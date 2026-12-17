import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { dedupeBatch, invalidationVerdict, isQuestionOnly, isRestatement, localDate, localStamp, losesDetail, mayInvalidate, pastDueToEpisode, sourceMessage } from "../src/dream-guards.ts";
import { buildDraftDreamingPrompt, formatRecallBlock, sanitizeStagingText } from "../src/dreaming.ts";
import { PaMemory } from "../src/index.ts";
import type { MemoryFact } from "../src/types.ts";

const fact = (id: string, text: string, entities: string[] = []) =>
  ({ id, text, entities, tags: [], provenance: { source: "u", trust: "user" } }) as unknown as MemoryFact;

/** Two-stage fake LLM: stage 1 returns drafts, stage 2 returns the given actions. */
function fakeLlm(drafts: unknown[], actions: unknown[]) {
  let calls = 0;
  return {
    get calls() {
      return calls;
    },
    async complete() {
      calls++;
      return JSON.stringify(calls === 1 ? { drafts } : { actions });
    },
  };
}

describe("Dreaming guards", () => {
  it("refuses an invalidation that drops a weekday/time without replacing it", () => {
    const old = fact("o1", "我每周二下午4点去做理疗");
    assert.equal(losesDetail(old.text, "我在康复中心做理疗，医生姓林"), true);
    assert.equal(mayInvalidate(old, "MERGE", "我在康复中心做理疗，医生姓林"), false);
    assert.equal(mayInvalidate(old, "SUPERSEDE", "理疗改到每周五下午4点了"), true);
    assert.equal(mayInvalidate(fact("o2", "房租每月6800元"), "SUPERSEDE", "房租涨到每月7200元"), true);
  });

  it("refuses a MERGE that does not carry the old fact's content", () => {
    const old = fact("o3", "我们部门的新系统内部叫北极星");
    assert.equal(mayInvalidate(old, "MERGE", "我最近忙着北极星上线，组长老是加班"), false);
    assert.equal(mayInvalidate(old, "MERGE", "我们部门的新系统内部叫北极星，下月上线"), true);
  });

  it("treats a pure restatement as no change, but not a new entity", () => {
    const old = fact("o4", "我家狗叫豆包，吃的是皇家狗粮", ["豆包", "皇家狗粮"]);
    assert.equal(isRestatement(old, { text: "豆包吃的是皇家狗粮", entities: ["豆包"] }), true);
    assert.equal(isRestatement(old, { text: "豆包改吃冠能狗粮了", entities: ["豆包", "冠能"] }), false);
  });

  it("dedupes near-identical candidates but keeps facts about different people", () => {
    const a = { text: "我下周三去北京出差", supersedes: [] as string[] };
    const b = { text: "我下周三要去北京出差", supersedes: ["x"] };
    const out = dedupeBatch([a, b]);
    assert.equal(out.length, 1);
    assert.deepEqual(out[0].supersedes, ["x"]);
    assert.equal(dedupeBatch([{ text: "我不吃香菜", supersedes: [] }, { text: "我老婆不吃香菜", supersedes: [] }]).length, 2);
    assert.equal(dedupeBatch([{ text: "我周三上瑜伽课", supersedes: [] }, { text: "我周五上瑜伽课", supersedes: [] }]).length, 2);
    const kidA = { text: "小米每周六在少年宫上舞蹈课", supersedes: [] as string[], entities: ["小米", "少年宫"] };
    const kidB = { text: "豆豆每周六在少年宫上舞蹈课", supersedes: [] as string[], entities: ["豆豆", "少年宫"] };
    assert.equal(dedupeBatch([kidA, kidB]).length, 2);
  });

  it("never lets one dated event replace another from a different year", () => {
    const old = fact("o5", "我2024年负责过一个报表迁移项目");
    assert.equal(invalidationVerdict(old, "MERGE", "我2026年在做一个风控模型项目"), "different_event");
    assert.equal(invalidationVerdict(old, "SUPERSEDE", "我2024年负责过报表迁移项目，用了三个月"), null);
  });

  it("lets an explicit change drop the old time, but not a silent rewrite", () => {
    const old = fact("o6", "我每周四晚上7点去社区合唱团排练");
    assert.equal(invalidationVerdict(old, "SUPERSEDE", "合唱团排练不去了，改去学陶艺"), null);
    assert.equal(invalidationVerdict(old, "SUPERSEDE", "我在社区合唱团唱女中音"), "would_lose_detail");
    assert.equal(invalidationVerdict(old, "MERGE", "合唱团排练不去了，改去学陶艺"), "would_lose_detail");
    assert.equal(invalidationVerdict(old, "ADD", "我在学陶艺"), "not_invalidating");
  });

  it("reads the change cue from the user's own message when the rewrite drops it", () => {
    const old = fact("o7", "我每年3月在城东那家诊所做洗牙");
    const said = ["今天好热", "今年开始改去城西的牙科诊所洗牙了"];
    const next = "我今年开始在城西的牙科诊所洗牙";
    assert.equal(sourceMessage(next, said), said[1]);
    assert.equal(invalidationVerdict(old, "SUPERSEDE", next), "would_lose_detail");
    assert.equal(invalidationVerdict(old, "SUPERSEDE", next, sourceMessage(next, said)), null);
    assert.equal(sourceMessage(next, ["今天好热"]), "");
  });

  it("stores a schedule whose end already passed as an episode, not as expired", () => {
    const now = new Date("2026-11-25T15:30:00Z");
    assert.deepEqual(pastDueToEpisode("schedule", "2026-10-06T00:00:00+08:00", now), { kind: "episode", expiresAt: null });
    assert.deepEqual(pastDueToEpisode("schedule", "2026-12-06T00:00:00+08:00", now), { kind: "schedule", expiresAt: "2026-12-06T00:00:00+08:00" });
    assert.deepEqual(pastDueToEpisode("preference", null, now), { kind: "preference", expiresAt: null });
  });

  it("recognises question-only turns", () => {
    assert.equal(isQuestionOnly("我爸的眼药水是哪个牌子来着？"), true);
    assert.equal(isQuestionOnly("搬家了，新地址在滨江，物业电话多少？"), false);
    assert.equal(isQuestionOnly("我什么都吃"), false);
  });

  it("formats local wall-clock time instead of UTC", () => {
    assert.equal(localStamp("2026-03-01T17:10:00Z", "Asia/Shanghai"), "2026-03-02 01:10 周一");
    assert.equal(localDate(new Date("2026-03-01T17:10:00Z"), "Asia/Shanghai"), "2026-03-02");
  });
});

describe("staging and Dreaming prompt", () => {
  it("keeps the end of a long message and drops small talk", () => {
    const filler = "今天在单位开了一整天的会，中午食堂排队排了好久，下午还要改报表，".repeat(6);
    const long = filler + "对了，我的牙医复诊改到下周六上午十点了。";
    const note = sanitizeStagingText(long);
    assert.ok(note != null);
    assert.ok([...note].length <= 200);
    assert.ok(note.includes("牙医复诊改到下周六上午十点"), note);
    assert.ok(note.startsWith("今天在单位开了"));
    assert.equal(sanitizeStagingText("哈哈好累啊，随便聊聊"), null);
    assert.equal(sanitizeStagingText("嗯嗯好的，谢谢啦"), null);
    assert.ok(sanitizeStagingText("好累，帮我订周五去上海的高铁"));
  });

  it("gives the LLM local times and cuts long assistant replies", () => {
    const longReply = "推荐你试试这几家：".padEnd(400, "某某餐厅环境不错，");
    const p = buildDraftDreamingPrompt(
      [
        { id: "1", ts: "2026-03-01T17:10:00Z", role: "user", source: "u", text: "周末想请同事吃饭" },
        { id: "2", ts: "2026-03-01T17:11:00Z", role: "assistant", source: "a", text: longReply },
      ],
      { now: new Date("2026-03-01T18:00:00Z"), timeZone: "Asia/Shanghai" },
    );
    const payload = JSON.parse(p.user.slice(p.user.indexOf("{")));
    assert.equal(payload.today, "2026-03-02 02:00 周一");
    assert.equal(payload.conversation[0].time, "2026-03-02 01:10 周一");
    assert.ok([...payload.conversation[1].text].length < 160);
    assert.match(p.system, /只写他说过或确认过的/);
  });
});

describe("runDreaming with guards", () => {
  it("skips extraction when the user only asked questions", async () => {
    const mem = new PaMemory({ dbPath: ":memory:" });
    const llm = fakeLlm([{ text: "x" }], []);
    const res = await mem.runDreaming(
      [
        { id: "1", ts: "2026-03-01T10:00:00Z", role: "user", source: "u", text: "我爸的眼药水是哪个牌子来着？" },
        { id: "2", ts: "2026-03-01T10:00:05Z", role: "assistant", source: "a", text: "是某某牌的。" },
      ],
      llm,
    );
    assert.equal(res.status, "empty");
    assert.equal(llm.calls, 0);
    mem.close();
  });

  it("keeps an old fact active when the LLM's MERGE would lose its schedule, and still applies a clean SUPERSEDE", async () => {
    const mem = new PaMemory({ dbPath: ":memory:" });
    mem.addFact({ id: "boss", text: "我的组长是周姐，每周四上午10点开周会", provenance: { source: "u", trust: "user" }, entities: ["周姐", "周会"], tags: ["work"] });
    mem.addFact({ id: "gym", text: "我每周二晚上去健身房", provenance: { source: "u", trust: "user" }, entities: ["健身房"], tags: ["habit"] });
    const llm = fakeLlm(
      [{ text: "周姐最近一直催进度" }, { text: "健身改到每周三晚上" }, { text: "健身改成每周三晚上" }],
      [
        { op: "MERGE", text: "我在赶项目，组长周姐一直催进度", entities: ["周姐"], supersedes: ["boss"] },
        { op: "SUPERSEDE", text: "我改成每周三晚上去健身房", entities: ["健身房"], supersedes: ["gym"] },
        { op: "SUPERSEDE", text: "我改为每周三晚上去健身房", entities: ["健身房"], supersedes: ["gym"] },
      ],
    );
    const res = await mem.runDreaming(
      [{ id: "1", ts: "2026-03-01T10:00:00Z", role: "user", source: "u", text: "周姐天天催进度。对了健身改到每周三晚上了" }],
      llm,
      new Date("2026-03-01T15:00:00Z"),
      { timeZone: "Asia/Shanghai" },
    );
    assert.equal(res.status, "done");
    assert.deepEqual(res.invalidatedFactIds, ["gym"]);
    assert.equal(mem.getFact("boss")?.invalidAt, null, "boss fact kept");
    assert.deepEqual(res.rejectedInvalidations?.map((r) => r.factId), ["boss"]);
    assert.equal(res.newFacts.length, 2, "duplicate SUPERSEDE collapsed");
    assert.equal(res.digest?.date, "2026-03-01");
    mem.close();
  });

  it("stores key, source and said-at time, and shows same-key facts to Stage 2 which decides", async () => {
    const mem = new PaMemory({ dbPath: ":memory:" });
    const day1 = fakeLlm(
      [
        { subject: "我", aspect: "排练时间", category: "爱好", src: ["m1"], text: "我每周四晚上去合唱团排练", entities: ["合唱团"], kind: "preference" },
        { subject: "我", aspect: "声部", category: "爱好", src: ["m2"], text: "我在合唱团唱女中音", entities: ["合唱团"], kind: "profile" },
      ],
      [],
    );
    const r1 = await mem.runDreaming(
      [
        { id: "a", ts: "2026-03-01T02:00:00Z", role: "user", source: "u", text: "我每周四晚上去合唱团排练" },
        { id: "b", ts: "2026-03-01T02:05:00Z", role: "user", source: "u", text: "我唱女中音" },
      ],
      day1,
      new Date("2026-03-01T15:00:00Z"),
      { timeZone: "Asia/Shanghai" },
    );
    assert.equal(r1.newFacts.length, 2);
    const rehearsal = r1.newFacts.find((f) => f.aspect === "排练时间");
    assert.ok(rehearsal != null);
    assert.equal(rehearsal.saidAt, "2026-03-01T02:00:00Z");
    assert.deepEqual(rehearsal.sourceIds, ["a"]);
    assert.ok(rehearsal.entities.includes("爱好"), "category becomes an entity");
    assert.deepEqual(mem.listKnownKeys().map((k) => k.aspect).sort(), ["声部", "排练时间"]);

    const prompts: string[] = [];
    const day2 = {
      calls: 0,
      async complete(req: { user: string }) {
        this.calls++;
        prompts.push(req.user);
        if (this.calls === 1) {
          return JSON.stringify({ drafts: [{ subject: "我", aspect: "排练时间", src: ["m1"], text: "合唱团排练改到每周六下午", entities: ["合唱团"], kind: "preference" }] });
        }
        return JSON.stringify({ actions: [{ draft: 0, op: "SUPERSEDE", text: "合唱团排练改到每周六下午", entities: ["合唱团"], supersedes: [rehearsal.id] }] });
      },
    };
    const r2 = await mem.runDreaming(
      [{ id: "c", ts: "2026-03-02T11:00:00Z", role: "user", source: "u", text: "合唱团排练改到每周六下午了" }],
      day2,
      new Date("2026-03-02T15:00:00Z"),
      { timeZone: "Asia/Shanghai" },
    );
    assert.equal(day2.calls, 2);
    assert.match(prompts[0], /我｜排练时间/, "Stage 1 sees known keys");
    assert.match(prompts[1], /"key": "我｜排练时间"/, "Stage 2 sees the same-key fact with its key");
    assert.deepEqual(r2.invalidatedFactIds, [rehearsal.id]);
    assert.equal(r2.newFacts[0].aspect, "排练时间");
    assert.equal(r2.newFacts[0].saidAt, "2026-03-02T11:00:00Z");
    const now = r2.newFacts[0];
    const prev = mem.previousVersions([now.id]);
    assert.deepEqual(prev.get(now.id)?.map((f) => f.id), [rehearsal.id]);
    const block = formatRecallBlock([now], prev);
    assert.match(block, /合唱团排练改到每周六下午\n {4}· 此前（说于 2026-03-01 \d\d:00 周日，已被上条取代）：我每周四晚上去合唱团排练/);
    mem.close();
  });
});

