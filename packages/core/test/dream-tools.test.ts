import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { test, type TestContext } from "node:test";
import { createDreamTools, PaMemory, SCHEMA_VERSION } from "../src/index.ts";

function memoryFixture(t: TestContext) {
  const mem = new PaMemory({ dbPath: ":memory:" });
  t.after(() => mem.close());
  return mem;
}

const now = new Date("2026-12-02T00:10:00+08:00");
const log = { overview: () => "", turn: () => "", result: () => "", search: () => "", unfinished: () => [] };
const make = (mem: PaMemory, limits?: { adds: number; changes: number }) => {
  const run = createDreamTools(mem, log, { date: "2026-12-02", now, limits });
  return Object.assign(run, {
    call: async (name: string, args: Record<string, unknown> = {}) => (run.tools.find(t => t.name === name) ?? assert.fail("Expected run.tools.find")).execute(args),
  });
};
const userQuote = "我把资料放在工作台了。";
const rawRef = "daylog:2026-12-01:0";
const quote = { ref: rawRef, quote: userQuote };
const at = "2026-12-01T10:00:00Z";

test("mobile edits and undo append idempotent journal requests without changing versions", t => {
  const mem = memoryFixture(t);
  const older = mem.addFact({ text: "资料放在工作台", provenance: { source: "test", trust: "user" } });
  const batch = (date: string, original: typeof older, id: string) => mem.commitToolDream(
    { date, added: [], changed: [], invalidated: [], questions: [] },
    [{ id, op: "supersede", text: "资料在柜子里", targets: [original], trust: "user",
      evidence: [{ ref: rawRef, quote: userQuote, at }] }],
    now, date, "{}", "Asia/Shanghai",
  );
  batch("2026-12-01", older, "batch-fact");
  assert.equal(mem.mobileMemory({ action: "undo", id: "tool:2026-12-01" }).status, 202);
  assert.ok(mem.getFact(older.id)?.invalidAt);
  assert.equal(mem.getFact("batch-fact")?.invalidAt,null);
  batch("2026-12-02", (mem.getFact("batch-fact") ?? assert.fail("Expected mem.getFact")), "next-fact");
  const edit = { action: "edit", id: "next-fact", version: "next-fact", text: "资料在书架上", requestId: "request" };
  const first = mem.mobileMemory(edit);
  assert.equal(first.status, 202);
  assert.deepEqual(mem.mobileMemory(edit), first);
  assert.equal(mem.mobileMemory({ ...edit, text: "另一条更正" }).status, 409);
  assert.equal(mem.mobileMemory({ action: "undo", id: "tool:2026-12-02" }).status, 202);
  assert.equal(mem.listActiveFacts().at(0)?.text, "资料在柜子里");
  assert.equal(mem.layers.journalWindow().through,3);
  assert.equal(mem.mobileMemory({ action: "export" }).status, 200);
});

test("evidence must come from tool results in this run, including external results", async t => {
  const mem = memoryFixture(t);
  const run = make(mem);
  const proposal = { op: "add", text: "资料在工作台", evidence: [{ ref: rawRef, quote: "我把资料 放在工作台了" }] };
  assert.match(await run.call("memory_propose", proposal), /已返回的工具结果/);
  run.recordToolResult({ tool: "daylog_turn", text: userQuote, sources: [{ ...quote, at, text: userQuote, trust: "user" }] });
  assert.match(await run.call("memory_propose", { ...proposal, evidence: [...proposal.evidence, { ref: rawRef, quote: "我把钥匙丢了" }] }), /未接受/);
  assert.match(await run.call("memory_propose", { ...proposal, evidence: [{ ref: "daylog:wrong", quote: userQuote }] }), /未接受/);
  assert.match(await run.call("memory_propose", proposal), /已接受/);
  const external = { ref: "tool:future_source", quote: "维护窗口改到下周五" };
  run.recordToolResult({ tool: "future_source", text: "工单 R-4：维护窗口改到下周五。" });
  assert.match(await run.call("memory_propose", { op: "add", text: "工单 R-4 的维护改到下周五", evidence: [external] }), /已接受/);
  assert.match(await run.call("memory_propose", { ...proposal, text: "工作台上放着资料", evidence: [quote, external] }), /已接受/);
  assert.match(await make(mem).call("memory_propose", { ...proposal, evidence: [external] }), /未接受/);
  assert.match(await run.call("dream_finish"), /先调用/);
  await run.call("dream_note");
  await run.call("dream_finish");
  const completed = run.complete();
  assert.ok(completed != null);
  assert.equal(mem.listActiveFacts().length, 0);
  mem.commitToolDream(completed.note, completed.proposals, now, "2026-12-02", "{}", "Asia/Shanghai");
  const mixed = mem.getFact(completed.note.added[2].factId);
  assert.ok(mixed != null);
  assert.equal(mixed.provenance.ref, rawRef);
  assert.deepEqual(new Set(mem.factEvidence(mixed.id).map(e => e.ref)), new Set([rawRef, external.ref]));
  assert.equal(mem.getFact(completed.note.added[1].factId)?.provenance.trust, "external");
  assert.deepEqual(mem.getDreamNote("2026-12-02"), completed.note);
});

test("source exclusion needs a user observation and only takes effect on successful commit", async t => {
  const mem = memoryFixture(t);
  const event={source:"chat",event:"m1",at,author:"user",trust:"user" as const,text:userQuote};
  const ref=(mem.layers.observe(event) ?? assert.fail("Expected mem.layers.observe"));
  const authority=(mem.layers.observe({...event,event:"m2",text:"请忘掉刚才的经历"}) ?? assert.fail("Expected mem.layers.observe"));
  const fact=mem.addFact({text:userQuote,sourceIds:[ref.slice(3)],provenance:{source:"chat",trust:"user"}});
  const run=make(mem);
  const request={target:ref,authority,quote:"请忘掉刚才的经历",scope:"event"};
  assert.match(await run.call("dream_exclude",request),/未接受/);
  run.recordToolResult({tool:"mem",text:"",sources:[{ref:authority,at,text:request.quote,trust:"user"}]});
  assert.match(await run.call("dream_exclude",request),/已暂存/);
  assert.ok(mem.getFact(fact.id));
  assert.equal(run.complete(),undefined);
  await run.call("dream_note");await run.call("dream_finish");
  const result=(run.complete() ?? assert.fail("Expected run.complete"));
  mem.commitToolDream(result.note,result.proposals,now,"2026-12-02","{}","Asia/Shanghai",result.edits,result.base,undefined,result.exclusions);
  assert.equal(mem.getFact(fact.id),null);
  assert.equal(mem.layers.observe(event),undefined);
  assert.ok(mem.layers.observe({...event,event:"independent"}));
  assert.deepEqual(mem.listNegatives(),[]);
});

test("calendar and todo time/title repeats are rejected, and reasons and outcomes are allowed", async t => {
  const mem = memoryFixture(t);
  const run = make(mem);
  run.recordToolResult({ tool: "calendar", text: "e12@2026-12-01 测试评审 · 2026-12-01 15:00 · 至 2026-12-01 16:00 · 线上" });
  run.recordToolResult({ tool: "todo", text: "t3 交预算 · 截止 2026-12-05 · 未完成" });
  run.recordToolResult({ tool: "future_source", text: "打样延迟，因为测试评审发现了过热问题。" });
  const propose = (text: string) => run.call("memory_propose", { op: "add", text, evidence: [{ ref: "tool:future_source", quote: "测试评审发现了过热问题" }] });
  assert.match(await propose("2026-12-01 15:00 参加测试评审"), /日程或待办已有/);
  assert.match(await propose("十二月一日下午三点到四点参加测试评审"), /日程或待办已有/);
  assert.match(await propose("12月5日交预算"), /日程或待办已有/);
  assert.match(await propose("2026-12-01 15:00 测试评审发现过热问题，打样因此延迟"), /已接受/);
});

test("supersede, merge and invalidate use source timestamps and the per-night change cap", async t => {
  const mem = memoryFixture(t);
  const old = (text: string) => mem.addFact({ text, validAt: "2026-11-30T10:00:00Z", provenance: { source: "user", trust: "user" } });
  const first = old("资料在柜子里");
  const second = old("设计草稿用蓝色文件夹");
  const run = make(mem, { adds: 1, changes: 1 });
  run.recordToolResult({ tool: "daylog_turn", text: userQuote, sources: [
    { ref: "old", at: "2026-11-29T10:00:00Z", text: userQuote, trust: "user" },
    { ref: rawRef, at, text: userQuote, trust: "user" },
  ] });
  assert.match(await run.call("memory_propose", { op: "invalidate", targets: [first.id], why: "旧位置作废", evidence: [{ ...quote, ref: "old" }] }), /更新的原话/);
  assert.match(await run.call("memory_propose", { op: "supersede", targets: [first.id], text: "资料在工作台", evidence: [{ ...quote, ref: "old" }] }), /更新的原话/);
  assert.match(await run.call("memory_propose", { op: "merge", targets: [first.id], text: "会议取消", evidence: [quote] }), /不能取代/);
  assert.match(await run.call("memory_propose", { op: "supersede", targets: [first.id], text: "资料在工作台", subject: "资料", aspect: "位置", evidence: [quote] }), /已接受/);
  assert.match(await run.call("memory_propose", { op: "invalidate", targets: [second.id], why: "作废", evidence: [quote] }), /到上限/);
  assert.match(await run.call("memory_propose", { op: "add", text: "有关资料", evidence: [quote] }), /已接受/);
  assert.match(await run.call("memory_propose", { op: "add", text: "另一件事", evidence: [quote] }), /到上限/);
  await run.call("dream_note");
  await run.call("dream_finish");
  const completed = run.complete();
  assert.ok(completed != null);
  mem.commitToolDream(completed.note, completed.proposals, now, "2026-12-02", "{}", "Asia/Shanghai");
  assert.equal(mem.memoryHistory("资料", "位置")[0]?.text, "资料在工作台");
  assert.equal(mem.previousVersions([completed.note.changed[0].factId]).get(completed.note.changed[0].factId)?.[0]?.id, first.id);
  assert.equal(mem.getFact(second.id)?.invalidAt, null);
});

test("an existing v4 database is refused without changing provenance or schema", () => {
  const path = join(mkdtempSync(join(tmpdir(), "pa-mem-v4-")), "mem.db");
  const original = new PaMemory({ dbPath: path });
  const f = original.addFact({ text: "旧记忆", provenance: { source: "old", trust: "user", ref: "old-ref" } });
  original.close();
  using db = new DatabaseSync(path);
  db.exec("DROP TABLE fact_evidence; DROP TABLE negatives; DROP TABLE dream_notes; PRAGMA user_version=4");
  assert.throws(() => new PaMemory({ dbPath: path }), /memory-init/);
  assert.equal(JSON.parse(String((db.prepare("SELECT provenance FROM facts WHERE id=?").get(f.id) ?? assert.fail("Expected db.prepare")).provenance)).ref, "old-ref");
  assert.equal((db.prepare("SELECT count(*) n FROM sqlite_master WHERE name IN ('fact_evidence','negatives','dream_notes')").get() ?? assert.fail("Expected db.prepare")).n,0);
  assert.equal(db.prepare("PRAGMA user_version").get()?.user_version, 4);
  assert.ok(SCHEMA_VERSION > 4);
});

test("mixed exclusion and edit roll back together, then advance each affected L2 once", async t => {
  const mem = memoryFixture(t);
  const layers = mem.layers;
  const stamp = new Date(Date.now() - 1000);
  const observe = (event: string, text: string, author = "assistant") =>
    (layers.observe({ source: "fixture", event, text, at: stamp.toISOString(), author, trust: author === "user" ? "user" : "system" }) ?? assert.fail("Expected layers.observe"));
  const target = observe("first", "实测排版");
  const independent = observe("second", "实测排版");
  const authority = observe("request", "忘记第一次实验", "user");
  const note = (date: string) => ({ date, added: [], changed: [], invalidated: [], questions: [] });
  mem.commitToolDream(note("2026-01-01"), [target, independent].map((ref, i) => ({
    id: "f" + i, op: "add", targets: [], trust: "system", text: "实验 " + i,
    evidence: [{ ref, at: stamp.toISOString(), quote: "实测排版" }],
  })), stamp, "", "{}", "UTC", [
    { doc: "user", id: "old", op: "add", baseRevision: 0, title: "初版", content: "实验一", refs: ["L1/f0"] },
    { doc: "self", id: "old", op: "add", baseRevision: 0, title: "判断", content: "实验一", refs: ["L1/f0"] },
    { doc: "user", id: "keep", op: "add", baseRevision: 0, title: "独立", content: "实验二", refs: ["L1/f1"] },
  ]);
  await mem.journalWrite("旧引用", ["L2/self/old"], "UTC");
  await mem.journalWrite("独立引用", ["L2/user/keep"], "UTC");
  const commit = (baseRevision: number) => mem.commitToolDream(note("2026-01-02"), [], new Date(), "", "{}", "UTC",
    [{ doc: "user", id: "keep", op: "edit", baseRevision, content: "保留修改" }],
    undefined, { boundary: 9, endTime: 10, journalEnd: 2 }, [{ target, authority, scope: "event" }]);
  const prior = layers.cycle();
  assert.throws(() => commit(0), /版本/);
  assert.equal(layers.hidden(target), false);
  assert.ok(mem.getFact("f0"));
  assert.deepEqual(layers.cycle(), prior);
  commit(1);
  assert.deepEqual([layers.versions().user, layers.versions().self], [2, 2]);
  assert.equal(layers.hidden(target), true);
  assert.equal(layers.hidden(independent), false);
  assert.equal(mem.getFact("f0"), null);
  assert.ok(mem.getFact("f1"));
  assert.match(prior.text, /实验一/);
  assert.doesNotMatch(layers.cycle().text, /实验一/);
  assert.match(layers.cycle().text, /保留修改/);
  assert.equal(layers.entries("self").length, 0);
  assert.equal(mem.journalRange(0, 2).entries.length, 1);
  assert.deepEqual((await mem.journalRead("UTC")).entries?.map(e => e.content), ["独立引用"]);
});

test("historical reads, forward and reverse references agree after a move and retirement", async t => {
  t.mock.timers.enable({ apis: ["Date"], now: Date.parse(at) });
  const mem = memoryFixture(t);
  const { layers } = mem;
  const facts = ["原始观察", "后续观察"].map((text, i) => {
    const ref = layers.observe({ source: "work", event: String(i), text, at, author: "assistant", trust: "system" });
    assert.ok(ref);
    return mem.addFact({ text, sourceIds: [ref.slice(3)], provenance: { source: "work", trust: "system" } });
  });
  const ref = "L2/self/layout";
  const entry = { doc: "self", id: "layout" } as const;
  layers.apply([{ ...entry, op: "add", baseRevision: 0, title: "初稿", content: "第一版", refs: ["L1/" + facts[0].id] }]);
  const first = new Date().toISOString();
  t.mock.timers.tick(100);
  layers.apply([{ ...entry, op: "edit", baseRevision: 1, content: "第二版", refs: ["L1/" + facts[1].id] }]);
  t.mock.timers.tick(100);
  layers.apply([{ ...entry, op: "move", baseRevision: 2, position: 9 }]);
  const moved = new Date().toISOString();
  t.mock.timers.tick(100);
  layers.apply([{ ...entry, op: "retire", baseRevision: 3 }]);
  for (const [time, version, position] of [[first, 0, 0], [moved, 1, 9]] as const) {
    const query = async (...args: string[]) => (await mem.query([...args, "--at", time], new AbortController().signal)).data;
    const content = version ? "第二版" : "第一版";
    assert.partialDeepStrictEqual(await query("read", ref), { item: { content, position } });
    assert.match(JSON.stringify(await query("read", "L2/self")), new RegExp(content));
    assert.match(JSON.stringify(await query("refs", ref)), new RegExp(facts[version].id));
    for (const [i, fact] of facts.entries()) {
      assert.equal(JSON.stringify(await query("refs", "L1/" + fact.id, "--reverse")).includes(ref), i === version);
    }
  }
  assert.equal(layers.entries("self").length, 0);
});
