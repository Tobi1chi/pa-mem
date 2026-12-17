import assert from "node:assert/strict";
import { existsSync, mkdtempDisposableSync, readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import type { SessionEvent } from "@deepseek-ai/dsh-session";
import { PaMemory } from "@pa-mem/core";
import { createNightlyDream, type DreamAgentRun } from "../src/dream.ts";
import { createDayLogWriter, DEFAULT_DAY_LOG } from "../src/daylog.ts";

const text = "我把项目用的示波器和测试转接头放在实验室三号工作台上。";
const days = ["2026-11-30", "2026-12-01"];
const date = "2026-12-02";
const file = ".dreamed.json";

function fixture(dir: string, timeoutMs = 1000, fallbackFails = false) {
  const memory = new PaMemory({ dbPath: ":memory:" });
  const write = createDayLogWriter(dir, "Asia/Shanghai", { keepDays: 0, maxMB: 0 });
  for (const day of days) write({ type: "user/message", id: day, sessionId: "pa-main", ts: day + "T10:00:00Z",
    turn: 1, source: { kind: "user" }, content: [{ type: "text", text }] });
  const prompts: string[] = [];
  const runner = createNightlyDream({ memory, dayLogDir: dir, timeZone: "Asia/Shanghai", retention: DEFAULT_DAY_LOG,
    replyTools: ["im_send"], timeoutMs, logError() {}, llm: { async complete({ user }) {
      prompts.push(user);
      if (fallbackFails) throw new Error("fake fallback failure");
      return '{"drafts":[]}';
    } },
  });
  return { runner, memory, prompts };
}

type Fixture = ReturnType<typeof fixture>;

function session(f: Fixture, run: DreamAgentRun, id: string) {
  run.bind(id);
  const state = f.runner.session(id);
  assert.ok(state != null);
  let n = 0;
  return {
    async call(name: string, args: Record<string, unknown> = {}, returned = true) {
      const tool = state.tools.find(t => t.name === name);
      assert.ok(tool != null);
      const callId = String(++n);
      state.observe({ type: "tool/call", data: { name, callId } } as unknown as SessionEvent);
      const text = await tool.execute(args);
      if (returned) state.observe({ type: "tool/result", data: { message: { toolCallId: callId, content: [{ type: "text", text }] } } } as unknown as SessionEvent);
      return text;
    },
    end(kind = "completed") {
      state.observe({ type: "turn/end", data: { reason: { kind } } } as unknown as SessionEvent);
    },
  };
}

test("only returned pages advance on dream_finish and unfinished dates resume the next night", async () => {
  using work = mkdtempDisposableSync(join(tmpdir(), "pa-tool-dream-"));
  const f = fixture(work.path);
  const checkpoint = join(work.path, file);
  try {
    const first = await f.runner.run(date, async run => {
      const s = session(f, run, "fresh-1");
      const page = JSON.parse(await s.call("daylog_overview"));
      assert.equal(page.turns[0].user[0].ref, "daylog:2026-11-30:0");
      await s.call("daylog_overview", {}, false);
      await s.call("dream_note");
      await s.call("dream_finish");
      s.end("blocked"); // The driver refuses the extra step after the finish result.
      assert.equal(existsSync(checkpoint), false);
    });
    assert.equal(first.status, "done");
    if (first.status !== "done") return;
    assert.deepEqual(first.note.unfinished, [{ date: "2026-12-01", from: 0 }]);
    assert.equal(f.runner.session("fresh-1"), undefined);
    assert.ok(JSON.parse(readFileSync(checkpoint, "utf8"))["2026-11-30.jsonl"].offset > 0);
    const next = await f.runner.run("2026-12-03", async run => {
      const s = session(f, run, "fresh-2");
      const page = JSON.parse(await s.call("daylog_overview"));
      assert.equal(page.turns[0].user[0].ref, "daylog:2026-12-01:0");
      await s.call("dream_note");
      await s.call("dream_finish");
      s.end();
    });
    assert.equal(next.status, "done");
    if (next.status === "done") assert.equal(next.note.unfinished, undefined);
    assert.deepEqual(f.prompts, []);
  } finally { await f.runner.close(); f.memory.close(); }
});

test("failed session keeps both unread dates for the next run without a second pipeline", async () => {
  using work = mkdtempDisposableSync(join(tmpdir(), "pa-dream-fallback-"));
  const f = fixture(work.path);
  try {
    const outcome = await f.runner.run(date, async run => {
      const s = session(f, run, "interrupted");
      const { turns: [{ user: [record] }] } = JSON.parse(await s.call("daylog_overview"));
      const proposal = await s.call("memory_propose", { op: "add", text, evidence: [{ ref: record.ref, quote: record.text }] });
      assert.match(proposal, /已接受/);
      await s.call("dream_note");
      await s.call("dream_finish");
      s.end("error");
    });
    assert.equal(outcome.status, "failed");
    assert.equal(f.prompts.length, 0);
    assert.equal(existsSync(join(work.path, file)), false);
    await f.runner.run(date,async run => {
      const retry = session(f,run,"retry");
      for (const day of days) assert.match(await retry.call("daylog_overview",{date:day}),new RegExp(day));
      await retry.call("dream_note");
      await retry.call("dream_finish");
      retry.end();
    });
    assert.deepEqual(f.memory.listActiveFacts(), []);
    assert.ok(existsSync(join(work.path, file)));
  } finally { await f.runner.close(); f.memory.close(); }
});

test("timeout leaves checkpoint untouched without a fallback", async () => {
  using work = mkdtempDisposableSync(join(tmpdir(), "pa-dream-timeout-"));
  const f = fixture(work.path, 10, true);
  try {
    const outcome = await f.runner.run(date, async run => {
      const s = session(f, run, "timed-out");
      await s.call("daylog_overview");
      // Run the real timeout with a referenced handle so node:test waits for the abort.
      await new Promise<void>(resolve => {
        const guard = setTimeout(resolve, 1000);
        run.signal.addEventListener("abort", () => { clearTimeout(guard); resolve(); }, { once: true });
      });
    });
    assert.equal(outcome.status, "failed");
    assert.equal(f.prompts.length, 0);
    assert.equal(existsSync(join(work.path, file)), false);
    assert.equal(f.memory.getDreamNote(date), undefined);
  } finally { await f.runner.close(); f.memory.close(); }
});

test("quotes from a turn view and a full result count as evidence; PA lines alone do not", async () => {
  using work = mkdtempDisposableSync(join(tmpdir(), "pa-dream-evidence-"));
  const f = fixture(work.path);
  const write = createDayLogWriter(work.path, "Asia/Shanghai", { keepDays: 0, maxMB: 0 });
  const s0 = { sessionId: "pa-main", turn: 2 };
  const ts = "2026-12-01T11:00:00Z";
  write({ ...s0, type: "user/message", id: "u2", ts, source: { kind: "user" }, content: [{ type: "text", text: "我下周三去苏州出差" }] });
  write({ ...s0, type: "tool/call", step: 1, callId: "c1", name: "mail_read", ts, arguments: '{"id":"mail:9"}' });
  write({ ...s0, type: "tool/result", step: 1, id: "r1", callId: "c1", isError: false, ts,
    content: [{ type: "text", text: "酒店确认：苏州园区店，入住 12 月 9 日。" + "附加条款".repeat(200) }] });
  write({ ...s0, type: "turn/end", ts });
  try {
    const outcome = await f.runner.run(date, async run => {
      const s = session(f, run, "evidence");
      const overview = JSON.parse(await s.call("daylog_overview", { date: "2026-12-01" }));
      const turnRef = overview.turns.at(-1).turn;
      const view = JSON.parse(await s.call("daylog_turn", { ref: turnRef }));
      const user = view.records.find((r: { speaker: string }) => r.speaker === "用户");
      const tool = view.records.find((r: { speaker: string }) => r.speaker === "PA 工具");
      assert.match(await s.call("memory_propose", { op: "add", text: "用户下周三去苏州出差。",
        evidence: [{ ref: user.ref, quote: "下周三去苏州出差" }] }), /已接受/);
      assert.match(await s.call("memory_propose", { op: "add", text: "苏州出差住园区店。",
        evidence: [{ ref: tool.result.ref, quote: "苏州园区店" }] }), /已接受/);
      const full = JSON.parse(await s.call("daylog_result", { ref: tool.result.ref }));
      assert.match(await s.call("memory_propose", { op: "add", text: "酒店合同有附加条款。",
        evidence: [{ ref: tool.result.ref, quote: full.text.slice(-20) }] }), /已接受/);
      const hit = JSON.parse(await s.call("daylog_result", { ref: tool.result.ref, query: "入住" }));
      assert.match(await s.call("memory_propose", { op: "add", text: "酒店 12 月 9 日入住。",
        evidence: [{ ref: tool.result.ref, quote: hit.snippets[0].slice(0, 30) }] }), /已接受/);
      assert.match(await s.call("memory_propose", { op: "add", text: "PA 读过邮件。",
        evidence: [{ ref: tool.ref, quote: "mail_read" }] }), /未接受/);
      await s.call("dream_note");
      await s.call("dream_finish");
      s.end();
    });
    assert.equal(outcome.status, "done");
    assert.equal(f.memory.listActiveFacts().length, 4);
  } finally { await f.runner.close(); f.memory.close(); }
});

test("journal progress follows contiguous returned pages across failure, retry and daily cutover", async t => {
  const work = mkdtempDisposableSync(join(tmpdir(), "pa-journal-"));
  const f = fixture(work.path);
  t.after(async () => { await f.runner.close(); f.memory.close(); work.remove(); });
  const { memory, runner } = f;
  const write = (i: number) => memory.journalWrite("日记 " + i, [], "Asia/Shanghai");
  for (let i = 1; i <= 21; i++) await write(i);
  const night = (day: string, pages: number[], failed = false) => runner.run(day, async run => {
    assert.ok(run.startFork);
    run.startFork(42, 100);
    const s = session(f, run, day);
    const state = runner.session(day);
    assert.ok(state);
    assert.throws(() => state.readJournal(0), RangeError);
    for (const number of pages) {
      const result = state.readJournal(number);
      assert.equal(result.page, number + "/" + (run.journal.after ? 1 : 2));
      assert.equal(result.entries.length, run.journal.after ? 2 : number === 1 ? 20 : 1);
      state.record("journal_read", JSON.stringify(result));
    }
    if (day === "2026-12-03") await write(22);
    await s.call("dream_note");
    await s.call("dream_finish");
    s.end(failed ? "error" : "completed");
  });
  assert.equal((await night(date, [1, 2], true)).status, "failed");
  assert.equal(memory.layers.cycle().boundary, 0);
  for (const [day, pages, end] of [
    [date, [2], 0], ["2026-12-03", [1, 1], 20], ["2026-12-04", [], 20], ["2026-12-05", [1], 22],
  ] as const) {
    assert.equal((await night(day, [...pages])).status, "done");
    const cycle = memory.layers.cycle();
    assert.equal(cycle.batch, day);
    assert.equal(cycle.boundary, 42);
    assert.equal(cycle.journalEnd, end);
    assert.equal(cycle.versions.user + cycle.versions.self, 0);
    await runner.run(day, async () => assert.fail("duplicate night"));
  }
});
