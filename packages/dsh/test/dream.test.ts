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
  const state = f.runner.session(id)!;
  let n = 0;
  return {
    async call(name: string, args: Record<string, unknown> = {}, returned = true) {
      const tool = state.tools.find(t => t.name === name)!;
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
      const page = JSON.parse(await s.call("daylog_read"));
      assert.equal(page.records[0].ref, "daylog:2026-11-30:0");
      await s.call("daylog_read", {}, false);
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
      const page = JSON.parse(await s.call("daylog_read"));
      assert.equal(page.records[0].ref, "daylog:2026-12-01:0");
      await s.call("dream_note");
      await s.call("dream_finish");
      s.end();
    });
    assert.equal(next.status, "done");
    if (next.status === "done") assert.equal(next.note.unfinished, undefined);
    assert.deepEqual(f.prompts, []);
  } finally { await f.runner.close(); f.memory.close(); }
});

test("the existing pipeline retries all unread logs after a failed session and discards proposed writes", async () => {
  using work = mkdtempDisposableSync(join(tmpdir(), "pa-dream-fallback-"));
  const f = fixture(work.path);
  try {
    const outcome = await f.runner.run(date, async run => {
      const s = session(f, run, "interrupted");
      const { records: [record] } = JSON.parse(await s.call("daylog_read"));
      const proposal = await s.call("memory_propose", { op: "add", text, evidence: [{ ref: record.ref, quote: record.text }] });
      assert.match(proposal, /已接受/);
      await s.call("dream_note");
      await s.call("dream_finish");
      s.end("error");
    });
    assert.equal(outcome.status, "done");
    assert.equal(f.prompts.length, 1);
    assert.match(f.prompts[0], /2026-11-30/);
    assert.match(f.prompts[0], /2026-12-01/);
    assert.deepEqual(f.memory.listActiveFacts(), []);
    assert.ok(existsSync(join(work.path, file)));
  } finally { await f.runner.close(); f.memory.close(); }
});

test("timeout starts fallback, and a failed fallback leaves the checkpoint untouched", async () => {
  using work = mkdtempDisposableSync(join(tmpdir(), "pa-dream-timeout-"));
  const f = fixture(work.path, 10, true);
  try {
    const outcome = await f.runner.run(date, async run => {
      const s = session(f, run, "timed-out");
      await s.call("daylog_read");
      // Run the real timeout with a referenced handle so node:test waits for the abort.
      await new Promise<void>(resolve => {
        const guard = setTimeout(resolve, 1000);
        run.signal.addEventListener("abort", () => { clearTimeout(guard); resolve(); }, { once: true });
      });
    });
    assert.equal(outcome.status, "failed");
    assert.equal(f.prompts.length, 1);
    assert.equal(existsSync(join(work.path, file)), false);
    assert.equal(f.memory.getDreamNote(date), undefined);
  } finally { await f.runner.close(); f.memory.close(); }
});
