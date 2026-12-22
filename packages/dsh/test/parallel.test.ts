import assert from "node:assert/strict";
import { channel } from "node:diagnostics_channel";
import { test, type TestContext } from "node:test";
import { setImmediate as flush } from "node:timers/promises";
import type { Context } from "@deepseek-ai/cordis";
import type { Agent } from "@deepseek-ai/dsh-agent";
import { formatRecallBlock, PaMemory, type MemoryFact } from "@pa-mem/core";
import { parallelRecall } from "../src/parallel.ts";

function fixture(t: TestContext, commit = false) {
  const memory = new PaMemory({ dbPath: ":memory:" });
  const data = { allowed: true, extra: [] as MemoryFact[], error: undefined as Error | undefined };
  const events: string[] = [], appended: { id: string; text: string }[] = [];
  const trace = channel("pa.trace");
  const record = (entry: unknown) => {
    const { action, status } = entry as { action: string; status: string };
    events.push(action + "/" + status);
  };
  trace.subscribe(record);
  let cleanup: () => Promise<void>;
  let hold: ReturnType<typeof Promise.withResolvers<void>> | undefined;
  const nodes: number[] = [];
  const history: { type: string; data: object }[] = [];
  function show(text: string, source: { kind: string; role?: string }) {
    nodes.push(history.length);
    history.push({ type: "user/message", data: { role: "user", source, content: [{ type: "text", text }] } });
  }
  const bus = {
    async appendContext(item: { id: string; text: string; beforeCommit(): void }) {
      if (hold) await hold.promise;
      item.beforeCommit();
      appended.push({ id: item.id, text: item.text });
      if (commit) show(item.text, { kind: "pa-fork-result", role: "recall" });
      return item.id;
    },
  };
  const ctx = {
    on() {}, get(name: string) { return name === "paAgentmsg" ? bus : undefined; },
    tools: { get: () => data.allowed },
    effect(setup: () => () => Promise<void>) { cleanup = setup(); },
  } as unknown as Context;
  const parent = { session: { id: "pa-main", surface: { nodes },
    eventAt: (seq: number) => history[seq], deriveEventMessage: (event: { data: object }) => event.data,
  } } as unknown as Agent;
  const inject = parallelRecall(ctx, memory, async () => {
    if (data.error) throw data.error;
    return data.extra;
  }, undefined, 5);
  t.after(async () => { hold?.resolve(); await cleanup(); trace.unsubscribe(record); memory.close(); });
  return {
    data, memory, events, appended, show,
    hold() { hold = Promise.withResolvers<void>(); return hold.resolve; },
    run(turn: number, step = 1, text = "纸风车") {
      return inject(parent, turn, step, "m" + turn + "-" + step, text, true, new AbortController().signal);
    },
    add(id: string) {
      memory.addFact({ id, text: "纸风车在二楼。", inferred: true, provenance: { source: "通知", trust: "external" } });
      return memory.recalledFacts(["L1/" + id], 1);
    },
  };
}

test("a miss, a duplicate or a timeout is diagnostic only; useful evidence is attached once", async t => {
  const f = fixture(t);
  assert.deepEqual(await f.run(1), []);
  f.data.extra = f.add("windmill");
  assert.deepEqual(await f.run(2), f.data.extra);
  assert.deepEqual(await f.run(2, 2), []);
  f.data.error = new DOMException("unavailable", "TimeoutError");
  assert.deepEqual(await f.run(3, 1, "另一件经历"), []);
  await flush();
  assert.equal(f.appended.length, 0);
  assert.ok(f.events.includes("recall.deep/no-experience"));
  assert.ok(f.events.includes("recall.deep/no-change"));
  assert.ok(f.events.includes("recall.deep/timeout"));
  f.data.error = undefined;
  f.data.extra.push(f.data.extra[0]);
  assert.deepEqual(await f.run(4, 2, "另一次经历"), []);
  await flush();
  assert.equal(f.appended.length, 1);
  const receipt = f.appended.at(0) ?? assert.fail("missing delivery");
  assert.equal(receipt.id, "pa-main:4:2:deep");
  assert.match(receipt.text, /第 4 轮第 2 步.*\n<pa-memory-recall>\n- \[L1\/windmill\]/);
  assert.match(receipt.text, /外部来源.*推断.*纸风车在二楼/);
  assert.equal(receipt.text.match(/L1\/windmill/g)?.length, 1);
  assert.doesNotMatch(receipt.text, /没有新增|不要说|用不上的忽略|长期记忆（/);
});

test("deep reply batches add only new evidence and ignore quoted blocks from other sources", async t => {
  const f = fixture(t, true);
  const [old, arc, fresh] = ["old", "arc", "fresh"].flatMap(id => f.add(id));
  const run = async (turn: number, ...facts: MemoryFact[]) => {
    f.data.extra = facts;
    assert.deepEqual(await f.run(turn, 1, "沿用上次的方案"), []);
    await flush();
  };
  f.show(formatRecallBlock([old]), { kind: "user" });
  f.show(formatRecallBlock([arc]), { kind: "pa-fork-result", role: "heartbeat" });
  await run(1, old, arc);
  await run(2, arc);
  await run(3, old, arc, fresh);
  await run(4, old);
  assert.deepEqual(f.appended.map(item => item.id), ["pa-main:1:1:deep", "pa-main:3:1:deep"]);
  assert.ok(f.appended[0].text.endsWith(formatRecallBlock([old, arc])));
  assert.ok(f.appended[1].text.endsWith(formatRecallBlock([fresh])));
  assert.equal(f.events.filter(e => e === "recall.deep/no-change").length, 2);
  f.show(formatRecallBlock([{ ...old, inferred: false }]), { kind: "plugin:pa-memory" });
  await run(5, old);
  assert.equal(f.appended.length, 3, "the same ref with a different uncertainty marker must be refreshed");
  assert.ok(f.appended[2].text.endsWith(formatRecallBlock([old])));
});

test("late results remain associated with the original request and recheck context at actual append", async t => {
  const f = fixture(t);
  f.data.extra = f.add("held");
  const release = f.hold();
  await f.run(1, 1, "上一轮问题");
  f.data.extra = [...f.data.extra, ...f.add("additional")];
  await f.run(2, 1, "新问题");
  await flush();
  assert.equal(f.appended.length, 0);
  release();
  await flush();
  assert.deepEqual(f.appended.map(r => r.id), ["pa-main:1:1:deep", "pa-main:2:1:deep"]);
  assert.match(f.appended[0].text, /L1\/held/);
  assert.match(f.appended[1].text, /L1\/additional/);
  assert.doesNotMatch(f.appended[1].text, /L1\/held/);
  const pending = f.hold();
  await f.run(3, 1, "换日前的问题");
  await flush();
  const date = "2026-12-03";
  f.memory.commitToolDream({ date, added: [], changed: [], invalidated: [], questions: [] },
    [], new Date(), date, "{}", "UTC");
  pending();
  await flush();
  assert.equal(f.appended.length, 2);
  const revoked = f.hold();
  await f.run(4, 1, "权限变动前的问题");
  await flush();
  f.data.allowed = false;
  revoked();
  await flush();
  assert.equal(f.appended.length, 2);
  assert.equal(f.events.filter(e => e === "recall.append/cancelled").length, 2);
});
