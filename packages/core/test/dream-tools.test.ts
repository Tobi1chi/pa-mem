import assert from "node:assert/strict";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { test } from "node:test";
import { createDreamTools, createMemoryTools, PaMemory, SCHEMA_VERSION } from "../src/index.ts";

const now = new Date("2026-12-02T00:10:00+08:00");
const log = { overview: () => "", turn: () => "", result: () => "", search: () => "", unfinished: () => [] };
const make = (mem: PaMemory, limits?: { adds: number; changes: number }) => {
  const run = createDreamTools(mem, log, { date: "2026-12-02", now, limits });
  return Object.assign(run, {
    call: async (name: string, args: Record<string, unknown> = {}) => run.tools.find(t => t.name === name)!.execute(args),
  });
};
const userQuote = "我把资料放在工作台了。";
const rawRef = "daylog:2026-12-01:0";
const quote = { ref: rawRef, quote: userQuote };
const at = "2026-12-01T10:00:00Z";

test("mobile edits use immutable versions and protect later corrections from undo", t => {
  const mem = new PaMemory({ dbPath: ":memory:" });
  t.after(() => mem.close());
  const older = mem.addFact({ text: "资料放在工作台", provenance: { source: "test", trust: "user" } });
  const batch = (date: string, original: typeof older, id: string) => mem.commitToolDream(
    { date, added: [], changed: [], invalidated: [], questions: [] },
    [{ id, op: "supersede", text: "资料在柜子里", targets: [original], trust: "user",
      evidence: [{ ref: rawRef, quote: userQuote, at }] }],
    now, date, "{}", "Asia/Shanghai",
  );
  batch("2026-12-01", older, "batch-fact");
  assert.equal(mem.mobileMemory({ action: "undo", id: "tool:2026-12-01" }).status, 200);
  assert.equal(mem.getFact(older.id)?.invalidAt, null);
  assert.ok(mem.getFact("batch-fact")?.invalidAt);
  batch("2026-12-02", older, "next-fact");
  const edit = { action: "edit", id: "next-fact", version: "next-fact", text: "资料在书架上", requestId: "request" };
  const first = mem.mobileMemory(edit);
  assert.equal(first.status, 200);
  assert.deepEqual(mem.mobileMemory(edit), first);
  assert.equal(mem.mobileMemory({ ...edit, requestId: "different" }).status, 409);
  assert.equal(mem.mobileMemory({ action: "undo", id: "tool:2026-12-02" }).status, 409);
  assert.equal(mem.listActiveFacts().at(0)?.text, edit.text);
  assert.equal(mem.mobileMemory({ action: "export" }).status, 200);
});

test("evidence must come from tool results in this run, including external results", async t => {
  const mem = new PaMemory({ dbPath: ":memory:" });
  t.after(() => mem.close());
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
  const completed = run.complete()!;
  assert.equal(mem.listActiveFacts().length, 0);
  mem.commitToolDream(completed.note, completed.proposals, now, "2026-12-02", "{}", "Asia/Shanghai");
  const mixed = mem.getFact(completed.note.added[2].factId)!;
  assert.equal(mixed.provenance.ref, rawRef);
  assert.deepEqual(new Set(mem.factEvidence(mixed.id).map(e => e.ref)), new Set([rawRef, external.ref]));
  assert.equal(mem.getFact(completed.note.added[1].factId)?.provenance.trust, "external");
  assert.deepEqual(mem.getDreamNote("2026-12-02"), completed.note);
});

test("negatives from explicit feedback close the fact and block replay", async t => {
  const mem = new PaMemory({ dbPath: ":memory:", embedder: { model: "fake", async embed(texts) {
    return texts.map(() => new Float32Array([1, 0]));
  } } });
  t.after(() => mem.close());
  const fact = mem.addFact({ text: "资料在工作台", provenance: { source: "user", trust: "user" } });
  const feedback = createMemoryTools(mem)[1];
  assert.match(await feedback.execute({ action: "invalidate", factId: fact.id, doNotRecord: true }), /以后别记/);
  assert.ok(mem.getFact(fact.id)?.invalidAt);
  assert.equal(mem.listNegatives()[0]?.text, fact.text);
  const run = make(mem);
  run.recordToolResult({ tool: "daylog_turn", text: userQuote, sources: [{ ref: rawRef, at, text: userQuote, trust: "user" }] });
  assert.match(await run.call("memory_propose", { op: "add", text: "工作台放了资料", evidence: [quote] }), /别记记录/);
  assert.match(await feedback.execute({ action: "invalidate", text: "还没保存的话", doNotRecord: true }), /以后别记/);
  assert.equal(mem.listNegatives().length, 2);
});

test("calendar and todo time/title repeats are rejected, and reasons and outcomes are allowed", async t => {
  const mem = new PaMemory({ dbPath: ":memory:" });
  t.after(() => mem.close());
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
  const mem = new PaMemory({ dbPath: ":memory:" });
  t.after(() => mem.close());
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
  const completed = run.complete()!;
  mem.commitToolDream(completed.note, completed.proposals, now, "2026-12-02", "{}", "Asia/Shanghai");
  assert.equal(mem.memoryHistory("资料", "位置")[0]?.text, "资料在工作台");
  assert.equal(mem.previousVersions([completed.note.changed[0].factId]).get(completed.note.changed[0].factId)?.[0]?.id, first.id);
  assert.equal(mem.getFact(second.id)?.invalidAt, null);
});

test("an existing v4 database migrates in place and preserves provenance.ref", () => {
  const path = join(mkdtempSync(join(tmpdir(), "pa-mem-v4-")), "mem.db");
  const original = new PaMemory({ dbPath: path });
  const f = original.addFact({ text: "旧记忆", provenance: { source: "old", trust: "user", ref: "old-ref" } });
  original.close();
  using db = new DatabaseSync(path);
  db.exec("DROP TABLE fact_evidence; DROP TABLE negatives; DROP TABLE dream_notes; PRAGMA user_version=4");
  const migrated = new PaMemory({ dbPath: path });
  try {
    assert.equal(migrated.getFact(f.id)?.provenance.ref, "old-ref");
    assert.deepEqual(migrated.factEvidence(f.id), []);
    assert.deepEqual(migrated.listNegatives(), []);
    assert.equal(migrated.getDreamNote("2026-12-02"), undefined);
    assert.equal(db.prepare("PRAGMA user_version").get()?.user_version, SCHEMA_VERSION);
  } finally { migrated.close(); }
});
