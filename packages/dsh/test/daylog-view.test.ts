import assert from "node:assert/strict";
import { mkdtempDisposableSync, readFileSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { createDayLogWriter, createDreamDayLog, restoreDreamProgress } from "../src/daylog.ts";
import type { DayLogRecord } from "../src/daylog-entries.ts";
import { findSnippets, splitParts } from "../src/daylog-view.ts";

const day = "2026-12-02";
const tonight = "2026-12-03";
const base = Date.parse("2026-12-02T08:00:00Z");
const at = (minute: number) => new Date(base + minute * 60_000).toISOString();
const hits = Array.from({ length: 3 }, (_, i) =>
  `<external-content source="search" url="https://example.com/${i}">\n${"Colab GPU 资料".repeat(400)}\n</external-content>`).join("\n");

/** One realistic turn: user asks, runtime noise, a reply, a web search with a long result, inbox and a subagent report. */
function busyTurn(turn: number, minute: number): DayLogRecord[] {
  const s = { sessionId: "pa-main", turn };
  return [
    { ...s, type: "user/message", id: `u${turn}`, ts: at(minute), source: { kind: "user" }, content: [{ type: "text", text: `帮我看看 colab 新实例 ${turn}` }] },
    { ...s, type: "user/message", id: `t${turn}`, ts: at(minute), source: { kind: "time-context" }, content: [{ type: "text", text: "<system-reminder>现在是北京时间 16:00</system-reminder>" }] },
    { ...s, type: "user/message", id: `i${turn}`, ts: at(minute), source: { kind: "pa-agentmsg" }, content: [{ type: "text", text: `【助理收件箱】以下是收件内容，请与用户原话分开看。\n\nT-2 读书会报名仍待审批\n${"细节".repeat(1000)}` }] },
    { ...s, type: "assistant/message", id: `a${turn}`, ts: at(minute), content: [{ type: "text", text: "先去查一下。" }] },
    { ...s, type: "tool/call", step: 1, callId: `s${turn}`, name: "im_send", ts: at(minute), arguments: JSON.stringify({ text: "好喵，这就去查。" }) },
    { ...s, type: "tool/result", step: 1, id: `rs${turn}`, callId: `s${turn}`, isError: false, ts: at(minute), content: [{ type: "text", text: "已显示在网页。" }] },
    { ...s, type: "tool/call", step: 2, callId: `w${turn}`, name: "web_search", ts: at(minute), arguments: JSON.stringify({ queries: ["Colab new GPU"] }) },
    { ...s, type: "tool/result", step: 2, id: `rw${turn}`, callId: `w${turn}`, isError: false, ts: at(minute), content: [{ type: "text", text: hits }] },
    { ...s, type: "user/message", id: `r${turn}`, ts: at(minute + 1), source: { kind: "subagent-settled" }, content: [
      { type: "text", text: "Background subagent colab-instances finished and will do no further work unless you send it more." },
      { type: "text", text: "Its closing message:" }, { type: "text", text: "Colab 现在可选 T4、L4、A100。" }] },
    { ...s, type: "turn/end", ts: at(minute + 1) },
  ];
}

function quietTurn(turn: number, minute: number): DayLogRecord[] {
  const s = { sessionId: "pa-main", turn };
  return [
    { ...s, type: "user/message", id: `q${turn}`, ts: at(minute), source: { kind: "time-context" }, content: [{ type: "text", text: "<system-reminder>整点</system-reminder>" }] },
    { ...s, type: "turn/end", ts: at(minute) },
  ];
}

function fixture(records: DayLogRecord[]) {
  const work = mkdtempDisposableSync(join(tmpdir(), "pa-daylog-view-"));
  const write = createDayLogWriter(work.path, "Asia/Shanghai", { keepDays: 0, maxMB: 0 });
  records.forEach(write);
  return work;
}

test("the overview shows what happened in a turn and leaves runtime noise out", () => {
  using work = fixture([...busyTurn(1, 0), ...quietTurn(2, 60)]);
  const log = createDreamDayLog(work.path, tonight);
  const page = JSON.parse(log.overview({}));
  assert.equal(page.date, day);
  assert.equal(page.turns.length, 1);
  assert.equal(page.quiet, 1);
  const [turn] = page.turns;
  assert.equal(turn.turn, `daylog:${day}:0`);
  assert.equal(turn.time, "16:00");
  assert.deepEqual(turn.user.map((u: { text: string }) => u.text), ["帮我看看 colab 新实例 1"]);
  assert.deepEqual(turn.reply, ["好喵，这就去查。"]);
  assert.equal(turn.did.length, 1);
  assert.match(turn.did[0], /^web_search queries=\["Colab new GPU"\] → 结果 \d+ 字$/);
  assert.match(turn.inbox[0], /^T-2 读书会报名仍待审批 \/ 细节/);
  assert.deepEqual(turn.report, ["colab-instances：Colab 现在可选 T4、L4、A100。"]);
  assert.doesNotMatch(JSON.stringify(page), /system-reminder|先去查一下/);
});

test("listed turns move the cursor only after the page reaches the model, and paging resumes by next", () => {
  const records = Array.from({ length: 30 }, (_, i) => busyTurn(i + 1, i * 2)).flat();
  using work = fixture(records);
  const log = createDreamDayLog(work.path, tonight);
  const first = log.overview({});
  const page = JSON.parse(first);
  assert.ok(page.next, "a long day pages");
  assert.ok(page.left > 0);
  // Not returned to the model: progress stays.
  assert.deepEqual(log.unfinished(), [{ date: day, from: 0 }]);
  log.acknowledge(first);
  const [{ from }] = log.unfinished();
  assert.equal(`daylog:${day}:${from}`, page.next);
  const second = JSON.parse(log.overview({}));
  assert.equal(second.turns[0].turn, page.next);
  assert.deepEqual(JSON.parse(log.overview({ from: page.next })), second);
  assert.match(log.overview({ from: `daylog:${day}:${from + 1}` }), /next/);
});

test("an old checkpoint inside a turn is passed when the overview lists that turn from the start of the day", () => {
  using work = fixture([...busyTurn(1, 0), ...busyTurn(2, 10)]);
  const raw = readFileSync(join(work.path, `${day}.jsonl`));
  const middle = raw.lastIndexOf(10, raw.indexOf('"tool/call"')) + 1; // a record boundary inside the first turn
  assert.ok(middle > 0);
  const { dev, ino, birthtimeMs } = statSync(join(work.path, `${day}.jsonl`));
  restoreDreamProgress(work.path, JSON.stringify({ [`${day}.jsonl`]: { offset: middle, chars: 1400, dev, ino, birthtimeMs } }));
  const log = createDreamDayLog(work.path, tonight);
  assert.deepEqual(log.unfinished(), [{ date: day, from: middle }]);
  const page = log.overview({ date: day });
  log.acknowledge(page);
  assert.deepEqual(log.unfinished(), []);
});

test("a turn read gives full user words and replies, and cuts long material with a result ref", () => {
  using work = fixture(busyTurn(1, 0));
  const log = createDreamDayLog(work.path, tonight);
  const overview = JSON.parse(log.overview({}));
  const inner = overview.turns[0].user[0].ref;
  const view = JSON.parse(log.turn({ ref: inner }));
  assert.equal(view.turn, `daylog:${day}:0`);
  const speakers = view.records.map((r: { speaker: string }) => r.speaker);
  assert.deepEqual(speakers, ["用户", "收件箱", "PA 正文", "PA（发给用户）", "PA 工具", "子任务汇报"]);
  const inbox = view.records[1];
  assert.equal(inbox.more, true);
  const search = view.records[4];
  assert.equal(search.text, 'web_search queries=["Colab new GPU"]');
  assert.ok(search.result.chars > 3000);
  assert.match(search.result.preview, /^<external-content source="search"/);
  const full = JSON.parse(log.result({ ref: search.result.ref }));
  assert.equal(full.speaker, "工具结果");
  assert.equal(full.parts, 3);
  assert.match(full.text, /example\.com\/0/);
  assert.doesNotMatch(full.text, /example\.com\/1/);
  assert.match(JSON.parse(log.result({ ref: search.result.ref, part: 2 })).text, /example\.com\/1/);
  assert.equal(log.result({ ref: search.result.ref, part: 9 }), "这条只有 3 段。");
  assert.equal(log.result({ ref: `daylog:${day}:3` }), "找不到这条记录。");
  assert.match(log.turn({ ref: "daylog:2026-01-01:0" }), /ref 请填/);
});

test("search looks into words and tool results but not runtime noise", () => {
  using work = fixture([...busyTurn(1, 0), ...quietTurn(2, 60)]);
  const log = createDreamDayLog(work.path, tonight);
  const found = JSON.parse(log.search({ query: "example.com/2" }));
  assert.equal(found.records.length, 1);
  assert.equal(found.records[0].speaker, "工具结果");
  assert.ok(found.records[0].text.length < 400);
  assert.equal(JSON.parse(log.search({ query: "整点" })).records.length, 0);
});

test("long text splits at search hits first and never loses characters", () => {
  const parts = splitParts(hits, 6000);
  assert.equal(parts.join(""), hits);
  assert.ok(parts.every(p => [...p].length <= 6000));
  const plain = "字".repeat(13_000);
  assert.deepEqual(splitParts(plain, 6000).map(p => p.length), [6000, 6000, 1000]);
});

test("a keyword inside one record returns verbatim snippets, merged and capped", () => {
  using work = fixture(busyTurn(1, 0));
  const log = createDreamDayLog(work.path, tonight);
  const view = JSON.parse(log.turn({ ref: `daylog:${day}:0` }));
  const ref = view.records.find((r: { result?: unknown }) => r.result).result.ref;
  const found = JSON.parse(log.result({ ref, query: "EXAMPLE.com/1" }));
  assert.equal(found.matches, 1);
  assert.equal(found.snippets.length, 1);
  assert.match(found.snippets[0], /example\.com\/1/);
  assert.ok(found.snippets[0].length <= 200 * 2 + 13);
  const full = JSON.parse(log.result({ ref, part: 1 })).text + JSON.parse(log.result({ ref, part: 2 })).text + JSON.parse(log.result({ ref, part: 3 })).text;
  assert.ok(full.includes(found.snippets[0]), "snippets are exact substrings");
  const many = JSON.parse(log.result({ ref, query: "Colab" }));
  assert.equal(many.matches, 1200);
  assert.ok(many.snippets.every((snippet: string) => snippet.length <= 800 + 2));
  assert.ok(many.snippets.join("").length <= 6000);
  assert.ok(many.hidden > 0);
  assert.equal(JSON.parse(log.result({ ref, query: "不存在的词" })).matches, 0);
});

test("snippet search treats the query literally and merges touching windows", () => {
  const text = "a(b)c " + "x".repeat(50) + " a(b)c";
  assert.deepEqual(findSnippets(text, "A(B)C", 10, 1000), { matches: 2, snippets: ["a(b)c xxxxxxxxx", "xxxxxxxxx a(b)c"], hidden: 0 });
  assert.deepEqual(findSnippets(text, "a(b)c", 40, 1000).snippets, [text]);
  assert.equal(findSnippets("😀查询😀", "查询", 1, 100).snippets[0], "😀查询😀");
});
