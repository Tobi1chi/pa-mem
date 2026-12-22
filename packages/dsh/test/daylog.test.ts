import assert from "node:assert/strict";
import { appendFileSync, existsSync, mkdtempDisposableSync, readFileSync, readdirSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import type { SessionEntry } from "@pa-mem/core";
import { DEFAULT_REPLY_TOOLS, toDreamingEntries, type DayLogRecord } from "../src/daylog-entries.ts";
import { createDayLogWriter, createDreamDayLog, DEFAULT_TIME_ZONE, pruneDayLog, runDayLogDreaming, searchRecentDialogue } from "../src/daylog.ts";

const ts = "2026-11-30T07:00:00.000Z";
const base = (turn: number) => ({ sessionId: "pa-main", ts, turn });
const content = (text: string) => [{ type: "text", text }];
const user = (turn: number, id: string, text: string, kind = "user"): DayLogRecord =>
  ({ ...base(turn), type: "user/message", id, source: { kind }, content: content(text) });
const assistant = (turn: number, id: string, text: string): DayLogRecord =>
  ({ ...base(turn), type: "assistant/message", id, content: content(text) });
const end = (turn: number): DayLogRecord => ({ ...base(turn), type: "turn/end" });
const call = (turn: number, callId: string, name: string, args: string): DayLogRecord =>
  ({ ...base(turn), type: "tool/call", step: 1, name, callId, arguments: args });
const result = (turn: number, callId: string, isError = false): DayLogRecord =>
  ({ ...base(turn), type: "tool/result", step: 1, callId, id: callId + ":result", isError, content: content("internal result") });
const project = (records: DayLogRecord[], tools?: string[]) =>
  toDreamingEntries(records, tools).map(({ entry }) => [entry.id, entry.role, entry.trust, entry.text]);

test("conversion preserves user steers and uses only the last completed assistant prose", () => {
  assert.deepEqual(project([
    user(1, "user", "  记一下我的团练。 "), assistant(1, "draft", "draft"),
    call(1, "other", "read", "{}"), result(1, "other"),
    user(1, "steer", "周末下午。"), assistant(1, "final", "收到，周末下午。"), assistant(1, "empty", ""), end(1),
    assistant(2, "hidden", "后台正文"), end(2),
    user(3, "inbox", "信".repeat(220), "pa-agentmsg"), user(3, "notice", "子任务完成", "subagent"), end(3),
    user(4, "live", "正在输入的内容"), assistant(4, "not-final", "还在回复"),
  ]), [
    ["user", "user", "user", "  记一下我的团练。 "],
    ["steer", "user", "user", "周末下午。"],
    ["final", "assistant", "system", "收到，周末下午。"],
    ["inbox", "system", "external", "信".repeat(200)],
    ["notice", "system", "external", "子任务完成"],
    ["live", "user", "user", "正在输入的内容"],
  ]);
});

test("successful reply calls project in place, with options, and failed calls never count as speech", () => {
  assert.deepEqual(project([
    user(1, "event", "唤醒", "pa-agentmsg"), assistant(1, "hidden-1", "看不到的一段"),
    call(1, "ask", "im_send", '{"text":"团练改到周六下午，行吗？","options":["行","不行"]}'),
    result(1, "ask"), assistant(1, "hidden-2", "看不到的末段"), end(1),
    user(2, "yes", "行"), call(2, "error", "im_send", "invalid arguments"), result(2, "error", true),
    assistant(2, "hidden-3", "发错后也不取正文"), end(2),
    call(3, "alternate", "custom_reply", '{"text":"下周见"}'), result(3, "alternate"), end(3),
  ], ["im_send", "custom_reply"]), [
    ["event", "system", "external", "唤醒"],
    ["ask:result", "assistant", "system", "团练改到周六下午，行吗？\n选项：行、不行"],
    ["yes", "user", "user", "行"],
    ["alternate:result", "assistant", "system", "下周见"],
  ]);
});

const retainAll = { keepDays: 0, maxMB: 0 };
const run = (dir: string, dream: (entries: SessionEntry[], earlier: SessionEntry[]) => Promise<{ status: string }>,
  now = new Date(ts), retention = retainAll) =>
  runDayLogDreaming(dir, now, DEFAULT_TIME_ZONE, retention, DEFAULT_REPLY_TOOLS, dream);
const texts = (entries: SessionEntry[]) => entries.map(e => e.text);
const jsonl = (dir: string) => readdirSync(dir).filter(file => file.endsWith(".jsonl")).sort();
const snapshot = (dir: string) => readFileSync(join(dir, ".dreamed.json"), "utf8");

test("recent dialogue searches the week of user messages and visible PA answers", () => {
  using tmp = mkdtempDisposableSync(join(tmpdir(), "pa-mem-recent-dialogue-"));
  const write = createDayLogWriter(tmp.path, DEFAULT_TIME_ZONE, retainAll);
  write({ ...user(1, "old", "旧的量规记录"), ts: "2026-11-20T00:00:00Z" });
  write(user(2, "user", "我已经核对过量规了。"));
  write(user(2, "external", "外部来源说量规丢了。", "pa-agentmsg"));
  write(call(2, "sent", "im_send", '{"text":"量规清单已经发过了。"}'));
  write(result(2, "sent"));
  write(assistant(2, "internal", "这段量规草稿没有发给用户。"));
  write(end(2));
  assert.deepEqual(searchRecentDialogue(tmp.path, ["量规"], DEFAULT_TIME_ZONE, Date.parse(ts)), [
    { at: ts, speaker: "PA", text: "量规清单已经发过了。" },
    { at: ts, speaker: "用户", text: "我已经核对过量规了。" },
  ]);
});

test("only complete lines advance the byte cursor, and failure leaves it unchanged", async () => {
  using tmp = mkdtempDisposableSync(join(tmpdir(), "pa-mem-day-log-"));
  const dir = tmp.path;
  const write = createDayLogWriter(dir, DEFAULT_TIME_ZONE, retainAll);
  write(user(1, "first", "石榴茶罐放在窗台"));
  const path = join(dir, jsonl(dir)[0]);
  const firstSize = statSync(path).size;
  const raw = JSON.stringify(user(2, "second", "我的自行车是蓝色"));
  appendFileSync(path, raw.slice(0, -5));
  let calls = 0;
  assert.equal((await run(dir, async (entries, earlier) => {
    calls++;
    assert.deepEqual(texts(entries), ["石榴茶罐放在窗台"]);
    assert.deepEqual(earlier, []);
    return { status: "done" };
  })).entries, 1);
  const checkpoint = snapshot(dir);
  assert.equal(JSON.parse(checkpoint)[jsonl(dir)[0]].offset, firstSize);
  assert.equal((await run(dir, async () => assert.fail("the unfinished line is not a batch"))).entries, 0);
  appendFileSync(path, raw.slice(-5) + "\n");
  for (const status of ["failed", "empty"]) {
    await run(dir, async (entries, earlier) => {
      calls++;
      assert.deepEqual(texts(entries), ["我的自行车是蓝色"]);
      assert.deepEqual(texts(earlier), ["石榴茶罐放在窗台"]);
      return { status };
    });
    if (status === "failed") assert.equal(snapshot(dir), checkpoint);
  }
  assert.equal(JSON.parse(snapshot(dir))[jsonl(dir)[0]].offset, statSync(path).size);
  assert.equal((await run(dir, async () => assert.fail("already processed"))).entries, 0);
  assert.equal(calls, 3);
});

test("a long initial cycle remains searchable by the real event time", () => {
  using work = mkdtempDisposableSync(join(tmpdir(), "pa-long-cycle-"));
  const write = createDayLogWriter(work.path, DEFAULT_TIME_ZONE, retainAll, () => "");
  write({ ...user(1, "old", "旧的记录"), ts: "2026-11-01T01:00:00Z" });
  write(user(2, "new", "新的记录"));
  assert.deepEqual(jsonl(work.path), ["2026-11-01.initial.jsonl"]);
  assert.deepEqual(searchRecentDialogue(work.path, ["记录"], DEFAULT_TIME_ZONE, Date.parse(ts)), [
    { at: ts, speaker: "用户", text: "新的记录" },
  ]);
});

test("earlier context keeps the last ten spoken messages across dates and matches a result across a checkpoint", async () => {
  using tmp = mkdtempDisposableSync(join(tmpdir(), "pa-mem-day-log-"));
  const write = createDayLogWriter(tmp.path, DEFAULT_TIME_ZONE, retainAll);
  const night = "2026-11-29T15:59:59Z", morning = "2026-11-29T16:00:01Z";
  for (let i = 0; i < 12; i++) write({ ...user(i, `msg-${i}`, `较早的话 ${i}`), ts: night });
  write({ ...call(13, "send", "im_send", '{"text":"确认周六下午团练？"}'), ts: night });
  await run(tmp.path, async entries => {
    assert.equal(entries.length, 12);
    return { status: "done" };
  });
  write({ ...result(13, "send"), ts: morning });
  write({ ...end(13), ts: morning });
  await run(tmp.path, async (entries, earlier) => {
    assert.deepEqual(texts(entries), ["确认周六下午团练？"]);
    assert.deepEqual(texts(earlier), Array.from({ length: 10 }, (_, i) => `较早的话 ${i + 2}`));
    return { status: "empty" };
  });
  write({ ...user(14, "inbox", "外部说法", "pa-agentmsg"), ts: morning });
  write({ ...user(14, "yes", "行"), ts: morning });
  await run(tmp.path, async (entries, earlier) => {
    assert.deepEqual(texts(entries), ["行"]);
    assert.equal(earlier.length, 10);
    assert.equal(earlier.at(-1)?.text, "确认周六下午团练？");
    return { status: "done" };
  });
  assert.deepEqual(jsonl(tmp.path), ["2026-11-29.jsonl", "2026-11-30.jsonl"]);
});

test("a restarted writer appends after the last complete record", async () => {
  using tmp = mkdtempDisposableSync(join(tmpdir(), "pa-mem-day-log-"));
  createDayLogWriter(tmp.path, DEFAULT_TIME_ZONE, retainAll)(user(1, "first", "第一条完整消息"));
  const path = join(tmp.path, jsonl(tmp.path)[0]);
  appendFileSync(path, '{"type":"user/message","id":"partial');
  const prefix = readFileSync(path);
  const ref = createDayLogWriter(tmp.path, DEFAULT_TIME_ZONE, retainAll)(user(2, "second", "重启后的消息"));
  assert.deepEqual(readFileSync(path).subarray(0, prefix.length), prefix);
  const log = createDreamDayLog(tmp.path, "2026-12-01");
  assert.equal(JSON.parse(log.result({ ref })).text, "重启后的消息");
  assert.equal(JSON.parse(log.overview({})).turns[1].user[0].ref, ref);
  await run(tmp.path, async entries => {
    assert.deepEqual(texts(entries), ["第一条完整消息", "重启后的消息"]);
    return { status: "done" };
  });
});

test("crossing local midnight applies age retention and creates private paths", async () => {
  using tmp = mkdtempDisposableSync(join(tmpdir(), "pa-mem-day-log-"));
  const dir = join(tmp.path, "daylog");
  const write = createDayLogWriter(dir, DEFAULT_TIME_ZONE, { keepDays: 3, maxMB: 200 });
  const put = (day: number, text: string) =>
    write({ ...user(day, String(day), text), ts: `2026-11-${day}T01:00:00Z` });
  put(25, "已经处理的旧消息");
  await run(dir, async () => ({ status: "done" }));
  put(26, "未处理的旧消息");
  put(27, "第三天的消息");
  await run(dir, async () => ({ status: "done" }));
  put(28, "第四天的消息");
  put(29, "第五天的消息");
  put(30, "第六天的消息");
  // The prior run consumed the 26th and 27th. The rollover retained the latest three dates.
  assert.deepEqual(jsonl(dir), ["2026-11-28.jsonl", "2026-11-29.jsonl", "2026-11-30.jsonl"]);
  assert.equal(statSync(dir).mode & 0o777, 0o700);
  for (const file of jsonl(dir)) assert.equal(statSync(join(dir, file)).mode & 0o777, 0o600);
  assert.equal(statSync(join(dir, ".dreamed.json")).mode & 0o777, 0o600);
});

test("retention recycles processed logs and protects unread files even above the size target", async t => {
  using tmp = mkdtempDisposableSync(join(tmpdir(), "pa-mem-day-log-"));
  const dir = tmp.path;
  const write = createDayLogWriter(dir, DEFAULT_TIME_ZONE, retainAll);
  const put = (day: number, text: string) => write({ ...user(day, String(day), text), ts: `2026-11-${day}T01:00:00Z` });
  put(24, "first");
  await run(dir, async () => ({ status: "done" }));
  put(25, "old unread");
  put(29, "last unread");
  const [, old, latest] = jsonl(dir);
  const warn = t.mock.method(console, "warn", () => {});
  const bytes = readFileSync(join(dir, jsonl(dir)[0]));
  pruneDayLog(dir, "2026-11-30", { keepDays: 3, maxMB: 0 });
  assert.deepEqual(jsonl(dir), [old, latest], "age retention keeps unread records");
  const recycled = readdirSync(join(dir, ".trash"));
  assert.equal(recycled.length, 1);
  assert.deepEqual(readFileSync(join(dir, ".trash", recycled[0])), bytes);
  assert.ok(String(warn.mock.calls[0].arguments).includes(recycled[0]));
  pruneDayLog(dir, "2026-11-30", { keepDays: 0, maxMB: statSync(join(dir, latest)).size / (1024 ** 2) });
  assert.deepEqual(jsonl(dir), [old, latest]);
  assert.equal(warn.mock.callCount(), 2);
  assert.match(String(warn.mock.calls[1].arguments[0]), /未读记录已保留/);
  assert.ok(existsSync(join(dir, ".dreamed.json")));
});

test("a size-pruned day can be recreated without inheriting the deleted file's cursor", async () => {
  using tmp = mkdtempDisposableSync(join(tmpdir(), "pa-mem-day-log-"));
  const write = createDayLogWriter(tmp.path, DEFAULT_TIME_ZONE, retainAll);
  write(user(1, "old", "古".repeat(500)));
  await run(tmp.path, async () => ({ status: "done" }), new Date(ts), { keepDays: 0, maxMB: 0.00001 });
  assert.deepEqual(jsonl(tmp.path), []);
  write(user(2, "new", "新内容"));
  await run(tmp.path, async entries => {
    assert.deepEqual(texts(entries), ["新内容"]);
    return { status: "done" };
  });
});
