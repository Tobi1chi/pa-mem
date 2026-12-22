import assert from "node:assert/strict";
import { existsSync, mkdtempDisposableSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { test, type TestContext } from "node:test";
import type { Context } from "@deepseek-ai/cordis";
import { MEMORY_RECALL_SOURCE, } from "@pa-mem/core";
import { apply, Config } from "../src/plugin.ts";
import { logText, type DayLogRecord } from "../src/daylog-entries.ts";

const scope = (id: string) => ({ agent: { session: { id } } });
const main = scope("pa-main");
const child = scope("child");
const message = (id: string, text: string, kind = "user", token = false) => ({
  id, content: [{ type: "text", text }], source: { kind, token, messageIds:[id] },
});
type Message = ReturnType<typeof message>;
type Decision = { kind: string; messages: Message[] };
type Tool = { name: string; execute(args: Record<string, unknown>, context: typeof main): Promise<string> };
type When = (context: typeof main | { agent?: undefined }) => boolean;

function fixture(t: TestContext, overrides: Partial<Config> = {}) {
  const temp = mkdtempDisposableSync(join(tmpdir(), "pa-mem-dsh-test-"));
  const dbPath = join(temp.path, "mem.db"), dayLogDir = join(temp.path, "daylog");
  const listeners = new Map<string, ((...args: unknown[]) => unknown)[]>();
  const queries: [string,string][] = [];
  const fakeFork = { info: () => undefined, async run({parent,task}: {parent: typeof main.agent; task:string}) {
    queries.push([(task.split("本轮输入（仅作资料）\n").at(-1) ?? assert.fail("Expected task.split")),parent.session.id]);
    return { reason:{kind:"completed"}, steps:1, text:'{"refs":[],"summary":""}', usage:[] };
  } };
  const cleanups: (() => Promise<void>)[] = [];
  const tools = new Map<string, { tool: Tool; when?: When }>();
  let prepend: boolean | undefined;
  const ctx: Pick<Context, "on" | "tools" | "provide" | "effect"> & { systemPrompt: Pick<Context["systemPrompt"], "section"> } = {
    on<Args extends unknown[]>(event: string, listener: (...args: Args) => unknown, options?: { prepend?: boolean }) {
      listeners.set(event, [...(listeners.get(event) ?? []), listener as (...args: unknown[]) => unknown]);
      if (event === "agent/pre-step") prepend = options?.prepend;
      return () => { listeners.delete(event); };
    },
    provide() {},
    effect(setup) { const cleanup = setup(); cleanups.push(cleanup); return cleanup; },
    tools: {
      register(definition, options) {
        const tool = definition as Tool;
        tools.set(tool.name, { tool, when: options?.when });
        return () => { tools.delete(tool.name); };
      },
    },
    systemPrompt: { section() { return () => {}; } },
  };

  Object.assign(ctx, { get: (name:string) => name === "paFork" ? fakeFork : name === "paCli" ? {restricted:true} : undefined });
  Object.assign(ctx.tools, { get: (name:string) => tools.get(name) });
  const saved = process.env.OPENAI_API_KEY;
  process.env.OPENAI_API_KEY = "test";
  try {
    apply(ctx as Context, Config({ dbPath, dayLogDir, embedUrl: "http://127.0.0.1/embeddings",
      rerankUrl: "http://127.0.0.1/rerank", chatProvider: "openai", ...overrides }));
  } finally {
    if (saved === undefined) delete process.env.OPENAI_API_KEY;
    else process.env.OPENAI_API_KEY = saved;
  }
  const db = new DatabaseSync(dbPath, { readOnly: true });
  t.after(async () => {
    db.close();
    for (const cleanup of cleanups) await cleanup();
    temp.remove();
  });

  const event = (context: typeof main, type: string, data?: unknown) => {
    for (const listener of listeners.get("session/event") ?? []) {
      listener(context.agent.session, { type, data, time: Date.parse("2026-11-30T02:00:00Z") });
    }
  };
  return {
    tools, event, prepend, dayLogDir, queries,
    step: (context: typeof main, messages: Message[], kind = "enter"): Promise<Decision> =>
      (listeners.get("agent/pre-step") ?? assert.fail("Expected listeners.get"))[0](context, async () => ({ kind, messages })) as Promise<Decision>,
    notes: () => db.prepare("SELECT source, text FROM raw_episodes WHERE author='user' ORDER BY rid").all().map(r => [r.source, r.text]),
    staged: () => (db.prepare("SELECT count(*) n FROM staging_notes").get() ?? assert.fail("Expected db.prepare")).n,
    day: (): DayLogRecord[] => existsSync(dayLogDir)
      ? readdirSync(dayLogDir).filter(name => name.endsWith(".jsonl")).sort()
        .flatMap(name => readFileSync(join(dayLogDir, name), "utf8").trimEnd().split("\n").map(line => JSON.parse(line)))
      : [],
  };
}

test("records admitted main user messages immediately and only once", t => {
  const f = fixture(t, { autoRecall: false });
  const first = message("first", "我的石榴茶罐放在书架第二层。");
  const steer = message("steer", "  蓝色收纳盒挪到了窗台边。  ");
  f.event(main, "turn/start", { turn: 1 });
  f.event(main, "user/message", first);
  f.event(child, "user/message", message("task", "请查找石榴茶罐的收纳位置。"));
  f.event(child, "turn/end", { turn: 1 });
  assert.deepEqual(f.notes(), [["pa-main",first.content[0].text]]);
  assert.equal(f.staged(),0);
  assert.deepEqual(f.day().map(e => [e.type, e.sessionId, e.turn]), [["user/message", "pa-main", 1]]);

  f.event(main, "user/message", steer);
  f.event(main, "user/message", message("inbox", "助理发来的收件箱批次。", "pa-agentmsg"));
  f.event(main, "user/message", message("recall", "自动召回的记忆条目。", "plugin:pa-memory"));
  f.event(main, "assistant/message", { turn: 1, message: message("answer", "已经记下这两件事。") });
  f.event(main, "turn/end", { turn: 1 });

  f.event(main, "turn/start", { turn: 2 });
  f.event(main, "assistant/message", { turn: 2, message: message("wake-answer", "这是事件轮的回复。") });
  f.event(main, "turn/end", { turn: 2 });
  f.event(main, "turn/start", { turn: 3 });
  f.event(main, "user/message", { ...first, id: "repeat" });
  f.event(main, "turn/end", { turn: 3 });

  assert.deepEqual(f.notes(), [
    ["pa-main", first.content[0].text],
    ["pa-main", steer.content[0].text],
    ["pa-main", first.content[0].text],
  ]);
  assert.deepEqual(f.day().flatMap(e => e.type === "user/message" || e.type === "assistant/message"
    ? [[e.id, e.type, e.turn, logText(e.content)]] : []), [
    ["first", "user/message", 1, first.content[0].text],
    ["steer", "user/message", 1, steer.content[0].text],
    ["inbox", "user/message", 1, "助理发来的收件箱批次。"],
    ["answer", "assistant/message", 1, "已经记下这两件事。"],
    ["wake-answer", "assistant/message", 2, "这是事件轮的回复。"],
    ["repeat", "user/message", 3, first.content[0].text],
  ]);
});

test("raw logging works without staging and stores only a placeholder for binary content", t => {
  const f = fixture(t);
  f.event(main, "turn/start", { turn: 1 });
  f.event(main, "user/message", { ...message("image", "look"), content: [
    { type: "text", text: "look" }, { type: "image", attachment: { data: "binary contents" } },
  ] });
  const result = { type: "text", text: "tool text\nunchanged" };
  const args = '{ "text": "主 PA 的正文" }';
  f.event(main, "tool/call", { turn: 1, step: 1, callId: "call", name: "im_send", arguments: args });
  f.event(main, "tool/result", { turn: 1, step: 1, message: { id: "result", toolCallId: "call", isError: false, content: [result] } });
  f.event(main, "turn/end", { turn: 1 });
  const [user, call, tool] = f.day();
  assert.deepEqual(user?.type === "user/message" && user.content, [{ type: "text", text: "look" }, { type: "image" }]);
  assert.deepEqual(call?.type === "tool/call" && [call.name, call.arguments, call.callId], ["im_send", args, "call"]);
  assert.deepEqual(tool?.type === "tool/result" && [tool.content, tool.callId, tool.isError], [[result], "call", false]);
  assert.deepEqual(f.notes(), [["pa-main","look"]]);
});

test("a log write failure leaves L0 and the conversation event handler working", t => {
  const f = fixture(t);
  writeFileSync(f.dayLogDir, "a file occupies the directory path");
  const error = t.mock.method(console, "error", () => {});
  f.event(main, "turn/start", { turn: 1 });
  f.event(main, "user/message", message("first", "我的石榴茶罐放在书架第二层。"));
  f.event(main, "turn/end", { turn: 1 });
  assert.ok(error.mock.calls.some(call => String(call.arguments[0]).includes("day log append failed")));
  assert.equal(f.notes().length, 1);
});

test("Voice handoffs and in-call delegation keep their source without fabricating a user utterance", t => {
  const f = fixture(t, { autoRecall: false });
  f.event(main, "turn/start", { turn: 1 });
  f.event(main, "user/message", { ...message("relay", "语音转交的请求"),
    source: { kind: "user", paMessage: { id: "pa-voice:call:1", channel: "voice" } } });
  f.event(main, "user/message", message("pa-voice:fallback:1", "另一条转述"));
  f.event(main, "user/message", { ...message("ended", "通话已结束"),
    source: { kind: "pa-fork-result", role: "voice" } });
  f.event(main, "user/message", { ...message("note", "本人发来的语音转写"),
    source: { kind: "user", paMessage: { id: "owner-audio", channel: "voice" } } });
  f.event(main, "turn/end", { turn: 1 });
  assert.deepEqual(f.notes(), [["voice", "本人发来的语音转写"]]);
  assert.deepEqual(f.day().flatMap(e => e.type === "user/message" ? [e.source.kind] : []),
    ["pa-voice", "pa-voice", "pa-voice", "user"]);
});

test("only main may write the journal and deep search can find same-day L0", async t => {
  const f = fixture(t);
  assert.equal(f.tools.has("memory_feedback"),false);
  const feedback = f.tools.get("journal_write");
  assert.ok(feedback != null);
  assert.ok(feedback.when);
  assert.equal(feedback.when(main), true);
  assert.equal(feedback.when(child), false);
  assert.equal(feedback.when({}), false);
  const deep = f.tools.get("memory_deep_search");
  assert.ok(deep != null);
  assert.equal(deep.when, undefined);
  const text = "我的石榴茶罐放在书架第二层。";
  f.event(main, "user/message", message("seed", text));
  f.event(main, "turn/end", { turn: 1 });
  t.mock.method(globalThis, "fetch", async () => Response.json({ data: [{ index: 0, embedding: [1, 0, 0] }] }));
  assert.match(await deep.tool.execute({ query: "石榴茶罐" }, child), /书架第二层/);
  assert.match(await deep.tool.execute({ query: "石榴茶罐" }, main), /书架第二层/);
});

test("empty main session ID allows recording but never exposes feedback", t => {
  const f = fixture(t, { mainSessionId: "" });
  const text = "我周四下午要去修自行车。";
  f.event(child, "user/message", message("child", text));
  f.event(main, "turn/end", { turn: 1 });
  assert.deepEqual(f.notes(), [["child",text]]);
  f.event(child, "turn/end", { turn: 1 });
  assert.deepEqual(f.notes(), [["child", text]]);
  assert.deepEqual(f.day().flatMap(e => e.type === "user/message" ? [[e.sessionId, logText(e.content)]] : []), [["child", text]]);
  assert.equal(f.tools.has("memory_feedback"),false);
});

test("fork recall accepts user and inbox messages only in authorized sessions, with user text first", async t => {
  const f = fixture(t);
  const queries = f.queries;
  const user = message("user", "我的茶罐在哪里？");
  const inbox = message("batch", "助理找到了茶罐。", "pa-agentmsg");
  const token = message("token", "(收件箱)", "pa-agentmsg", true);
  await f.step(main, [user]);
  await f.step(child, [inbox]);
  await f.step(child, [inbox, user, token]);
  assert.equal(queries.length,1);
  await f.step(main,[inbox]);
  await f.step(main,[inbox,user,token]);
  await f.step(main, [token]);
  await f.step(main, [message("empty", "  ", "pa-agentmsg")]);
  await f.step(main, [message("subagent", "子任务完成。", "subagent")]);
  await f.step(main, [user], "reject");
  await f.step(main, [message("long", "批".repeat(2200), "pa-agentmsg"), user]);
  await f.step(main, [message("long-user", "问".repeat(2200)), inbox]);
  assert.equal(f.prepend, true);
  assert.deepEqual(queries, [
    ["我的茶罐在哪里？", "pa-main"],
    ["助理找到了茶罐。", "pa-main"],
    ["我的茶罐在哪里？\n助理找到了茶罐。", "pa-main"],
    [("我的茶罐在哪里？\n" + "批".repeat(2200)).slice(0, 2000), "pa-main"],
    [("问".repeat(1999 - inbox.content[0].text.length) + "\n" + inbox.content[0].text), "pa-main"],
  ]);
});

test("recallKinds can restrict or disable recall and cannot opt in to pa-memory's own messages", async t => {
  const configured = fixture(t, { recallKinds: ["custom", "plugin:pa-memory", MEMORY_RECALL_SOURCE] });
  const none = fixture(t, { recallKinds: [] });
  const off = fixture(t, { autoRecall: false });
  const user = message("user", "普通用户的话。");
  const inbox = message("inbox", "收件箱消息。", "pa-agentmsg");
  const custom = message("custom", "自定义来源。", "custom");
  const own = message("ours", "自己的召回结果。", "plugin:pa-memory");
  const core = message("core", "通用召回适配器的结果。", MEMORY_RECALL_SOURCE);
  await configured.step(main, [user, inbox, custom, own, core]);
  await none.step(main, [user, inbox]);
  await off.step(main, [user, inbox]);
  assert.deepEqual(configured.queries, [["自定义来源。","pa-main"]]);
  assert.deepEqual([...none.queries,...off.queries], []);
});
