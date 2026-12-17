// DSH_BIN=/path/to/dsh PA_MEM_SMOKE_DIR=/path/to/test-work node --test packages/dsh/test/integration/multi-agent.test.mjs
import assert from "node:assert/strict";
import { execFile, spawn } from "node:child_process";
import { appendFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, symlinkSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { DatabaseSync } from "node:sqlite";
import { setTimeout as delay } from "node:timers/promises";
import { test } from "node:test";
import { promisify } from "node:util";

const seed = "我的石榴茶罐放在书架第二层。";
const delegate = "请安排助理查找石榴茶罐的位置。";
const firstSteer = "先补充一句，蓝色收纳盒放在窗边。";
const secondSteer = "再补充一句，周四下午去修自行车。";
const childTask = "DELEGATED_TASK 请用 memory_deep_search 查询石榴茶罐。";
const expected = [seed, delegate, firstSteer, secondSteer];
const question = "我建议合唱团排练改到周六下午，可以吗？";
const hidden = "HIDDEN_EVENT_ASSISTANT_TEXT";
const exec = promisify(execFile);
const packageDir = fileURLToPath(new URL("../../", import.meta.url));

function jsonLines(path) {
  return existsSync(path) ? readFileSync(path, "utf8").split("\n").filter(Boolean).map(line => JSON.parse(line)) : [];
}

async function listen(server) {
  await new Promise((resolve, reject) => {
    server.once("error", reject);
    server.listen(0, "127.0.0.1", resolve);
  });
  return server.address().port;
}

test("DSH keeps main-session steers and Dreaming reads proactive IM followed by the user's reply", { timeout: 60_000 }, async t => {
  assert.ok(process.env.DSH_BIN && process.env.PA_MEM_SMOKE_DIR, "Set DSH_BIN and PA_MEM_SMOKE_DIR");
  const run = mkdtempSync(join(resolve(process.env.PA_MEM_SMOKE_DIR), "multi-agent-"));
  const home = join(run, "home"), profile = join(home, "profiles/smoke"), workspace = join(run, "workspace");
  const driver = join(profile, "node_modules/pa-mem-smoke"), bundle = join(profile, "node_modules/@pa-mem/dsh");
  const dbPath = join(run, "mem.db"), dayLog = join(run, "daylog"), turns = join(run, "turns.jsonl");
  const dshLog = join(run, "dsh.log");
  mkdirSync(driver, { recursive: true });
  mkdirSync(join(profile, "node_modules/@pa-mem"));
  mkdirSync(workspace);
  symlinkSync(packageDir, bundle);
  const peers = join(process.env.PA_TEST_DSH_NODE_MODULES ?? join(packageDir, "../../node_modules"), "@deepseek-ai");
  symlinkSync(peers, join(profile, "node_modules/@deepseek-ai"));
  writeFileSync(join(driver, "plugin.mjs"), readFileSync(new URL("./driver.mjs", import.meta.url)));
  writeFileSync(join(driver, "package.json"), JSON.stringify({ name: "pa-mem-smoke", dsh: { bundle: { patch: "./cordis.patch.yml" } } }));
  writeFileSync(join(driver, "cordis.patch.yml"), "- insert:\n    - id: pa-mem-smoke\n      name: './plugin.mjs'\n");
  writeFileSync(join(profile, "cordis.yml"), "[]\n");
  writeFileSync(join(profile, "package.json"), JSON.stringify({
    name: "dsh-profile-smoke", private: true,
    dependencies: { "@pa-mem/dsh": "link:" + packageDir, "pa-mem-smoke": "link:" + driver },
    dsh: { profile: { bundles: ["@deepseek-ai/dsh-base", "@pa-mem/dsh", "pa-mem-smoke"] } },
  }));

  const probe = createServer();
  const driverPort = await listen(probe);
  await new Promise(resolve => probe.close(resolve));
  const driverUrl = `http://127.0.0.1:${driverPort}`;
  const steer = async (text, path = "") => {
    const res = await fetch(driverUrl + path, { method: "POST", body: text });
    assert.ok(res.ok);
  };
  let childTools, childResult, childFeedbackResult, requestError;
  const contentText = m => typeof m.content === "string" ? m.content : (m.content ?? []).map(b => b.text ?? "").join("\n");
  const stageOne = [];
  let sentFirst = false, sentSecond = false, calledChild = false;
  let callId = 0;
  const fake = createServer(async (req, res) => {
    try {
      let body = "";
      for await (const chunk of req) body += chunk;
      const { messages, model, tools, input } = JSON.parse(body);
      if (req.url === "/embeddings") {
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ data: input.map((_text, index) => ({ index, embedding: [1, 0, 0] })) }));
        return;
      }
      const last = messages.at(-1);
      const text = contentText(last);
      if (req.url === "/compatible-mode/v1/chat/completions") {
        stageOne.push(JSON.parse(text.slice(text.indexOf("\n") + 1)));
        res.writeHead(200, { "content-type": "application/json" });
        res.end(JSON.stringify({ choices: [{ message: { content: '{"drafts":[]}' } }] }));
        return;
      }
      const child = messages.some(m => m.role === "user" && contentText(m).startsWith("DELEGATED_TASK"));
      let action;
      let answer = child ? "CHILD_DONE" : "MAIN_DONE";
      if (text.startsWith("WAKE_FOR_IM")) {
        action = ["im_send", { text: question, options: ["行", "稍后决定"] }];
      } else if (last.role === "tool" && text === "sent") {
        answer = hidden;
      } else if (child) {
        childTools ??= (tools ?? []).map(tool => tool.function.name);
        if (childResult === undefined) {
          if (last.role === "tool") {
            childResult = text;
            action = ["memory_feedback", { action: "add", text: "FORBIDDEN_CHILD_WRITE" }];
          } else {
            action = ["memory_deep_search", { query: "石榴茶罐" }];
          }
        } else if (last.role === "tool") {
          childFeedbackResult = text;
        }
      } else if (!sentFirst && text.includes(delegate)) {
        sentFirst = true;
        await steer(firstSteer);
        calledChild = true;
        action = ["subagent", { name: "memory-reader", description: "Find the tea tin", prompt: childTask }];
      } else if (calledChild && !sentSecond && messages.some(m => m.role === "user" && contentText(m).includes(firstSteer))) {
        sentSecond = true;
        await steer(secondSteer);
      }
      res.writeHead(200, { "content-type": "text/event-stream" });
      const chunk = (delta, finish = null) => res.write("data: " + JSON.stringify({
        id: "smoke", object: "chat.completion.chunk", created: 1, model, choices: [{ index: 0, delta, finish_reason: finish }],
      }) + "\n\n");
      if (action) {
        chunk({ role: "assistant", tool_calls: [{ index: 0, id: "call_" + ++callId, type: "function",
          function: { name: action[0], arguments: JSON.stringify(action[1]) },
        }] });
        chunk({}, "tool_calls");
      } else {
        chunk({ role: "assistant", content: answer });
        chunk({}, "stop");
      }
      res.end("data: [DONE]\n\n");
    } catch (error) {
      requestError = error;
      res.writeHead(500).end();
    }
  });
  const fakePort = await listen(fake);
  t.after(() => { fake.close(); fake.closeAllConnections(); });
  writeFileSync(join(profile, "cordis.patch.yml"), `
- id: hmr
  disabled: true
- id: llm-pi-ai
  config:
    providers:
      fake:
        apiKeyEnv: SMOKE_KEY
        api: openai-completions
        baseURL: http://127.0.0.1:${fakePort}/v1
        compat: { supportsDeveloperRole: false, maxTokensField: max_tokens }
        retryPolicy: { mode: normal, maxRetries: 0 }
        models: [{ id: fake-1, contextWindow: 65536, maxTokens: 4096, input: [text] }]
- id: agent-default-model
  config: { provider: fake, model: fake-1 }
- id: agent-loop
  config:
    agents: [{ id: pa-main, sessionId: pa-main, provider: fake, model: fake-1, cwd: ${JSON.stringify(workspace)} }]
`);
  const env = { PATH: process.env.PATH, HOME: home, TMPDIR: run, DSH_HOME: home, DSH_TELEMETRY_DISABLED: "1", TZ: "Asia/Shanghai",
    SMOKE_KEY: "fake-local", SMOKE_DRIVER_PORT: String(driverPort), SMOKE_TURNS: turns,
    PA_MEMORY_DB: dbPath, PA_DAYLOG_DIR: dayLog, PA_AUTO_RECALL: "0", PA_GUIDE: "0",
    PA_EMBED_URL: `http://127.0.0.1:${fakePort}/embeddings`, PA_RERANK_URL: `http://127.0.0.1:${fakePort}/rerank`,
    PA_BAILIAN_BASE: `http://127.0.0.1:${fakePort}`, BAILIAN_API_KEY: "fake-local" };
  const dsh = spawn(process.env.DSH_BIN, ["--profile", "smoke"], {
    cwd: workspace,
    env,
    stdio: ["ignore", "pipe", "pipe"],
  });
  const exited = new Promise((resolve, reject) => {
    dsh.once("exit", resolve);
    dsh.once("error", reject);
  });
  for (const stream of [dsh.stdout, dsh.stderr]) stream.on("data", data => appendFileSync(dshLog, data));
  t.after(async () => {
    dsh.kill();
    const forced = setTimeout(() => dsh.kill("SIGKILL"), 3000);
    try { await exited; } finally { clearTimeout(forced); }
  });
  t.diagnostic(`DSH log: ${dshLog}`);
  async function waitFor(fn, description) {
    const end = Date.now() + 12_000;
    while (Date.now() < end) {
      if (requestError) throw requestError;
      if (dsh.exitCode !== null) throw new Error(`DSH exited with ${dsh.exitCode}`);
      if (await fn()) return;
      await delay(25);
    }
    throw new Error(`Timed out waiting for ${description}`);
  }
  const idle = async () => fetch(driverUrl, { signal: AbortSignal.timeout(1000) })
    .then(async res => (await res.text()) === "idle", () => false);
  await waitFor(idle, "main agent");
  await steer(seed);
  await waitFor(() => jsonLines(turns).some(e => e.sessionId === "pa-main"), "seed turn");
  await steer(delegate);
  await waitFor(() => jsonLines(turns).filter(e => e.sessionId === "pa-main").length >= 2 &&
    jsonLines(turns).some(e => e.sessionId !== "pa-main"), "main and child turns");
  await waitFor(idle, "main to finish processing the subagent result");

  using db = new DatabaseSync(dbPath, { readOnly: true });
  assert.equal(db.prepare("SELECT count(*) n FROM staging_notes").get().n, 0);
  const notes = db.prepare("SELECT source, text FROM raw_episodes WHERE author='user' ORDER BY rowid").all().map(r => [r.source, r.text]);
  const raw = () => readdirSync(dayLog).filter(file => file.endsWith(".jsonl")).sort()
    .flatMap(file => jsonLines(join(dayLog, file)));
  const entries = raw();
  const day = entries.filter(e => e.type === "user/message" && e.source.kind === "user")
    .map(e => [e.sessionId, e.content.map(block => block.text ?? "").join("\n")]);
  const expectedNotes = expected.map(text => ["pa-main", text]);
  t.diagnostic(JSON.stringify({ notes, day,
    childRead: childResult?.includes(seed) ?? false, childFeedback: childTools?.includes("memory_feedback") ?? false,
    childFeedbackResult, mainTurns: jsonLines(turns).filter(e => e.sessionId === "pa-main").length }));
  assert.deepEqual({ notes, day, childRead: childResult?.includes(seed), childFeedback: childTools?.includes("memory_feedback") }, {
    notes: expectedNotes,
    day: expectedNotes,
    childRead: true,
    childFeedback: false,
  });
  assert.ok(entries.every(e => e.sessionId === "pa-main"));
  const ids = entries.flatMap(e => e.id ? [e.id] : []);
  assert.equal(new Set(ids).size, ids.length);
  assert.equal(new Set(entries.filter(e => e.type === "user/message" && e.source.kind === "user").slice(1).map(e => e.turn)).size, 1);
  assert.equal(childFeedbackResult, 'Error: unknown tool "memory_feedback"');
  assert.equal(db.prepare("SELECT count(*) AS n FROM facts").get().n, 0);

  async function dream() {
    const { stdout } = await exec(process.execPath, [join(packageDir, "bin/dream.ts"), run], { env, timeout: 15_000 });
    return JSON.parse(stdout.trim());
  }
  await dream();
  const before = stageOne.length;
  // The standalone evaluator retries an empty extraction once for >=60 user characters.
  assert.equal(before, 2);
  assert.deepEqual(stageOne[1], stageOne[0]);
  assert.deepEqual(stageOne[0].conversation.filter(row => row.role === "user").map(row => row.text), expected);
  const mainTurns = () => jsonLines(turns).filter(e => e.sessionId === "pa-main").length;
  async function turn(text, path) {
    const count = mainTurns();
    await steer(text, path);
    await waitFor(() => mainTurns() > count, "turn end");
    await waitFor(idle, "main to be idle after the turn");
  }
  await turn("WAKE_FOR_IM", "/event");
  const imCall = raw().find(e => e.type === "tool/call" && e.name === "im_send");
  assert.equal(JSON.parse(imCall?.arguments).text, question);
  assert.ok(raw().some(e => e.type === "tool/result" && e.callId === imCall.callId && !e.isError));
  assert.ok(raw().some(e => e.type === "assistant/message" && e.content.some(b => b.text === hidden)));
  await turn("行");
  const fresh = await dream();
  assert.equal(stageOne.length, before + 1);
  const imText = question + "\n选项：行、稍后决定";
  assert.deepEqual(stageOne.at(-1).conversation.slice(0, 2).map(e => [e.role, e.text]), [["assistant", imText], ["user", "行"]]);
  assert.doesNotMatch(JSON.stringify(stageOne.at(-1)), /WAKE_FOR_IM|HIDDEN_EVENT_ASSISTANT_TEXT/);
  const again = await dream();
  assert.equal(again.entries, 0);
  assert.equal(stageOne.length, before + 1);

  await turn("WAKE_FOR_IM", "/event");
  const staged = await dream();
  assert.equal(staged.entries, 1);
  assert.equal(stageOne.length, before + 1);
  await turn("行");
  const next = await dream();
  assert.equal(stageOne.length, before + 2);
  assert.equal(stageOne.at(-1).earlier_context.at(-1).text, imText);
  assert.equal(stageOne.at(-1).conversation[0].text, "行");
  const rawRequests = stageOne.length;
  const checkpoint = readFileSync(join(dayLog, ".dreamed.json"), "utf8");
  const legacyEntry = { id: "legacy", ts: new Date().toISOString(), role: "user", source: "dsh:pa-main",
    trust: "user", text: "旧格式日志的测试消息。" };
  const legacy = join(run, "day.jsonl");
  const legacyBytes = JSON.stringify(legacyEntry) + "\n";
  writeFileSync(legacy, legacyBytes);
  const both = await exec(process.execPath, [join(packageDir, "bin/dream.ts"), run], { env, timeout: 15_000 });
  assert.deepEqual(both.stdout.trim().split("\n").map(line => JSON.parse(line).entries), [1, 0]);
  assert.equal(stageOne.length, rawRequests + 1);
  assert.equal(stageOne.at(-1).earlier_context, undefined);
  assert.equal(stageOne.at(-1).conversation[0].text, legacyEntry.text);
  assert.equal(readFileSync(legacy, "utf8"), legacyBytes);
  assert.equal(readFileSync(join(dayLog, ".dreamed.json"), "utf8"), checkpoint);
  t.diagnostic(JSON.stringify({ initialRequests: before, eventAndReply: fresh.entries, repeatEntries: again.entries,
    eventOnly: staged.entries, afterCheckpoint: next.entries, rawStageOneRequests: rawRequests, legacyStageOneRequests: 1,
    sameBatchOrder: ["assistant", "user"], checkpointOrder: ["earlier_context", "conversation"] }));
});
