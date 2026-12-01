import assert from "node:assert/strict";
import { test } from "node:test";
import { createDreamingStack, createMemoryStack } from "../src/index.ts";

const local = {
  embedUrl: "http://127.0.0.1/embeddings",
  rerankUrl: "http://127.0.0.1/rerank",
  chatProvider: "openai",
  openaiChatUrl: "http://127.0.0.1/chat/completions",
  openaiApiKey: "fixture",
} as const;

test("the local embedding and rerank stack uses compatible endpoints without a Bailian key", async t => {
  const sent: { url: string; body: Record<string, unknown> }[] = [];
  t.mock.method(globalThis, "fetch", async (url: string, init: RequestInit) => {
    sent.push({ url, body: JSON.parse(String(init.body)) });
    if (url === local.embedUrl) return Response.json({ data: [{ index: 0, embedding: [1, 0, 0] }] });
    if (url === local.rerankUrl) return Response.json({ results: [{ index: 0, relevance_score: 0.8 }] });
    return Response.json({ choices: [{ message: { content: "{}" } }] });
  });

  const stack = createMemoryStack(local);
  assert.equal(stack.reranker.model, "qwen3-reranker:4b-q8_0");
  await stack.embedder.embed(["text"]);
  assert.deepEqual(await stack.reranker.rerank("query", ["text"], 1), [{ index: 0, score: 0.8 }]);
  await stack.chat.complete({ system: "system", user: "user" });
  assert.deepEqual(sent.map(s => s.url), [local.embedUrl, local.rerankUrl, local.openaiChatUrl]);
  assert.equal(sent[1]!.body.model, "qwen3-reranker:4b-q8_0");
  assert.equal(sent[1]!.body.query, "query");
  assert.deepEqual(sent[1]!.body.documents, ["text"]);
  assert.equal(sent[1]!.body.top_n, 1);
  assert.equal(createMemoryStack({ ...local, rerankModel: "custom" }).reranker.model, "custom");
});

test("a missing Bailian key names the port that needs it", () => {
  assert.throws(() => createMemoryStack({ ...local, embedUrl: undefined }), /百炼向量模型.*BAILIAN_API_KEY/);
  assert.throws(() => createMemoryStack({ ...local, rerankUrl: undefined }), /百炼重排模型.*BAILIAN_API_KEY/);
  assert.throws(() => createMemoryStack({ ...local, chatProvider: "bailian" }), /百炼对话模型.*BAILIAN_API_KEY/);
});

test("Dreaming with local embeddings and OpenAI chat needs neither a reranker nor a Bailian key", () => {
  const { embedder, chat } = createDreamingStack({
    embedUrl: local.embedUrl, chatProvider: local.chatProvider, openaiApiKey: local.openaiApiKey,
  });
  assert.equal(embedder.model, "qwen3-embedding:0.6b-q8_0");
  assert.ok(chat.complete);
  assert.throws(() => createDreamingStack({ embedUrl: local.embedUrl }), /百炼对话模型.*BAILIAN_API_KEY/);
});

test("a chat call reasons only when the request asks for it", async t => {
  const bodies: Record<string, unknown>[] = [];
  t.mock.method(globalThis, "fetch", async (_url: string, init: RequestInit) => {
    bodies.push(JSON.parse(String(init.body)));
    return Response.json({ choices: [{ message: { content: "{}" } }] });
  });
  const input = { system: "system", user: "user" };
  const openai = createDreamingStack(local).chat;
  const bailian = createDreamingStack({ embedUrl: local.embedUrl, bailianApiKey: "fixture" }).chat;
  await openai.complete({ ...input, reason: true });
  await openai.complete(input);
  await bailian.complete({ ...input, reason: true });
  await bailian.complete(input);
  assert.deepEqual(bodies.map(b => [b.reasoning_effort, b.enable_thinking]), [["low", undefined], ["none", undefined], [undefined, true], [undefined, false]]);
});
