import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { createBailianChatLlm, createDefaultChatLlm, createDefaultQueryPlanner, createOpenAiChatLlm } from "../src/index.ts";

describe("chat adapter dialects", () => {
  it("sends qwen-only fields to Bailian and leaves them out for OpenAI reasoning models", async () => {
    const sent: Array<Record<string, unknown>> = [];
    const orig = globalThis.fetch;
    globalThis.fetch = (async (_url: unknown, init: { body: string }) => {
      sent.push(JSON.parse(init.body));
      return new Response(JSON.stringify({ choices: [{ message: { content: "{}" } }] }), { status: 200 });
    }) as unknown as typeof fetch;
    try {
      await createBailianChatLlm({ apiKey: "k", model: "qwen3.7-flash" }).complete({ system: "s", user: "u", json: true });
      await createOpenAiChatLlm({ apiKey: "k", model: "gpt-6-luna" }).complete({ system: "只输出 JSON", user: "u", json: true });
    } finally {
      globalThis.fetch = orig;
    }
    assert.equal(sent[0]!.enable_thinking, false);
    assert.equal(sent[0]!.temperature, 0.1);
    assert.equal("enable_thinking" in sent[1]!, false);
    assert.equal("temperature" in sent[1]!, false);
    assert.equal(sent[1]!.reasoning_effort, "none");
    assert.deepEqual(sent[1]!.response_format, { type: "json_object" });
  });

  it("defaults Dreaming and the planner to gpt-6-luna when an OpenAI key is present, else to Bailian", async () => {
    const sent: Array<{ url: string; body: Record<string, unknown> }> = [];
    const orig = globalThis.fetch;
    globalThis.fetch = (async (url: unknown, init: { body: string }) => {
      sent.push({ url: String(url), body: JSON.parse(init.body) });
      const content = JSON.stringify({ needMemory: false, directions: [], isAggregation: false, todayNoteIds: [] });
      return new Response(JSON.stringify({ choices: [{ message: { content } }] }), { status: 200 });
    }) as unknown as typeof fetch;
    try {
      await createDefaultChatLlm({ openaiApiKey: "o", bailianApiKey: "b" }).complete({ system: "只输出 JSON", user: "u", json: true });
      const planner = createDefaultQueryPlanner({ openaiApiKey: "o" });
      assert.equal(planner.model, "gpt-6-luna");
      await planner.plan("今天天气");
      await createDefaultChatLlm({ bailianApiKey: "b" }).complete({ system: "s", user: "u" });
    } finally {
      globalThis.fetch = orig;
    }
    assert.equal(sent[0]!.body.model, "gpt-6-luna");
    assert.match(sent[0]!.url, /api\.openai\.com/);
    assert.equal(sent[1]!.body.model, "gpt-6-luna");
    assert.equal("temperature" in sent[1]!.body, false);
    assert.match(sent[2]!.url, /dashscope/);
    assert.throws(() => createDefaultChatLlm({}));
  });
});
