/**
 * One call that builds every port PaMemory needs (embedder, reranker, planner) plus the chat LLM for Dreaming
 * and feedback merge, from plain settings. Host adapters (e.g. @pa-mem/dsh) map their config onto this.
 */
import type { EmbedderPort, LlmPort, QueryPlannerPort, RerankerPort } from "@pa-mem/core";
import {
  createBailianChatLlm,
  createBailianEmbedder,
  createBailianQueryPlanner,
  createBailianReranker,
  createOpenAiChatLlm,
} from "./clients.ts";

export interface MemoryStackOptions {
  /** Bailian (DashScope) key; used for the reranker, and for embedding and chat unless overridden below. */
  bailianApiKey: string;
  /** Send Bailian calls to this base URL instead of dashscope.aliyuncs.com (e.g. a key-injecting relay). */
  bailianBaseUrl?: string;
  /** OpenAI-compatible embeddings endpoint of a local embedder; when set, Bailian embedding is not used. */
  embedUrl?: string;
  /** Model name for `embedUrl` (default qwen3-embedding:0.6b-q8_0). */
  embedModel?: string;
  /** Query-side instruction prefix for instruction-tuned local embedders. */
  embedInstruct?: string;
  /** Chat provider for the planner and Dreaming (default "bailian"). */
  chatProvider?: "bailian" | "openai";
  /** Chat model override for the chosen provider. */
  chatModel?: string;
  /** Needed when chatProvider is "openai". */
  openaiApiKey?: string;
  /** OpenAI-compatible chat completions URL override for chatProvider "openai". */
  openaiChatUrl?: string;
}

export interface MemoryStack {
  embedder: EmbedderPort;
  reranker: RerankerPort;
  planner: QueryPlannerPort;
  chat: LlmPort;
}

export function createMemoryStack(o: MemoryStackOptions): MemoryStack {
  const base = o.bailianBaseUrl?.replace(/\/$/, "");
  const ep = (path: string) => (base ? `${base}${path}` : undefined);
  const apiKey = o.bailianApiKey;
  const chatModel = o.chatModel || undefined;
  const embedder = o.embedUrl
    ? createBailianEmbedder({ apiKey: "local", model: o.embedModel ?? "qwen3-embedding:0.6b-q8_0", endpoint: o.embedUrl, queryInstruct: o.embedInstruct || undefined })
    : createBailianEmbedder({ apiKey, model: "text-embedding-v4", dimensions: 1024, endpoint: ep("/compatible-mode/v1/embeddings") });
  const reranker = createBailianReranker({ apiKey, model: "qwen3-rerank", endpoint: ep("/compatible-api/v1/reranks") });
  if (o.chatProvider === "openai") {
    if (!o.openaiApiKey) throw new Error("createMemoryStack: chatProvider openai needs openaiApiKey");
    return {
      embedder,
      reranker,
      planner: createBailianQueryPlanner({ apiKey: o.openaiApiKey, dialect: "openai", model: chatModel, endpoint: o.openaiChatUrl }),
      chat: createOpenAiChatLlm({ apiKey: o.openaiApiKey, model: chatModel, endpoint: o.openaiChatUrl }),
    };
  }
  const chatUrl = ep("/compatible-mode/v1/chat/completions");
  return {
    embedder,
    reranker,
    planner: createBailianQueryPlanner({ apiKey, enableThinking: false, endpoint: chatUrl, model: chatModel }),
    chat: createBailianChatLlm({ apiKey, endpoint: chatUrl, enableThinking: false, model: chatModel }),
  };
}
