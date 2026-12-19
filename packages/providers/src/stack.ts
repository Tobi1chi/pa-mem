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
  /** Bailian (DashScope) key, needed for ports that use Bailian. */
  bailianApiKey?: string;
  /** Send Bailian calls to this base URL instead of dashscope.aliyuncs.com (e.g. a key-injecting relay). */
  bailianBaseUrl?: string;
  /** OpenAI-compatible embeddings endpoint of a local embedder; when set, Bailian embedding is not used. */
  embedUrl?: string;
  /** Model name for `embedUrl` (default qwen3-embedding:0.6b-q8_0). */
  embedModel?: string;
  /** Query-side instruction prefix for instruction-tuned local embedders. */
  embedInstruct?: string;
  /** Compatible rerank endpoint, e.g. a local llama-server /rerank. */
  rerankUrl?: string;
  /** Model name for `rerankUrl` (default qwen3-reranker:4b-q8_0). */
  rerankModel?: string;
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

function bailianEndpoint(o: MemoryStackOptions, path: string): string | undefined {
  const base = o.bailianBaseUrl?.replace(/\/$/, "");
  return base ? `${base}${path}` : undefined;
}

function bailianKey(o: MemoryStackOptions, service: string): string {
  if (!o.bailianApiKey) throw new Error(`使用百炼${service}需要设置 BAILIAN_API_KEY`);
  return o.bailianApiKey;
}

function createEmbedder(o: MemoryStackOptions): EmbedderPort {
  return o.embedUrl
    ? createBailianEmbedder({ apiKey: "local", model: o.embedModel ?? "qwen3-embedding:0.6b-q8_0",
      dimensions: o.embedModel === "gte-small-zh-int8" ? 512 : undefined,
      endpoint: o.embedUrl, queryInstruct: o.embedInstruct || undefined })
    : createBailianEmbedder({ apiKey: bailianKey(o, "向量模型"), model: "text-embedding-v4", dimensions: 1024, endpoint: bailianEndpoint(o, "/compatible-mode/v1/embeddings") });
}

function chatOptions(o: MemoryStackOptions) {
  const model = o.chatModel || undefined;
  if (o.chatProvider === "openai") {
    if (!o.openaiApiKey) throw new Error("createMemoryStack: chatProvider openai needs openaiApiKey");
    return { apiKey: o.openaiApiKey, dialect: "openai" as const, model, endpoint: o.openaiChatUrl };
  }
  return { apiKey: bailianKey(o, "对话模型"), dialect: "qwen" as const, model,
    endpoint: bailianEndpoint(o, "/compatible-mode/v1/chat/completions"), enableThinking: false };
}

function createChat(options: ReturnType<typeof chatOptions>, extra: { timeoutMs?: number } = {}): LlmPort {
  return options.dialect === "openai" ? createOpenAiChatLlm({ ...options, ...extra }) : createBailianChatLlm({ ...options, ...extra });
}

export function createDreamingStack(o: MemoryStackOptions): Pick<MemoryStack, "embedder" | "chat"> {
  // Stage 1 of Dreaming asks for reasoning; it runs at night, so allow it time.
  return { embedder: createEmbedder(o), chat: createChat(chatOptions(o), { timeoutMs: 180_000 }) };
}

export function createMemoryStack(o: MemoryStackOptions): MemoryStack;
export function createMemoryStack(o: MemoryStackOptions, optional: true): Pick<MemoryStack, "chat" | "planner"> & Partial<MemoryStack>;
export function createMemoryStack(o: MemoryStackOptions, optional = false) {
  const { embedder, reranker } = retrievalStack(o,optional);
  const options = chatOptions(o);
  return { embedder,reranker,planner:createBailianQueryPlanner(options),chat:createChat(options) };
}

export function retrievalStack(o: MemoryStackOptions, optional = true) {
  const embedder = optional && !o.embedUrl && !o.bailianApiKey ? undefined : createEmbedder(o);
  const reranker = o.rerankUrl
    ? createBailianReranker({ apiKey: "local", model: o.rerankModel ?? "qwen3-reranker:4b-q8_0", endpoint: o.rerankUrl })
    : optional && !o.bailianApiKey ? undefined : createBailianReranker({ apiKey: bailianKey(o, "重排模型"), model: "qwen3-rerank", endpoint: bailianEndpoint(o, "/compatible-api/v1/reranks") });
  return {embedder,reranker};
}
