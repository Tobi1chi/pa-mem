import { setTimeout as delay } from "node:timers/promises";
/**
 * HTTP clients behind pa-mem's ports: Aliyun Bailian (DashScope) embedding / rerank / chat, and OpenAI chat.
 * The embedder and chat clients speak the OpenAI-compatible wire format, so they also work with local servers
 * (llama-server, Ollama, vLLM) by passing `endpoint`. Uses Node's built-in fetch, no dependencies.
 */
import { createLlmQueryPlanner, type EmbedderPort, type LlmPort, type QueryPlannerPort, type RerankItem, type RerankerPort } from "@pa-mem/core";

export const DEFAULT_BAILIAN_EMBED_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings";
export const DEFAULT_BAILIAN_RERANK_URL = "https://dashscope.aliyuncs.com/compatible-api/v1/reranks";
/** Bailian chat model for planner, Dreaming and feedback merge when no OpenAI key is configured (thinking off). */
export const DEFAULT_BAILIAN_CHAT_MODEL = "qwen3.8-flash";
/**
 * Default chat model for Dreaming, the query planner and feedback merge (reasoning off).
 * On the dense dev set it beat qwen3.7-flash at Dreaming (57/57 vs 55/50 same-day) at similar latency.
 */
export const DEFAULT_OPENAI_CHAT_MODEL = "gpt-6-luna";
export const DEFAULT_BAILIAN_CHAT_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions";

export const DEFAULT_RERANK_INSTRUCT =
  "给定用户当前输入，判断候选个人记忆是否包含回答该输入所需的直接相关个人事实或约束。若两者主题无关，或用户输入仅为闲聊、情绪表达、通用知识问答，则判为不相关。";

interface RetryOptions {
  maxRetries?: number;
  timeoutMs?: number;
  baseDelayMs?: number;
}

async function fetchJsonWithRetry(url: string, init: RequestInit, label: string, opts: RetryOptions = {}): Promise<unknown> {
  const maxRetries = opts.maxRetries ?? 2;
  const timeoutMs = opts.timeoutMs ?? 6000;
  const baseDelayMs = opts.baseDelayMs ?? 400;

  let lastErr: unknown;
  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    try {
      const deadline = AbortSignal.timeout(timeoutMs);
      const res = await fetch(url, {
        ...init,
        signal: init.signal ? AbortSignal.any([init.signal, deadline]) : deadline,
      });
      if (res.ok) return res.json();
      const body = await res.text().catch(() => "");
      const retryable = res.status === 429 || res.status === 502 || res.status === 503 || res.status === 504;
      if (retryable && attempt < maxRetries) {
        const retryAfterRaw = res.headers.get("retry-after");
        const retryAfterSec = retryAfterRaw ? Number(retryAfterRaw) : NaN;
        const jitter = Math.floor(Math.random() * 150);
        const delayMs = Number.isFinite(retryAfterSec) && retryAfterSec > 0
          ? Math.min(retryAfterSec * 1000, 8000) + jitter
          : baseDelayMs * 2 ** attempt + jitter;
        await delay(delayMs, undefined, { signal: init.signal ?? undefined });
        continue;
      }
      throw new Error(`${label} HTTP ${res.status}: ${body.slice(0, 300)}`);
    } catch (err) {
      init.signal?.throwIfAborted();
      lastErr = err;
      const isTimeoutOrNet =
        err instanceof Error &&
        (err.name === "TimeoutError" || err.name === "AbortError" || err.name === "TypeError");
      if (isTimeoutOrNet && attempt < maxRetries) {
        const jitter = Math.floor(Math.random() * 150);
        await delay(baseDelayMs * 2 ** attempt + jitter, undefined, { signal: init.signal ?? undefined });
        continue;
      }
      throw err;
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error(`${label} exceeded retries`);
}

export interface BailianEmbedderOptions {
  apiKey: string;
  model?: string;
  dimensions?: number;
  endpoint?: string;
  batchSize?: number;
  /** Instruction prefixed to query texts only (embedQuery), for instruction-tuned models such as local Qwen3-Embedding. */
  queryInstruct?: string;
}

export function createBailianEmbedder(opts: BailianEmbedderOptions): EmbedderPort {
  const model = opts.model ?? "text-embedding-v4";
  const dimensions = opts.dimensions ?? 1024;
  const endpoint = opts.endpoint ?? DEFAULT_BAILIAN_EMBED_URL;
  // DashScope OpenAI-compatible embeddings supports up to 10 texts per batch
  const batchSize = Math.max(1, Math.min(opts.batchSize ?? 10, 10));

  const embedder: EmbedderPort = {
    model,
    supportsInstruct: true, queryInstruct: opts.queryInstruct,
    async embed(texts: string[], signal?: AbortSignal): Promise<Float32Array[]> {
      if (texts.length === 0) return [];
      const out: Float32Array[] = [];
      for (let i = 0; i < texts.length; i += batchSize) {
        const chunk = texts.slice(i, i + batchSize);
        const json = (await fetchJsonWithRetry(
          endpoint,
          {
            method: "POST", signal,
            headers: {
              "Content-Type": "application/json",
              Authorization: `Bearer ${opts.apiKey}`,
            },
            body: JSON.stringify({ model, input: chunk, dimensions }),
          },
          "Bailian embedding",
        )) as {
          data?: Array<{ index: number; embedding: number[] }>;
        };
        if (!Array.isArray(json.data) || json.data.length !== chunk.length) {
          throw new Error(`Bailian embedding unexpected response length: ${json.data?.length}`);
        }
        const sorted = [...json.data].sort((a, b) => a.index - b.index);
        for (const item of sorted) {
          out.push(Float32Array.from(item.embedding));
        }
      }
      return out;
    },
  };
  embedder.embedQuery = (texts, instruct = opts.queryInstruct ?? "", signal) => embedder.embed(texts.map(t => instruct + t), signal);
  return embedder;
}

export interface BailianRerankerOptions {
  apiKey: string;
  model?: string;
  endpoint?: string;
  instruct?: string;
}

export function createBailianReranker(opts: BailianRerankerOptions): RerankerPort {
  const model = opts.model ?? "qwen3-rerank";
  const endpoint = opts.endpoint ?? DEFAULT_BAILIAN_RERANK_URL;
  const instruct = opts.instruct ?? DEFAULT_RERANK_INSTRUCT;

  return {
    model,
    async rerank(query: string, documents: string[], topN?: number, signal?: AbortSignal): Promise<RerankItem[]> {
      if (documents.length === 0) return [];
      const json = (await fetchJsonWithRetry(
        endpoint,
        {
          method: "POST", signal,
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${opts.apiKey}`,
          },
          body: JSON.stringify({
            model,
            query,
            documents,
            top_n: topN ?? documents.length,
            return_documents: false,
            instruct,
          }),
        },
        "Bailian rerank",
      )) as {
        results?: Array<{ index: number; relevance_score: number }>;
      };
      if (!Array.isArray(json.results)) {
        throw new Error("Bailian rerank unexpected response format");
      }
      return json.results
        .map((r) => ({ index: r.index, score: r.relevance_score }))
        .sort((a, b) => b.score - a.score);
    },
  };
}

export interface BailianChatOptions {
  apiKey: string;
  model?: string;
  endpoint?: string;
  enableThinking?: boolean;
  temperature?: number;
  timeoutMs?: number;
  maxRetries?: number;
  /**
   * Request dialect of the OpenAI-compatible endpoint. "qwen" (default) sends temperature and enable_thinking;
   * "openai" sends neither (OpenAI reasoning models reject both) and sends reasoning_effort when given.
   */
  dialect?: "qwen" | "openai";
  reasoningEffort?: "none" | "low" | "medium" | "high" | "xhigh";
}

export const DEFAULT_OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions";

/** OpenAI chat model (default gpt-6-luna) behind the same LlmPort; reasoning is off unless asked for. */
export function createOpenAiChatLlm(opts: { apiKey: string; model?: string; endpoint?: string; reasoningEffort?: BailianChatOptions["reasoningEffort"]; timeoutMs?: number; maxRetries?: number }): LlmPort {
  return createBailianChatLlm({
    apiKey: opts.apiKey,
    model: opts.model ?? DEFAULT_OPENAI_CHAT_MODEL,
    endpoint: opts.endpoint ?? DEFAULT_OPENAI_CHAT_URL,
    dialect: "openai",
    reasoningEffort: opts.reasoningEffort ?? "none",
    timeoutMs: opts.timeoutMs ?? 60000,
    maxRetries: opts.maxRetries,
  });
}

export function createBailianChatLlm(opts: BailianChatOptions): LlmPort {
  const model = opts.model ?? DEFAULT_BAILIAN_CHAT_MODEL;
  const endpoint = opts.endpoint ?? DEFAULT_BAILIAN_CHAT_URL;
  const timeoutMs = opts.timeoutMs ?? 30000;
  const maxRetries = opts.maxRetries ?? 3;
  const temperature = opts.temperature ?? 0.1;

  return {
    async complete(req): Promise<string> {
      const body: Record<string, unknown> = {
        model,
        messages: [
          { role: "system", content: req.system },
          { role: "user", content: req.user },
        ],
      };
      if (opts.dialect === "openai") {
        if (opts.temperature !== undefined) body.temperature = opts.temperature;
        const effort = req.reason && (opts.reasoningEffort ?? "none") === "none" ? "low" : opts.reasoningEffort;
        if (effort) body.reasoning_effort = effort;
      } else {
        body.temperature = temperature;
        // qwen3.x models think by default (~4x latency); keep it off unless a caller opts in.
        body.enable_thinking = req.reason || (opts.enableThinking ?? false);
      }
      if (req.json) body.response_format = { type: "json_object" };
      if (req.maxTokens !== undefined) {
        const field = opts.dialect === "openai" && new URL(endpoint).hostname === "api.openai.com"
          ? "max_completion_tokens" : "max_tokens";
        body[field] = req.maxTokens;
      }
      const json = (await fetchJsonWithRetry(
        endpoint,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            Authorization: `Bearer ${opts.apiKey}`,
          },
          body: JSON.stringify(body),
          signal: req.signal,
        },
        opts.dialect === "openai" ? "OpenAI chat" : "Bailian chat",
        { timeoutMs, maxRetries: req.signal ? 0 : maxRetries, baseDelayMs: 800 },
      )) as {
        choices?: Array<{ message?: { content?: string } }>;
      };
      const content = json.choices?.[0]?.message?.content;
      if (typeof content !== "string") throw new Error("Bailian chat empty content");
      return content;
    },
  };
}

export interface BailianPlannerOptions {
  apiKey: string;
  model?: string;
  endpoint?: string;
  enableThinking?: boolean;
  timeoutMs?: number;
  /** "openai" for OpenAI chat models (endpoint defaults to OpenAI; no temperature / enable_thinking). */
  dialect?: "qwen" | "openai";
  reasoningEffort?: BailianChatOptions["reasoningEffort"];
}

export function createBailianQueryPlanner(opts: BailianPlannerOptions): QueryPlannerPort {
  const model = opts.model ?? (opts.dialect === "openai" ? DEFAULT_OPENAI_CHAT_MODEL : DEFAULT_BAILIAN_CHAT_MODEL);
  const llm =
    opts.dialect === "openai"
      ? createOpenAiChatLlm({ apiKey: opts.apiKey, model, endpoint: opts.endpoint, reasoningEffort: opts.reasoningEffort, timeoutMs: opts.timeoutMs ?? 15000, maxRetries: 2 })
      : createBailianChatLlm({
          apiKey: opts.apiKey,
          model,
          endpoint: opts.endpoint,
          enableThinking: opts.enableThinking ?? false,
          temperature: 0,
          timeoutMs: opts.timeoutMs ?? 6000,
          maxRetries: 2,
        });

  return createLlmQueryPlanner(llm, { model });
}

/** API keys for the default chat provider choice. */
export interface ChatProviderKeys {
  openaiApiKey?: string;
  bailianApiKey?: string;
}

/**
 * Default chat LLM for Dreaming and feedback merge: OpenAI gpt-6-luna (reasoning none) when an OpenAI key is
 * given, otherwise Bailian qwen. Pass `model` to pin a specific model of the chosen provider.
 */
export function createDefaultChatLlm(keys: ChatProviderKeys, opts: { model?: string } = {}): LlmPort {
  if (keys.openaiApiKey) return createOpenAiChatLlm({ apiKey: keys.openaiApiKey, model: opts.model });
  if (keys.bailianApiKey) return createBailianChatLlm({ apiKey: keys.bailianApiKey, model: opts.model });
  throw new Error("createDefaultChatLlm: need openaiApiKey or bailianApiKey");
}

/** Default query planner, same provider choice as createDefaultChatLlm. */
export function createDefaultQueryPlanner(keys: ChatProviderKeys, opts: { model?: string } = {}): QueryPlannerPort {
  if (keys.openaiApiKey) return createBailianQueryPlanner({ apiKey: keys.openaiApiKey, model: opts.model, dialect: "openai" });
  if (keys.bailianApiKey) return createBailianQueryPlanner({ apiKey: keys.bailianApiKey, model: opts.model });
  throw new Error("createDefaultQueryPlanner: need openaiApiKey or bailianApiKey");
}
