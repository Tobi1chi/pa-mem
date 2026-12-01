/**
 * DSH (cordis) plugin around pa-memory.
 * - agent/pre-step: run planned recall for configured sources and append a <pa-memory-recall> user-role
 *   message on a hit (tail placement keeps the system prompt static and cacheable).
 * - Tools: memory_deep_search for all sessions; memory_feedback for the writing session.
 * - `guide`: register the static memory guide as a system-prompt section (the tool-only wording when
 *   `autoRecall` is off); `persona`: also register the 小拾 persona section.
 * - `staging`: write same-day user notes at turn end.
 * - `dayLogDir`: append live session events to the raw log for Dreaming.
 * API keys come from the environment (BAILIAN_API_KEY, PA_CHAT_API_KEY or OPENAI_API_KEY), never from config files.
 */
import type { Context } from "@deepseek-ai/cordis";
import type { SessionEvent } from "@deepseek-ai/dsh-session";
import Schema from "@deepseek-ai/schemastery";
import { defineTool } from "@deepseek-ai/dsh-tools";
import { createUserMessage } from "@deepseek-ai/dsh-llm";
import { createMemoryTools, formatRecallBlock, MEMORY_RECALL_SOURCE, PA_MEMORY_GUIDE, PA_MEMORY_GUIDE_TOOL_ONLY, PaMemory, type RecallHit } from "@pa-mem/core";
import { createMemoryStack } from "@pa-mem/providers";
import { createDayLogWriter, DEFAULT_DAY_LOG, DEFAULT_TIME_ZONE, type DayLogRetention } from "./daylog.ts";
import { logText, type DayLogRecord, type LogBlock } from "./daylog-entries.ts";
import { PA_PERSONA_SECTION } from "./prestep.ts";

export const name = "pa-memory";
export const inject = ["tools", "systemPrompt"];

export interface Config {
  dbPath: string;
  maxStaticEntities: number;
  limit: number;
  autoRecall: boolean;
  guide: boolean;
  persona: boolean;
  feedback: boolean;
  staging: boolean;
  mainSessionId: string;
  recallKinds: string[];
  dayLogDir?: string;
  dayLog: DayLogRetention;
  bailianBaseUrl?: string;
  embedUrl?: string;
  embedModel?: string;
  embedInstruct?: string;
  rerankUrl?: string;
  rerankModel?: string;
  chatProvider: "bailian" | "openai";
  chatModel?: string;
  chatUrl?: string;
}

export const Config: Schema<Config> = Schema.object({
  dbPath: Schema.string().required(),
  maxStaticEntities: Schema.number().default(400),
  limit: Schema.number().default(5),
  autoRecall: Schema.boolean().default(true),
  guide: Schema.boolean().default(true),
  persona: Schema.boolean().default(false),
  feedback: Schema.boolean().default(true),
  staging: Schema.boolean().default(true),
  mainSessionId: Schema.string().default("pa-main"),
  recallKinds: Schema.array(Schema.string()).default(["user", "pa-agentmsg"]),
  dayLogDir: Schema.string(),
  dayLog: Schema.object({
    keepDays: Schema.number().default(DEFAULT_DAY_LOG.keepDays),
    maxMB: Schema.number().default(DEFAULT_DAY_LOG.maxMB),
  }).default(DEFAULT_DAY_LOG),
  bailianBaseUrl: Schema.string(),
  embedUrl: Schema.string(),
  embedModel: Schema.string(),
  embedInstruct: Schema.string(),
  rerankUrl: Schema.string(),
  rerankModel: Schema.string(),
  chatProvider: Schema.union(["bailian", "openai"]).default("bailian"),
  chatModel: Schema.string(),
  chatUrl: Schema.string(),
});

interface Block { type: string; text?: string }
interface Msg { id: string; source?: { kind?: string; token?: boolean }; content: Block[] }
interface AgentContext { agent?: { session: { id: string } } }

const messageText = (message: Msg, separator = "\n") =>
  message.content.filter(b => b.type === "text" && b.text).map(b => b.text).join(separator);
const recallSource = "plugin:pa-memory";

type SessionBlock = SessionEvent<"user/message">["data"]["content"][number];

function logBlocks(content: readonly SessionBlock[]): LogBlock[] {
  return content.map(block => {
    if (block.type === "text" || block.type === "tool-call") return block;
    if (block.type === "tool-result") return { ...block, content: logBlocks(block.content) };
    return { type: block.type };
  });
}

function logRecord(sessionId: string, event: SessionEvent, userTurn: number): DayLogRecord | undefined {
  if (event.type !== "user/message" && event.type !== "assistant/message" && event.type !== "tool/call"
    && event.type !== "tool/result" && event.type !== "turn/end") return;
  const ts = new Date(event.time).toISOString();
  switch (event.type) {
    case "user/message": {
      const { id, content } = event.data;
      const kind: string = event.data.source.kind;
      if (kind === recallSource || kind === MEMORY_RECALL_SOURCE) return;
      return { type: event.type, sessionId, turn: userTurn, ts, id, source: { kind }, content: logBlocks(content) };
    }
    case "assistant/message": {
      const { turn, message } = event.data;
      return { type: event.type, sessionId, turn, ts, id: message.id, content: logBlocks(message.content) };
    }
    case "tool/call": {
      const { turn, step, callId, name, arguments: args } = event.data;
      return { type: event.type, sessionId, turn, ts, step, callId, name, arguments: args };
    }
    case "tool/result": {
      const { turn, step, message } = event.data;
      return { type: event.type, sessionId, turn, ts, step, id: message.id,
        callId: message.toolCallId, isError: message.isError, content: logBlocks(message.content) };
    }
    case "turn/end":
      return { type: event.type, sessionId, turn: event.data.turn, ts };
  }
}

export function apply(ctx: Context, config: Config): void {
  const { embedder, reranker, planner, chat } = createMemoryStack({
    bailianApiKey: process.env.BAILIAN_API_KEY,
    bailianBaseUrl: config.bailianBaseUrl || undefined,
    embedUrl: config.embedUrl || undefined,
    embedModel: config.embedModel || undefined,
    embedInstruct: config.embedInstruct || undefined,
    rerankUrl: config.rerankUrl || undefined,
    rerankModel: config.rerankModel || undefined,
    chatProvider: config.chatProvider,
    chatModel: config.chatModel || undefined,
    openaiChatUrl: config.chatUrl || undefined,
    openaiApiKey: process.env.PA_CHAT_API_KEY || process.env.OPENAI_API_KEY,
  });
  const mem = new PaMemory({ dbPath: config.dbPath, embedder, reranker, planner, maxStaticEntities: config.maxStaticEntities });
  ctx.on("dispose", () => mem.close());
  if (mem.rerankCalibration?.status === "uncalibrated") {
    console.error(`[pa-memory] reranker ${mem.rerankCalibration.model} has no calibration profile; recall thresholds may be off`);
  }

  const systemPrompt = (ctx as unknown as { systemPrompt: { section(o: object): () => void } }).systemPrompt;
  if (config.persona) systemPrompt.section({ name: "pa-persona", order: 10, text: PA_PERSONA_SECTION, interpolate: false });
  if (config.guide) {
    systemPrompt.section({ name: "pa-memory-guide", order: 20, text: config.autoRecall ? PA_MEMORY_GUIDE : PA_MEMORY_GUIDE_TOOL_ONLY, interpolate: false });
  }

  const canWrite = (sessionId?: string) => config.mainSessionId === "" || sessionId === config.mainSessionId;

  const [deep, feedback] = createMemoryTools(mem, { llm: chat, trust: "user", sourcePrefix: "dsh:feedback" });
  const register = (t: typeof deep, params: Record<string, unknown>, when?: (context: AgentContext) => boolean) =>
    ctx.tools.register(
      defineTool({
        name: t.name,
        description: t.description,
        parameters: params,
        output: { schema: { type: "string" }, render: (_a: unknown, value: string) => [{ type: "text", text: value }] },
        execute: async (args: Record<string, unknown>) => t.execute({ ...args } as never),
      }),
      { when },
    );
  register(deep, {
    query: { type: "string", required: true, description: "Primary search query covering the user's question." },
    subQueries: { type: "array", items: { type: "string" }, description: "Up to 5 short concrete sub-queries covering every angle/entity/constraint of the question." },
    includeHistory: { type: "boolean", description: "true only when the user asks about past/previous history." },
    limit: { type: "number", description: "Max hits (default 12)." },
  });
  if (config.feedback) {
    register(feedback, {
      action: { type: "string", required: true, enum: ["invalidate", "amend", "add"] },
      factId: { type: "string", description: "EXACT fact ID shown in brackets in <pa-memory-recall>, when the target fact is there." },
      targetQuery: { type: "string", description: "Fallback query to locate the target fact when factId is unknown." },
      text: { type: "string", description: "Updated or new fact text (required for amend/add)." },
      replaceFrom: { type: "string", description: "Optional exact substring in the old fact to replace." },
    }, config.mainSessionId === "" ? undefined : ({ agent }) => canWrite(agent?.session.id));
  }

  // Run after pa-agentmsg adds its inbox batch, in either plugin load order.
  ctx.on("agent/pre-step", async (payload: AgentContext & { signal?: AbortSignal }, next: () => Promise<{ kind: string; messages: Msg[] }>) => {
    const decision = await next();
    if (!config.autoRecall || decision.kind !== "enter" || payload.signal?.aborted) return decision;
    const users: string[] = [];
    const other: string[] = [];
    let hasInbox = false;
    for (const message of decision.messages) {
      const kind = message.source?.kind;
      if (!kind || kind === recallSource || kind === MEMORY_RECALL_SOURCE || !config.recallKinds.includes(kind)) continue;
      if (kind === "pa-agentmsg" && message.source?.token) continue;
      const text = messageText(message).trim();
      if (!text) continue;
      (kind === "user" ? users : other).push(text);
      if (kind === "pa-agentmsg") hasInbox = true;
    }
    let userText = users.join("\n");
    const otherText = other.join("\n");
    const maxQueryChars = 2000;
    if (hasInbox) {
      // Keep room for both sources when the user text alone could fill the query.
      const userBudget = Math.max(maxQueryChars / 2, maxQueryChars - otherText.length - 1);
      userText = userText.slice(0, userBudget);
    }
    const combined = [userText, otherText].filter(Boolean).join("\n");
    const query = hasInbox ? combined.slice(0, maxQueryChars) : combined;
    if (!query) return decision;
    const t0 = Date.now();
    let hits: RecallHit[] = [];
    try {
      hits = await mem.recall(query, { limit: config.limit, sessionId: payload.agent?.session.id });
    } catch (err) {
      console.error(`[pa-memory] recall failed: ${String(err)}`);
    }
    const staged = hits.filter((h) => h.via.includes("staging")).length;
    console.error(`[pa-memory] recall ms=${Date.now() - t0} hits=${hits.length} staging=${staged}`);
    if (hits.length === 0) return decision;
    const injection = createUserMessage({
      content: [{ type: "text", text: formatRecallBlock(hits.map((h) => h.fact)) }],
      source: { kind: recallSource, form: "recall" },
    } as never);
    return { ...decision, messages: [...decision.messages, injection as Msg] };
  }, { prepend: true });

  if (config.staging || config.dayLogDir) {
    const writeLog = config.dayLogDir && createDayLogWriter(config.dayLogDir, process.env.TZ || DEFAULT_TIME_ZONE, config.dayLog);
    const turns = new Map<string, number>();
    const users = new Map<string, Map<string, string>>();
    ctx.on("session/event", (session: { id: string }, event: SessionEvent) => {
      const sid = session.id;
      if (!canWrite(sid)) return;
      if (writeLog) {
        if (event.type === "turn/start") turns.set(sid, event.data.turn);
        try {
          const record = logRecord(sid, event, turns.get(sid) ?? 0);
          if (record) writeLog(record);
        } catch (error) {
          console.error(`[pa-memory] day log append failed: ${String(error)}`);
        }
        if (event.type === "turn/end") turns.delete(sid);
      }
      if (!config.staging) return;
      if (event.type === "user/message") {
        if (event.data.source?.kind !== "user") return;
        const text = logText(event.data.content);
        if (!text.trim()) return;
        let messages = users.get(sid);
        if (!messages) users.set(sid, messages = new Map());
        if (!messages.has(event.data.id)) messages.set(event.data.id, text);
      } else if (event.type === "turn/end") {
        const messages = users.get(sid);
        users.delete(sid);
        if (!messages) return;
        const ts = new Date().toISOString();
        const t0 = performance.now();
        const source = `dsh:${sid}`;
        let stored = 0;
        for (const text of messages.values()) {
          if (mem.addStagingNote({ sessionId: sid, text, trust: "user", ts, source })) stored++;
        }
        console.error(`[pa-memory] staging ms=${(performance.now() - t0).toFixed(1)} stored=${stored}`);
      }
    });
  }
}
