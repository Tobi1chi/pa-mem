/**
 * DSH (cordis) plugin around pa-memory.
 * - agent/pre-step: on a new user message, run planned recall and append a <pa-memory-recall> user-role
 *   message after it, only on a hit (tail placement keeps the system prompt static and cacheable).
 * - Tools: memory_deep_search (read-only); memory_feedback when `feedback` is on.
 * - `guide`: register the static memory guide as a system-prompt section (the tool-only wording when
 *   `autoRecall` is off); `persona`: also register the 小拾 persona section.
 * - `staging`: at turn end, write the user's text to same-day staging notes and, when `dayLogPath` is set,
 *   append user/assistant text to that JSONL day log for the nightly Dreaming run (bin/dream.ts).
 * API keys come from the environment (BAILIAN_API_KEY, OPENAI_API_KEY), never from config files.
 */
import { appendFileSync } from "node:fs";
import type { Context } from "@deepseek-ai/cordis";
import Schema from "@deepseek-ai/schemastery";
import { defineTool } from "@deepseek-ai/dsh-tools";
import { createUserMessage } from "@deepseek-ai/dsh-llm";
import { createMemoryTools, formatRecallBlock, PA_MEMORY_GUIDE, PA_MEMORY_GUIDE_TOOL_ONLY, PaMemory, type RecallHit } from "@pa-mem/core";
import { createMemoryStack } from "@pa-mem/providers";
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
  dayLogPath?: string;
  bailianBaseUrl?: string;
  embedUrl?: string;
  embedModel?: string;
  embedInstruct?: string;
  chatProvider: "bailian" | "openai";
  chatModel?: string;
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
  dayLogPath: Schema.string(),
  bailianBaseUrl: Schema.string(),
  embedUrl: Schema.string(),
  embedModel: Schema.string(),
  embedInstruct: Schema.string(),
  chatProvider: Schema.union(["bailian", "openai"]).default("bailian"),
  chatModel: Schema.string(),
});

interface Block { type: string; text?: string }
interface Msg { source?: { kind?: string }; content: Block[] }

export function apply(ctx: Context, config: Config): void {
  const bailianApiKey = process.env.BAILIAN_API_KEY;
  if (!bailianApiKey) throw new Error("pa-memory: BAILIAN_API_KEY missing");
  const { embedder, reranker, planner, chat } = createMemoryStack({
    bailianApiKey,
    bailianBaseUrl: config.bailianBaseUrl || undefined,
    embedUrl: config.embedUrl || undefined,
    embedModel: config.embedModel || undefined,
    embedInstruct: config.embedInstruct || undefined,
    chatProvider: config.chatProvider,
    chatModel: config.chatModel || undefined,
    openaiApiKey: process.env.OPENAI_API_KEY,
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

  // Per-session state: the session id is read from the pre-step payload.
  const lastUser = new Map<string, string>();
  const lastAssistant = new Map<string, string>();
  let currentSession = "";

  const [deep, feedback] = createMemoryTools(mem, { llm: chat, trust: "user", sourcePrefix: "dsh:feedback" });
  const register = (t: typeof deep, params: Record<string, unknown>) =>
    ctx.tools.register(
      defineTool({
        name: t.name,
        description: t.description,
        parameters: params,
        output: { schema: { type: "string" }, render: (_a: unknown, value: string) => [{ type: "text", text: value }] },
        execute: async (args: Record<string, unknown>) => t.execute({ ...args } as never),
      }),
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
    });
  }

  ctx.on("agent/pre-step", async (payload: { signal?: AbortSignal; agent?: { session?: { id?: string } } }, next: () => Promise<{ kind: string; messages: Msg[] }>) => {
    const decision = await next();
    if (decision.kind === "reject" || payload.signal?.aborted) return decision;
    const userMsgs = decision.messages.filter((m) => m.source?.kind === "user");
    if (userMsgs.length === 0) return decision;
    const query = userMsgs.flatMap((m) => m.content).filter((b) => b.type === "text" && b.text).map((b) => b.text).join("\n").trim();
    if (!query) return decision;
    const sid = String(payload.agent?.session?.id ?? "default");
    currentSession = sid;
    lastUser.set(sid, query);
    if (!config.autoRecall) return decision;
    const t0 = Date.now();
    let hits: RecallHit[] = [];
    try {
      hits = await mem.recall(query, { limit: config.limit, sessionId: sid });
    } catch (err) {
      console.error(`[pa-memory] recall failed: ${String(err)}`);
    }
    const staged = hits.filter((h) => h.via.includes("staging")).length;
    console.error(`[pa-memory] recall ms=${Date.now() - t0} hits=${hits.length} staging=${staged}`);
    if (hits.length === 0) return decision;
    const injection = createUserMessage({
      content: [{ type: "text", text: formatRecallBlock(hits.map((h) => h.fact)) }],
      source: { kind: "plugin:pa-memory", form: "recall" },
    } as never);
    return { kind: "enter", messages: [...decision.messages, injection as unknown as Msg] };
  });

  if (config.staging) {
    const daylog = config.dayLogPath || undefined;
    ctx.on("session/event" as never, ((session: { id?: string }, event: { type: string; data?: { message?: { content?: Block[] } } }) => {
      const sid = String(session?.id ?? currentSession);
      if (event.type === "assistant/message") {
        const t = (event.data?.message?.content ?? []).filter((b) => b.type === "text" && b.text).map((b) => b.text).join("").trim();
        if (t) lastAssistant.set(sid, t);
      } else if (event.type === "turn/end") {
        const user = lastUser.get(sid) ?? lastUser.get(currentSession);
        const assistant = lastAssistant.get(sid) ?? "";
        if (!user) return;
        const ts = new Date().toISOString();
        const t0 = performance.now();
        const note = mem.addStagingNote({ sessionId: sid, text: user, trust: "user", ts, source: `dsh:${sid}` });
        console.error(`[pa-memory] staging ms=${(performance.now() - t0).toFixed(1)} stored=${note ? 1 : 0}`);
        if (daylog) {
          appendFileSync(daylog, JSON.stringify({ id: `${sid}:u`, ts, role: "user", source: `dsh:${sid}`, trust: "user", text: user }) + "\n");
          if (assistant) appendFileSync(daylog, JSON.stringify({ id: `${sid}:a`, ts, role: "assistant", source: `dsh:${sid}`, trust: "system", text: assistant }) + "\n");
        }
        lastUser.delete(sid);
        lastAssistant.delete(sid);
      }
    }) as never);
  }
}
