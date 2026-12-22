import { createRecall } from "./recall.ts";
import { newRecallFacts, parallelRecall } from "./parallel.ts";
import type { Agent } from "@deepseek-ai/dsh-agent";
/**
 * DSH (cordis) plugin around pa-memory.
 * - agent/pre-step: run bounded Fork recall for configured sources and append a <pa-memory-recall> user-role
 *   message on a hit (tail placement keeps the system prompt static and cacheable).
 * - Tools: memory_deep_search for all sessions; natural-language Journal for the writing session.
 * - `guide`: register the static memory guide as a system-prompt section (the tool-only wording when
 *   `autoRecall` is off); `persona`: also register the 小拾 persona section.
 * - `dayLogDir`: append live session events to the raw log for Dreaming.
 * Retrieval credentials stay on the host.
 */
import type { Context } from "@deepseek-ai/cordis";
import type { PreStepDecision } from "@deepseek-ai/dsh-agent";
import type { SessionEvent, UserMessage } from "@deepseek-ai/dsh-session";
import Schema from "@deepseek-ai/schemastery";
import { defineTool, type ParameterSchemaSpec } from "@deepseek-ai/dsh-tools";
import { createUserMessage } from "@deepseek-ai/dsh-llm";
import { memoryHelp, formatRecallBlock, MEMORY_RECALL_SOURCE, PA_MEMORY_GUIDE, PA_MEMORY_GUIDE_TOOL_ONLY, PaMemory, type MemoryFact } from "@pa-mem/core";
import { retrievalStack } from "@pa-mem/providers";
import { createDayLogWriter, DEFAULT_DAY_LOG, DEFAULT_TIME_ZONE, type DayLogRetention } from "./daylog.ts";
import { DEFAULT_REPLY_TOOLS, logText, type DayLogRecord, type LogBlock } from "./daylog-entries.ts";
import { createNightlyDream, senseItems, type PaMemoryDream } from "./dream.ts";
import { PA_PERSONA_SECTION } from "./prestep.ts";

export const name = "pa-memory";
export const inject = ["tools", "systemPrompt"];
export type { DreamAgentRun, PaMemoryDream } from "./dream.ts";

declare module "@deepseek-ai/cordis" {
  interface Context { paMemoryDream: PaMemoryDream }
}

export interface Config {
  dbPath: string;
  maxStaticEntities: number;
  limit: number;
  userTokens?: number;
  selfTokens?: number;
  autoRecall: boolean;
  parallelRecall?: boolean;
  guide: boolean;
  persona: boolean;
  mainSessionId: string;
  recallKinds: string[];
  dayLogDir?: string;
  recentDialogueReaders?: string[];
  dayLog: DayLogRetention;
  dreamTimeoutMs?: number;
  bailianBaseUrl?: string;
  embedUrl?: string;
  embedModel?: string;
  embedInstruct?: string;
  rerankUrl?: string;
  rerankModel?: string;
}

export const Config: Schema<Config> = Schema.object({
  dbPath: Schema.string().required(),
  maxStaticEntities: Schema.number().default(400),
  limit: Schema.number().default(5),
  userTokens: Schema.natural().default(8192), selfTokens: Schema.natural().default(8192),
  autoRecall: Schema.boolean().default(true),
  parallelRecall: Schema.boolean().default(false),
  guide: Schema.boolean().default(true),
  persona: Schema.boolean().default(false),
  mainSessionId: Schema.string().default("pa-main"),
  recallKinds: Schema.array(Schema.string()).default(["user", "pa-agentmsg"]),
  dayLogDir: Schema.string(),
  recentDialogueReaders: Schema.array(Schema.string()),
  dayLog: Schema.object({
    keepDays: Schema.number().default(DEFAULT_DAY_LOG.keepDays),
    maxMB: Schema.number().default(DEFAULT_DAY_LOG.maxMB),
  }).default(DEFAULT_DAY_LOG),
  dreamTimeoutMs: Schema.number().default(1_800_000),
  bailianBaseUrl: Schema.string(),
  embedUrl: Schema.string(),
  embedModel: Schema.string(),
  embedInstruct: Schema.string(),
  rerankUrl: Schema.string(),
  rerankModel: Schema.string(),
});

interface Block { type: string; text?: string }
interface Msg { id: string; source?: { kind?: string; token?: boolean }; content: readonly Block[] }
interface AgentContext { agent?: { ctx?: Context; session: { id: string } } }

const messageText = (message: Msg, separator = "\n") =>
  message.content.filter(b => b.type === "text" && b.text).map(b => b.text).join(separator);
const recallSource = "plugin:pa-memory";
const journalTools = new Set(["journal_read","journal_write","shell","bash","memory_save_result","memory_deep_search","mail_read","mail_search","source_read","source_search"]);

// The two Voice delegates use owner routing for live replies. Their task
// paraphrase and playback hint are not a verbatim utterance by the owner.
function voiceDelegation(message: Pick<UserMessage, "id" | "source">) {
  const origin = (message.source as { paMessage?: { id: string; channel: string } }).paMessage;
  return message.source.kind === "user" && (origin ? origin.channel === "voice" && origin.id.startsWith("pa-voice:")
    : message.id.startsWith("pa-voice:"));
}

type Action = {
  name: string; resultRef: string; success: boolean; outcome?: string;
  receipt?: string; text?: string; to?: string;
};

function confirmedText(action: Action) {
  if (action.name !== "im_send" || !action.success || action.to?.trim()) return;
  const confirmed = action.outcome === undefined
    ? /^已送达|^已显示在网页/.test(action.receipt ?? "")
    : action.outcome === "confirmed";
  if (confirmed) return action.text?.trim();
}

type SessionBlock = SessionEvent<"user/message">["data"]["content"][number]
  | { type: "tool-result"; content: SessionBlock[] };

function logBlocks(content: readonly SessionBlock[]): LogBlock[] {
  return content.map(block => {
    if (block.type === "tool-call" && journalTools.has(block.name)) return { ...block, arguments: "{}" };
    if (block.type === "text" || block.type === "tool-call") return block;
    if (block.type === "tool-result") return { ...block, content: logBlocks(block.content) };
    return { type: block.type };
  });
}

function logRecord(sessionId: string, event: SessionEvent, userTurn: number, journalCalls: Set<string>): DayLogRecord | undefined {
  if (event.type !== "user/message" && event.type !== "assistant/message" && event.type !== "tool/call"
    && event.type !== "tool/result" && event.type !== "turn/end") return;
  const ts = new Date(event.time).toISOString();
  switch (event.type) {
    case "user/message": {
      const { id, content } = event.data;
      const kind: string = event.data.source.kind;
      if (kind === recallSource || kind === MEMORY_RECALL_SOURCE ||
          (kind === "pa-fork-result" && (event.data.source as { role?: string }).role === "recall")) return;
      const voice = voiceDelegation(event.data) ||
        (kind === "pa-fork-result" && (event.data.source as { role?: string }).role === "voice");
      return { type: event.type, sessionId, turn: userTurn, ts, id, source: { kind: voice ? "pa-voice" : kind }, content: logBlocks(content) };
    }
    case "assistant/message": {
      const { turn, message } = event.data;
      return { type: event.type, sessionId, turn, ts, id: message.id, content: logBlocks(message.content) };
    }
    case "tool/call": {
      const { turn, step, callId, name, arguments: args } = event.data;
      // Journal text must not re-enter Dreaming as independent evidence via daylog_result.
      if (journalTools.has(name)) {
        journalCalls.add(callId);
        return { type: event.type, sessionId, turn, ts, step, callId, name, arguments: "{}" };
      }
      return { type: event.type, sessionId, turn, ts, step, callId, name, arguments: args };
    }
    case "tool/result": {
      const { turn, step, message } = event.data;
      return { type: event.type, sessionId, turn, ts, step, id: message.id,
        callId: message.toolCallId, isError: !!message.isError,
        content: journalCalls.delete(message.toolCallId) ? [] : logBlocks(message.content) };
    }
    case "turn/end":
      return { type: event.type, sessionId, turn: event.data.turn, ts };
  }
}

export function apply(ctx: Context, config: Config): void {
  const { embedder, reranker } = retrievalStack({
    bailianApiKey: process.env.BAILIAN_API_KEY,
    bailianBaseUrl: config.bailianBaseUrl || undefined,
    embedUrl: config.embedUrl || undefined,
    embedModel: config.embedModel || undefined,
    embedInstruct: config.embedInstruct || undefined,
    rerankUrl: config.rerankUrl || undefined,
    rerankModel: config.rerankModel || undefined,
  });
  const mem = new PaMemory({ dbPath: config.dbPath, embedder, reranker, limits: { user: config.userTokens, self: config.selfTokens }, maxStaticEntities: config.maxStaticEntities });
  ctx.provide("paExperience", (input: Parameters<typeof mem.layers.observe>[0]) => mem.layers.observe(input));
  ctx.provide("paMobileMemory", (input: Parameters<PaMemory["mobileMemory"]>[0]) => mem.mobileMemory(input,process.env.TZ || DEFAULT_TIME_ZONE));
  const timeZone = process.env.TZ || DEFAULT_TIME_ZONE;
  const night = config.dayLogDir ? createNightlyDream({
    memory: mem, dayLogDir: config.dayLogDir, retention: config.dayLog ?? DEFAULT_DAY_LOG,
    timeZone, timeoutMs: config.dreamTimeoutMs ?? 1_800_000,
    replyTools: process.env.PA_DAYLOG_REPLY_TOOLS?.split(",").map(s => s.trim()).filter(Boolean) ?? DEFAULT_REPLY_TOOLS,
    logError: (stage, kind) => console.warn("[pa-memory] 整理助理未正常完成。", { stage, kind }),
  }) : undefined;
  ctx.effect(() => async () => { await night?.close(); mem.close(); });
  const forkInfo = (agent: Agent) => (ctx.get("paFork" as never) as {
    info(a: Agent): { rootId: string; role: string; runId?: string } | undefined;
  } | undefined)?.info(agent);
  const ownsSession = (agent?: AgentContext["agent"]) => !!agent && (
    agent.session.id === (config.mainSessionId || "pa-main") ||
    !!(ctx.get("paFork" as never) as { isInherited?(a:Agent): boolean } | undefined)?.isInherited?.(agent as Agent)
  );
  type Cycle = ReturnType<typeof mem.layers.cycle>;
  const branches = new WeakMap<Agent,Cycle>();
  const running = new WeakMap<object,Cycle>();
  type Sources = Map<string, string>;
  const consulted = new WeakMap<object, { reads: Sources; matches: Sources; sent: Map<string, Sources> }>();
  const heartbeats = new WeakSet<object>();
  ctx.on("agent/created", ({ agent }) => {
    const info = forkInfo(agent);
    if (info?.role === "heartbeat" && info.rootId === config.mainSessionId && ownsSession(agent))
      heartbeats.add(agent.session);
    return undefined;
  });
  ctx.on("session/event", (session: {id:string}, event:SessionEvent) => {
    if (session.id !== config.mainSessionId && !heartbeats.has(session)) return;
    if (event.type==="turn/start") {
      if (session.id === config.mainSessionId) running.set(session,mem.layers.cycle());
      consulted.set(session, { reads: new Map(), matches: new Map(), sent: new Map() });
    }
    if (event.type==="turn/end") {
      running.delete(session);
      consulted.delete(session);
    }
  });
  ctx.on("tools/execute", async (exec,next) => {
    const turn = exec.agent && consulted.get(exec.agent.session);
    if (!turn) return next();
    // The outer shell result can contain several sends interleaved with reads.
    if (exec.name === "im_send") {
      const refs = [...turn.matches, ...turn.reads].slice(-8);
      if (refs.length) turn.sent.set(exec.callId, new Map(refs));
      return next();
    }
    if (exec.name !== "source_read" && exec.name !== "source_search") return next();
    const read = exec.name === "source_read";
    const result = await next();
    if (!result.isError && typeof result.value === "string") {
      const items = senseItems(result.value);
      // An adjacent correction may carry a different ref from the requested
      // original. Retain it as a lead, behind explicit reads. No body is stored.
      if (!read && items.length > 5) return result;
      for (const [i,item] of items.entries()) {
        const focus = read && i === 0;
        if (!focus && turn.reads.has(item.ref)) continue;
        const refs = focus ? turn.reads : turn.matches;
        turn.matches.delete(item.ref);
        turn.reads.delete(item.ref);
        refs.set(item.ref,item.at);
        const oldest = refs.keys().next().value;
        if (refs.size > 8 && oldest) refs.delete(oldest);
      }
    }
    return result;
  });
  function cycleFor(agent:Agent) {
    if (agent.session.id === config.mainSessionId) return running.get(agent.session) ?? mem.layers.cycle();
    return branches.get(agent);
  }
  const committedCycle = (): string => mem.layers.cycle().batch;
  ctx.provide("paCognition", {
    committedCycle,
    note: (date: string) => mem.getDreamNote(date),
    async idleJournal() {
      const journal = await mem.journalRead(timeZone, undefined, true);
      return (journal.entries ?? []).slice(-2).map(e => e.content.slice(0, 700));
    },
    mayRemember: (texts: string[]) => mem.mayRemember(texts),
    mayRecallOwner: (channel: string, id: string) => mem.layers.hasOwnerMessage(channel,id),
    consultedRefs(agent: Agent) {
      const turn = consulted.get(agent.session);
      // A search excerpt or an adjacent item is not a direct read of this ref.
      return turn && new Set(turn.reads.keys());
    },
    mayRecallObservation(refs: string[], observedAt: number) {
      const at = new Date(observedAt).toISOString();
      return !refs.some(ref => mem.layers.excluded(ref,at));
    },
    async recordIdle(runId: string, text: string, signal: AbortSignal, beforeWrite: () => void) {
      return (await mem.journalWrite(text, ["heartbeat:" + runId], timeZone, signal, beforeWrite)).ok;
    },
    inherit(parent:Agent) {
      const cycle = cycleFor(parent);
      return (agent:Agent) => {
        if (cycle && forkInfo(agent)?.rootId === config.mainSessionId) branches.set(agent,cycle);
      };
    },
    prepare(agent:Agent) {
      const cycle = cycleFor(agent);
      if (!cycle) return;
      const main = agent.session.id === config.mainSessionId;
      const boundary = main && cycle.boundary && agent.session.snapshotEvents()[cycle.boundary-1]?.time === cycle.endTime ? cycle.boundary : 0;
      return {batch:cycle.batch,text:cycle.text,boundary};
    },
  });
  const recallReads = new WeakMap<Agent, Set<string>>();
  async function queryReadOnly(argv: string[], signal: AbortSignal, agent: Agent) {
    const session = night?.session(agent.session.id);
    const reading = recallReads.has(agent) && forkInfo(agent)?.role === "recall";
    if (!ownsSession(agent) && !session && !reading) throw new Error("未授权的记忆查询");
    if (!ctx.tools.get?.("memory_deep_search", agent)) throw new Error("当前会话无记忆查询权限");
    const result = await mem.query(argv,signal,true);
    const gateway = ctx.get("paSense" as never) as {list(): Promise<{id:string;status:string}[]>} | undefined;
    const dataRows = result.data as {items?: unknown[]; item?: unknown};
    const external = (dataRows.items ?? [dataRows.item]).filter(Boolean) as {source?:string;availability?:string;ref?:string}[];
    if (external.some(r=>/^(pa-)?sense:/.test(r.source ?? ""))) {
      const live = await gateway?.list();
      for (const r of external) if (/^(pa-)?sense:/.test(r.source ?? "")) {
        const match = live?.find(item=>item.id === r.source?.split(":")[1]);
        r.availability = match?.status ?? "unavailable";
      }
    }
    signal.throwIfAborted();
    if (external.some(r=> "ref" in r && typeof r.ref==="string" && mem.layers.hidden(r.ref))) throw new Error("查询来源不可用");
    if (session) {
      const data = result.data as {items?: unknown[]; item?: unknown};
      const sources = (data.items ?? [data.item]).filter(Boolean) as {ref:string;at:string;excerpt:string;trust:"user"|"external"|"system";source:string;consulted?:string[]}[];
      if (ctx.tools.get?.("source_read",agent)) for (const row of sources) {
        if (row.source !== "delivered" || !row.ref?.startsWith("L0/")) continue;
        const links = mem.layers.consulted(row.ref);
        if (links.length) row.consulted = links;
      }
      session.recordToolResult({tool:"mem",text:"",sources:sources.filter(r=>r.ref?.startsWith("L0/") && r.excerpt)
        .map(r=>({ref:r.ref,at:r.at,text:r.excerpt,trust:r.trust}))});
    }
    for (const item of external) if (item.ref) recallReads.get(agent)?.add(item.ref);
    return result;
  }

  ctx.provide("paMemoryCommands" as never, {
    routes: { memory_deep_search:"mem deep",journal_read:"journal read",journal_write:"journal write", memory_save_result:"mem save-result" },
    dreamRoutes: {daylog_overview:"daylog overview",daylog_turn:"daylog turn",daylog_result:"daylog result",history_search:"daylog search",
      journal_read:"journal read",journal_write:"journal write",dream_preview:"dream preview",dream_exclude:"dream exclude",
      memory_propose:"dream propose",dream_note:"dream note",dream_finish:"dream finish"},
    nativeChanges: { memory_feedback:"原 memory_feedback 已移除。用 journal_write 记录更正和遗忘意图，夜间生效。详见当前工具定义。" },
    changes: { memory_feedback:"删除即时修改入口。用 pa journal write 记录自然语言意图与 refs，待夜间整理。详见 pa journal write --help。",
      "memory_save_result":"pa mem save-result 仅保存本会话中经批准的结果片段，详见 pa mem save-result --help。",
      "mem/smartgrep":"pa mem smartgrep 查询词作为首个参数，--instruct 指定检索意图，--rerank 设置重排条数，默认 8，0 关闭。详见 pa mem smartgrep --help。",
      "mem/refs":"facts 和 episodes 改用 L1 和 L0，用 pa mem refs 逐层追溯。详见 pa mem refs --help。" },
    help: memoryHelp,
    guide: config.guide ? "按需用 memory_deep_search 核对经历，区分原话、观测和推断。" : "",
    finished: (agent: { session: { id: string } }) => night?.session(agent.session.id)?.finished ?? false,
    observe: (agent: { session: { id: string } }, tool: string, text: string) => night?.session(agent.session.id)?.record(tool, text),
  } as never);
  const dreamChild = (agent: AgentContext["agent"]) =>
    agent?.ctx && forkInfo(agent as Agent)?.role === "dream" ? night?.session(agent.session.id) : undefined;
  if (night) {
    ctx.provide("paMemoryDream", { pending: night.pending, published: night.published, async run(...args: Parameters<typeof night.run>) {
      const result = await night.run(...args);
      if (result.status === "done" && embedder) {
        await mem.syncEmbeddings().catch(() => console.warn("[pa-memory] 索引更新失败，保留词法查询"));
      }
      return result;
    } });
    for (const descriptor of night.tools) {
      ctx.tools.register(defineTool({
        name: descriptor.name,
        description: descriptor.description,
        parameters: descriptor.parameters as ParameterSchemaSpec,
        output: { schema: { type: "string" }, render: (_: unknown, text: string) => [{ type: "text", text }] },
        async execute(args: Record<string, unknown>, exec: { agent?: Parameters<typeof dreamChild>[0]; signal: AbortSignal }) {
          exec.signal.throwIfAborted();
          const tool = dreamChild(exec.agent)?.tools.find(t => t.name === descriptor.name);
          return tool ? tool.execute(args) : "这个会话没有夜间整理权限。";
        },
      }), { when: ({ agent }) => !!dreamChild(agent) });
    }
    ctx.on("session/event", (session: { id: string }, event: SessionEvent) => night.session(session.id)?.observe(event));
  }
  if (mem.rerankCalibration?.status === "uncalibrated") {
    console.error(`[pa-memory] reranker ${mem.rerankCalibration.model} has no calibration profile; recall thresholds may be off`);
  }

  const systemPrompt = (ctx as unknown as { systemPrompt: { section(o: object): () => void } }).systemPrompt;
  if (config.persona) systemPrompt.section({ name: "pa-persona", order: 10, text: PA_PERSONA_SECTION, interpolate: false });
  if (config.guide) {
    systemPrompt.section({ name: "pa-memory-guide", order: 20, text: () => ctx.get?.("paCli" as never) ? "" : config.autoRecall ? PA_MEMORY_GUIDE : PA_MEMORY_GUIDE_TOOL_ONLY, interpolate: false });
  }

  const canWrite = (sessionId?: string) => config.mainSessionId === "" || sessionId === config.mainSessionId;
  const canJournal = ({ agent }: AgentContext) =>
    ownsSession(agent) || !!dreamChild(agent);
  const journalOutput = { schema: { type: "string" }, render: (_: unknown, text: string) => [{ type: "text" as const, text }] } as const;
  const denied = JSON.stringify({ ok: false, error: "此会话不能访问日记。" });
  ctx.tools.register(defineTool({
    name: "journal_read",
    description: "cycle=true 按本次整理周期读取日记。page 显示当前页/总页数，传 page 指定页码，默认第 1 页。也可按日期读取。主观想法和推测不能作为用户事实的证据。",
    parameters: {cycle:{type:"boolean"},page:{type:"integer"}, date: { type: "string", description: "YYYY-MM-DD，默认今天，按宿主日志时区。" } },
    output: journalOutput,
    async execute({ date,cycle,page }: { date?: string;cycle?:boolean;page?:number }, exec: AgentContext) {
      if (cycle) {
        const session = dreamChild(exec.agent);
        return session ? JSON.stringify(session.readJournal(page)) : denied;
      }
      return canJournal(exec) ? JSON.stringify(await mem.journalRead(timeZone, date)) : denied;
    },
  }), { when: canJournal });
  ctx.tools.register(defineTool({
    name: "journal_write",
    description: "给今天的日记追加一条自己的经历或思考。区分原话、观察和猜测，遵守别记要求。可以追加更正。",
    parameters: {
      content: { type: "string", required: true },
      refs: { type: "array", items: { type: "string" }, description: "可选的原始记录引用。" },
    },
    output: journalOutput,
    async execute({ content, refs = [] }: { content: string; refs?: string[] }, exec: AgentContext & { signal: AbortSignal }) {
      if (!canJournal(exec)) return denied;
      const info = exec.agent && heartbeats.has(exec.agent.session) ? forkInfo(exec.agent as Agent) : undefined;
      if (info?.runId) refs = [...new Set([...refs, "heartbeat:" + info.runId])];
      return JSON.stringify(await mem.journalWrite(content, refs, timeZone, exec.signal));
    },
  }), { when: canJournal });

  ctx.on("tools/pre-execute",async (exec,next)=>{
    const decision=await next();
    if (exec.name !== "memory_save_result" || decision.kind !== "allow") return decision;
    if (!ownsSession(exec.agent)) return {kind:"deny",reason:"只能保存本会话的行动结果"};
    return {kind:"ask",reason:"将选中的原始结果片段保存为 L0 证据？请确认未包含凭据或私人数据。"};
  });
  ctx.tools.register(defineTool({
    name:"memory_save_result",
    description:"从本会话的已执行行动中选取必要的原始结果片段，批准后可供夜间查证。禁止保存凭据、环境变量、完整私人资料。",
    parameters:{ref:{type:"string",required:true},resultRef:{type:"string",required:true},quote:{type:"string",required:true}},
    output:journalOutput,
    async execute({ref,resultRef,quote}:{ref:string;resultRef:string;quote:string},exec:{agent?:Agent}) {
      const agent=exec.agent;
      if (!agent || !ownsSession(agent)) throw new Error("无权保存结果");
      const result=agent.session.snapshotEvents().findLast(e=>e.type==="tool/result" && e.data.message.id===resultRef);
      if (result?.type!=="tool/result" || !result.data.message.content.some((b:Block)=>b.type==="text" && b.text?.includes(quote))) throw new Error("原始结果不可用或引文不匹配");
      return JSON.stringify(mem.layers.saveResult(ref,resultRef,quote));
    },
  }),{when:({agent}:AgentContext)=>ownsSession(agent)});
  ctx.tools.register(defineTool({
    name: "memory_deep_search", description: "用 query 查证 L1 和 L0。或在 argv 中传入只读 pa mem 的参数，如 [\"ls\",\"L0\",\"--dialogue\"]、[\"read\",\"L2/self\"]。",
    parameters: {
      argv:{type:"array",items:{type:"string"}},query:{type:"string"},subQueries:{type:"array",items:{type:"string"}},
      includeHistory:{type:"boolean"},includeRaw:{type:"boolean"},limit:{type:"number"},
    },
    output: journalOutput,
    async execute({argv,query,subQueries=[],includeHistory,includeRaw=true,limit=12}: {
      argv?:string[];query?:string;subQueries?:string[];includeHistory?:boolean;includeRaw?:boolean;limit?:number;
    },exec: AgentContext & {signal?:AbortSignal}) {
      const signal=exec.signal ?? new AbortController().signal;
      if (argv) {
        if (!exec.agent || !Object.hasOwn(memoryHelp, argv[0])) throw Error("仅可查询授权记忆");
        return JSON.stringify(await queryReadOnly(argv, signal, exec.agent as Agent));
      }
      if (!query?.trim()) throw Error("请提供 query 或 argv");
      const found=new Map<string,unknown>();
      for (const q of [query,...subQueries.slice(0,5)]) {
        for (const range of includeRaw ? ["L1","L0"] : ["L1"]) {
          const result=await mem.query(["smartgrep",q,"--in",range,"--limit",String(limit),...includeHistory?["--all"]:[]],signal,false);
          for (const item of (result.data as {items:{ref:string}[]}).items) found.set(item.ref,item);
        }
      }
      if (exec.agent) for (const ref of [...found.keys()].slice(0,limit)) recallReads.get(exec.agent as Agent)?.add(ref);
      return JSON.stringify([...found.values()].slice(0,limit));
    },
  }));
  const recall = createRecall(ctx, mem, config.limit, recallReads);
  const fast = config.parallelRecall ? parallelRecall(ctx, mem, recall, reranker, config.limit) : undefined;
  // Run after pa-agentmsg adds its inbox batch, in either plugin load order.
  ctx.on("agent/pre-step", async (payload: AgentContext & { turn?: number; step?: number; signal?: AbortSignal }, next: () => Promise<PreStepDecision>) => {
    const decision = await next();
    if (!config.autoRecall || night?.session(payload.agent?.session.id) || decision.kind !== "enter" || payload.signal?.aborted) return decision;
    const parent = payload.agent as Agent | undefined;
    const fork = ctx.get?.("paFork" as never) as { info(agent: Agent): { role: string } | undefined } | undefined;
    const role = parent && fork?.info(parent)?.role;
    if (role === "recall" || role==="watch" || role === "dream") return decision;
    if (!parent || (parent.session.id !== config.mainSessionId && role !== "voice")) return decision;
    const ids: string[] = [];
    const users: string[] = [];
    const other: string[] = [];
    let hasInbox = false, hasOwner = false;
    for (const message of decision.messages) {
      const source = message.source as Msg["source"];
      const kind = source?.kind;
      if (kind === "user") hasOwner = true;
      if (!kind || kind === "pa-fork-result" || kind === recallSource || kind === MEMORY_RECALL_SOURCE || !config.recallKinds.includes(kind)) continue;
      if (kind === "pa-agentmsg" && source?.token) continue;
      if (kind === "pa-agentmsg") {
        const inbox = source as { heartbeat?: boolean; messageIds?: string[] };
        if (inbox.heartbeat || !inbox.messageIds?.length) continue;
        ids.push(...inbox.messageIds);
      } else ids.push(message.id);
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
    if (!query && !fast) return decision;
    const t0 = Date.now();
    let facts: MemoryFact[];
    try {
      const key = JSON.stringify([payload.turn, ...ids]);
      const signal = payload.signal ?? new AbortController().signal;
      facts = fast
        ? await fast(parent,payload.turn ?? 0,payload.step ?? 1,key,(userText || query).slice(0,maxQueryChars),hasOwner,signal)
        : newRecallFacts(ctx, parent, await recall(parent,key,query.slice(0,maxQueryChars),signal));
    } catch {
      console.warn("[pa-memory] recall failed ms=" + (Date.now() - t0));
      return decision;
    }
    if (!fast) console.info("[pa-memory] recall ms=%s hits=%s", Date.now() - t0, facts.length);
    if (!facts.length || payload.signal?.aborted) return decision;
    const injection = createUserMessage({
      content: [{ type: "text", text: formatRecallBlock(facts) }],
      source: { kind: recallSource, form: "recall" },
    } as never);
    return { ...decision, messages: [...decision.messages, injection as UserMessage] };
  }, { prepend: true });

  {
    type PendingCall = { name: string; args?: string; daylog?: string };
    const actions = new Map<string, Map<string, PendingCall>>();
    const writeLog = config.dayLogDir && createDayLogWriter(config.dayLogDir, timeZone, config.dayLog ?? DEFAULT_DAY_LOG, committedCycle);
    const turns = new Map<string, { number: number; journalCalls: Set<string> }>();
    ctx.on("agent/disposed", ({ agent }) => { actions.delete(agent.session.id); });
    ctx.on("session/event", (session: { id: string; inheritedEventCount?: number }, event: SessionEvent) => {
      const sid = session.id;
      const heartbeat = heartbeats.has(session);
      if (heartbeat) {
        // Keep only newly confirmed owner deliveries. Branch inputs, drafts
        // and intermediate tool output stay out of Main's log and L0.
        if (event.seq < (session.inheritedEventCount ?? 0) ||
          !(event.type === "tool/result" || event.type === "turn/end" ||
            (event.type === "tool/call" && event.data.name === "im_send"))) return;
      } else if (!canWrite(sid) || /^pa-(?:voice|recall|dream|heartbeat|watch)-/.test(sid)) return;
      const ts = new Date(event.time).toISOString();
      const linked = event.type === "tool/result" ? (event.data.meta as { paActions?: Action[] } | undefined)?.paActions : undefined;
      const sentLogs = new Map<string, string>();
      let daylog: string | undefined;
      if (writeLog && !heartbeat) {
        if (event.type === "turn/start") turns.set(sid, { number: event.data.turn, journalCalls: new Set() });
        try {
          const turn = turns.get(sid);
          const record = logRecord(sid, event, turn?.number ?? 0, turn?.journalCalls ?? new Set());
          if (record) daylog = writeLog(record);
          if (event.type === "tool/result" && linked) {
            for (const action of linked) {
              const base = { sessionId: sid, ts, turn: event.data.turn,
                step: event.data.step, callId: action.resultRef };
              const ref = writeLog({ ...base, type: "tool/call", name: action.name, arguments: JSON.stringify({ text: confirmedText(action) }) });
              if (ref && action.name === "im_send") sentLogs.set(action.resultRef,ref);
              writeLog({ ...base, type: "tool/result", id: action.resultRef, isError: !action.success, content: [] });
            }
          }
        } catch (error) {
          console.error(`[pa-memory] day log append failed: ${String(error)}`);
        }
        if (event.type === "turn/end") turns.delete(sid);
      }
      if (event.type === "tool/call") {
        const { name, callId, arguments: args } = event.data;
        const calls = actions.get(sid) ?? new Map<string, PendingCall>();
        calls.set(callId, { name, args: name === "im_send" ? args : undefined, daylog });
        actions.set(sid, calls);
      }
      if (event.type === "turn/end") actions.delete(sid);
      if (event.type === "user/message" && event.data.source.kind === "user" && !voiceDelegation(event.data)) {
        const source = event.data.source as { paMessage?: { id: string; channel: string } };
        mem.layers.observe({ source: source.paMessage?.channel ?? sid, event: source.paMessage?.id ?? event.data.id, at: ts,
          text: logText(event.data.content), author: "user", trust: "user", daylog });
      }
      if (event.type === "tool/result") {
        const { message } = event.data;
        const calls = actions.get(sid);
        const tool = calls?.get(message.toolCallId);
        calls?.delete(message.toolCallId);
        const records: Action[] = linked?.length ? linked : tool ? [{ name: tool.name, resultRef: message.id, success: !message.isError, receipt: logText(message.content) }] : [];
        if (!linked?.length && tool?.args && !message.isError && /^已送达|^已显示在网页/.test(records[0].receipt ?? "")) {
          const { text, to } = JSON.parse(tool.args);
          records[0].text = text;
          records[0].to = to;
          if (tool.daylog) sentLogs.set(message.id,tool.daylog);
        }
        for (const action of records) {
          if (["journal_read","journal_write","memory_deep_search","memory_save_result"].includes(action.name)) continue;
          const receipt = action.receipt ?? "";
          const exit = /\[exit code: (\d+)\]/.exec(receipt)?.[1];
          const outcome = action.outcome ?? (!action.success || (exit && exit !== "0") ? "failed" : /排队中|pending/.test(receipt) ? "queued"
            : /结果不明|uncertain/.test(receipt) ? "unknown" : exit === "0" || /^已送达|^已显示在网页/.test(receipt) ? "confirmed" : "unknown");
          if (!heartbeat) mem.layers.observe({source:"action",event:action.resultRef,at:ts,author:"PA",trust:"system",
            text: action.name+" "+outcome, outcome, daylog, resultRef:String(message.id)});
          const text = confirmedText(action);
          if (text && !mem.matchesNegative(text)) {
            // Link the words to the original call, independently of the shell receipt.
            mem.layers.observe({source:"delivered",event:action.resultRef,at:ts,author:"PA",trust:"system",
              text, outcome:"confirmed", daylog:sentLogs.get(action.resultRef), resultRef:String(message.id),
              consulted:consulted.get(session)?.sent.get(linked?.length ? action.resultRef : message.toolCallId)});
          }
        }
      }
    });
  }
}
