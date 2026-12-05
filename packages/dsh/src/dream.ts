import { createDreamTools, type DreamNote, type DreamSource, type LlmPort, type MorningMemoryDigest, type PaMemory } from "@pa-mem/core";
import type { SessionEvent } from "@deepseek-ai/dsh-session";
import { logText } from "./daylog-entries.ts";
import { createDreamDayLog, pruneDayLog, restoreDreamProgress, runDayLogDreaming, type DayLogRetention } from "./daylog.ts";

type NightResult = { status: "done"; note: DreamNote; digest?: MorningMemoryDigest | null } | { status: "failed" };
interface Options {
  memory: PaMemory;
  dayLogDir: string;
  timeZone: string;
  retention: DayLogRetention;
  replyTools: string[];
  llm: LlmPort;
  timeoutMs: number;
  logError(): void;
}

export interface DreamAgentRun {
  date: string;
  signal: AbortSignal;
  bind(sessionId: string): void;
  readonly finished: boolean;
  readonly usedTokens: number;
  readonly remainingMs: number;
}

const dayLogTools = new Set(["daylog_overview", "daylog_turn", "daylog_result", "history_search"]);
const trustOf = (speaker: string): DreamSource["trust"] => speaker === "用户" ? "user" : speaker.startsWith("PA") ? "system" : "external";

type Row = { ref: string; at: string; speaker?: string; text: string; snippets?: string[]; result?: { ref: string; preview: string } };
/** Every quotable line a day-log tool returned, with the ref the model sees next to it. */
function dayLogSources(tool: string, parsed: unknown): DreamSource[] {
  const value = parsed as { turns?: { user?: Row[] }[]; records?: Row[] } & Partial<Row>;
  if (tool === "daylog_overview") {
    return (value.turns ?? []).flatMap(turn => (turn.user ?? []).map(row => ({ ref: row.ref, at: row.at, text: row.text, trust: "user" as const })));
  }
  if (tool === "daylog_result") {
    const { ref, at } = value;
    if (!ref || !at) return [];
    const texts = typeof value.text === "string" ? [value.text] : value.snippets ?? [];
    return texts.map(text => ({ ref, at, text, trust: trustOf(value.speaker ?? "") }));
  }
  return (value.records ?? []).flatMap(row => [
    { ref: row.ref, at: row.at, text: row.text, trust: trustOf(row.speaker ?? "") },
    ...(row.result ? [{ ref: row.result.ref, at: row.at, text: row.result.preview, trust: "external" as const }] : []),
  ]);
}

const writes = new Set(["memory_propose", "dream_note", "dream_finish", "surfacing_mark", "card_close", "card_retitle"]);
const internalReads = new Set(["memory_search", "memory_history", "negatives", "surfacing_yesterday", "cards_review"]);

function dreamSession(memory: PaMemory, log: ReturnType<typeof createDreamDayLog>, date: string, now: Date, timeZone: string) {
  const dream = createDreamTools(memory, log, { date, now, timeZone });
  const calls = new Map<string, string>();
  let usedTokens = 0;
  let reason: string | undefined;
  let finishResult = false;

  return {
    ...dream,
    get finished() { return dream.finished && finishResult; },
    get usedTokens() { return usedTokens; },
    get reason() { return reason; },
    observe(event: SessionEvent) {
      switch (event.type) {
        case "assistant/message": {
          const u = event.data.usage;
          if (u) usedTokens += u.totalTokens ?? (u.inputTokens + u.outputTokens + (u.cacheReadTokens ?? 0) + (u.cacheWriteTokens ?? 0));
          break;
        }
        case "turn/end":
          reason = event.data.reason.kind;
          break;
        case "tool/call":
          calls.set(String(event.data.callId), event.data.name);
          break;
        case "tool/result": {
          const { message } = event.data;
          const id = String(message.toolCallId);
          const tool = calls.get(id);
          calls.delete(id);
          if (!tool || message.isError) return;
          const text = logText(message.content);
          if (writes.has(tool) || internalReads.has(tool)) {
            if (tool === "dream_finish" && text === "整理结束。") finishResult = true;
            return;
          }
          if (dayLogTools.has(tool)) {
            if (!text.startsWith("{")) return;
            let parsed: unknown;
            try { parsed = JSON.parse(text); } catch { return; } // The result may have been truncated by DSH.
            if (tool === "daylog_overview") log.acknowledge(text);
            dream.recordToolResult({ tool, text, sources: dayLogSources(tool, parsed) });
          } else if (tool === "source_read" || tool === "source_search") {
            // Bind a quote to its own item so adjacent records cannot vouch for it.
            const payload = /^<external-content source="pa-sense" trust="untrusted">\n(.*)\n<\/external-content>$/s.exec(text);
            if (!payload) return;
            let result: { items: Omit<DreamSource, "trust">[] };
            try { result = JSON.parse(payload[1]); } catch { return; } // DSH may truncate the result.
            dream.recordToolResult({ tool, text, sources: result.items.map(item => ({
              ...item, text: [item.title, item.text].filter(Boolean).join("\n"), trust: "external",
            })) });
          } else {
            dream.recordToolResult({ tool, text, observedAt: new Date(event.time).toISOString() });
          }
          break;
        }
      }
    },
  };
}

export function createNightlyDream(options: Options) {
  const { memory, dayLogDir, timeZone, retention } = options;
  const sessions = new Map<string, ReturnType<typeof dreamSession>>();
  const stopping = new AbortController();
  let active: Promise<NightResult> | undefined;
  let last: { date: string; result: NightResult } | undefined;

  async function run(date: string, drive: (run: DreamAgentRun) => Promise<void>): Promise<NightResult> {
    const now = new Date();
    let bound: string | undefined;
    try {
      stopping.signal.throwIfAborted();
      const checkpoint = memory.getDreamCheckpoint();
      if (checkpoint) restoreDreamProgress(dayLogDir, checkpoint);
      const saved = memory.getDreamNote(date);
      if (saved) return { status: "done", note: saved };
      const signal = AbortSignal.any([stopping.signal, AbortSignal.timeout(options.timeoutMs)]);
      const deadline = performance.now() + options.timeoutMs;
      const log = createDreamDayLog(dayLogDir, date, { timeZone, replyTools: options.replyTools });
      const session = dreamSession(memory, log, date, now, timeZone);
      await drive({
        date, signal,
        bind(sessionId) { bound = sessionId; sessions.set(sessionId, session); },
        get finished() { return session.finished; },
        get usedTokens() { return session.usedTokens; },
        get remainingMs() { return Math.max(0, deadline - performance.now()); },
      });
      signal.throwIfAborted();
      const result = session.complete();
      if (!session.finished || (session.reason !== "completed" && session.reason !== "blocked") || !result) {
        throw new Error("整理助理没有正常调用 dream_finish。");
      }
      // Both the accepted operations and the checkpoint survive together, before mirroring to the daylog.
      const next = log.checkpoint();
      const cutoff = result.note.unfinished?.[0]?.date ?? date;
      memory.commitToolDream(result.note, result.proposals, now, cutoff, next, timeZone);
      restoreDreamProgress(dayLogDir, next);
      pruneDayLog(dayLogDir, date, retention);
      return { status: "done", note: result.note };
    } catch {
      options.logError();
      if (stopping.signal.aborted || memory.getDreamNote(date)) return { status: "failed" };
    } finally {
      if (bound) sessions.delete(bound);
    }

    try {
      // The legacy pipeline keeps its old behaviour: no spend cap, only the night's time limit.
      const signal = AbortSignal.any([stopping.signal, AbortSignal.timeout(options.timeoutMs)]);
      const llm: LlmPort = { async complete(req) {
        signal.throwIfAborted();
        return options.llm.complete({ ...req, signal });
      } };
      const { result } = await runDayLogDreaming(dayLogDir, now, timeZone, retention, options.replyTools,
        (entries, earlierContext) => memory.runDreaming(entries, llm, now, { timeZone, earlierContext, signal }), date);
      if (result?.status === "failed") return { status: "failed" };
      const invalidated = (result?.invalidatedFactIds ?? []).flatMap(id => {
        const fact = memory.getFact(id);
        return fact ? [{ factId: id, text: fact.text, why: "旧流程更新" }] : [];
      });
      const note: DreamNote = { date, added: (result?.newFacts ?? []).map(f => ({ factId: f.id, text: f.text })),
        changed: [], invalidated, questions: [] };
      memory.saveDreamNote(note);
      memory.clearDreamStaging(date, timeZone);
      return { status: "done", note, digest: result?.digest };
    } catch {
      return { status: "failed" };
    }
  }

  return {
    tools: createDreamTools(memory, { overview: () => "", turn: () => "", result: () => "", search: () => "", unfinished: () => [] },
      { date: "", now: new Date() }).tools,
    session: (id?: string) => id === undefined ? undefined : sessions.get(id),
    run(date: string, drive: (run: DreamAgentRun) => Promise<void>) {
      if (last?.date === date) return Promise.resolve(last.result);
      if (active) return Promise.resolve({ status: "failed" } as const);
      active = run(date, drive).catch((): NightResult => ({ status: "failed" })).then(result => {
        if (!stopping.signal.aborted) last = { date, result };
        return result;
      }).finally(() => { active = undefined; });
      return active;
    },
    async close() { stopping.abort(); await active; },
  };
}

export type PaMemoryDream = Pick<ReturnType<typeof createNightlyDream>, "run">;
