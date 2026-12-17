import { createDreamTools, type DreamNote, type DreamSource, type LlmPort, type MorningMemoryDigest, type PaMemory } from "@pa-mem/core";
import type { SessionEvent } from "@deepseek-ai/dsh-session";
import { logText } from "./daylog-entries.ts";
import { createDreamDayLog, pruneDayLog, restoreDreamProgress, type DayLogRetention } from "./daylog.ts";

type NightResult = { status: "done"; note: DreamNote; digest?: MorningMemoryDigest | null } | { status: "failed" };
interface Options {
  memory: PaMemory;
  dayLogDir: string;
  timeZone: string;
  retention: DayLogRetention;
  replyTools: string[];
  llm?: LlmPort;
  timeoutMs: number;
  logError(stage: string, kind: string): void;
}

export interface DreamAgentRun {
  date: string;
  since?: string;
  previousReflection?: string;
  signal: AbortSignal;
  journal: { after:number; through:number; firstDay:string; lastDay:string };
  startFork?(boundary:number,endTime:number): void;
  bind(sessionId: string): void;
  readonly finished: boolean;
  readonly usedTokens: number;
  readonly remainingMs: number;
}

const dayLogTools = new Set(["daylog_overview", "daylog_turn", "daylog_result", "history_search"]);
export function senseItems(text: string): Omit<DreamSource,"trust">[] {
  const payload = /^<external-content source="pa-sense" trust="untrusted">\n(.*)\n<\/external-content>$/s.exec(text);
  if (!payload) return [];
  try { return JSON.parse(payload[1]).items ?? []; } catch { return []; } // DSH may truncate the result.
}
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

function dreamSession(memory: PaMemory, log: ReturnType<typeof createDreamDayLog>, date: string, now: Date, timeZone: string) {
  const journal = memory.layers.journalWindow();
  let journalEnd = journal.after;
  let nextPage = 1;
  const pageEnds = new Map<string, number>();
  function readJournal(page = 1) {
    const { end, ...result } = memory.journalRange(journal.after, journal.through, page);
    pageEnds.set(result.page, end);
    return result;
  }
  const dream = createDreamTools(memory, log, { date, now, timeZone });
  const calls = new Map<string, string>();
  let usedTokens = 0;
  let reason: string | undefined;
  let finishResult = false;

  function record(tool: string, text: string, time = Date.now()) {
    if (tool === "journal_read") {
      // A date lookup, skipped page or truncated result cannot advance the cycle cursor.
      let page: { page: string };
      try { page = JSON.parse(text); } catch { return; }
      const end = pageEnds.get(page?.page);
      if (end !== undefined && page.page.startsWith(nextPage + "/")) {
        journalEnd = end;
        nextPage++;
      }
      return;
    }
    if (tool === "dream_finish") {
      if (text === "整理结束。") finishResult = true;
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
      dream.recordToolResult({ tool, text, sources: senseItems(text).map(item => ({
        ...item, text: [item.title, item.text].filter(Boolean).join("\n"), trust: "external",
      })) });
    } else if (tool === "calendar" || tool === "todo") {
      dream.recordToolResult({ tool, text, observedAt: new Date(time).toISOString() });
    }
    // Previews, summaries and other internal tools cannot witness their own claims.
  }
  return {
    ...dream, record, journal, readJournal,
    get journalEnd() { return journalEnd; },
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
          if (tool !== "shell") record(tool, text, event.time);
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


  async function run(date: string, drive: (run: DreamAgentRun) => Promise<void>): Promise<NightResult> {
    const now = new Date();
    let forked = false;
    let bound: string | undefined;
    let stage = "prepare";
    try {
      stopping.signal.throwIfAborted();
      const checkpoint = memory.getDreamCheckpoint();
      if (checkpoint) restoreDreamProgress(dayLogDir, checkpoint);
      const saved = memory.getDreamNote(date);
      if (saved) return { status: "done", note: await memory.visibleDreamNote(saved) };
      const signal = AbortSignal.any([stopping.signal, AbortSignal.timeout(options.timeoutMs)]);
      const deadline = performance.now() + options.timeoutMs;
      const log = createDreamDayLog(dayLogDir, date, { timeZone, replyTools: options.replyTools,
        visible: (ref,record) => !memory.layers.hidden(ref) &&
          (record.type !== "tool/call" || record.name !== "im_send" || !!memory.layers.dialogueAt(ref,"","system")),
      });
      const session = dreamSession(memory, log, date, now, timeZone);
      const prior = memory.layers.cycle();
      const previous = memory.getDreamNote(prior.batch);
      const journal = session.journal;
      const cut = { boundary:0, endTime:0, journalEnd:journal.after };
      stage = "agent";
      await drive({
        date, signal, since: prior.endTime ? new Date(prior.endTime).toISOString() : undefined,
        previousReflection: previous && (await memory.visibleDreamNote(previous)).reflection,
        journal,
        startFork(boundary,endTime) { forked = true; Object.assign(cut,{boundary,endTime}); },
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
      const note = await memory.visibleDreamNote(result.note);
      signal.throwIfAborted();
      cut.journalEnd = session.journalEnd;
      stage = "commit";
      memory.commitToolDream(note, result.proposals, now, cutoff, next, timeZone, result.edits, result.base, cut, result.exclusions);
      stage = "checkpoint";
      restoreDreamProgress(dayLogDir, next);
      pruneDayLog(dayLogDir, date, retention);
      return { status: "done", note };
    } catch (error) {
      options.logError(stage, error instanceof Error ? error.name : "unknown");
      const committed = memory.getDreamNote(date);
      if (committed && forked) {
        const checkpoint = memory.getDreamCheckpoint();
        if (checkpoint) restoreDreamProgress(dayLogDir, checkpoint);
        return { status: "done", note: await memory.visibleDreamNote(committed) };
      }
      return { status: "failed" };
    } finally {
      if (bound) sessions.delete(bound);
    }

  }

  return {
    tools: createDreamTools(memory, { overview: () => "", turn: () => "", result: () => "", search: () => "", unfinished: () => [] },
      { date: "", now: new Date() }).tools,
    pending: () => memory.layers.pendingNights().flatMap(date => memory.getDreamNote(date) ?? []),
    published: (date: string) => memory.layers.published(date),
    session: (id?: string) => id === undefined ? undefined : sessions.get(id),
    run(date: string, drive: (run: DreamAgentRun) => Promise<void>) {
      if (active) return Promise.resolve({ status: "failed" } as const);
      active = run(date, drive).catch((): NightResult => ({ status: "failed" })).finally(() => { active = undefined; });
      return active;
    },
    async close() { stopping.abort(); await active; },
  };
}

export type PaMemoryDream = Pick<ReturnType<typeof createNightlyDream>, "run" | "pending" | "published">;
