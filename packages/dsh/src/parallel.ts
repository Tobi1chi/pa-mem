import { channel } from "node:diagnostics_channel";
import type { Context } from "@deepseek-ai/cordis";
import type { Agent } from "@deepseek-ai/dsh-agent";
import type { SessionEvent } from "@deepseek-ai/dsh-session";
import { isTrivialQuery, type MemoryFact, type PaMemory, type RerankerPort } from "@pa-mem/core";
import type { createRecall } from "./recall.ts";

const trace = channel("pa.trace");
type Turn = {
  number: number;
  abort: AbortController;
  sent: Set<string>;
  ready: string[];
  key?: string;
};

export function parallelRecall(ctx: Context, mem: PaMemory, deep: ReturnType<typeof createRecall>,
  reranker: RerankerPort | undefined, limit: number) {
  const turns = new Map<string, Turn>();
  const pending = new Set<Promise<void>>();
  function stop(id: string) {
    const turn = turns.get(id);
    turns.delete(id);
    turn?.abort.abort();
  }
  ctx.on("session/event", (session: { id: string }, e: SessionEvent) => {
    if (e.type === "turn/end" && turns.get(session.id)?.number === e.data.turn) stop(session.id);
  });
  ctx.on("agent/disposed", ({agent}) => stop(agent.session.id));
  ctx.effect(() => async () => {
    for (const id of turns.keys()) stop(id);
    await Promise.allSettled(pending);
  });

  // Resolve every reference again at delivery time, including late lookups.
  const resolve = (ids: string[]) => mem.recalledFacts(ids, ids.length).filter(f =>
    !f.invalidAt && !mem.layers.hidden(f.id) && !mem.matchesNegative(f.text));

  return async (parent: Agent, number: number, step: number, key: string, text: string,
    owner: boolean, signal: AbortSignal) => {
    const sessionId = parent.session.id;
    let turn = turns.get(sessionId);
    // Owners can steer an already running turn. Invalidate the previous
    // generation synchronously, even for a short "stop" with no lookup.
    if (turn?.number !== number || (owner && turn.key !== key)) {
      const sent = turn?.number === number ? turn.sent : new Set<string>();
      stop(sessionId);
      if (!text) return [];
      turn = {number,abort:new AbortController(),sent,ready:[]};
      turns.set(sessionId, turn);
    }
    if (!ctx.tools.get?.("memory_deep_search", parent) || signal.aborted) return [];
    const state = turn;
    const start = performance.now();
    const log = (action: string, status: string, count: number) => trace.publish({
      action, status, count, sessionId, turn: number, step, elapsedMs: performance.now()-start,
    });
    let immediate: string[] = [];
    if (text && !isTrivialQuery(text) && state.key !== key) {
      state.key = key;
      const deadline = AbortSignal.any([signal, state.abort.signal, AbortSignal.timeout(350)]);
      let seed: MemoryFact[] = [];
      const search = async () => {
        const hits = await mem.query(["smartgrep", "--in", "L1", "--limit", "5", "--rerank", "0", "--", text], deadline, false);
        deadline.throwIfAborted();
        seed = resolve((hits.data as {items:{ref:string}[]}).items.map(i=>i.ref));
        if (reranker && seed.length) {
          const ranks = await reranker.rerank(text, seed.map(f=>f.text.slice(0,420)), seed.length, deadline);
          deadline.throwIfAborted();
          return ranks.filter(r=>r.score >= 0.5 && seed[r.index]).map(r=>seed[r.index].id);
        }
        // No relevance judge: only an exact phrase is suitable for automatic injection.
        return seed.filter(f=>f.text.includes(text)).map(f=>f.id);
      };
      try {
        const timeout = new Promise<never>((_, reject) =>
          deadline.addEventListener("abort", () => reject(deadline.reason), {once:true}));
        immediate = await Promise.race([search(), timeout]);
        if (performance.now()-start > 350) immediate = [];
        log("recall.fast","done",immediate.length);
      } catch {
        log("recall.fast", deadline.aborted ? "deadline" : "unavailable",0);
      }
      if (signal.aborted || state.abort.signal.aborted || turns.get(sessionId) !== state) return [];
      if (owner && mem.hasExperience() && ctx.tools.get("memory_deep_search",parent)) {
        const work = deep(parent,key,text,AbortSignal.any([signal,state.abort.signal]),seed)
          .then(items => {
            if (state.abort.signal.aborted || signal.aborted || turns.get(sessionId) !== state) return;
            const extra = items.map(f=>f.id).filter(id=>!state.sent.has(id));
            state.ready.push(...extra);
            log("recall.ready","available",extra.length);
          }).catch(() => { /* createRecall already traced the failure or cancellation. */ })
          .finally(()=>pending.delete(work));
        pending.add(work);
      }
    }
    // An ordinary next step drains only completed work. Never steer the PA or
    // wait for a fork, and never import results into a different turn.
    const ids = [...new Set([...state.ready, ...immediate])].filter(id=>!state.sent.has(id));
    if (!ids.length || !ctx.tools.get("memory_deep_search",parent)) return [];
    const items = resolve(ids).slice(0,limit);
    state.ready = [];
    for (const f of items) state.sent.add(f.id);
    log("recall.inject","selected",items.length);
    return items;
  };
}
