import { channel } from "node:diagnostics_channel";
import type { Context } from "@deepseek-ai/cordis";
import type { Agent } from "@deepseek-ai/dsh-agent";
import { formatRecallBlock, formatRecallEntry, isTrivialQuery, MEMORY_RECALL_CLOSE, MEMORY_RECALL_OPEN,
  MEMORY_RECALL_SOURCE, type MemoryFact, type PaMemory, type RerankerPort } from "@pa-mem/core";
import { RecallUnavailable, type createRecall } from "./recall.ts";

const trace = channel("pa.trace");
type Bus = {
  appendContext(input: {
    role: "recall"; id: string; target: Agent; signal: AbortSignal; text: string; beforeCommit(): void;
  }): Promise<string>;
};

// Derive this from the surviving DSH surface, never a permanent "seen" list.
// Replacements, restarts and day cuts can each change what Main actually sees.
export function newRecallFacts(ctx: Context, agent: Agent, facts: MemoryFact[]): MemoryFact[] {
  const { session } = agent;
  const nodes = session.surface?.nodes;
  if (!facts.length || !nodes?.length) return facts;
  const cognition = ctx.get("paCognition" as never) as { prepare(agent: Agent): { boundary: number } | undefined } | undefined;
  const boundary = cognition?.prepare(agent)?.boundary ?? 0;
  const novel = new Map(facts.map(f => [f.id, f]));
  const remaining = new Set(novel.keys());
  for (let i = nodes.length - 1; i >= 0 && remaining.size; i--) {
    if (nodes[i] < boundary) continue;
    const event = session.eventAt(nodes[i]);
    if (event?.type !== "user/message") continue;
    const source = event.data.source as { kind: string; role?: string };
    if (source.kind !== "plugin:pa-memory" && source.kind !== MEMORY_RECALL_SOURCE &&
      !(source.kind === "pa-fork-result" && source.role === "recall")) continue;
    const message = session.deriveEventMessage(event);
    if (!message || message.role !== "user") continue;
    const text = message.content.flatMap((b: { type: string; text?: string }) => b.type === "text" ? [b.text] : []).join("\n");
    const start = text.indexOf(MEMORY_RECALL_OPEN + "\n");
    if (start < 0 || !text.endsWith("\n" + MEMORY_RECALL_CLOSE)) continue;
    const body = text.slice(start + MEMORY_RECALL_OPEN.length + 1, -MEMORY_RECALL_CLOSE.length - 1);
    for (const line of body.split(/\n(?=- \[L[01]\/)/)) {
      const ref = /^- \[(L[01]\/[^\]\n]+)\] /.exec(line)?.[1];
      if (!ref || !remaining.delete(ref)) continue;
      const fact = novel.get(ref);
      if (fact && line === formatRecallEntry(fact)) novel.delete(ref);
    }
  }
  return [...novel.values()];
}

export function parallelRecall(ctx: Context, mem: PaMemory, deep: ReturnType<typeof createRecall>,
  reranker: RerankerPort | undefined, limit: number) {
  // The listener's signal handles explicit cancellation. A normal turn end
  // does not invalidate a request that is still looking up its evidence.
  const pending = new Set<Promise<void>>();
  const lifetimes = new WeakMap<Agent, AbortController>();
  const shutdown = new AbortController();
  ctx.on("agent/disposed", ({agent}) => lifetimes.get(agent)?.abort());
  ctx.effect(() => async () => {
    shutdown.abort();
    await Promise.allSettled(pending);
  });

  const turns = new WeakMap<Agent, { number: number; cycle: string; generation: number; keys: Set<string>; sent: Set<string> }>();
  const outstanding = new WeakMap<Agent, Set<string>>();
  const resolve = (ids: string[]) => mem.recalledFacts(ids, ids.length).filter(f =>
    !f.invalidAt && !mem.layers.hidden(f.id) && !mem.matchesNegative(f.text));

  return async (parent: Agent, number: number, step: number, key: string, text: string,
    owner: boolean, signal: AbortSignal) => {
    if (signal.aborted || !text || isTrivialQuery(text) || !ctx.tools.get?.("memory_deep_search", parent)) return [];
    const cycle = mem.layers.cycle().batch;
    const generation = parent.session.surface?.contentGeneration ?? 0;
    let turn = turns.get(parent);
    if (turn?.number !== number || turn.cycle !== cycle || turn.generation !== generation) {
      turn = {number, cycle, generation, keys:new Set(), sent:new Set()};
      turns.set(parent, turn);
    }
    if (turn.keys.has(key)) return [];
    turn.keys.add(key);
    const { sent } = turn;
    const sessionId = parent.session.id;
    const start = performance.now();
    const log = (action: string, status: string, count: number) => trace.publish({
      action, status, count, sessionId, turn: number, step, elapsedMs: performance.now()-start,
    });
    const bus = ctx.get("paAgentmsg" as never) as Bus | undefined;
    const waiting = outstanding.get(parent) ?? new Set<string>();
    outstanding.set(parent, waiting);
    const keyOf = (fact: MemoryFact) => cycle + "\n" + formatRecallEntry(fact);
    function select(ids: string[]) {
      const eligible = resolve([...new Set(ids)]).filter(f => {
        const key = keyOf(f);
        return !sent.has(key) && !waiting.has(key);
      });
      return newRecallFacts(ctx, parent, eligible).slice(0, limit);
    }
    let lifetime = lifetimes.get(parent);
    if (!lifetime) {
      lifetime = new AbortController();
      lifetimes.set(parent, lifetime);
    }
    const active = AbortSignal.any([signal, lifetime.signal, shutdown.signal]);
    const current = () => !active.aborted && !!ctx.tools.get?.("memory_deep_search", parent) && mem.layers.cycle().batch === cycle;

    function track(work: Promise<void>) {
      const done = work.catch(error => {
        const cancelled = active.aborted || error?.name === "AbortError";
        log("recall.append",cancelled ? "cancelled" : "failed",0);
        if (!cancelled) console.warn("[pa-memory] recall append failed");
      }).finally(() => pending.delete(done));
      pending.add(done);
    }

    async function deliver(stage: "late" | "deep", ids: string[]) {
      if (!current() || !bus?.appendContext) return;
      const facts = select(ids);
      // Empty, duplicate and failed searches belong in diagnostics, not conversation history.
      if (!facts.length) return log("recall." + stage, "no-change", 0);
      const keys = facts.map(keyOf);
      for (const entry of keys) waiting.add(entry);
      const content = formatRecallBlock(facts);
      try {
        await bus.appendContext({
          role:"recall", id:sessionId+":"+number+":"+step+":"+stage, target:parent, signal:active,
          text:"【回查·第 "+number+" 轮第 "+step+" 步】\n"+content,
          beforeCommit() {
            // A result can wait across tools, permission changes or a day cut.
            if (!current() || formatRecallBlock(resolve(facts.map(f=>f.id))) !== content)
              throw new DOMException("Recall expired","AbortError");
          },
        });
      } finally {
        for (const entry of keys) waiting.delete(entry);
      }
      log("recall.append",stage,facts.length);
    }

    // The synchronous budget limits waiting, not the lifetime of the search.
    const budget = AbortSignal.timeout(350);
    const deadline = AbortSignal.any([active, AbortSignal.timeout(2000)]);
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
      return seed.filter(f=>f.text.includes(text)).map(f=>f.id);
    };
    const lookup = search().catch(() => null);
    const cutoff = AbortSignal.any([budget, deadline]);
    const timeout = new Promise<undefined>(resolve => {
      if (cutoff.aborted) resolve(undefined);
      else cutoff.addEventListener("abort", () => resolve(undefined), {once:true});
    });
    const result = await Promise.race([lookup, timeout]);
    if (!current()) return [];
    let immediate: string[] = [];
    if (deadline.aborted || result === null) {
      log("recall.fast", deadline.aborted ? "cancelled" : "unavailable", 0);
    } else if (!result || performance.now()-start > 350) {
      log("recall.fast", "deadline", 0);
      track(lookup.then(ids => {
        if (!current()) return;
        log("recall.late", ids ? "available" : "unavailable", ids?.length ?? 0);
        if (ids?.length) return deliver("late", ids);
      }));
    } else {
      immediate = result;
      log("recall.fast","done",immediate.length);
    }
    const items = select(immediate);
    for (const f of items) sent.add(keyOf(f));
    if (items.length) log("recall.inject","selected",items.length);
    if (owner && bus?.appendContext) {
      if (!mem.hasExperience()) {
        log("recall.deep", "no-experience", 0);
      } else {
        track(deep(parent,key,text,active,seed).then(
          facts => deliver("deep", facts.map(f => f.id)),
          error => log("recall.deep", active.aborted ? "cancelled" : error instanceof RecallUnavailable ? "unavailable"
            : error?.name === "TimeoutError" ? "timeout" : "failed", 0),
        ));
      }
    }
    return items;
  };
}
