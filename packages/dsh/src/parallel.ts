import { channel } from "node:diagnostics_channel";
import type { Context } from "@deepseek-ai/cordis";
import type { Agent } from "@deepseek-ai/dsh-agent";
import { formatRecallBlock, isTrivialQuery, type MemoryFact, type PaMemory, type RerankerPort } from "@pa-mem/core";
import { RecallUnavailable, type createRecall } from "./recall.ts";

const trace = channel("pa.trace");
type Bus = {
  appendContext(input: {
    role: "recall"; id: string; target: Agent; signal: AbortSignal; text: string; beforeCommit(): void;
  }): Promise<string>;
};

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

  const turns = new WeakMap<Agent, { number: number; keys: Set<string>; sent: Set<string> }>();
  const resolve = (ids: string[]) => mem.recalledFacts(ids, ids.length).filter(f =>
    !f.invalidAt && !mem.layers.hidden(f.id) && !mem.matchesNegative(f.text));

  return async (parent: Agent, number: number, step: number, key: string, text: string,
    owner: boolean, signal: AbortSignal) => {
    if (signal.aborted || !text || isTrivialQuery(text) || !ctx.tools.get?.("memory_deep_search", parent)) return [];
    let turn = turns.get(parent);
    if (turn?.number !== number) {
      turn = {number, keys:new Set(), sent:new Set()};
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
    const cycle = mem.layers.cycle().batch;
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

    async function deliver(stage: "late" | "deep", ids: string[], status: string) {
      if (!current() || !bus?.appendContext) return;
      const facts = resolve(ids.filter(id => !sent.has(id))).slice(0,limit);
      if (!facts.length && stage === "late") return;
      for (const f of facts) sent.add(f.id);
      const content = formatRecallBlock(facts) || status;
      await bus.appendContext({
        role:"recall", id:sessionId+":"+number+":"+step+":"+stage, target:parent, signal:active,
        text:"【记忆回查 · 第 "+number+" 轮第 "+step+" 步】以下只关联该次输入，后续更正优先。\n"+content,
        beforeCommit() {
          // A result can wait across tools, permission changes or a day cut.
          if (!current() || (facts.length && formatRecallBlock(resolve(facts.map(f=>f.id))) !== content))
            throw new DOMException("Recall expired","AbortError");
        },
      });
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
        if (ids?.length) return deliver("late", ids, "");
      }));
    } else {
      immediate = result;
      log("recall.fast","done",immediate.length);
    }
    const items = resolve(immediate.filter(id=>!sent.has(id))).slice(0, limit);
    for (const f of items) sent.add(f.id);
    if (items.length) log("recall.inject","selected",items.length);
    if (owner && bus?.appendContext) {
      if (!mem.hasExperience()) {
        track(deliver("deep", [], "没有可供回查的个人经历，未启动深度检索。"));
      } else {
        track(deep(parent,key,text,active,seed).then(
          facts => deliver("deep",facts.map(f=>f.id),"检索完成，没有新增的相关记忆。"),
          error => deliver("deep",[],error instanceof RecallUnavailable ? "深度检索未运行，相关服务不可用。"
            : error?.name === "TimeoutError" ? "深度检索超时。" : "深度检索失败。"),
        ));
      }
    }
    return items;
  };
}
