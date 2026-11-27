/**
 * Deterministic guards around the planner: per-direction round-robin merge, anchor override
 * for planner over-refusal, and successor lookup for "还在用旧X吗" questions.
 */
import assert from "node:assert/strict";
import { describe, it } from "node:test";
import {
  mergeLanesRoundRobin,
  PaMemory,
  type EmbedderPort,
  type MemoryFact,
  type QueryPlannerPort,
  type RecallHit,
  type RerankerPort,
} from "../src/index.ts";

const U = { source: "u", trust: "user" as const };

/** Every text embeds to the same vector; relevance comes only from the mock reranker. */
const embedder: EmbedderPort = {
  model: "flat-embed",
  async embed(texts) {
    return texts.map(() => Float32Array.from([1, 0, 0]));
  },
};

function bigrams(s: string): Set<string> {
  const c = [...s.replace(/\s+/g, "")];
  return new Set(c.slice(0, -1).map((ch, i) => ch + c[i + 1]));
}

/** Relevant (0.9) iff query and doc share a bigram, else 0.05. */
const reranker: RerankerPort = {
  model: "bigram-rerank",
  async rerank(query, docs) {
    const q = bigrams(query);
    return docs
      .map((d, index) => ({ index, score: [...bigrams(d)].some((g) => q.has(g)) ? 0.9 : 0.05 }))
      .sort((a, b) => b.score - a.score);
  },
};

/** A planner that always refuses, to exercise the deterministic override. */
const refusingPlanner: QueryPlannerPort = {
  model: "refusing-planner",
  async plan() {
    return { needMemory: false, directions: [] };
  },
};

function hit(id: string, score: number): RecallHit {
  const fact = { id, text: id, validAt: "", invalidAt: null, createdAt: "", provenance: U, inferred: false, entities: [], tags: [] } as MemoryFact;
  return { fact, score, lexicalScore: 0, vectorScore: 0, rerankScore: score, via: ["vector"] };
}

function newMem(): PaMemory {
  return new PaMemory({ dbPath: ":memory:", embedder, reranker, planner: refusingPlanner });
}

describe("recall guards", () => {
  it("round-robin merge keeps every direction's best hit under the limit", () => {
    const a = [hit("a1", 0.95), hit("a2", 0.9), hit("a3", 0.85)];
    const b = [hit("b1", 0.6)];
    const c = [hit("c1", 0.58), hit("a1", 0.99)];
    const out = mergeLanesRoundRobin([], [a, b, c], 3).map((h) => h.fact.id);
    assert.deepEqual(out, ["a1", "b1", "c1"]);
  });

  it("overrides a planner refusal when the user names a specific item of their own", async () => {
    const mem = newMem();
    // Anchors need >=3 chars to count as specific; 2-char words are too ambiguous to bypass the planner.
    mem.addFact({ id: "P1", text: "书房那盆琴叶榕要等盆土干透再浇水", provenance: U, entities: ["琴叶榕"], tags: ["home"] });
    const { plan, hits } = await mem.recallWithPlan("家里那盆琴叶榕怎么浇水");
    assert.equal(plan.override, "anchor");
    assert.deepEqual(hits.map((h) => h.fact.id), ["P1"]);
    mem.close();
  });

  it("does not override when a different modifier names another object (near-neighbour trap)", async () => {
    const mem = newMem();
    mem.addFact({ id: "C1", text: "光大信用卡账单日是每月7号", provenance: U, entities: ["光大信用卡", "信用卡"], tags: ["finance"] });
    const { plan, hits } = await mem.recallWithPlan("我民生信用卡账单日几号");
    assert.equal(plan.override, undefined);
    assert.equal(hits.length, 0);
    mem.close();
  });

  it("does not treat a request beneficiary (帮我…) or a partial Latin token as ownership", async () => {
    const mem = newMem();
    mem.addFact({ id: "T1", text: "后端脚本统一用 Golang 写", provenance: U, entities: ["Golang"], tags: ["tech"] });
    mem.addFact({ id: "T2", text: "开发机是一台 Mac Studio", provenance: U, entities: ["Mac"], tags: ["gear"] });
    for (const q of ["帮我写一段Golang代码解析CSV", "我那台Mac mini放哪了"]) {
      const { plan, hits } = await mem.recallWithPlan(q);
      assert.equal(plan.override, undefined, q);
      assert.equal(hits.length, 0, q);
    }
    mem.close();
  });

  it("answers '还在用旧X吗' with the current successor fact, never the closed one", async () => {
    const mem = newMem();
    mem.addFact({
      id: "OLD",
      text: "之前用的手机是诺基亚N9",
      validAt: "2025-01-01T00:00:00Z",
      invalidAt: "2026-09-01T00:00:00Z",
      provenance: U,
      entities: ["诺基亚N9", "手机"],
      tags: ["gear"],
    });
    mem.addFact({ id: "NEW", text: "现在在用的手机是 Pixel 8", provenance: U, entities: ["Pixel 8", "手机"], tags: ["gear"] });
    const { plan, hits } = await mem.recallWithPlan("诺基亚N9我现在还在用吗");
    assert.equal(plan.override, "superseded");
    const ids = hits.map((h) => h.fact.id);
    assert.ok(ids.includes("NEW"), `expected successor in ${ids}`);
    assert.ok(!ids.includes("OLD"));
    mem.close();
  });
  it("tail hints surface off-directory facts by meaning and by literal name, ignoring date digits", async () => {
    // Texts mentioning cookware embed together; everything else lands elsewhere.
    const topicEmbedder: EmbedderPort = {
      model: "topic-embed",
      async embed(texts) {
        return texts.map((t) => Float32Array.from(/锅|炉/.test(t) ? [1, 0, 0] : [0, 1, 0]));
      },
    };
    const mem = new PaMemory({ dbPath: ":memory:", embedder: topicEmbedder, reranker, maxStaticEntities: 1 });
    mem.addFact({ id: "K1", text: "露营炊具是一只钛合金套锅加一个分体气炉", provenance: U, entities: ["钛合金套锅", "分体气炉"], tags: ["outdoor"] });
    mem.addFact({ id: "Z1", text: "老周负责网关压测接口的联调", provenance: U, entities: ["老周", "压测接口"], tags: ["work"] });
    for (let i = 0; i < 6; i++) {
      mem.addFact({ id: `N${i}`, text: `第${i}条杂项备忘，2026年10月整理`, provenance: U, entities: [`杂项${i}`], tags: ["misc"] });
    }
    await mem.syncEmbeddings();

    const implicit = await mem.findTailHints("想背个铸铁锅上山，看看我现有装备");
    assert.ok(implicit.facts.some((f) => f.id === "K1"), "semantic lane must find the cookware fact");

    const literal = await mem.findTailHints("2026年10月我跟老周联调过什么");
    assert.equal(literal.facts[0]?.id, "Z1", "literal mention must rank first, not date-digit matches");
    mem.close();
  });
});
