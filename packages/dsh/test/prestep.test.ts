import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { MEMORY_RECALL_SOURCE, PaMemory, type EmbedderPort, type QueryPlannerPort, type RerankerPort } from "@pa-mem/core";
import { augmentPreStepMessages } from "../src/prestep.ts";

describe("DSH pre-step recall injection", () => {
  it("augmentPreStepMessages appends recall block ONLY on hit", async () => {
    const mem = new PaMemory({ dbPath: ":memory:" });
    mem.addFact({
      id: "F05",
      text: "老王上周发过外包合同初稿，最晚11月30号前签完",
      provenance: { source: "user", trust: "user" },
      entities: ["老王", "合同"],
      tags: ["work"],
    });

    const miss = await augmentPreStepMessages(mem, [{ source: { kind: "user" }, content: [{ type: "text", text: "哈哈行吧" }] }]);
    assert.equal(miss.length, 1, "miss must not append recall message");

    const hit = await augmentPreStepMessages(mem, [{ source: { kind: "user" }, content: [{ type: "text", text: "老王那个合同啥时候签" }] }]);
    assert.equal(hit.length, 2, "hit must append tagged recall message");
    assert.equal(hit[1].source?.kind, MEMORY_RECALL_SOURCE);
    assert.ok((hit[1].content[0].text ?? assert.fail("Expected hit")).includes("11月30号"));
    mem.close();
  });

  it("uses planned_hybrid_rerank when a planner is wired", async () => {
    let plannerCalled = 0;
    const embedder: EmbedderPort = {
      model: "mock-embed",
      async embed(texts) {
        return texts.map(() => Float32Array.from([1, 0, 0]));
      },
    };
    const reranker: RerankerPort = {
      model: "mock-rerank",
      async rerank(_q, docs) {
        return docs.map((_, i) => ({ index: i, score: 0.9 }));
      },
    };
    const planner: QueryPlannerPort = {
      model: "mock-planner",
      async plan() {
        plannerCalled++;
        return { needMemory: true, directions: ["过敏"] };
      },
    };
    const mem = new PaMemory({ dbPath: ":memory:", embedder, reranker, planner });
    mem.addFact({
      id: "F02",
      text: "对花生轻微过敏",
      provenance: { source: "u", trust: "user" },
      entities: ["花生", "过敏"],
      tags: ["health"],
    });
    const out = await augmentPreStepMessages(mem, [{ source: { kind: "user" }, content: [{ type: "text", text: "今天吃宫保鸡丁行吗" }] }]);
    assert.equal(plannerCalled, 1);
    assert.equal(out.length, 2);
    assert.ok((out[1].content[0].text ?? assert.fail("Expected out")).includes("花生"));
    mem.close();
  });

  it("fails open when every remote stage is down", async () => {
    const mem = new PaMemory({
      dbPath: ":memory:",
      planner: { model: "bad-planner", async plan() { throw new Error("429 planner"); } },
      reranker: { model: "bad-rerank", async rerank() { throw new Error("503 rerank"); } },
      embedder: { model: "bad-embed", async embed() { throw new Error("timeout embed"); } },
      onDegrade: () => {},
    });
    mem.addFact({
      id: "F05",
      text: "老王的外包合同最晚11月30号前签完",
      provenance: { source: "u", trust: "user" },
      entities: ["老王", "合同"],
      tags: ["work"],
    });
    const res = await augmentPreStepMessages(mem, [{ source: { kind: "user" }, content: [{ type: "text", text: "老王合同" }] }]);
    assert.equal(res.length, 2);
    mem.close();
  });
});
