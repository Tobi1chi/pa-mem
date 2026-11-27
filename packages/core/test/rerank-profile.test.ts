import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { calibrateReranker, mapRerankScore, PaMemory, type RerankerPort } from "../src/index.ts";

const fake = (model: string, scores: number[]): RerankerPort => ({
  model,
  async rerank(_q, docs) {
    return docs.map((_, index) => ({ index, score: scores[index] ?? 0 }));
  },
});

describe("rerank profiles", () => {
  it("identity leaves scores alone; a logit-linear map is monotonic and lifts saturated low scores", () => {
    assert.equal(mapRerankScore(0.37, { a: 1, b: 0 }), 0.37);
    const p = { a: 0.3, b: 1.2 };
    const xs = [1e-5, 1e-3, 0.02, 0.5, 0.98].map((s) => mapRerankScore(s, p));
    for (let i = 1; i < xs.length; i++) assert.ok(xs[i]! > xs[i - 1]!);
    assert.ok(xs[1]! > 0.1);
  });

  it("calibrateReranker keeps indices and maps scores", async () => {
    const r = calibrateReranker(fake("m", [0.001, 0.9]), { a: 0.5, b: 1 });
    const out = await r.rerank("q", ["a", "b"]);
    assert.deepEqual(out.map((x) => x.index), [0, 1]);
    assert.ok(out[0]!.score > 0.001 && out[0]!.score < out[1]!.score);
  });

  it("PaMemory picks the built-in profile, honours explicit ones, and flags unknown models", () => {
    const ref = new PaMemory({ dbPath: ":memory:", reranker: fake("qwen3-rerank", []) });
    assert.equal(ref.rerankCalibration?.status, "profile");
    const unk = new PaMemory({ dbPath: ":memory:", reranker: fake("some-new-reranker", []) });
    assert.equal(unk.rerankCalibration?.status, "uncalibrated");
    const exp = new PaMemory({ dbPath: ":memory:", reranker: fake("some-new-reranker", []), rerankProfile: { model: "some-new-reranker", a: 0.4, b: 1 } });
    assert.equal(exp.rerankCalibration?.status, "explicit");
    const raw = new PaMemory({ dbPath: ":memory:", reranker: fake("x", []), rerankProfile: null });
    assert.equal(raw.rerankCalibration?.status, "raw");
    for (const m of [ref, unk, exp, raw]) m.close();
  });
});
