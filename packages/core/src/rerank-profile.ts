/**
 * Per-model rerank score calibration.
 *
 * pa's recall thresholds (0.54 primary floor, 0.38 default, co-constraint gaps, deep-search floors…) were tuned on the
 * score distribution of the reference reranker, Bailian qwen3-rerank. Another reranker can rank well and still score on a
 * different scale (Qwen3-Reranker GGUF via llama-server returns near-0/near-1 sigmoid outputs), so its raw scores are
 * mapped onto the reference scale before any threshold sees them:
 *
 *   s' = sigmoid(a · logit(s) + b)        (a = 1, b = 0 is the identity)
 *
 * a/b come from eval/stress/rerank-calib.ts: Platt-fit P(relevant | logit s) for both models on the same labelled pairs,
 * compose the new model's fit with the inverse of the reference's, then sweep around that start point end to end.
 */
import type { RerankItem, RerankerPort } from "./types.ts";

export const REFERENCE_RERANK_MODEL = "qwen3-rerank";

export interface RerankProfile {
  /** Reranker model id this profile was calibrated for (matched against RerankerPort.model). */
  model: string;
  a: number;
  b: number;
  /** Where the numbers came from (calibration set, date). */
  note?: string;
}

/** Built-in profiles. Add one per reranker after running eval/stress/rerank-calib.ts on it. */
export const RERANK_PROFILES: RerankProfile[] = [
  { model: REFERENCE_RERANK_MODEL, a: 1, b: 0, note: "reference scale" },
  // llama-server GGUF; Platt fit a=0.122 b=0.781 (raw 0.006 ≈ reference 0.54), b tightened by the sweep (2026-11-26)
  { model: "qwen3-reranker:4b-q8_0", a: 0.122, b: 0.4151, note: "rerank-calib on the synthetic stress store, tune half" },
];

const EPS = 1e-6;
export const logit = (s: number): number => {
  const p = Math.min(1 - EPS, Math.max(EPS, s));
  return Math.log(p / (1 - p));
};
export const sigmoid = (x: number): number => 1 / (1 + Math.exp(-x));

export function mapRerankScore(score: number, profile: Pick<RerankProfile, "a" | "b">): number {
  if (profile.a === 1 && profile.b === 0) return score;
  return sigmoid(profile.a * logit(score) + profile.b);
}

export function findRerankProfile(model: string, profiles: RerankProfile[] = RERANK_PROFILES): RerankProfile | undefined {
  return profiles.find((p) => p.model === model);
}

/** Wrap a reranker so every score it returns is on the reference scale. Order is unchanged (the map is monotonic). */
export function calibrateReranker(port: RerankerPort, profile: Pick<RerankProfile, "a" | "b">): RerankerPort {
  if (profile.a === 1 && profile.b === 0) return port;
  return {
    model: port.model,
    async rerank(query: string, documents: string[], topN?: number, signal?: AbortSignal): Promise<RerankItem[]> {
      const items = await port.rerank(query, documents, topN, signal);
      return items.map((it) => ({ index: it.index, score: mapRerankScore(it.score, profile) }));
    },
  };
}
