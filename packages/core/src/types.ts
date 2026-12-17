export type Trust = "user" | "system" | "external";

export type FactKind = "profile" | "preference" | "constraint" | "schedule" | "episode" | "fact";

export interface Provenance {
  source: string;
  trust: Trust;
  ref?: string;
}

export interface MemoryFact {
  id: string;
  text: string;
  validAt: string;
  invalidAt: string | null;
  createdAt: string;
  provenance: Provenance;
  inferred: boolean;
  entities: string[];
  tags: string[];
  kind?: FactKind;
  expiresAt?: string | null;
  archivedAt?: string | null;
  rescuedCount?: number;
  lastRecalledAt?: string | null;
  /** Who/what the fact is about ("我", a person, a project…). */
  subject?: string | null;
  /** Which side of the subject it states ("上线时间", "预算"…); subject + aspect identify what a later version replaces. */
  aspect?: string | null;
  /** When the user said it (timestamp of the source message), set by code, not by the LLM. */
  saidAt?: string | null;
  /** Session entry ids the fact was drawn from. */
  sourceIds?: string[];
}

export interface DeepSearchOptions {
  query: string;
  subQueries?: string[];
  limit?: number;
  includeHistory?: boolean;
  includeStaging?: boolean;
  sessionId?: string;
  recordRescue?: boolean;
}

export interface MemoryFeedbackInput {
  action: "invalidate" | "amend" | "add";
  /** Store a negative as well as closing the selected fact, if one exists. */
  doNotRecord?: boolean;
  factId?: string;
  targetQuery?: string;
  text?: string;
  replaceFrom?: string;
  entities?: string[];
  tags?: string[];
  kind?: FactKind;
  trust?: Trust;
  source?: string;
}

export interface MemoryFeedbackResult {
  ok: boolean;
  action: "invalidate" | "amend" | "add";
  closedFactId?: string;
  createdFact?: MemoryFact;
  negativeId?: string;
  reason?: string;
}

export interface NewFactInput {
  subject?: string;
  aspect?: string;
  sourceIds?: string[];
  id?: string;
  text: string;
  validAt?: string;
  invalidAt?: string | null;
  provenance: Provenance;
  inferred?: boolean;
  entities?: string[];
  tags?: string[];
  supersedes?: string[];
  runId?: string;
  kind?: FactKind;
  expiresAt?: string | null;
  archivedAt?: string | null;
  rescuedCount?: number;
  lastRecalledAt?: string | null;
}

export interface DreamFollowup {
  text: string;
  due?: string;
  refs: string[];
}

export interface DreamNote {
  versions?: import("./layers.ts").Versions;
  date: string;
  added: { factId: string; text: string }[];
  changed: { factId: string; before: string; after: string }[];
  invalidated: { factId: string; text: string; why: string }[];
  questions: { text: string; about: string[] }[];
  followups?: DreamFollowup[];
  reflection?: string;
  unfinished?: { date: string; from: number; chars?: number }[];
}

export interface JournalEntry {
  id: number;
  timestamp: string;
  content: string;
  refs: string[];
}

export interface FactEvidence {
  ref: string;
  quote: string;
  at: string;
}

export interface StagingNote {
  id: number;
  sessionId: string;
  ts: string;
  trust: Trust;
  text: string;
}

export interface AddStagingNoteInput {
  sessionId: string;
  text: string;
  ts?: string;
  trust?: Trust;
  source?: string;
}

export interface MorningDigestItem {
  index: number;
  factId: string;
  text: string;
}

export interface MorningMemoryDigest {
  id: string;
  date: string;
  items: MorningDigestItem[];
}

export interface MemoryCorrection {
  factId: string;
  action: "invalidate" | "amend";
  text?: string;
  amendPart?: string;
  replaceFrom?: string;
  provenance: Provenance;
}

export interface SessionEntry {
  id: string;
  ts: string;
  role: "user" | "assistant" | "system";
  source: string;
  text: string;
  trust?: Trust;
}

export interface RawEpisode {
  seq: number;
  id: string;
  ts: string;
  source: string;
  trust: Trust;
  text: string;
}

export interface RawEpisodeSearchOptions {
  query: string;
  subQueries?: string[];
  /** Source message IDs from recalled facts to look up directly alongside lexical search. */
  sourceIds?: string[];
  limit?: number;
}

export interface RecallHit {
  fact: MemoryFact;
  score: number;
  lexicalScore: number;
  vectorScore: number;
  rerankScore: number | null;
  via: ("lexical" | "vector" | "hop1" | "staging")[];
}

export interface RecallOptions {
  limit?: number;
  tags?: string[];
  mode?: "lexical" | "hybrid" | "hybrid_rerank" | "planned_hybrid_rerank";
  /** Override rerank score threshold (default 0.38) */
  rerankThreshold?: number;
  /** Override vector cosine floor (default 0.32) */
  vectorFloor?: number;
  /** Current session ID for same-day staging note deduplication */
  sessionId?: string;
  /** Include L2 archived facts (e.g. expired schedules) for historical queries */
  includeArchived?: boolean;
  /** Include invalidated/superseded facts for point-in-time historical queries */
  includeInvalidated?: boolean;
}

export interface QueryPlan {
  needMemory: boolean;
  directions: string[];
  isAggregation?: boolean;
  todayNoteIds?: number[];
  /** Set when deterministic query anchors overrode a planner refusal (diagnostics only). */
  override?: "anchor" | "superseded";
}

export interface PlannerContext {
  entityIndex?: string;
  todayNotesText?: string;
  tailEntityHints?: string[];
  /** Off-directory memories as "entity/entity：short text" lines (preferred over tailEntityHints). */
  tailFactHints?: string[];
}

export interface QueryPlannerPort {
  readonly model: string;
  plan(query: string, ctx?: string | PlannerContext): Promise<QueryPlan>;
}

export interface EmbedderPort {
  readonly model: string;
  readonly supportsInstruct?: boolean;
  readonly queryInstruct?: string;
  embed(texts: string[], signal?: AbortSignal): Promise<Float32Array[]>;
  /** Optional query-side embedding (e.g. Qwen3-Embedding's "Instruct: …\nQuery: …" prefix); falls back to embed(). */
  embedQuery?(texts: string[], instruct?: string, signal?: AbortSignal): Promise<Float32Array[]>;
}

export interface RerankItem {
  index: number;
  score: number;
}

export interface RerankerPort {
  readonly model: string;
  rerank(query: string, documents: string[], topN?: number, signal?: AbortSignal): Promise<RerankItem[]>;
}

export interface LlmPort {
  /** reason: let the model think briefly first (for judgement calls where latency does not matter). */
  complete(req: { system: string; user: string; json?: boolean; reason?: boolean; signal?: AbortSignal; maxTokens?: number }): Promise<string>;
}

export function isTrust(x: unknown): x is Trust {
  return x === "user" || x === "system" || x === "external";
}
