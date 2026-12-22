import { fail as invariantFailure } from "node:assert/strict";
import { Layers, attributable, type Doc, type Edit, type Versions, type CycleCut, type Exclusion } from "./layers.ts";
import { queryMemory } from "./query.ts";
import { preparePriors, type MemoryPriors } from "./priors.ts";
/**
 * Core PaMemory engine:
 * - Single-file dual-temporal SQLite store (facts + entities + tags + FTS5 + Float32 embeddings + staging_notes)
 * - Hybrid retrieval: Short-query fast gate -> Daily frozen core index + tail hints + staging_notes ->
 *   Planner -> Batch Embed + FTS5 + IDF-weighted 1-Hop Entity Expansion -> RRF -> Qwen Rerank (with 3-level degradation)
 * - Two-stage anti-echo Dreaming (Draft -> Local Top-K -> Reconcile) with trust guard, run lock & L1->L2 archival
 */
import { randomUUID } from "node:crypto";
import { setImmediate as yieldToLoop } from "node:timers/promises";
import type { DatabaseSync } from "node:sqlite";
import { composeAmendText, parseCorrection } from "./correction.ts";
import { contentGrams, dedupeBatch, invalidationVerdict, isRestatement, jaccard, localDate, normalizeQuote, pastDueToEpisode, sourceMessage, userOnlyAsked } from "./dream-guards.ts";
import type { AcceptedDreamProposal } from "./dream-tools.ts";
import {
  buildDraftDreamingPrompt,
  hasReplyToAssistant,
  buildReconcileDreamingPrompt,
  filterSessionForDreaming,
  isOnlySmalltalk,
  isValueLikeEntity,
  MEMORY_RECALL_SOURCE,
  normalizeEntityTagSplit,
  parseDraftDreamingOutput,
  parseReconcileOutput,
  pickDigestFacts,
  sanitizeStagingText,
  TRUST_RANK,
  type ExtractedDraft,
  type ReconciledAction,
} from "./dreaming.ts";
import { calibrateReranker, findRerankProfile, type RerankProfile } from "./rerank-profile.ts";
import { decodeFloat32, encodeFloat32, openMemoryDb, tx } from "./schema.ts";
import { buildGrams, cosineSimilarity, escapeLike, factKey, ftsExpr, isTrivialQuery, normKey, scoreText } from "./text.ts";
import { isTrust } from "./types.ts";
import type {
  AddStagingNoteInput,
  DeepSearchOptions,
  EmbedderPort,
  DreamNote,
  FactEvidence,
  FactKind,
  JournalEntry,
  LlmPort,
  MemoryCorrection,
  MemoryFact,
  MemoryFeedbackInput,
  MemoryFeedbackResult,
  MorningMemoryDigest,
  NewFactInput,
  QueryPlan,
  QueryPlannerPort,
  RawEpisode,
  RawEpisodeSearchOptions,
  RecallHit,
  RecallOptions,
  RerankerPort,
  SessionEntry,
  StagingNote,
  Trust,
} from "./types.ts";

export interface PaMemoryOptions {
  /** SQLite file path or ":memory:" */
  dbPath: string;
  limits?: Partial<Record<Doc, number>>;
  embedder?: EmbedderPort;
  reranker?: RerankerPort;
  planner?: QueryPlannerPort;
  /** Default rerank threshold for hybrid_rerank mode (default 0.38) */
  rerankThreshold?: number;
  /** Default vector cosine floor (default 0.32) */
  vectorFloor?: number;
  /** Max unique entities kept in the frozen system entity directory (default 400) */
  maxStaticEntities?: number;
  /** Max total chars kept in same-day staging_notes (default 3000) */
  maxStagingChars?: number;
  /** Optional callback invoked when a remote stage degrades gracefully */
  onDegrade?: (stage: string, err: unknown) => void;
  /**
   * Maps the reranker's raw scores onto the reference (qwen3-rerank) scale that recall thresholds are tuned on.
   * Default: the built-in profile for `reranker.model`; an unknown model keeps raw scores and shows up as
   * `rerankCalibration.status === "uncalibrated"` (hosts should warn). Pass null to always use raw scores.
   */
  rerankProfile?: RerankProfile | null;
}

export interface DreamingRunSummary {
  runId: string;
  status: "done" | "empty" | "failed";
  filteredEntries: number;
  newFacts: MemoryFact[];
  invalidatedFactIds: string[];
  /** Invalidations the LLM asked for that the guards refused (old fact kept active). */
  rejectedInvalidations?: Array<{ factId: string; op: string; reason: string }>;
  digest: MorningMemoryDigest | null;
  error?: string;
}

interface FactRow {
  rid: number;
  id: string;
  text: string;
  valid_at: string;
  invalid_at: string | null;
  created_at: string;
  provenance: string;
  inferred: number;
  kind: string | null;
  expires_at: string | null;
  archived_at: string | null;
  rescued_count: number | null;
  last_recalled_at: string | null;
  subject: string | null;
  aspect: string | null;
  said_at: string | null;

}

/** Code-side facts about a Stage 1 draft: its key, and when and where the user said it. */
interface DraftMeta {
  key: string | null;
  subject: string | null;
  aspect: string | null;
  saidAt: string | null;
  sourceIds: string[];
}

interface ScopeFilter {
  includeInvalidated?: boolean;
  includeArchived?: boolean;
}

const CORE_KINDS = new Set<string>(["profile", "preference", "constraint"]);
const CORE_TAGS = new Set<string>([
  "preference",
  "health",
  "style",
  "habit",
  "people",
  "schedule",
  "location",
  "finance",
  "travel",
]);

const SNAPSHOT_KEY = "daily_entity_index";
const DELTA_KEY = "daily_delta_entities";

/** First-person / possessive / demonstrative-classifier cues: the user is asking about their own thing. */
const PERSONAL_CUE_RE = /我|咱|俺|自己|家里|家门口|老家|(?:那|这)[台只辆盆双把件部套张棵个位]/u;
/** "帮我写…/给我推荐…": the 我 is the beneficiary of a request, not an owner. */
const REQUEST_ME_RE = /(?:帮|给|替|让|叫|陪|带|教|告诉)我/gu;
/** Function / classifier / locative characters that may precede an anchor without narrowing it. */
const FUNCTION_CHARS = new Set("的在那这把给用去从到上里我你他她咱和跟与及个台只盆双件部套张棵位些家是还换么吗呢".split(""));
const HAN_RE = /\p{Script=Han}/u;
/** Current-state / change cues: "还在用X吗", "换了没", "以前…". */
const STATE_CUE_RE = /还在|还是|还用|还留|还开|还住|现在还|换了|换成|之前|以前|原来|最早/u;
/** An anchor entity must be specific enough to mean "this exact thing", not a category word. */
const MAX_ANCHOR_DF = 3;

function isSpecificEntity(entity: string): boolean {
  if (isValueLikeEntity(entity)) return false;
  const chars = [...entity.trim()];
  if (/[A-Za-z]/.test(entity)) return chars.length >= 3;
  return chars.length >= 3;
}

/**
 * Merge per-direction hit lists rank by rank (all lanes' #1, then all lanes' #2, ...), so one
 * high-scoring direction cannot push every hit of another direction out of the final limit.
 * Staging hits go first; duplicates keep their best score.
 */
export function mergeLanesRoundRobin(first: RecallHit[], lanes: RecallHit[][], limit: number): RecallHit[] {
  const out: RecallHit[] = [];
  const pos = new Map<string, number>();
  const push = (h: RecallHit) => {
    const i = pos.get(h.fact.id);
    if (i !== undefined) {
      if (h.score > out[i].score) out[i] = h;
      return;
    }
    if (out.length >= limit) return;
    pos.set(h.fact.id, out.length);
    out.push(h);
  };
  for (const h of first) push(h);
  const depth = Math.max(0, ...lanes.map((l) => l.length));
  for (let rank = 0; rank < depth && out.length < limit; rank++) {
    const tier = lanes.filter((l) => rank < l.length).map((l) => l[rank]);
    tier.sort((a, b) => b.score - a.score);
    for (const h of tier) push(h);
  }
  return out;
}

interface VectorIndex {
  ids: string[];
  idToRow: Map<string, number>;
  dim: number;
  /** Contiguous L2-normalized row-major Float32 matrix: row i occupies [i*dim, (i+1)*dim). */
  matrix: Float32Array;
}

function normalizeVector(vec: Float32Array): Float32Array | null {
  if (vec.length === 0) return null;
  let sumSq = 0;
  for (let i = 0; i < vec.length; i++) {
    const x = vec[i];
    sumSq += x * x;
  }
  if (sumSq === 0) return null;
  const inv = 1 / Math.sqrt(sumSq);
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] * inv;
  return out;
}

function buildVectorIndex(entries: Map<string, Float32Array>): VectorIndex {
  const ids: string[] = [];
  const valid: Float32Array[] = [];
  let dim = 0;
  for (const [id, vec] of entries.entries()) {
    if (vec.length === 0) continue;
    if (dim === 0) dim = vec.length;
    if (vec.length !== dim) continue;
    ids.push(id);
    valid.push(vec);
  }
  const idToRow = new Map<string, number>();
  const matrix = new Float32Array(ids.length * dim);
  for (let row = 0; row < ids.length; row++) {
    idToRow.set(ids[row], row);
    const vec = valid[row];
    let sumSq = 0;
    for (let j = 0; j < dim; j++) {
      const x = vec[j];
      sumSq += x * x;
    }
    if (sumSq === 0) continue;
    const inv = 1 / Math.sqrt(sumSq);
    const base = row * dim;
    for (let j = 0; j < dim; j++) matrix[base + j] = vec[j] * inv;
  }
  return { ids, idToRow, dim, matrix };
}

function scanVectorIndex(
  index: VectorIndex,
  queryVec: Float32Array,
  floor: number,
): Array<{ factId: string; score: number }> {
  if (index.ids.length === 0 || index.dim === 0 || queryVec.length !== index.dim) return [];
  const qUnit = normalizeVector(queryVec);
  if (!qUnit) return [];
  const { ids, dim, matrix } = index;
  const hits: Array<{ factId: string; score: number }> = [];
  for (let row = 0; row < ids.length; row++) {
    const base = row * dim;
    let dot = 0;
    for (let j = 0; j < dim; j++) dot += matrix[base + j] * qUnit[j];
    if (dot >= floor) hits.push({ factId: ids[row], score: dot });
  }
  return hits;
}

function cosineInIndex(index: VectorIndex, factId: string, qUnit: Float32Array): number | null {
  if (index.dim === 0 || qUnit.length !== index.dim) return null;
  const row = index.idToRow.get(factId);
  if (row === undefined) return null;
  const base = row * index.dim;
  const { matrix, dim } = index;
  let dot = 0;
  for (let j = 0; j < dim; j++) dot += matrix[base + j] * qUnit[j];
  return dot;
}

export class PaMemory {
  readonly layers: Layers;
  private readonly db: DatabaseSync;
  private readonly embedder?: EmbedderPort;
  private readonly reranker?: RerankerPort;
  /** How reranker scores are mapped before thresholds (see rerank-profile.ts). */
  readonly rerankCalibration?: { model: string; status: "profile" | "explicit" | "raw" | "uncalibrated"; a: number; b: number };
  private readonly planner?: QueryPlannerPort;
  private readonly defaultRerankThreshold: number;
  private readonly defaultVectorFloor: number;
  private readonly maxStaticEntities: number;
  private readonly maxStagingChars: number;
  private readonly onDegrade?: (stage: string, err: unknown) => void;

  private embCache = new Map<string, Float32Array>();
  private embCacheModel: string | null = null;
  private embCacheLoaded = false;
  private embIndex: VectorIndex | null = null;
  private warming?: {
    model: string;
    revision: number;
    readers: number;
    stop: AbortController;
    ready: Promise<Map<string, Float32Array>>;
  };

  private snapshotBaseText: string | null = null;
  private staticEntityKeys = new Set<string>();
  private totalActiveEntityCount = 0;
  private deltaEntities: string[] = [];
  private deltaEntityKeys = new Set<string>();

  constructor(opts: PaMemoryOptions) {
    this.db = openMemoryDb(opts.dbPath);
    this.layers = new Layers(this.db, opts.limits);
    this.embedder = opts.embedder;
    if (opts.reranker) {
      const explicit = opts.rerankProfile;
      const profile = explicit === undefined ? findRerankProfile(opts.reranker.model) : explicit;
      this.rerankCalibration = {
        model: opts.reranker.model,
        status: explicit === null ? "raw" : explicit ? "explicit" : profile ? "profile" : "uncalibrated",
        a: profile?.a ?? 1,
        b: profile?.b ?? 0,
      };
      this.reranker = profile ? calibrateReranker(opts.reranker, profile) : opts.reranker;
    }
    this.planner = opts.planner;
    this.defaultRerankThreshold = opts.rerankThreshold ?? 0.38;
    this.defaultVectorFloor = opts.vectorFloor ?? 0.32;
    this.maxStaticEntities = opts.maxStaticEntities ?? 400;
    this.maxStagingChars = opts.maxStagingChars ?? 3000;
    this.onDegrade = opts.onDegrade;
  }

  close(): void {
    this.warming?.stop.abort();
    this.db.close();
  }

  importPriors(pack: MemoryPriors) {
    const now = new Date().toISOString();
    const { records, facts, edits } = preparePriors(pack, now);
    return tx(this.db, () => {
      const occupied = ["cycles","journal_entries","tombstones","negatives","staging_notes","understandings","dream_notes","dreaming_runs"]
        .some(table => this.db.prepare(`SELECT 1 FROM ${table} LIMIT 1`).get());
      if (occupied || this.hasExperience() || Object.values(this.layers.versions()).some(Boolean))
        throw new Error("先验只能导入全新空库，请选择新的 PA_RUN");
      const refs = new Map<string,string>();
      for (const [alias, r] of records) {
        const author = r.kind === "user" ? "user" : "external";
        const ref = this.layers.observe({ source: `prior-${r.kind}`, event: r.id, origin: r.origin,
          at: r.at, text: r.text, author, trust: author, outcome: "imported" });
        if (!ref) throw new Error(`未能导入 ${alias}`);
        refs.set(alias, ref);
      }
      const insert = this.db.prepare("INSERT INTO fact_evidence(fact_id,ref,quote,at,start_pos,end_pos) VALUES(?,?,?,?,?,?)");
      for (const f of facts) {
        const trust = f.evidence.every(e => e.record.kind === "user") ? "user" : "external";
        this.insertFactRowTx({ id: f.id, text: f.text, validAt: now, createdAt: now, invalidAt: null,
          provenance: { source: "prior", trust, ref: refs.get(f.evidence[0].ref) },
          inferred: 0, supersedes: [], runId: null, kind: "fact", expiresAt: null, archivedAt: null, entities: [], tags: [] });
        for (const e of f.evidence) {
          const start = e.record.text.indexOf(e.quote);
          const ref = refs.get(e.ref) ?? invariantFailure("Missing prior source");
          insert.run(f.id, ref.slice(3), e.quote, e.record.at, start, start + e.quote.length);
        }
      }
      const versions = this.layers.initializePriors(edits);
      const entries = [...this.layers.entries("user"), ...this.layers.entries("self")];
      return { L0: records.size, L1: facts.length, L2: { user: entries.filter(e => e.doc === "user").length,
        self: entries.filter(e => e.doc === "self").length }, versions, budget: this.layers.budget(entries) };
    });
  }

  addFact(input: NewFactInput): MemoryFact {
    const now = new Date().toISOString();
    const id = input.id ?? `fact_${randomUUID().slice(0, 12)}`;
    const validAt = input.validAt ?? now;
    const invalidAt = input.invalidAt ?? null;
    const inferred = input.inferred ? 1 : 0;
    const kind: FactKind = input.kind ?? "fact";
    const expiresAt = input.expiresAt ?? null;
    const archivedAt = input.archivedAt ?? null;
    const split = normalizeEntityTagSplit(input.entities ?? [], input.tags ?? []);

    tx(this.db, () => {
      this.insertFactRowTx({
        id,
        text: input.text.trim(),
        validAt,
        invalidAt,
        createdAt: now,
        provenance: input.provenance,
        inferred,
        subject: input.subject, aspect: input.aspect, sourceIds: input.sourceIds,
        supersedes: input.supersedes ?? [],
        runId: input.runId ?? null,
        kind,
        expiresAt,
        archivedAt,
        entities: split.entities,
        tags: split.tags,
      });
      if (input.supersedes?.length) this.layers.apply([],new Set(input.supersedes));
    });

    if (invalidAt === null && archivedAt === null) {
      this.recordDeltaEntities(split.entities);
    }
    return (this.getFact(id) ?? invariantFailure("Expected this.getFact"));
  }

  query(argv: string[], signal: AbortSignal, allowDocs = true) {
    return queryMemory(argv, signal, this.db, this.layers,
      () => this.queryEmbeddings((this.embedder ?? invariantFailure("Expected this.embedder")).model, signal), this.embedder, this.reranker, allowDocs);
  }

  hasExperience() {
    return !!this.db.prepare("SELECT 1 FROM facts UNION ALL SELECT 1 FROM raw_episodes LIMIT 1").get();
  }

  recalledFacts(refs: string[], limit: number): MemoryFact[] {
    const now = new Date().toISOString();
    const ids = (prefix: string) => JSON.stringify(refs.filter(ref => ref.startsWith(prefix)).map(ref => ref.slice(3)));
    const rows = this.db.prepare("SELECT * FROM facts WHERE id IN (SELECT value FROM json_each(?)) AND valid_at<=? AND archived_at IS NULL AND (expires_at IS NULL OR expires_at>?) AND (invalid_at IS NULL OR invalid_reason='superseded')")
      .all(ids("L1/"),now,now) as unknown as FactRow[];
    const found = new Map<string,MemoryFact>();
    for (const fact of this.hydrateMany(rows)) {
      const ref = "L1/"+fact.id;
      found.set(ref,{...fact,id:ref,text:"["+fact.provenance.source+" · "+fact.provenance.trust+"] "+fact.text});
    }
    for (const r of this.db.prepare(`SELECT * FROM raw_episodes WHERE id IN (SELECT value FROM json_each(?)) AND ts<=? AND ${attributable}`).iterate(ids("L0/"),now)) {
      const ref = "L0/"+r.id;
      found.set(ref,{id:ref,text:"["+r.author+" · "+r.source+" · "+r.outcome+"] "+String(r.text).slice(0,600),
        validAt:String(r.ts),invalidAt:null,createdAt:String(r.ts),inferred:false,entities:[],tags:[],
        provenance:{ source:String(r.source),trust:r.trust as Trust }});
    }
    return refs.flatMap(ref => found.get(ref) ?? []).slice(0,limit);
  }

  getFact(id: string): MemoryFact | null {
    const row = this.db
      .prepare(
        "SELECT rid, id, text, valid_at, invalid_at, created_at, provenance, inferred, kind, expires_at, archived_at, rescued_count, last_recalled_at, subject, aspect, said_at FROM facts WHERE id = ?",
      )
      .get(id) as FactRow | undefined;
    if (!row) return null;
    return this.hydrateMany([row])[0] ?? null;
  }

  memoryHistory(subject: string, aspect: string): MemoryFact[] {
    const key = factKey(subject, aspect);
    if (!key) return [];
    const rows = this.db.prepare(`WITH RECURSIVE versions(id) AS (
      SELECT id FROM facts WHERE fact_key=?
      UNION
      SELECT f.id FROM facts f JOIN versions v ON f.invalidated_by=v.id
    )
    SELECT * FROM facts WHERE id IN (SELECT id FROM versions) ORDER BY coalesce(said_at, valid_at) DESC, rid DESC LIMIT 30`)
      .all(key) as unknown as FactRow[];
    return this.hydrateMany(rows);
  }

  factEvidence(id: string): FactEvidence[] {
    return this.db.prepare("SELECT CASE WHEN r.source='verified' THEN r.origin ELSE e.ref END ref,e.quote,e.at FROM fact_evidence e JOIN raw_episodes r ON r.id=e.ref WHERE fact_id=? ORDER BY e.at,e.ref")
      .all(id) as unknown as FactEvidence[];
  }

  correctUnderstanding(ref: string, content: string, revision: number) {
    const [level,doc,id] = ref.split("/");
    if (level !== "L2" || (doc !== "user" && doc !== "self") || !id) throw new RangeError();
    if (!content.trim()) return this.layers.apply([{doc,id,op:"retire",baseRevision:revision}]);
    if (doc !== "user") throw new Error("自我理解可撤下，修订需要重新核对实际经历");
    return tx(this.db,()=>{
      const at = new Date().toISOString(), event = randomUUID();
      const source = this.layers.observe({source:"correction",event,at,text:content,author:"user",trust:"user"});
      if (!source) throw new Error("禁止记录");
      const fid = "fact_"+event;
      this.insertFactRowTx({id:fid,text:content,validAt:at,createdAt:at,invalidAt:null,provenance:{source:"correction",trust:"user"},
        inferred:0,supersedes:[],runId:null,kind:"fact",expiresAt:null,archivedAt:null,entities:[],tags:[],sourceIds:[source.slice(3)]});
      return this.layers.apply([{doc,id,op:"edit",content,refs:["L1/"+fid],baseRevision:revision}]);
    });
  }

  forget(ref: string) {
    const status = this.layers.revoke(ref);
    this.embCacheLoaded=false;
    this.embCache.clear();
    this.embIndex=null;
    this.snapshotBaseText=null;
    this.deltaEntities=[];
    this.staticEntityKeys.clear();
    this.deltaEntityKeys.clear();
    return status;
  }

  mobileMemory(input: { action: string; id?: string; category?: string; query?: string; offset?: number;
    version?: string; text?: string; requestId?: string }, timeZone = process.env.TZ || "Asia/Shanghai") {
    const category = (fact: MemoryFact) => {
      if (fact.kind === "profile") return "人";
      if (fact.kind === "preference") return "偏好";
      if (fact.kind === "schedule") return "在跟的事";
      if (fact.kind === "constraint" || fact.tags.includes("习惯")) return "习惯";
      return "其他";
    };
    const record = (fact: MemoryFact) => ({ ...fact, category: category(fact), version: fact.id });
    const batches = () => this.db.prepare(
      "SELECT id,date,undone_at AS undoneAt FROM mobile_dream_batches ORDER BY date DESC, rowid DESC LIMIT 30",
    ).all();
    const detail = (id: string) => {
      const fact = this.getFact(id);
      if (!fact) return { status: 404 };
      return { status: 200, data: { ...record(fact), evidence: this.factEvidence(id) } };
    };
    switch (input.action) {
      case "detail": return detail(input.id ?? "");
      case "edit": case "undo": case "correct": case "forget": case "add": case "amend": case "invalidate": case "exclude": {
        const {action,id = "",requestId} = input;
        const text = input.text?.trim();
        const forget = action==="forget" || action==="exclude";
        if ((!id && action!=="add") || (!forget && !["undo","invalidate"].includes(action) && !text) || (text?.length ?? 0)>8000) return { status:400 };
        const ref = !id ? "" : action==="undo" ? "batch/"+id : /^L[012]\//.test(id) ? id : "L1/"+id;
        const content = "用户通过移动端提出" + ({edit:"更正",undo:"撤回整理批次",forget:"遗忘指定经历",exclude:"持续排除指定来源",
          correct:"纠正",amend:"修订",add:"记住",invalidate:"作废"}[action]) + " " + ref + (forget || !text ? "" : "，用户原话："+text);
        return tx(this.db,()=>{
          const key = requestId ?? (action==="undo" ? "undo:"+ref : randomUUID());
          const prior=this.db.prepare("SELECT j.id,j.content FROM journal_requests q JOIN journal_entries j ON j.id=q.entry WHERE q.id=?").get(key);
          const response = (entry:number) => ({status:202,data:{pending:true,journalId:entry,message:"已记入日记，待夜间整理"}});
          if (prior) return prior.content===content ? response(Number(prior.id)) : {status:409};
          if (action==="edit" && (input.version!==id || this.getFact(id)?.invalidAt!==null)) return {status:409};
          if (action==="undo" && !this.db.prepare("SELECT 1 FROM mobile_dream_batches WHERE id=?").get(id)) return {status:404};
          const now=new Date();
          const source=this.layers.observe({source:"mobile",event:key,at:now.toISOString(),author:"user",trust:"user",text:content});
          if (!source) throw new Error("来源不可用");
          const {id:entry}=this.appendJournal(content,[source,ref].filter(Boolean),timeZone,now);
          this.db.prepare("INSERT INTO journal_requests VALUES(?,?)").run(key,entry);
          return response(entry);
        });
      }
      case "export": {
        const rows = this.db.prepare("SELECT * FROM facts ORDER BY rid").all() as unknown as FactRow[];
        return { status: 200, data: { facts: this.hydrateMany(rows).map(fact => ({
          ...record(fact), evidence: this.factEvidence(fact.id),
        })), batches: batches() } };
      }
      case "summary":
      case "list": {
        const facts = this.listActiveFacts().reverse();
        if (input.action === "summary") {
          const counts: Record<string, number> = {};
          for (const fact of facts) counts[category(fact)] = (counts[category(fact)] ?? 0) + 1;
          return { status: 200, data: { count: facts.length, categories: counts, batches: batches() } };
        }
        const query = input.query?.trim().toLocaleLowerCase();
        const filtered = facts.filter(fact =>
          (!input.category || category(fact) === input.category) &&
          (!query || fact.text.toLocaleLowerCase().includes(query) ||
            fact.entities.some(entity => entity.toLocaleLowerCase().includes(query))));
        const offset = Math.max(0, input.offset ?? 0);
        return { status: 200, data: { items: filtered.slice(offset, offset + 25).map(record),
          next: filtered.length > offset + 25 ? offset + 25 : null } };
      }
      default: return { status: 400 };
    }
  }

  private saveMobileDream(id: string, date: string, added: string[], closed: string[]) {
    if (added.length === 0 && closed.length === 0) return;
    const ids = [...new Set([...added, ...closed])];
    const read = this.db.prepare("SELECT invalid_at,invalidated_by,invalid_reason FROM facts WHERE id=?");
    const changes = ids.map(fact => ({ id: fact, added: added.includes(fact), after: read.get(fact) }));
    this.db.prepare("INSERT INTO mobile_dream_batches (id,date,changes) VALUES (?,?,?)")
      .run(id, date, JSON.stringify(changes));
  }

  listNegatives(): { id: string; text: string; source: string; createdAt: string }[] {
    return this.db.prepare("SELECT id,text,source,created_at AS createdAt FROM negatives ORDER BY created_at DESC")
      .all() as ReturnType<PaMemory["listNegatives"]>;
  }

  private async negativeEmbeddings(texts: string[]): Promise<Float32Array[]> {
    if (!texts.length || !this.embedder || !this.db.prepare("SELECT 1 FROM negatives WHERE embedding IS NOT NULL LIMIT 1").get()) return [];
    return this.embedder.embed(texts);
  }

  async negativeEmbedding(text: string): Promise<Float32Array | undefined> {
    return (await this.negativeEmbeddings([text]))[0];
  }

  matchesNegative(text: string, vector?: Float32Array, rows?: { text: string; embedding: Uint8Array | null }[]): boolean {
    const normalized = normalizeQuote(text);
    const grams = contentGrams(text);
    const negatives = rows ?? this.db.prepare("SELECT text,embedding FROM negatives").all() as { text: string; embedding: Uint8Array | null }[];
    return negatives.some(n => {
      const negative = normalizeQuote(n.text);
      if (negative && (normalized.includes(negative) || jaccard(grams, contentGrams(n.text)) >= 0.8)) return true;
      if (!vector || !n.embedding) return false;
      const stored = decodeFloat32(n.embedding);
      return stored.length === vector.length && cosineSimilarity(vector, stored) >= 0.94;
    });
  }

  async mayRemember(texts: string[]) {
    if (texts.some(t => this.matchesNegative(t))) return false;
    const vectors = await this.negativeEmbeddings(texts);
    return !texts.some((t, i) => this.matchesNegative(t, vectors[i]));
  }

  async journalWrite(content: string, refs: string[], timeZone: string, signal?: AbortSignal, beforeWrite?: () => void) {
    content = content.trim();
    if (!content) return { ok: false, error: "日记内容为空。" };
    const blocked = (vector?: Float32Array) => this.matchesNegative(content, vector) || refs.some(ref => this.matchesNegative(ref));
    if (blocked()) return { ok: false, error: "匹配了用户的别记要求。" };
    const vector = await this.negativeEmbedding(content);
    signal?.throwIfAborted();
    if (blocked(vector)) return { ok: false, error: "匹配了用户的别记要求。" };
    beforeWrite?.();
    return this.appendJournal(content,refs,timeZone,new Date());
  }

  private appendJournal(content:string,refs:string[],timeZone:string,now:Date) {
    const date = localDate(now, timeZone);
    const timestamp = now.toISOString();
    const row = this.db.prepare("INSERT INTO journal_entries(day,ts,content,refs) VALUES (?,?,?,?)")
      .run(date, timestamp, content, JSON.stringify(refs));
    return { ok: true, id: Number(row.lastInsertRowid), date, timestamp, message:"已记入日记，待夜间整理" };
  }

  journalRange(after: number, through: number, page = 1) {
    const size = 20;
    const count = this.db.prepare("SELECT count(*) total FROM journal_entries WHERE id>? AND id<=?").get(after, through) ?? invariantFailure("Expected this.db.prepare");
    const pages = Math.max(1, Math.ceil(Number(count.total) / size));
    if (!Number.isInteger(page) || page < 1 || page > pages) throw new RangeError("日记页码超出范围");
    const rows = this.db.prepare("SELECT id,day,ts timestamp,content,refs FROM journal_entries WHERE id>? AND id<=? ORDER BY id LIMIT ? OFFSET ?")
      .all(after, through, size, (page - 1) * size) as (Omit<JournalEntry, "refs"> & { day: string; refs: string })[];
    const entries = rows.map(r => ({ ...r, refs: JSON.parse(r.refs) as string[] }))
      .filter(r => !this.matchesNegative(r.content) &&
        !r.refs.some(ref => this.layers.hiddenJournalRef(ref, r.timestamp) || this.matchesNegative(ref)));
    return { page: page + "/" + pages, entries, end: Number(rows.at(-1)?.id ?? after) };
  }

  async journalRead(timeZone: string, date = localDate(new Date(), timeZone), heartbeatOnly = false) {
    if (!/^\d{4}-\d{2}-\d{2}$/.test(date) || !Number.isFinite(Date.parse(date)) || new Date(date).toISOString().slice(0, 10) !== date) {
      return { ok: false, error: "请按 YYYY-MM-DD 填写有效的日期。" };
    }
    const rows = this.db.prepare("SELECT id,ts AS timestamp,content,refs FROM journal_entries WHERE day=? ORDER BY id")
      .all(date) as (Omit<JournalEntry, "refs"> & { refs: string })[];
    const visible = (entry: JournalEntry, vector?: Float32Array) =>
      !entry.refs.some(ref=>this.layers.hiddenJournalRef(ref,entry.timestamp)) && !this.matchesNegative(entry.content, vector) && !entry.refs.some(r => this.matchesNegative(r));
    const entries = rows.map(row => ({ ...row, refs: JSON.parse(row.refs) as string[] }))
      .filter(e => (!heartbeatOnly || e.refs.some(r => r.startsWith("heartbeat:"))) && visible(e));
    // A user may have opted out after writing. Exclude exact matches before sending anything to the embedder.
    const vectors = await this.negativeEmbeddings(entries.map(e => e.content));
    return { ok: true, date, entries: entries.filter((e, i) => visible(e, vectors[i])) };
  }

  /** Local snapshot. Recheck reflection visibility before passing a saved note to an agent. */
  getDreamNote(date: string): DreamNote | undefined {
    const row = this.db.prepare("SELECT json FROM dream_notes WHERE date=?").get(date) as { json: string } | undefined;
    if (!row) return;
    const note: DreamNote = JSON.parse(row.json);
    this.filterDreamRefs(note);
    if (note.reflection && this.matchesNegative(note.reflection)) delete note.reflection;
    return note;
  }

  private filterDreamRefs(note: DreamNote, blocked = new Set<string>()) {
    const unavailable = (ref:string) => blocked.has(ref) || this.layers.hidden(ref) || this.layers.hidden(`origin:${ref}`);
    if (note.followups) note.followups = note.followups.filter(f => !f.refs.some(unavailable));
    // Compare complete references so that excluding mail:1 leaves mail:10 intact.
    const refs = note.reflection?.match(/(?:L[012]\/|[\w-]+:)[\w%:@.~/-]+/g);
    if (refs?.some(ref=>unavailable(ref) || (/[.:]$/.test(ref) && unavailable(ref.replace(/[.:]+$/,""))))) delete note.reflection;
  }

  async visibleDreamNote(note: DreamNote): Promise<DreamNote> {
    const { reflection, ...rest } = note;
    if (!reflection || this.matchesNegative(reflection)) return rest;
    const vector = await this.negativeEmbedding(reflection).catch(error => {
      this.onDegrade?.("reflection_negative_embedder", error);
      return null;
    });
    return vector === null || this.matchesNegative(reflection, vector) ? rest : note;
  }

  saveDreamNote(note: DreamNote): void {
    this.db.prepare("INSERT INTO dream_notes(date,json) VALUES(?,?)").run(note.date, JSON.stringify(note));
  }

  getDreamCheckpoint(): string | undefined {
    const row = this.db.prepare("SELECT value FROM meta_snapshots WHERE key='tool_dream_checkpoint'").get() as { value: string } | undefined;
    return row?.value;
  }

  clearDreamStaging(before: string, timeZone: string): void {
    const remove = this.db.prepare("DELETE FROM staging_notes WHERE id=?");
    const rows = this.db.prepare("SELECT id, ts FROM staging_notes").all() as { id: number; ts: string }[];
    for (const row of rows) if (Number.isFinite(Date.parse(row.ts)) && localDate(new Date(row.ts), timeZone) < before) remove.run(row.id);
  }

  commitToolDream(note: DreamNote, proposals: readonly AcceptedDreamProposal[], now: Date, _before: string,
    checkpoint: string, _timeZone: string, edits: Edit[] = [], base?: Versions, cut?: CycleCut, exclusions:Exclusion[]=[]): void {
    const at = now.toISOString();
    tx(this.db, () => {
      const current = this.layers.versions();
      if (base && (base.user !== current.user || base.self !== current.self || base.revocation !== current.revocation)) throw new Error("整理期间记忆已变化");
      if (this.getDreamNote(note.date)) throw new Error("当晚已提交");
      const removal = this.layers.exclusionPlan(exclusions);
      const blocked = new Set([...removal.raw].map(id=>"L0/"+id));
      for (const id of removal.raw) {
        for (const log of this.db.prepare("SELECT ref FROM episode_logs WHERE id=?").iterate(id)) blocked.add(String(log.ref));
        const source = this.db.prepare("SELECT daylog,origin FROM raw_episodes WHERE id=?").get(id);
        if (source?.daylog) blocked.add(String(source.daylog));
        if (String(source?.origin).startsWith("daylog:")) blocked.add(String(source?.origin));
      }
      // Exclusions and edits belong to the same revision of each document.
      const changedDocs = new Set<Doc>();
      this.layers.remove(removal, changedDocs);
      for (const id of removal.facts) this.deleteCachedEmb(id);
      const dropped = new Set(removal.facts);
      const added: string[] = [], closed: string[] = [];
      const insertEvidence = this.db.prepare("INSERT OR IGNORE INTO fact_evidence(fact_id,ref,quote,at,start_pos,end_pos) VALUES(?,?,?,?,?,?)");
      for (const p of proposals) {
        if (p.evidence.some(e=>blocked.has(e.ref) || this.layers.excluded(e.ref,e.at,removal)) ||
          p.targets.some(t=>dropped.has(t.id))) {
          if (p.op !== "invalidate") dropped.add(p.id);
          continue;
        }
        for (const prior of p.targets) {
          if (this.getFact(prior.id)?.invalidAt !== null) throw new Error("整理期间目标记忆已改变。");
        }
        if (p.op !== "invalidate" && this.matchesNegative(p.text, p.vector)) throw new Error("整理期间别记记录已改变。");
        if (p.op === "invalidate") {
          this.db.prepare("UPDATE facts SET invalid_at=?, invalid_reason=? WHERE id=?").run(at, p.text, p.id);
          this.deleteCachedEmb(p.id);
          closed.push(p.id);
        } else {
          const prior = p.targets[0];
          const { entities, tags } = normalizeEntityTagSplit(p.entities ?? prior?.entities ?? [], p.tags ?? prior?.tags ?? []);
          this.insertFactRowTx({
            id: p.id, text: p.text, validAt: at, createdAt: at, invalidAt: null,
            provenance: { source: "dreaming", trust: p.trust, ref: p.evidence[0]?.ref },
            inferred: 0, supersedes: p.targets.map(f => f.id), runId: null,
            kind: p.kind ?? prior?.kind ?? "fact", expiresAt: null, archivedAt: null,
            entities, tags, subject: p.subject ?? prior?.subject, aspect: p.aspect ?? prior?.aspect,
            saidAt: p.saidAt, sourceIds: p.evidence.map(e => e.ref),
          });
          added.push(p.id);
          closed.push(...p.targets.map(fact => fact.id));
        }
        if (!p.evidence.length) throw new Error("L1 缺少证据");
        for (const e of p.evidence) {
          // A proposal may mix actors. Its strongest source must never relabel another speaker.
          const trust = e.trust ?? p.trust;
          let id = e.ref.startsWith("L0/") ? e.ref.slice(3) : this.db.prepare("SELECT id FROM raw_episodes WHERE (daylog=? OR (origin=? AND ts=?)) AND trust=? AND instr(text,?)>0 LIMIT 1").get(e.ref,e.ref,e.at,trust,e.quote)?.id;
          if (!id && !/^L[012]\//.test(e.ref)) id = this.layers.observe({source:"verified", event:randomUUID(),
            at:e.at, text:e.quote,author:this.layers.evidenceSource(e.ref,trust).author,trust,origin:e.ref})?.slice(3);
          const row = id && this.db.prepare("SELECT text FROM raw_episodes WHERE id=?").get(id);
          if (!row) throw new Error("证据已撤回");
          const text = String(row.text), start = text.indexOf(e.quote);
          if (start < 0) throw new Error("原文引用不匹配");
          insertEvidence.run(p.id,String(id),e.quote,e.at,start,start+e.quote.length);
        }
      }
      const keep = (f:{factId:string}) => !dropped.has(f.factId);
      note.added = note.added.filter(keep);
      note.changed = note.changed.filter(keep);
      note.invalidated = note.invalidated.filter(item=>keep(item) && closed.includes(item.factId));
      note.questions = note.questions.filter(q=>!q.about.some(id=>dropped.has(id.replace(/^L1\//,""))));
      const noteRefs = new Set([...blocked,...removal.events.values(),...[...dropped].map(id=>`L1/${id}`)]);
      this.filterDreamRefs(note,noteRefs);
      note.versions = this.layers.apply(edits.filter(e=>!e.refs?.some(ref=>dropped.has(ref.slice(3))) &&
        (e.op==="add" || this.layers.entries(e.doc,e.id,true).some(row=>row.status==="active"))),new Set(closed), changedDocs);
      this.db.prepare("INSERT INTO dream_versions VALUES(?,?)").run(note.date,JSON.stringify(note.versions));
      this.layers.commitCycle(note.date,cut ?? this.layers.cycle(),note.reflection);
      this.saveDreamNote(note);
      this.saveMobileDream(`tool:${note.date}`, note.date, added, closed);
      this.db.prepare("INSERT OR REPLACE INTO meta_snapshots(key,value,updated_at) VALUES('tool_dream_checkpoint',?,?)").run(checkpoint, at);

    });
    this.archiveExpiredFacts(now, 14);
    this.rebuildDailyEntitySnapshot(now);
  }

  /**
   * The versions each fact directly replaced (newest first, at most `perFact`), so recall can show "what it was before"
   * next to the current version instead of leaving that to a separate history search.
   */
  previousVersions(ids: string[], perFact = 2): Map<string, MemoryFact[]> {
    const out = new Map<string, MemoryFact[]>();
    const uniq = [...new Set(ids)];
    if (uniq.length === 0) return out;
    const rows = this.db
      .prepare(
        `SELECT rid, id, text, valid_at, invalid_at, created_at, provenance, inferred, kind, expires_at, archived_at, rescued_count, last_recalled_at, subject, aspect, said_at, invalidated_by
         FROM facts WHERE invalidated_by IN (${uniq.map(() => "?").join(",")}) AND invalid_reason = 'superseded'
         ORDER BY invalid_at DESC, rid DESC`,
      )
      .all(...uniq) as unknown as Array<FactRow & { invalidated_by: string }>;
    const facts = this.hydrateMany(rows);
    rows.forEach((r, i) => {
      const list = out.get(r.invalidated_by) ?? [];
      if (list.length < perFact) list.push(facts[i]);
      out.set(r.invalidated_by, list);
    });
    return out;
  }

  /** Subject/aspect names of live keyed facts, most recently written first (what Stage 1 should reuse). */
  listKnownKeys(limit = 300): Array<{ subject: string; aspect: string }> {
    return this.db
      .prepare(
        `SELECT subject, aspect FROM facts
         WHERE fact_key IS NOT NULL AND invalid_at IS NULL AND archived_at IS NULL
         GROUP BY fact_key ORDER BY MAX(created_at) DESC LIMIT ?`,
      )
      .all(limit) as unknown as Array<{ subject: string; aspect: string }>;
  }

  /** Live facts per fact key. */
  private activeFactsByKey(keys: string[]): Map<string, MemoryFact[]> {
    const out = new Map<string, MemoryFact[]>();
    const uniq = [...new Set(keys)];
    if (uniq.length === 0) return out;
    const rows = this.db
      .prepare(
        `SELECT rid, id, text, valid_at, invalid_at, created_at, provenance, inferred, kind, expires_at, archived_at, rescued_count, last_recalled_at, subject, aspect, said_at, fact_key
         FROM facts WHERE fact_key IN (${uniq.map(() => "?").join(",")}) AND invalid_at IS NULL AND archived_at IS NULL
         ORDER BY created_at ASC`,
      )
      .all(...uniq) as unknown as Array<FactRow & { fact_key: string }>;
    const facts = this.hydrateMany(rows);
    rows.forEach((r, i) => {
      const list = out.get(r.fact_key) ?? [];
      list.push(facts[i]);
      out.set(r.fact_key, list);
    });
    return out;
  }

  listActiveFacts(opts?: { includeArchived?: boolean }): MemoryFact[] {
    const where = opts?.includeArchived ? "invalid_at IS NULL" : "invalid_at IS NULL AND archived_at IS NULL";
    const rows = this.db
      .prepare(
        `SELECT rid, id, text, valid_at, invalid_at, created_at, provenance, inferred, kind, expires_at, archived_at, rescued_count, last_recalled_at, subject, aspect, said_at
         FROM facts WHERE ${where} ORDER BY valid_at ASC, id ASC`,
      )
      .all() as unknown as FactRow[];
    return this.hydrateMany(rows);
  }

  /** Embed facts matching scope (default active non-archived) that lack a stored embedding for the current model. */
  /** Query-side embeddings: the embedder's embedQuery when it has one (instruction-tuned models), else embed. */
  private embedQueries(texts: string[]): Promise<Float32Array[]> {
    const e = this.embedder ?? invariantFailure("Expected this.embedder");
    return e.embedQuery ? e.embedQuery(texts) : e.embed(texts);
  }

  async syncEmbeddings(scope?: ScopeFilter): Promise<number> {
    if (!this.embedder) return 0;
    const model = this.embedder.model;
    const scopeCond = this.scopeSql(scope, "f");
    const missing = this.db
      .prepare(
        `SELECT f.id, f.text, f.invalid_at, f.archived_at FROM facts f
         LEFT JOIN fact_embeddings e ON e.fact_id = f.id AND e.model = ?
         WHERE ${scopeCond} AND e.fact_id IS NULL`,
      )
      .all(model) as unknown as Array<{ id: string; text: string; invalid_at: string | null; archived_at: string | null }>;

    if (missing.length === 0) return 0;

    // Bulk load entities for missing facts in chunks (avoid N+1 queries)
    const entMap = this.fetchEntityMap(missing.map((m) => m.id));
    const textsToEmbed = missing.map((m) => {
      const ents = entMap.get(m.id) ?? [];
      return ents.length > 0 ? `${m.text}（相关：${ents.join("、")}）` : m.text;
    });

    const epoch = this.layers.versions().revocation;
    const vectors = await this.embedder.embed(textsToEmbed);
    if (epoch !== this.layers.versions().revocation) return 0;
    tx(this.db, () => {
      const stmt = this.db.prepare("INSERT OR REPLACE INTO fact_embeddings (fact_id, model, dim, vec) VALUES (?, ?, ?, ?)");
      for (let i = 0; i < missing.length; i++) {
        const v = vectors[i];
        const m = missing[i];
        stmt.run(m.id, model, v.length, encodeFloat32(v));
        if (this.embCacheLoaded && this.embCacheModel === model && m.invalid_at === null && m.archived_at === null) {
          this.setCachedEmb(m.id, v);
        }
      }
    });
    return missing.length;
  }

  /** Add a same-day append-only staging note (rejects external trust & trivial/empty content). */
  addStagingNote(input: AddStagingNoteInput): StagingNote | null {
    if (input.trust === "external" || input.source === MEMORY_RECALL_SOURCE) return null;
    const clean = sanitizeStagingText(input.text);
    if (!clean) return null;
    if (clean.length > this.maxStagingChars) return null;

    const ts = input.ts ?? new Date().toISOString();
    const trust: Trust = input.trust ?? "user";

    let insertedId = 0;
    tx(this.db, () => {
      const existing = this.db
        .prepare("SELECT id, length(text) AS len FROM staging_notes ORDER BY id ASC")
        .all() as unknown as Array<{ id: number; len: number }>;
      let total = existing.reduce((s, r) => s + r.len, 0);
      const delStmt = this.db.prepare("DELETE FROM staging_notes WHERE id = ?");
      for (const row of existing) {
        if (total + clean.length <= this.maxStagingChars) break;
        delStmt.run(row.id);
        total -= row.len;
      }
      const res = this.db
        .prepare("INSERT INTO staging_notes (session_id, ts, trust, text) VALUES (?, ?, ?, ?)")
        .run(input.sessionId, ts, trust, clean);
      insertedId = Number(res.lastInsertRowid);
    });

    return { id: insertedId, sessionId: input.sessionId, ts, trust, text: clean };
  }

  listStagingNotes(): StagingNote[] {
    const rows = this.db
      .prepare("SELECT id, session_id, ts, trust, text FROM staging_notes ORDER BY id ASC")
      .all() as unknown as Array<{ id: number; session_id: string; ts: string; trust: Trust; text: string }>;
    return rows.map((r) => ({
      id: r.id,
      sessionId: r.session_id,
      ts: r.ts,
      trust: r.trust,
      text: r.text,
    }));
  }

  clearStagingNotes(): number {
    const res = this.db.prepare("DELETE FROM staging_notes").run();
    return Number(res.changes);
  }

  formatStagingNotesForPlanner(notes?: StagingNote[]): string {
    const list = notes ?? this.listStagingNotes();
    if (list.length === 0) return "";
    return list
      .map((n) => {
        const tm = n.ts.length >= 16 ? n.ts.slice(11, 16) : n.ts.slice(0, 10);
        return `- [#${n.id}] (${tm}) ${n.text}`;
      })
      .join("\n");
  }

  /**
   * Archive expired L1 schedule facts into L2 (archived_at = now) without deleting them.
   */
  archiveExpiredFacts(now = new Date(), graceDays = 14): number {
    const cutoff = new Date(now.getTime() - graceDays * 86400_000).toISOString();
    const nowIso = now.toISOString();
    const rows = this.db
      .prepare(
        `SELECT id FROM facts
         WHERE invalid_at IS NULL AND archived_at IS NULL
           AND expires_at IS NOT NULL AND expires_at < ?`,
      )
      .all(cutoff) as unknown as Array<{ id: string }>;
    if (rows.length === 0) return 0;

    tx(this.db, () => {
      const stmt = this.db.prepare("UPDATE facts SET archived_at = ? WHERE id = ? AND archived_at IS NULL");
      for (const r of rows) {
        stmt.run(nowIso, r.id);
        this.deleteCachedEmb(r.id);
      }
    });
    return rows.length;
  }

  /**
   * Rebuild and persist the frozen daily 2-layer entity snapshot.
   * Caps static system directory at maxStaticEntities, prioritizing core profile/preference/constraint entities.
   */
  rebuildDailyEntitySnapshot(now = new Date()): string {
    const rows = this.db
      .prepare(
        `SELECT f.id AS fact_id, f.kind AS kind, f.rescued_count AS rescued_count, fe.entity AS entity, fe.entity_key AS entity_key, ft.tag AS tag
         FROM facts f
         JOIN fact_entities fe ON fe.fact_id = f.id
         LEFT JOIN fact_tags ft ON ft.fact_id = f.id
         WHERE f.invalid_at IS NULL AND f.archived_at IS NULL`,
      )
      .all() as unknown as Array<{
        fact_id: string;
        kind: string | null;
        rescued_count: number | null;
        entity: string;
        entity_key: string;
        tag: string | null;
      }>;

    interface EntMeta {
      entity: string;
      entityKey: string;
      tags: Set<string>;
      isCore: boolean;
      rescuedSum: number;
      factIds: Set<string>;
    }
    const byKey = new Map<string, EntMeta>();

    for (const r of rows) {
      if (isValueLikeEntity(r.entity)) continue;
      let meta = byKey.get(r.entity_key);
      if (!meta) {
        meta = {
          entity: r.entity,
          entityKey: r.entity_key,
          tags: new Set<string>(),
          isCore: false,
          rescuedSum: 0,
          factIds: new Set<string>(),
        };
        byKey.set(r.entity_key, meta);
      }
      if (!meta.factIds.has(r.fact_id)) {
        meta.factIds.add(r.fact_id);
        meta.rescuedSum += r.rescued_count ?? 0;
      }
      const tag = r.tag ?? "general";
      meta.tags.add(tag);
      if (CORE_KINDS.has(r.kind ?? "fact") || CORE_TAGS.has(tag)) {
        meta.isCore = true;
      }
    }

    this.totalActiveEntityCount = byKey.size;
    let selected: EntMeta[];
    if (byKey.size <= this.maxStaticEntities) {
      selected = [...byKey.values()];
    } else {
      selected = [...byKey.values()]
        .sort((a, b) => {
          const ar = a.rescuedSum > 0;
          const br = b.rescuedSum > 0;
          if (ar !== br) return ar ? -1 : 1;
          if (a.isCore !== b.isCore) return a.isCore ? -1 : 1;
          if (a.rescuedSum !== b.rescuedSum) return b.rescuedSum - a.rescuedSum;
          const fd = b.factIds.size - a.factIds.size;
          if (fd !== 0) return fd;
          return a.entityKey.localeCompare(b.entityKey);
        })
        .slice(0, this.maxStaticEntities);
    }

    this.staticEntityKeys = new Set(selected.map((m) => m.entityKey));
    const byTag = new Map<string, Set<string>>();
    for (const m of selected) {
      const tags = m.tags.size > 0 ? [...m.tags] : ["general"];
      for (const tag of tags) {
        let set = byTag.get(tag);
        if (!set) {
          set = new Set<string>();
          byTag.set(tag, set);
        }
        set.add(m.entity);
      }
    }

    const lines: string[] = [];
    for (const tag of [...byTag.keys()].sort()) {
      const ents = [...(byTag.get(tag) ?? invariantFailure("Expected byTag.get"))].sort();
      if (ents.length > 0) lines.push(`[${tag}] ${ents.join("、")}`);
    }
    const text = lines.join("\n");
    this.snapshotBaseText = text;
    this.deltaEntities = [];
    this.deltaEntityKeys.clear();

    const nowIso = now.toISOString();
    tx(this.db, () => {
      this.db
        .prepare("INSERT OR REPLACE INTO meta_snapshots (key, value, updated_at) VALUES (?, ?, ?)")
        .run(
          SNAPSHOT_KEY,
          JSON.stringify({
            text,
            staticKeys: [...this.staticEntityKeys],
            totalActiveEntityCount: this.totalActiveEntityCount,
          }),
          nowIso,
        );
      this.db.prepare("DELETE FROM meta_snapshots WHERE key = ?").run(DELTA_KEY);
    });

    return text;
  }

  /**
   * Return deterministic frozen daily 2-layer tree index + optional append-only [今日变更] delta.
   */
  buildEntityIndex(): string {
    this.ensureSnapshotLoaded();
    if (!this.snapshotBaseText) return this.deltaEntities.length > 0 ? `[今日变更] ${this.deltaEntities.join("、")}` : "";
    if (this.deltaEntities.length === 0) return this.snapshotBaseText;
    return `${this.snapshotBaseText}\n[今日变更] ${this.deltaEntities.join("、")}`;
  }

  /**
   * Off-directory long-tail candidates for the planner (user side only, never in the cached prefix).
   * Three lanes so implicit questions are covered, not just literal mentions:
   * literal entity mention (boundary-checked) > lexical scan (digits stripped, so dates do not
   * flood it) interleaved with query-embedding nearest facts. Only facts that carry at least one
   * entity outside the static directory are kept.
   */
  async findTailHints(
    query: string,
    limit = 8,
    scope?: ScopeFilter,
  ): Promise<{ entities: string[]; facts: MemoryFact[] }> {
    const { entities, facts } = await this.findTailHintsInternal(query, limit, scope);
    return { entities, facts };
  }

  private async findTailHintsInternal(
    query: string,
    limit = 8,
    scope?: ScopeFilter,
  ): Promise<{ entities: string[]; facts: MemoryFact[]; queryVec: Float32Array | null }> {
    this.ensureSnapshotLoaded();
    const includeHistory = Boolean(scope?.includeInvalidated || scope?.includeArchived);
    if (this.totalActiveEntityCount <= this.maxStaticEntities && !includeHistory) {
      return { entities: [], facts: [], queryVec: null };
    }
    const isOffDir = (e: string): boolean => {
      if (isValueLikeEntity(e)) return false;
      const k = normKey(e);
      return includeHistory || !(this.staticEntityKeys.has(k) || this.deltaEntityKeys.has(k));
    };

    const literal = this.findLiteralEntityFacts(query, scope);
    const lexQuery = query.replace(/\d+/g, " ");
    const lexical = this.lexicalSearch(lexQuery, null, 12, scope).map((x) => x.fact);
    let vector: MemoryFact[] = [];
    let queryVec: Float32Array | null = null;
    if (this.embedder) {
      try {
        await this.syncEmbeddings(scope);
        const vecRes = await this.vectorSearchWithVec(
          query,
          null,
          Math.max(limit * 3, 24),
          this.defaultVectorFloor,
          scope,
        );
        queryVec = vecRes.queryVec;
        vector = vecRes.hits.map((x) => x.fact);
      } catch {
        /* degrade to literal + lexical hints */
      }
    }

    const facts: MemoryFact[] = [];
    const seen = new Set<string>();
    const push = (f: MemoryFact | undefined): void => {
      if (!f || facts.length >= limit || seen.has(f.id) || !f.entities.some(isOffDir)) return;
      seen.add(f.id);
      facts.push(f);
    };
    literal.forEach(push);
    for (let i = 0; i < Math.max(lexical.length, vector.length); i++) {
      push(lexical[i]);
      push(vector[i]);
    }
    const entities = [...new Set(facts.flatMap((f) => f.entities.filter(isOffDir)))];
    return { entities, facts, queryVec };
  }

  /** Back-compat sync variant: literal + lexical lanes only, entity names only. */
  findTailEntityHints(query: string, limit = 15, scope?: ScopeFilter): string[] {
    this.ensureSnapshotLoaded();
    const includeHistory = Boolean(scope?.includeInvalidated || scope?.includeArchived);
    if (this.totalActiveEntityCount <= this.maxStaticEntities && !includeHistory) return [];
    const facts = [
      ...this.findLiteralEntityFacts(query, scope),
      ...this.lexicalSearch(query.replace(/\d+/g, " "), null, 12, scope).map((x) => x.fact),
    ];
    const out: string[] = [];
    const seenKeys = new Set<string>();
    for (const f of facts) {
      for (const ent of f.entities) {
        if (isValueLikeEntity(ent)) continue;
        const k = normKey(ent);
        if (seenKeys.has(k)) continue;
        if (!includeHistory && (this.staticEntityKeys.has(k) || this.deltaEntityKeys.has(k))) continue;
        seenKeys.add(k);
        out.push(ent);
        if (out.length >= limit) return out;
      }
    }
    return out;
  }

  /** Live facts whose (rare, boundary-checked) entity name appears verbatim in the query. */
  private findLiteralEntityFacts(query: string, scope?: ScopeFilter): MemoryFact[] {
    const q = normKey(query);
    const rows = this.db
      .prepare(
        `SELECT fe.entity AS entity, fe.entity_key AS k, f.id AS id
         FROM fact_entities fe JOIN facts f ON f.id = fe.fact_id
         WHERE ${this.scopeSql(scope, "f")}`,
      )
      .all() as unknown as Array<{ entity: string; k: string; id: string }>;
    const byKey = new Map<string, { entity: string; ids: Set<string> }>();
    for (const r of rows) {
      if ([...r.k].length < 2 || isValueLikeEntity(r.entity) || !q.includes(r.k)) continue;
      let m = byKey.get(r.k);
      if (!m) { m = { entity: r.entity, ids: new Set() }; byKey.set(r.k, m); }
      m.ids.add(r.id);
    }
    const ids: string[] = [];
    const ranked = [...byKey.entries()]
      .filter(([k, m]) => m.ids.size <= MAX_ANCHOR_DF && this.anchorStandsAlone(q, k))
      .sort((a, b) => [...b[0]].length - [...a[0]].length);
    for (const [, m] of ranked) for (const id of m.ids) if (!ids.includes(id)) ids.push(id);
    const map = this.getFactsMap(ids);
    return ids.map((id) => map.get(id)).filter((f): f is MemoryFact => Boolean(f && this.passesScope(f, scope)));
  }

  /**
   * Retrieve relevant active long-term facts (and cross-session staging notes when planned).
   * Always returns [] for trivial acknowledgements / chitchat with zero remote API calls.
   */
  async recall(query: string, opts: RecallOptions = {}): Promise<RecallHit[]> {
    if (isTrivialQuery(query)) return [];
    const limit = opts.limit ?? 5;
    const requestedMode =
      opts.mode ??
      (this.planner && this.embedder && this.reranker
        ? "planned_hybrid_rerank"
        : this.embedder && this.reranker
          ? "hybrid_rerank"
          : this.embedder
            ? "hybrid"
            : "lexical");
    const rerankThreshold = opts.rerankThreshold ?? this.defaultRerankThreshold;
    const vectorFloor = opts.vectorFloor ?? this.defaultVectorFloor;
    const tagFilter = opts.tags?.length ? new Set(opts.tags.map(normKey)) : null;
    const scope: ScopeFilter = {
      includeInvalidated: opts.includeInvalidated,
      includeArchived: opts.includeArchived,
    };

    // Level 1: planned_hybrid_rerank -> degrades to hybrid_rerank if planner/remote fails
    let effectiveMode = requestedMode;
    if (effectiveMode === "planned_hybrid_rerank" && this.planner && this.embedder && this.reranker) {
      try {
        const { hits } = await this.recallPlanned(query, {
          limit,
          tagFilter,
          rerankThreshold,
          vectorFloor,
          sessionId: opts.sessionId,
          scope,
        });
        return hits;
      } catch (err) {
        this.onDegrade?.("planner", err);
        effectiveMode = "hybrid_rerank";
      }
    }

    return this.recallSingleShot(query, {
      limit,
      mode: effectiveMode === "planned_hybrid_rerank" ? "hybrid_rerank" : effectiveMode,
      tagFilter,
      rerankThreshold,
      vectorFloor,
      explicitRerankThreshold: opts.rerankThreshold,
      scope,
    });
  }

  /**
   * Public helper to inspect both the generated QueryPlan and recalled hits for diagnostics/eval.
   */
  async recallWithPlan(
    query: string,
    opts: Omit<RecallOptions, "mode"> = {},
  ): Promise<{ plan: QueryPlan; hits: RecallHit[] }> {
    if (isTrivialQuery(query)) return { plan: { needMemory: false, directions: [] }, hits: [] };
    if (!this.planner || !this.embedder || !this.reranker) {
      const hits = await this.recall(query, { ...opts, mode: "hybrid_rerank" });
      return { plan: { needMemory: true, directions: [query] }, hits };
    }
    const tagFilter = opts.tags?.length ? new Set(opts.tags.map(normKey)) : null;
    const scope: ScopeFilter = {
      includeInvalidated: opts.includeInvalidated,
      includeArchived: opts.includeArchived,
    };
    try {
      return await this.recallPlanned(query, {
        limit: opts.limit ?? 6,
        tagFilter,
        rerankThreshold: opts.rerankThreshold ?? this.defaultRerankThreshold,
        vectorFloor: opts.vectorFloor ?? this.defaultVectorFloor,
        sessionId: opts.sessionId,
        scope,
      });
    } catch (err) {
      this.onDegrade?.("planner", err);
      const hits = await this.recallSingleShot(query, {
        limit: opts.limit ?? 6,
        mode: "hybrid_rerank",
        tagFilter,
        rerankThreshold: opts.rerankThreshold ?? this.defaultRerankThreshold,
        vectorFloor: opts.vectorFloor ?? this.defaultVectorFloor,
        explicitRerankThreshold: opts.rerankThreshold,
        scope,
      });
      return { plan: { needMemory: true, directions: [query] }, hits };
    }
  }

  private async recallSingleShot(
    query: string,
    cfg: {
      limit: number;
      mode: "lexical" | "hybrid" | "hybrid_rerank";
      tagFilter: Set<string> | null;
      rerankThreshold: number;
      vectorFloor: number;
      explicitRerankThreshold?: number;
      primaryFloorOverride?: number;
      relGap?: number;
      poolLimit?: number;
      scope: ScopeFilter;
      precomputedVec?: Float32Array | null;
      precomputedIndex?: VectorIndex | null;
      skipSync?: boolean;
    },
  ): Promise<RecallHit[]> {
    let mode = cfg.mode;
    const poolLimit = cfg.poolLimit ?? 12;
    const lexRanked = this.lexicalSearch(query, cfg.tagFilter, poolLimit, cfg.scope);

    let vecRanked: Array<{ fact: MemoryFact; score: number }> = [];
    let queryVec: Float32Array | null = cfg.precomputedVec ?? null;
    let vecIndex: VectorIndex | null = cfg.precomputedIndex ?? null;
    if (mode !== "lexical" && this.embedder) {
      try {
        if (!cfg.skipSync) await this.syncEmbeddings(cfg.scope);
        const vecRes = await this.vectorSearchWithVec(
          query,
          cfg.tagFilter,
          poolLimit,
          cfg.vectorFloor,
          cfg.scope,
          queryVec,
          vecIndex,
        );
        vecRanked = vecRes.hits;
        queryVec = vecRes.queryVec;
        vecIndex = vecRes.index;
      } catch (err) {
        this.onDegrade?.("embedder", err);
        mode = "lexical";
      }
    }

    const seedIds = [
      ...lexRanked.slice(0, 3).map((x) => x.fact.id),
      ...vecRanked.slice(0, 3).map((x) => x.fact.id),
    ];
    const hop1Facts = this.expandOneHop(seedIds, cfg.tagFilter, 6, cfg.scope, queryVec, vecIndex);
    const candidates = this.fuseCandidatesRrf(lexRanked, vecRanked, hop1Facts, poolLimit);
    if (candidates.length === 0) return [];
    this.backfillVectorScores(candidates, vecIndex, queryVec);

    if (mode === "lexical") {
      return candidates.filter((c) => c.lexicalScore >= 1).slice(0, cfg.limit);
    }

    if (mode === "hybrid" || !this.reranker) {
      return this.filterHybridFallback(candidates, cfg.vectorFloor, cfg.limit);
    }

    let reranked: Awaited<ReturnType<RerankerPort["rerank"]>>;
    try {
      reranked = await this.reranker.rerank(
        query,
        candidates.map((c) => c.fact.text),
        Math.min(candidates.length, cfg.poolLimit ? poolLimit : 10),
      );
    } catch (err) {
      this.onDegrade?.("reranker", err);
      return this.filterHybridFallback(candidates, cfg.vectorFloor, cfg.limit);
    }

    const fused: Array<{ cand: RecallHit; combined: number; r: number }> = [];
    for (const item of reranked) {
      const cand = candidates[item.index];
      if (!cand) continue;
      cand.rerankScore = item.score;
      const lexBonus = cand.lexicalScore >= 2 ? 0.04 : 0;
      const combined = 0.55 * item.score + 0.45 * cand.vectorScore + lexBonus;
      cand.score = combined;
      fused.push({ cand, combined, r: item.score });
    }
    fused.sort((a, b) => b.combined - a.combined);
    if (fused.length === 0) return [];

    const primaryFloor =
      cfg.primaryFloorOverride !== undefined
        ? cfg.primaryFloorOverride
        : cfg.explicitRerankThreshold !== undefined
          ? cfg.explicitRerankThreshold
          : Math.max(cfg.rerankThreshold, 0.54);
    if (cfg.explicitRerankThreshold === 0) {
      return fused.slice(0, cfg.limit).map((x) => x.cand);
    }

    const top = fused[0];
    if (top.combined < primaryFloor) return [];

    const relGap = cfg.relGap ?? 0.14;
    const kept: RecallHit[] = [top.cand];
    for (const entry of fused.slice(1)) {
      const strongCombined = entry.combined >= primaryFloor && entry.combined >= top.combined - relGap;
      const strongCoConstraint = entry.r >= 0.54 && entry.r >= top.r - 0.11 && entry.cand.vectorScore >= 0.38;
      const strongIndependent = entry.combined >= 0.62 && entry.r >= 0.64 && entry.cand.vectorScore >= 0.5;
      const strongHop1 =
        entry.cand.via.includes("hop1") && entry.combined >= 0.56 && entry.r >= 0.6 && entry.cand.vectorScore >= 0.45;
      if (strongCombined || strongCoConstraint || strongIndependent || strongHop1) {
        kept.push(entry.cand);
      }
      if (kept.length >= cfg.limit) break;
    }
    return kept;
  }

  /**
   * On-demand deep search for iterative Pass@2 recovery:
   * - Bypasses Planner gate entirely and runs relaxed hybrid_rerank across query + subQueries
   * - Optionally spans L2 archived / invalidated facts and same-day staging_notes
   * - Increments rescued_count on returned active facts for access-driven promotion
   */
  async deepSearch(opts: DeepSearchOptions): Promise<RecallHit[]> {
    const q = opts.query.trim();
    if (!q) return [];

    const limit = opts.limit ?? 12;
    const scope: ScopeFilter = {
      includeInvalidated: Boolean(opts.includeHistory),
      includeArchived: Boolean(opts.includeHistory),
    };
    const mode: "lexical" | "hybrid" | "hybrid_rerank" =
      this.embedder && this.reranker ? "hybrid_rerank" : this.embedder ? "hybrid" : "lexical";

    const rawLanes = opts.subQueries?.length
      ? [...opts.subQueries.map((s) => s.trim()).filter(Boolean).slice(0, 5), q]
      : [q];
    const lanes = [...new Set(rawLanes)];

    // Batch-embed all deep-search lanes in one call instead of N separate requests.
    let laneVecs: Array<Float32Array | null> = lanes.map(() => null);
    let sharedIndex: VectorIndex | null = null;
    let effectiveMode = mode;
    if (effectiveMode !== "lexical" && this.embedder) {
      try {
        await this.syncEmbeddings(scope);
        laneVecs = await this.embedQueries(lanes);
        sharedIndex = this.getVectorIndex(this.embedder.model, scope);
      } catch (err) {
        this.onDegrade?.("embedder", err);
        effectiveMode = "lexical";
      }
    }

    const laneResults = await Promise.all(
      lanes.map((lane, idx) =>
        this.recallSingleShot(lane, {
          limit: Math.max(limit, 10),
          mode: effectiveMode,
          tagFilter: null,
          rerankThreshold: 0.35,
          vectorFloor: 0.26,
          primaryFloorOverride: 0.36,
          relGap: 0.28,
          poolLimit: 16,
          scope,
          precomputedVec: laneVecs[idx] ?? null,
          precomputedIndex: sharedIndex,
          skipSync: true,
        }),
      ),
    );

    const stagingHits: RecallHit[] = [];
    if (opts.includeStaging !== false) {
      const notes = this.listStagingNotes();
      const gramsList = lanes.map((l) => buildGrams(l));
      for (const n of notes) {
        if (opts.sessionId && n.sessionId === opts.sessionId) continue;
        let bestSc = 0;
        for (const g of gramsList) {
          const sc = scoreText(n.text, g);
          if (sc > bestSc) bestSc = sc;
        }
        if (bestSc >= 1) {
          stagingHits.push({
            fact: {
              id: `staging_${n.id}`,
              text: n.text,
              validAt: n.ts,
              invalidAt: null,
              createdAt: n.ts,
              provenance: { source: `staging:${n.sessionId}`, trust: n.trust },
              inferred: false,
              entities: [],
              tags: ["today"],
              kind: "episode",
            },
            score: 0.95,
            lexicalScore: bestSc,
            vectorScore: 0,
            rerankScore: null,
            via: ["staging"],
          });
        }
      }
      stagingHits.sort((a, b) => b.lexicalScore - a.lexicalScore);
    }

    // Rank-interleaved round-robin merging prevents one noisy sub-query lane from starving other lanes' top hits.
    const ordered: RecallHit[] = [];
    const seenIndex = new Map<string, number>();
    const maxDepth = Math.max(0, ...laneResults.map((l) => l.length));
    for (let rank = 0; rank < maxDepth; rank++) {
      const tier: RecallHit[] = [];
      for (const laneHits of laneResults) {
        if (rank < laneHits.length) tier.push(laneHits[rank]);
      }
      tier.sort((a, b) => b.score - a.score);
      for (const h of tier) {
        const existingIdx = seenIndex.get(h.fact.id);
        if (existingIdx !== undefined) {
          if (h.score > ordered[existingIdx].score) ordered[existingIdx] = h;
          continue;
        }
        seenIndex.set(h.fact.id, ordered.length);
        ordered.push(h);
      }
      if (ordered.length >= limit) break;
    }

    const out: RecallHit[] = [];
    const outIds = new Set<string>();
    for (const h of [...stagingHits, ...ordered]) {
      if (outIds.has(h.fact.id)) continue;
      outIds.add(h.fact.id);
      out.push(h);
      if (out.length >= limit) break;
    }
    if (opts.recordRescue !== false && out.length > 0) {
      const activeIds = out
        .filter((h) => !h.via.includes("staging") && h.fact.invalidAt === null && h.fact.archivedAt === null)
        .map((h) => h.fact.id);
      if (activeIds.length > 0) {
        const nowIso = new Date().toISOString();
        tx(this.db, () => {
          const stmt = this.db.prepare(
            "UPDATE facts SET rescued_count = rescued_count + 1, last_recalled_at = ? WHERE id = ? AND invalid_at IS NULL AND archived_at IS NULL",
          );
          for (const fid of activeIds) stmt.run(nowIso, fid);
        });
      }
    }
    return out;
  }

  /**
   * Immediate mid-conversation feedback mutation (invalidate / amend / add).
   * Enforces hard security guard: external trust can never mutate memory.
   */
  async applyFeedback(input: MemoryFeedbackInput, llm?: LlmPort): Promise<MemoryFeedbackResult> {
    const effTrust: Trust = input.trust ?? "user";
    if (effTrust === "external") {
      return { ok: false, action: input.action, reason: "External trust cannot mutate memory via feedback" };
    }

    const source = input.source ?? "pa:feedback";
    const now = new Date().toISOString();
    if (input.doNotRecord && (input.action !== "invalidate" || effTrust !== "user")) {
      return { ok: false, action: input.action, reason: "Only explicit user invalidation can record a negative" };
    }

    if (input.action === "add") {
      const text = input.text?.trim();
      if (!text) return { ok: false, action: "add", reason: "Missing text for add action" };
      const created = this.addFact({
        sourceIds:[(this.layers.observe({source,event:randomUUID(),at:now,author:"user",trust:effTrust,text}) ?? invariantFailure("Expected this.layers.observe")).slice(3)],
        text,
        validAt: now,
        provenance: { source, trust: effTrust },
        inferred: false,
        entities: input.entities ?? [],
        tags: input.tags ?? [],
        kind: input.kind ?? "fact",
      });
      if (this.embedder) {
        try {
          await this.syncEmbeddings();
        } catch (err) {
          this.onDegrade?.("embedder", err);
        }
      }
      return { ok: true, action: "add", createdFact: created };
    }

    const normalizedFactId = input.factId?.trim().replace(/^\[|\]$/g, "").replace(/^L1\//,"") || undefined;
    let target: MemoryFact | null = normalizedFactId ? this.getFact(normalizedFactId) : null;
    if (!target && input.targetQuery) {
      const hits = await this.deepSearch({
        query: input.targetQuery,
        limit: 1,
        includeStaging: false,
        recordRescue: false,
      });
      target = hits[0]?.fact ?? null;
    }
    if (!target && input.doNotRecord && !normalizedFactId && !input.targetQuery && input.text?.trim()) {
      return {ok:false,action:"invalidate",reason:"请通过日记指定来源，由夜间整理处理"};
    }
    if (!target) {
      return { ok: false, action: input.action, reason: "Target fact not found" };
    }
    if (TRUST_RANK[effTrust] < TRUST_RANK[target.provenance.trust]) {
      return { ok: false, action: input.action, reason: "Insufficient trust rank to modify target fact" };
    }

    if (input.action === "invalidate") {
      if (input.doNotRecord) {
        this.forget("L1/"+target.id);
        return {ok:true,action:"invalidate",closedFactId:target.id,negativeId:"excluded"};
      }
      tx(this.db, () => {
        this.db
          .prepare("UPDATE facts SET invalid_at = ?, invalid_reason = ? WHERE id = ? AND invalid_at IS NULL")
          .run(now, "user_feedback", target.id);
        this.deleteCachedEmb(target.id);
        this.layers.apply([],new Set([target.id]));
      });
      return { ok: true, action: "invalidate", closedFactId: target.id };
    }

    const newPart = input.text?.trim();
    if (!newPart) return { ok: false, action: "amend", reason: "Missing text for amend action" };

    let finalText: string;
    let entities = input.entities?.length ? [...new Set([...target.entities, ...input.entities])] : [...target.entities];
    if (input.replaceFrom) {
      finalText = composeAmendText(target.text, newPart, input.replaceFrom);
    } else if (llm) {
      finalText = composeAmendText(target.text, newPart);
      try {
        const raw = await llm.complete({
          system:
            '你是记忆纠偏合并助手。给定原记忆、用户更正内容和旧实体，输出保留未改部分并替换已改部分的完整中文事实，及更新后的 Key 实体列表（不含纯数字/端口/价格）。只输出 JSON：{"text":"...","entities":["..."]}',
          user: JSON.stringify({ oldText: target.text, userCorrection: newPart, oldEntities: target.entities }),
          json: true,
        });
        const parsed = JSON.parse(raw.trim().replace(/^```(?:json)?\s*|\s*```$/g, "")) as {
          text?: unknown;
          entities?: unknown;
        };
        if (typeof parsed.text === "string" && parsed.text.trim()) finalText = parsed.text.trim();
        if (Array.isArray(parsed.entities)) {
          const parsedEnts = parsed.entities.filter((x): x is string => typeof x === "string" && x.trim().length > 0);
          if (parsedEnts.length > 0) entities = parsedEnts;
        }
      } catch (err) {
        this.onDegrade?.("feedback_llm", err);
      }
    } else if ([...newPart].length >= 12 && [...target.text].length <= 14) {
      finalText = newPart;
    } else {
      finalText = composeAmendText(target.text, newPart);
    }

    if (input.replaceFrom) {
      const rfNorm = normKey(input.replaceFrom);
      entities = entities.filter((e) => normKey(e) !== rfNorm);
    }
    entities = entities.filter((e) => !isValueLikeEntity(e));

    const created = this.addFact({
      sourceIds:[(this.layers.observe({source,event:randomUUID(),at:now,author:"user",trust:effTrust,text:newPart}) ?? invariantFailure("Expected this.layers.observe")).slice(3)],
      text: finalText,
      validAt: now,
      provenance: { source, trust: effTrust },
      inferred: false,
      entities,
      tags: input.tags?.length ? input.tags : target.tags,
      kind: input.kind ?? target.kind,
      expiresAt: target.expiresAt,
      supersedes: [target.id],
    });
    if (this.embedder) {
      try {
        await this.syncEmbeddings();
      } catch (err) {
        this.onDegrade?.("embedder", err);
      }
    }
    return { ok: true, action: "amend", closedFactId: target.id, createdFact: created };
  }

  /**
   * Deterministic anchors: specific library entities literally named in the query.
   * `active`: present in 1..MAX_ANCHOR_DF active facts. `superseded`: present only in closed/archived facts.
   */
  private findQueryAnchors(query: string): { active: string[]; superseded: Array<{ entity: string; factIds: string[] }> } {
    const q = normKey(query);
    const rows = this.db
      .prepare(
        `SELECT fe.entity AS entity, fe.entity_key AS k, f.id AS id,
                (f.invalid_at IS NULL AND f.archived_at IS NULL) AS live
         FROM fact_entities fe JOIN facts f ON f.id = fe.fact_id`,
      )
      .all() as unknown as Array<{ entity: string; k: string; id: string; live: number }>;
    const byKey = new Map<string, { entity: string; live: Set<string>; dead: Set<string> }>();
    for (const r of rows) {
      if (!q.includes(r.k)) continue;
      let m = byKey.get(r.k);
      if (!m) { m = { entity: r.entity, live: new Set(), dead: new Set() }; byKey.set(r.k, m); }
      (r.live ? m.live : m.dead).add(r.id);
    }
    const active: string[] = [];
    const superseded: Array<{ entity: string; factIds: string[] }> = [];
    for (const m of byKey.values()) {
      if (!isSpecificEntity(m.entity)) continue;
      if (!this.anchorStandsAlone(q, normKey(m.entity))) continue;
      if (m.live.size > 0 && m.live.size <= MAX_ANCHOR_DF) active.push(m.entity);
      else if (m.live.size === 0 && m.dead.size > 0) superseded.push({ entity: m.entity, factIds: [...m.dead] });
    }
    // Drop anchors contained in a longer anchor ("iPhone" inside "iPhone 14 Pro").
    const keep = (e: string, all: string[]) => !all.some((o) => o !== e && o.includes(e));
    const allNames = [...active, ...superseded.map((s) => s.entity)];
    return {
      active: active.filter((e) => keep(e, allNames)),
      superseded: superseded.filter((s) => keep(s.entity, allNames)),
    };
  }

  /**
   * Is the anchor used as the name of the thing, not as the head of a longer, different name?
   * - Latin anchors must be whole tokens ("Git" in "GitLab", "Mac" in "Mac mini" are rejected).
   * - Han anchors preceded by a content modifier ("建行信用卡", "法签的有效期") must have that
   *   modifier next to the anchor somewhere in the library; otherwise it names another object.
   */
  private anchorStandsAlone(q: string, anchor: string): boolean {
    const i = q.indexOf(anchor);
    if (i < 0) return false;
    const before = [...q.slice(0, i)];
    const after = q.slice(i + anchor.length);
    if (/[a-z0-9]/i.test(anchor)) {
      const prev = before.at(-1) ?? "";
      if (/[a-z0-9]/i.test(prev) || /^[a-z0-9]/i.test(after) || /^ [a-z0-9]/i.test(after)) return false;
      return true;
    }
    let p = before.length - 1;
    if (before[p] === "的") p -= 1;
    const c1 = before[p];
    if (!c1 || !HAN_RE.test(c1) || FUNCTION_CHARS.has(c1)) return true;
    const c0 = before[p - 1];
    const modifier = c0 && HAN_RE.test(c0) && !FUNCTION_CHARS.has(c0) ? c0 + c1 : c1;
    const texts = this.db
      .prepare("SELECT text FROM facts WHERE invalid_at IS NULL AND archived_at IS NULL AND lower(text) LIKE ? ESCAPE '\\'")
      .all(`%${escapeLike(anchor)}%`) as unknown as Array<{ text: string }>;
    return texts.some((t) => t.text.toLowerCase().includes(modifier));
  }

  /**
   * Current successors of closed facts: explicit invalidated_by links first, otherwise active facts
   * sharing a specific entity with the closed fact. Reranked against the query; returns at most 2.
   */
  private async findSuccessorHits(query: string, closedIds: string[], scope: ScopeFilter): Promise<RecallHit[]> {
    if (closedIds.length === 0 || !this.reranker) return [];
    const ph = closedIds.map(() => "?").join(",");
    const linked = this.db
      .prepare(`SELECT DISTINCT invalidated_by AS id FROM facts WHERE id IN (${ph}) AND invalidated_by IS NOT NULL`)
      .all(...closedIds) as unknown as Array<{ id: string }>;
    const shared = this.db
      .prepare(
        `SELECT DISTINCT f.id AS id FROM fact_entities old
         JOIN fact_entities fe ON fe.entity_key = old.entity_key AND fe.fact_id <> old.fact_id
         JOIN facts f ON f.id = fe.fact_id
         WHERE old.fact_id IN (${ph}) AND f.invalid_at IS NULL AND f.archived_at IS NULL`,
      )
      .all(...closedIds) as unknown as Array<{ id: string }>;
    const ids = [...new Set([...linked.map((r) => r.id), ...shared.map((r) => r.id)])].slice(0, 20);
    const facts = [...this.getFactsMap(ids).values()].filter((f) => this.passesScope(f, scope) || f.invalidAt === null);
    if (facts.length === 0) return [];
    const ranked = await this.reranker.rerank(query, facts.map((f) => f.text), facts.length);
    const linkedSet = new Set(linked.map((r) => r.id));
    return ranked
      .filter((r) => linkedSet.has(facts[r.index].id) || r.score >= 0.45)
      .slice(0, 2)
      .map((r) => ({
        fact: facts[r.index],
        score: r.score,
        lexicalScore: 0,
        vectorScore: 0,
        rerankScore: r.score,
        via: ["hop1"] as RecallHit["via"],
      }));
  }

  private async recallPlanned(
    query: string,
    cfg: {
      limit: number;
      tagFilter: Set<string> | null;
      rerankThreshold: number;
      vectorFloor: number;
      sessionId?: string;
      scope: ScopeFilter;
    },
  ): Promise<{ plan: QueryPlan; hits: RecallHit[] }> {
    const entityIndex = this.buildEntityIndex();
    const stagingNotes = this.listStagingNotes();
    const todayNotesText = stagingNotes.length > 0 ? this.formatStagingNotesForPlanner(stagingNotes) : undefined;
    const tail = await this.findTailHintsInternal(query, 8, cfg.scope);

    let plan = await (this.planner ?? invariantFailure("Expected this.planner")).plan(query, {
      entityIndex,
      todayNotesText,
      tailEntityHints: tail.entities.length > 0 ? tail.entities : undefined,
      tailFactHints:
        tail.facts.length > 0
          ? tail.facts.map((f) => `${f.entities.slice(0, 3).join("/")}：${[...f.text].slice(0, 32).join("")}`)
          : undefined,
    });

    // Deterministic guard against planner over-refusal: the query names a specific library entity
    // (or one that only exists in superseded facts) and is clearly about the user's own things.
    const anchors = this.findQueryAnchors(query);
    const personal = PERSONAL_CUE_RE.test(query.replace(REQUEST_ME_RE, ""));
    const stateQ = STATE_CUE_RE.test(query);
    const supersededHit = anchors.superseded.length > 0 && (personal || stateQ);
    const activeHit = anchors.active.length > 0 && personal;
    if (!plan.needMemory && (activeHit || supersededHit)) {
      plan = {
        ...plan,
        needMemory: true,
        directions: [...anchors.active, ...anchors.superseded.map((s) => s.entity)].slice(0, 4),
        override: supersededHit ? "superseded" : "anchor",
      };
    }
    let successorLane: RecallHit[] = [];
    if (supersededHit) {
      try {
        successorLane = await this.findSuccessorHits(
          query,
          anchors.superseded.flatMap((s) => s.factIds),
          cfg.scope,
        );
      } catch (err) {
        this.onDegrade?.("reranker", err);
      }
    }

    const stagingHits: RecallHit[] = [];
    if (plan.todayNoteIds?.length && stagingNotes.length > 0) {
      const noteMap = new Map(stagingNotes.map((n) => [n.id, n]));
      for (const nid of plan.todayNoteIds) {
        const note = noteMap.get(nid);
        if (!note) continue;
        // Same-session dedup: skip notes already in active session history
        if (cfg.sessionId && note.sessionId === cfg.sessionId) continue;
        stagingHits.push({
          fact: {
            id: `staging_${note.id}`,
            text: note.text,
            validAt: note.ts,
            invalidAt: null,
            createdAt: note.ts,
            provenance: { source: `staging:${note.sessionId}`, trust: note.trust },
            inferred: false,
            entities: [],
            tags: ["today"],
            kind: "episode",
          },
          score: 0.99,
          lexicalScore: 0,
          vectorScore: 0,
          rerankScore: null,
          via: ["staging"],
        });
      }
    }

    const isAgg = plan.isAggregation === true;
    const effectiveLimit = isAgg ? Math.max(cfg.limit, 12) : cfg.limit;

    if (!plan.needMemory || plan.directions.length === 0) {
      return { plan, hits: stagingHits.slice(0, effectiveLimit) };
    }

    const searchLanes = plan.directions.includes(query) ? plan.directions : [...plan.directions, query];
    let dirVecs: Float32Array[];
    try {
      await this.syncEmbeddings(cfg.scope);
      if (tail.queryVec) {
        const lanesToEmbed = searchLanes.filter((lane) => lane !== query);
        const embedded = lanesToEmbed.length > 0 ? await this.embedQueries(lanesToEmbed) : [];
        let cursor = 0;
        dirVecs = searchLanes.map((lane) => (lane === query ? (tail.queryVec ?? invariantFailure("Expected tail.queryVec")) : embedded[cursor++]));
      } else {
        dirVecs = await this.embedQueries(searchLanes);
      }
    } catch (err) {
      this.onDegrade?.("embedder", err);
      const lexHits = await this.recallSingleShot(query, {
        limit: effectiveLimit,
        mode: "lexical",
        tagFilter: cfg.tagFilter,
        rerankThreshold: cfg.rerankThreshold,
        vectorFloor: cfg.vectorFloor,
        scope: cfg.scope,
      });
      return { plan, hits: [...stagingHits, ...lexHits].slice(0, effectiveLimit) };
    }

    const vecIndex = this.getVectorIndex((this.embedder ?? invariantFailure("Expected this.embedder")).model, cfg.scope);
    const isHistorical = Boolean(cfg.scope.includeInvalidated || cfg.scope.includeArchived);
    const baseFloor = Math.max(cfg.rerankThreshold, 0.54);
    const primaryFloor = isAgg || isHistorical ? Math.min(baseFloor, 0.48) : baseFloor;
    const perDirPool = isAgg ? 10 : 6;
    const perDirKeep = isAgg ? 6 : 3;
    const relGap = isAgg || isHistorical ? 0.22 : 0.12;

    const perDirResults = await Promise.all(
      searchLanes.map(async (dir, idx) => {
        const qVec = dirVecs[idx];
        const lexRanked = this.lexicalSearch(dir, cfg.tagFilter, perDirPool, cfg.scope);

        const topMatches = scanVectorIndex(vecIndex, qVec, cfg.vectorFloor);
        topMatches.sort((a, b) => b.score - a.score);
        const candidateSlice = topMatches.slice(0, perDirPool * 2);
        const factLookup = this.getFactsMap(candidateSlice.map((m) => m.factId));
        const topVec: Array<{ fact: MemoryFact; score: number }> = [];
        for (const m of candidateSlice) {
          const f = factLookup.get(m.factId);
          if (!f || !this.passesScope(f, cfg.scope) || !this.passesTags(f, cfg.tagFilter)) continue;
          topVec.push({ fact: f, score: m.score });
          if (topVec.length >= perDirPool) break;
        }

        const seedIds = [...lexRanked.slice(0, 2).map((x) => x.fact.id), ...topVec.slice(0, 2).map((x) => x.fact.id)];
        const hop1 = this.expandOneHop(seedIds, cfg.tagFilter, isAgg ? 6 : 4, cfg.scope, qVec, vecIndex);
        const cands = this.fuseCandidatesRrf(lexRanked, topVec, hop1, perDirPool);
        if (cands.length === 0) return [] as RecallHit[];
        this.backfillVectorScores(cands, vecIndex, qVec);

        let reranked: Awaited<ReturnType<RerankerPort["rerank"]>>;
        try {
          reranked = await (this.reranker ?? invariantFailure("Expected this.reranker")).rerank(
            dir,
            cands.map((c) => c.fact.text),
            cands.length,
          );
        } catch (err) {
          this.onDegrade?.("reranker", err);
          return this.filterHybridFallback(cands, cfg.vectorFloor, perDirKeep);
        }

        const fused = reranked
          .map((item) => {
            const cand = cands[item.index];
            cand.rerankScore = item.score;
            const lexBonus = cand.lexicalScore >= 2 ? 0.04 : 0;
            const combined = 0.55 * item.score + 0.45 * cand.vectorScore + lexBonus;
            cand.score = combined;
            return { cand, combined, r: item.score };
          })
          .sort((a, b) => b.combined - a.combined);

        const top = fused[0];
        if (!top || top.combined < primaryFloor) return [] as RecallHit[];

        const kept: RecallHit[] = [top.cand];
        for (const entry of fused.slice(1)) {
          const close = entry.combined >= primaryFloor && entry.combined >= top.combined - relGap;
          const hopStrong =
            entry.cand.via.includes("hop1") &&
            (isAgg
              ? entry.combined >= 0.48 && entry.r >= 0.45
              : entry.combined >= 0.56 && entry.r >= 0.6 && entry.cand.vectorScore >= 0.45);
          if (close || hopStrong) kept.push(entry.cand);
          if (kept.length >= perDirKeep) break;
        }
        return kept;
      }),
    );

    return { plan, hits: mergeLanesRoundRobin(stagingHits, [successorLane, ...perDirResults], effectiveLimit) };
  }

  /**
   * Two-stage anti-echo Dreaming:
   * - Filters out pa-memory-recall blocks & smalltalk
   * - Acquires dreaming_runs idempotency lock
   * - Stage 1: Draft extract (zero old-DB context)
   * - Stage 2a: Local hybrid Top-K recall of related existing facts (<=35)
   * - Stage 2b: Reconcile (ADD/SUPERSEDE/MERGE/NOOP) with Trust enforcement
   * - Single atomic tx for DB facts + digests, followed by L1->L2 archival, snapshot rebuild & optional staging clear
   * - Deterministic guards (dream-guards.ts): question-only days skip extraction, in-batch dedupe,
   *   restatements become NOOP, and an old fact is only invalidated when the replacement keeps or
   *   replaces its time/number details (and a MERGE carries its content)
   */
  async runDreaming(
    entries: SessionEntry[],
    llm: LlmPort,
    now = new Date(),
    opts: { clearStaging?: boolean; archiveAfterDays?: number; timeZone?: string; earlierContext?: SessionEntry[]; signal?: AbortSignal } = {},
  ): Promise<DreamingRunSummary> {
    opts.signal?.throwIfAborted();
    const runId = `dream_${randomUUID().slice(0, 10)}`;
    const nowIso = now.toISOString();
    const filtered = filterSessionForDreaming(entries);
    const earlier = filterSessionForDreaming(opts.earlierContext ?? []);
    const onlySmalltalk = isOnlySmalltalk(filtered);
    const answered = onlySmalltalk && opts.earlierContext !== undefined && hasReplyToAssistant(filtered, earlier);

    if (filtered.length === 0 || (onlySmalltalk && !answered) || userOnlyAsked(filtered)) {
      this.db
        .prepare("INSERT INTO dreaming_runs (id, status, started_at, finished_at, consolidated, new_facts) VALUES (?, 'empty', ?, ?, ?, 0)")
        .run(runId, nowIso, nowIso, filtered.length);
      if (opts.clearStaging) this.clearStagingNotes();
      return {
        runId,
        status: "empty",
        filteredEntries: filtered.length,
        newFacts: [],
        invalidatedFactIds: [],
        digest: null,
      };
    }

    // Acquire run lock via dreaming_runs (reject concurrent run started within 10 minutes)
    const activeLockCutoff = new Date(now.getTime() - 600_000).toISOString();
    const running = this.db
      .prepare("SELECT id FROM dreaming_runs WHERE status = 'running' AND started_at > ? LIMIT 1")
      .get(activeLockCutoff) as { id: string } | undefined;
    if (running) {
      return {
        runId,
        status: "failed",
        filteredEntries: filtered.length,
        newFacts: [],
        invalidatedFactIds: [],
        digest: null,
        error: `Dreaming run already in progress: ${running.id}`,
      };
    }

    this.db
      .prepare("INSERT INTO dreaming_runs (id, status, started_at, consolidated, new_facts) VALUES (?, 'running', ?, ?, 0)")
      .run(runId, nowIso, filtered.length);

    // Persist lossless user utterances before Stage 1 so deep search can always verify details,
    // rationale, and chronological order even if Dreaming compresses or drops an item.
    this.recordRawEpisodes(filtered);

    try {
      // Determine maximum allowable trust from session entries
      const hasUserEntry = filtered.some((e) => (e.trust ?? (e.role === "user" ? "user" : "system")) === "user");
      const hasExternalOnly = !hasUserEntry && filtered.some((e) => e.trust === "external");
      const maxSessionTrust: Trust = hasExternalOnly ? "external" : "user";

      // Stage 1: Draft extract. Stage 1 sees the names of existing fact keys (no fact text) so it reuses them.
      const draftPrompt = buildDraftDreamingPrompt(filtered, {
        now, timeZone: opts.timeZone, knownKeys: this.listKnownKeys(),
        earlierContext: opts.earlierContext === undefined ? undefined : earlier,
      });
      const extractDrafts = async (): Promise<ExtractedDraft[]> => {
        const rawDrafts = await llm.complete({ system: draftPrompt.system, user: draftPrompt.user, json: true, reason: true });
        let parsed = parseDraftDreamingOutput(rawDrafts);
        if (earlier.length) {
          const userIds = new Set(filtered.flatMap((entry, i) => entry.role === "user" ? [`m${i + 1}`] : []));
          parsed = parsed.filter(draft => draft.src.some(id => userIds.has(id)));
        }
        return parsed;
      };
      let drafts = await extractDrafts();
      if (drafts.length === 0) {
        const userChars = filtered.filter((e) => e.role === "user").reduce((sum, e) => sum + e.text.trim().length, 0);
        if (userChars >= 60) {
          drafts = await extractDrafts();
        }
      }

      if (drafts.length === 0) {
        const fin = new Date().toISOString();
        this.db
          .prepare("UPDATE dreaming_runs SET status = 'empty', finished_at = ?, new_facts = 0 WHERE id = ?")
          .run(fin, runId);
        if (opts.clearStaging) this.clearStagingNotes();
        return {
          runId,
          status: "empty",
          filteredEntries: filtered.length,
          newFacts: [],
          invalidatedFactIds: [],
          digest: null,
        };
      }

      // Key, source and said-at time of each draft come from code: the key from subject + aspect, the time from the
      // latest message it cites (not from the LLM rewriting a date into the text).
      const byMsgId = new Map<string, SessionEntry>(filtered.map((e, i) => [`m${i + 1}`, e]));
      const meta: DraftMeta[] = drafts.map((d) => {
        const src = d.src.map((id) => byMsgId.get(id)).filter((e): e is SessionEntry => !!e);
        const ts = src.map((e) => e.ts).sort();
        const category = d.category;
        if (category && !d.entities.some((e) => normKey(e) === normKey(category))) d.entities.push(category);
        return { key: factKey(d.subject, d.aspect), subject: d.subject, aspect: d.aspect, saidAt: ts.at(-1) ?? null, sourceIds: src.map((e) => e.id) };
      });
      const keyedOld = this.activeFactsByKey(meta.map((m) => m.key).filter((k): k is string => !!k));

      // Stage 2a: related existing facts. Facts with the same subject + aspect come first: they are the ones a draft most
      // likely updates. Whether it does is still decided by content (Stage 2 + guards), never by the key alone, because
      // aspect names drift and LLM facts are not always one value each.
      let relatedExisting: MemoryFact[] = [];
      {
        const activeCountRow = this.db
          .prepare("SELECT COUNT(*) AS cnt FROM facts WHERE invalid_at IS NULL AND archived_at IS NULL")
          .get() as { cnt: number };
        if (activeCountRow.cnt <= 25) {
          relatedExisting = this.listActiveFacts();
        } else {
          const relatedMap = new Map<string, MemoryFact>();
          for (const m of meta) for (const f of m.key ? (keyedOld.get(m.key) ?? []) : []) relatedMap.set(f.id, f);
          if (this.embedder) {
            try {
              await this.syncEmbeddings();
            } catch (err) {
              this.onDegrade?.("dreaming_embedder", err);
            }
          }
          for (const d of drafts) {
            const lex = this.lexicalSearch(`${d.text} ${d.entities.join(" ")}`, null, 8);
            let vec: Array<{ fact: MemoryFact; score: number }> = [];
            if (this.embedder) {
              try {
                vec = await this.vectorSearch(d.text, null, 8, 0.28);
              } catch (err) {
                this.onDegrade?.("dreaming_embedder", err);
              }
            }
            const seeds = [...lex.slice(0, 3).map((x) => x.fact.id), ...vec.slice(0, 3).map((x) => x.fact.id)];
            const hops = this.expandOneHop(seeds, null, 4);
            for (const item of lex) relatedMap.set(item.fact.id, item.fact);
            for (const item of vec) relatedMap.set(item.fact.id, item.fact);
            for (const f of hops) relatedMap.set(f.id, f);
            if (relatedMap.size >= 40) break;
          }
          relatedExisting = [...relatedMap.values()].slice(0, 40);
        }
      }

      // Stage 2b: Reconcile
      const asAdd = (d: ExtractedDraft, i: number): ReconciledAction => ({
        op: "ADD", text: d.text, entities: d.entities, tags: d.tags, kind: d.kind, expiresAt: d.expiresAt,
        inferred: d.inferred, trust: d.trust, supersedes: [], draft: i,
      });
      let actions: ReconciledAction[];
      if (relatedExisting.length > 0) {
        const recPrompt = buildReconcileDreamingPrompt(drafts, relatedExisting);
        const rawRec = await llm.complete({ system: recPrompt.system, user: recPrompt.user, json: true });
        actions = parseReconcileOutput(rawRec);
      } else {
        actions = drafts.map(asAdd);
      }

      const relatedById = new Map(relatedExisting.map((f) => [f.id, f]));
      const newIds: string[] = [];
      const invalidated: string[] = [];
      const rejected: Array<{ factId: string; op: string; reason: string }> = [];

      // Guards: one fact per piece of news; drop restatements; never invalidate on a lossy replacement.
      const userTexts = filtered.filter((e) => e.role === "user").map((e) => e.text);
      const planned: Array<ReconciledAction & { meta: DraftMeta | null }> = [];
      for (const item of dedupeBatch(actions)) {
        const di = item.draft !== undefined && item.draft >= 0 && item.draft < drafts.length
          ? item.draft
          : drafts.findIndex((d) => d.text === item.text);
        const m = di >= 0 ? meta[di] : null;
        if (item.op === "ADD" || item.supersedes.length === 0) {
          planned.push({ ...item, supersedes: [], meta: m });
          continue;
        }
        const olds = item.supersedes
          .map((id) => relatedById.get(id) ?? this.getFact(id))
          .filter((f): f is MemoryFact => !!f && f.invalidAt === null);
        if (olds.length > 0 && olds.every((o) => isRestatement(o, item))) {
          for (const o of olds) rejected.push({ factId: o.id, op: item.op, reason: "restatement" });
          continue;
        }
        const keep: string[] = [];
        for (const o of olds) {
          const verdict = invalidationVerdict(o, item.op, item.text, sourceMessage(item.text, userTexts));
          if (verdict === null) keep.push(o.id);
          else rejected.push({ factId: o.id, op: item.op, reason: verdict });
        }
        planned.push({ ...item, op: keep.length ? item.op : "ADD", supersedes: keep, meta: m });
      }
      // Oldest statement first (insertion order of the new facts).
      planned.sort((a, b) => (a.meta?.saidAt ?? "\uffff").localeCompare(b.meta?.saidAt ?? "\uffff"));

      const negativeVectors = await Promise.all(planned.map(item => this.negativeEmbedding(item.text).catch(err => {
        this.onDegrade?.("dreaming_negative_embedder", err);
        return undefined;
      })));
      opts.signal?.throwIfAborted();
      // Single atomic transaction for facts + supersedes + digest + run status
      let digest: MorningMemoryDigest | null = null;
      tx(this.db, () => {
        for (const [index, item] of planned.entries()) {
          if (this.matchesNegative(item.text, negativeVectors[index])) continue;
          const effTrust: Trust =
            TRUST_RANK[item.trust] > TRUST_RANK[maxSessionTrust] ? maxSessionTrust : item.trust;
          const allowedSupersedes: string[] = [];
          for (const oldId of item.supersedes) {
            const oldFact = this.getFact(oldId);
            if (!oldFact || oldFact.invalidAt !== null) continue;
            // Trust security guard: external provenance can NEVER supersede user/system facts
            if (TRUST_RANK[effTrust] < TRUST_RANK[oldFact.provenance.trust]) continue;
            allowedSupersedes.push(oldId);
          }

          const newId = `fact_${randomUUID().slice(0, 12)}`;
          // A schedule whose end is already past when written is a past event, not something to archive at birth.
          const timing = pastDueToEpisode(item.kind, item.expiresAt, now);
          this.insertFactRowTx({
            id: newId,
            text: item.text,
            validAt: nowIso,
            invalidAt: null,
            createdAt: nowIso,
            provenance: { source: "dreaming", trust: effTrust },
            inferred: item.inferred ? 1 : 0,
            supersedes: allowedSupersedes,
            runId,
            kind: timing.kind,
            expiresAt: timing.expiresAt,
            archivedAt: null,
            entities: item.entities,
            tags: item.tags,
            subject: item.meta?.subject ?? null,
            aspect: item.meta?.aspect ?? null,
            saidAt: item.meta?.saidAt ?? null,
            sourceIds: item.meta?.sourceIds ?? [],
          });
          newIds.push(newId);
          invalidated.push(...allowedSupersedes);
        }

        const createdFacts = this.hydrateMany(
          newIds.length
            ? (this.db
                .prepare(
                  `SELECT rid, id, text, valid_at, invalid_at, created_at, provenance, inferred, kind, expires_at, archived_at, rescued_count, last_recalled_at, subject, aspect, said_at
                   FROM facts WHERE id IN (${newIds.map(() => "?").join(",")})`,
                )
                .all(...newIds) as unknown as FactRow[])
            : [],
        );
        const byNewId = new Map(createdFacts.map((f) => [f.id, f]));
        const orderedNewFacts = newIds.map((id) => (byNewId.get(id) ?? invariantFailure("Expected byNewId.get"))).filter(Boolean);

        const digestFacts = pickDigestFacts(orderedNewFacts, 5);
        digest =
          digestFacts.length > 0
            ? {
                id: `digest_${runId}`,
                date: localDate(now, opts.timeZone),
                items: digestFacts.map((f, i) => ({ index: i + 1, factId: f.id, text: f.text })),
              }
            : null;
        if (digest) {
          this.db
            .prepare("INSERT OR REPLACE INTO digests (id, date, items, created_at, run_id) VALUES (?, ?, ?, ?, ?)")
            .run(digest.id, digest.date, JSON.stringify(digest.items), nowIso, runId);
        }
        this.db
          .prepare("UPDATE dreaming_runs SET status = 'done', finished_at = ?, new_facts = ? WHERE id = ?")
          .run(new Date().toISOString(), newIds.length, runId);
        this.saveMobileDream(runId, localDate(now, opts.timeZone), newIds, invalidated);
      });

      if (this.embedder) {
        try {
          await this.syncEmbeddings();
        } catch (err) {
          this.onDegrade?.("dreaming_embedder", err);
        }
      }

      this.archiveExpiredFacts(now, opts.archiveAfterDays ?? 14);
      this.rebuildDailyEntitySnapshot(now);
      if (opts.clearStaging) this.clearStagingNotes();

      const finalNewFacts = newIds.length > 0 ? [...this.getFactsMap(newIds).values()] : [];
      return {
        runId,
        status: "done",
        filteredEntries: filtered.length,
        newFacts: finalNewFacts,
        invalidatedFactIds: [...new Set(invalidated)],
        rejectedInvalidations: rejected,
        digest,
      };
    } catch (err) {
      this.db
        .prepare("UPDATE dreaming_runs SET status = 'failed', finished_at = ?, error = ? WHERE id = ?")
        .run(new Date().toISOString(), err instanceof Error ? err.message : String(err), runId);
      return {
        runId,
        status: "failed",
        filteredEntries: filtered.length,
        newFacts: [],
        invalidatedFactIds: [],
        digest: null,
        error: err instanceof Error ? err.message : String(err),
      };
    }
  }

  parseCorrection(text: string, digest: MorningMemoryDigest): MemoryCorrection[] {
    return parseCorrection(text, digest);
  }

  async applyCorrection(c: MemoryCorrection, llm?: LlmPort): Promise<MemoryFact | null> {
    const old = this.getFact(c.factId);
    if (!old) return null;
    const now = new Date().toISOString();

    if (c.action === "invalidate") {
      tx(this.db, () => {
        this.db
          .prepare("UPDATE facts SET invalid_at = ?, invalid_reason = ? WHERE id = ? AND invalid_at IS NULL")
          .run(now, "user_invalidate", c.factId);
        this.deleteCachedEmb(c.factId);
      });
      return null;
    }

    let amendedText = c.text ?? old.text;
    let entities = [...old.entities];
    const tags = [...old.tags];

    if (llm && c.amendPart) {
      try {
        const raw = await llm.complete({
          system:
            '你是记忆纠偏合并助手。给定原记忆、用户修正片段和旧实体，输出保留未改部分并替换已改部分的完整中文事实，及更新后的 Key 实体列表（不含纯数字/端口/价格）。只输出 JSON：{"text":"...","entities":["..."]}',
          user: JSON.stringify({ oldText: old.text, userCorrection: c.amendPart, oldEntities: old.entities }),
          json: true,
        });
        const parsed = JSON.parse(raw.trim().replace(/^```(?:json)?\s*|\s*```$/g, "")) as {
          text?: unknown;
          entities?: unknown;
        };
        if (typeof parsed.text === "string" && parsed.text.trim()) amendedText = parsed.text.trim();
        if (Array.isArray(parsed.entities)) {
          entities = parsed.entities.filter((x): x is string => typeof x === "string" && x.trim().length > 0);
        }
      } catch (err) {
        this.onDegrade?.("correction_llm", err);
      }
    } else if (c.amendPart) {
      amendedText = composeAmendText(old.text, c.amendPart, c.replaceFrom);
    }

    // Remove stale replaced tokens or value-like entities no longer present in amendedText
    if (c.replaceFrom) {
      const rfNorm = normKey(c.replaceFrom);
      entities = entities.filter((e) => normKey(e) !== rfNorm);
    }
    entities = entities.filter((e) => !isValueLikeEntity(e));

    const created = this.addFact({
      text: amendedText,
      validAt: now,
      provenance: { ...c.provenance, trust: "user" },
      inferred: false,
      entities,
      tags,
      kind: old.kind,
      expiresAt: old.expiresAt,
      supersedes: [c.factId],
    });
    if (this.embedder) {
      try {
        await this.syncEmbeddings();
      } catch (err) {
        this.onDegrade?.("embedder", err);
      }
    }
    return created;
  }

  // ───────────────────────── internals ─────────────────────────

  private insertFactRowTx(row: {
    id: string;
    text: string;
    validAt: string;
    invalidAt: string | null;
    createdAt: string;
    provenance: NewFactInput["provenance"];
    inferred: number;
    supersedes: string[];
    runId: string | null;
    kind: FactKind;
    expiresAt: string | null;
    archivedAt: string | null;
    entities: string[];
    tags: string[];
    subject?: string | null;
    aspect?: string | null;
    saidAt?: string | null;
    sourceIds?: string[];
  }): void {
    if (row.supersedes.length) {
      const closeStmt = this.db.prepare(
        "UPDATE facts SET invalid_at = ?, invalidated_by = ?, invalid_reason = ? WHERE id = ? AND invalid_at IS NULL",
      );
      for (const oldId of row.supersedes) {
        closeStmt.run(row.createdAt, row.id, "superseded", oldId);
        this.deleteCachedEmb(oldId);
      }
    }

    const ins = this.db.prepare(
      `INSERT INTO facts (id, text, valid_at, invalid_at, created_at, provenance, inferred, run_id, kind, expires_at, archived_at,
                          subject, aspect, fact_key, said_at)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`,
    );
    const res = ins.run(
      row.id,
      row.text,
      row.validAt,
      row.invalidAt,
      row.createdAt,
      JSON.stringify(row.provenance),
      row.inferred,
      row.runId,
      row.kind,
      row.expiresAt,
      row.archivedAt,
      row.subject ?? null,
      row.aspect ?? null,
      factKey(row.subject, row.aspect),
      row.saidAt ?? null,

    );
    const rid = Number(res.lastInsertRowid);
    if (row.sourceIds && (row.runId || row.provenance.source !== "dreaming")) for (const ref of row.sourceIds) {
      this.db.prepare("INSERT OR IGNORE INTO fact_evidence(fact_id,ref,quote,at,end_pos) SELECT ?,id,text,ts,length(text) FROM raw_episodes WHERE id=?").run(row.id, ref);
    }
    this.db.prepare("INSERT INTO facts_fts (rowid, text) VALUES (?, ?)").run(rid, row.text);

    const entStmt = this.db.prepare("INSERT OR IGNORE INTO fact_entities (fact_id, entity, entity_key) VALUES (?, ?, ?)");
    for (const e of row.entities) entStmt.run(row.id, e, normKey(e));

    const tagStmt = this.db.prepare("INSERT OR IGNORE INTO fact_tags (fact_id, tag, tag_key) VALUES (?, ?, ?)");
    for (const t of row.tags) tagStmt.run(row.id, t, normKey(t));
  }

  private ensureSnapshotLoaded(): void {
    if (this.snapshotBaseText !== null) return;
    const snap = this.db.prepare("SELECT value FROM meta_snapshots WHERE key = ?").get(SNAPSHOT_KEY) as
      | { value: string }
      | undefined;
    if (snap) {
      try {
        const parsed = JSON.parse(snap.value) as {
          text?: string;
          staticKeys?: string[];
          totalActiveEntityCount?: number;
        };
        this.snapshotBaseText = parsed.text ?? "";
        this.staticEntityKeys = new Set(parsed.staticKeys ?? []);
        this.totalActiveEntityCount = parsed.totalActiveEntityCount ?? this.staticEntityKeys.size;
        const delta = this.db.prepare("SELECT value FROM meta_snapshots WHERE key = ?").get(DELTA_KEY) as
          | { value: string }
          | undefined;
        if (delta) {
          this.deltaEntities = JSON.parse(delta.value) as string[];
          this.deltaEntityKeys = new Set(this.deltaEntities.map(normKey));
        }
        return;
      } catch {
        /* fall through to rebuild */
      }
    }
    this.rebuildDailyEntitySnapshot();
  }

  private recordDeltaEntities(entities: string[]): void {
    if (this.snapshotBaseText === null) return;
    let added = false;
    for (const e of entities) {
      if (isValueLikeEntity(e)) continue;
      const k = normKey(e);
      if (this.staticEntityKeys.has(k) || this.deltaEntityKeys.has(k)) continue;
      this.deltaEntityKeys.add(k);
      this.deltaEntities.push(e);
      this.totalActiveEntityCount++;
      added = true;
    }
    if (added) {
      this.db
        .prepare("INSERT OR REPLACE INTO meta_snapshots (key, value, updated_at) VALUES (?, ?, ?)")
        .run(DELTA_KEY, JSON.stringify(this.deltaEntities), new Date().toISOString());
    }
  }

  private scopeSql(scope?: ScopeFilter, alias = "f"): string {
    const clauses: string[] = [];
    if (!scope?.includeInvalidated) clauses.push(`${alias}.invalid_at IS NULL`);
    if (!scope?.includeArchived) clauses.push(`${alias}.archived_at IS NULL`);
    return clauses.length > 0 ? clauses.join(" AND ") : "1=1";
  }

  private passesScope(fact: MemoryFact, scope?: ScopeFilter): boolean {
    if (!scope?.includeInvalidated && fact.invalidAt !== null) return false;
    if (!scope?.includeArchived && fact.archivedAt !== null) return false;
    return true;
  }

  private fetchEntityMap(ids: string[]): Map<string, string[]> {
    const map = new Map<string, string[]>();
    for (let i = 0; i < ids.length; i += 400) {
      const chunk = ids.slice(i, i + 400);
      const ph = chunk.map(() => "?").join(",");
      const rows = this.db
        .prepare(`SELECT fact_id, entity FROM fact_entities WHERE fact_id IN (${ph})`)
        .all(...chunk) as unknown as Array<{ fact_id: string; entity: string }>;
      for (const r of rows) {
        let arr = map.get(r.fact_id);
        if (!arr) {
          arr = [];
          map.set(r.fact_id, arr);
        }
        arr.push(r.entity);
      }
    }
    return map;
  }

  private fetchTagMap(ids: string[]): Map<string, string[]> {
    const map = new Map<string, string[]>();
    for (let i = 0; i < ids.length; i += 400) {
      const chunk = ids.slice(i, i + 400);
      const ph = chunk.map(() => "?").join(",");
      const rows = this.db
        .prepare(`SELECT fact_id, tag FROM fact_tags WHERE fact_id IN (${ph})`)
        .all(...chunk) as unknown as Array<{ fact_id: string; tag: string }>;
      for (const r of rows) {
        let arr = map.get(r.fact_id);
        if (!arr) {
          arr = [];
          map.set(r.fact_id, arr);
        }
        arr.push(r.tag);
      }
    }
    return map;
  }

  private hydrateMany(rows: FactRow[]): MemoryFact[] {
    if (rows.length === 0) return [];
    const ids = rows.map((r) => r.id);
    const evidence = new Map<string, string[]>();
    for (const e of this.db.prepare("SELECT DISTINCT fact_id,ref FROM fact_evidence WHERE fact_id IN (SELECT value FROM json_each(?))").iterate(JSON.stringify(ids))) {
      const list = evidence.get(String(e.fact_id)) ?? [];
      list.push(String(e.ref));
      evidence.set(String(e.fact_id), list);
    }
    const entMap = this.fetchEntityMap(ids);
    const tagMap = this.fetchTagMap(ids);
    return rows.map((row) => ({
      id: row.id,
      text: row.text,
      validAt: row.valid_at,
      invalidAt: row.invalid_at,
      createdAt: row.created_at,
      provenance: JSON.parse(row.provenance),
      inferred: row.inferred === 1,
      entities: entMap.get(row.id) ?? [],
      tags: tagMap.get(row.id) ?? [],
      kind: (row.kind as FactKind | null) ?? "fact",
      expiresAt: row.expires_at,
      archivedAt: row.archived_at,
      rescuedCount: row.rescued_count ?? 0,
      lastRecalledAt: row.last_recalled_at,
      subject: row.subject,
      aspect: row.aspect,
      saidAt: row.said_at,
      sourceIds: evidence.get(row.id) ?? [],
    }));
  }

  private getFactsMap(ids: string[]): Map<string, MemoryFact> {
    const out = new Map<string, MemoryFact>();
    if (ids.length === 0) return out;
    const uniq = [...new Set(ids)];
    const allRows: FactRow[] = [];
    for (let i = 0; i < uniq.length; i += 400) {
      const chunk = uniq.slice(i, i + 400);
      const ph = chunk.map(() => "?").join(",");
      const rows = this.db
        .prepare(
          `SELECT rid, id, text, valid_at, invalid_at, created_at, provenance, inferred, kind, expires_at, archived_at, rescued_count, last_recalled_at, subject, aspect, said_at
           FROM facts WHERE id IN (${ph})`,
        )
        .all(...chunk) as unknown as FactRow[];
      allRows.push(...rows);
    }
    for (const f of this.hydrateMany(allRows)) out.set(f.id, f);
    return out;
  }

  private passesTags(fact: MemoryFact, tagFilter: Set<string> | null): boolean {
    if (!tagFilter) return true;
    return fact.tags.some((t) => tagFilter.has(normKey(t)));
  }

  private setCachedEmb(factId: string, vec: Float32Array): void {
    this.embCache.set(factId, vec);
    this.embIndex = null;
  }

  private deleteCachedEmb(factId: string): void {
    if (this.embCache.delete(factId)) this.embIndex = null;
  }

  private activeEmbeddingRows(model: string) {
    return this.db.prepare(`SELECT e.fact_id, e.vec FROM fact_embeddings e
      JOIN facts f ON f.id = e.fact_id
      WHERE e.model = ? AND f.invalid_at IS NULL AND f.archived_at IS NULL`).iterate(model) as unknown as Iterable<{fact_id:string;vec:Uint8Array}>;
  }

  private writeCount() {
    return Number(this.db.prepare("SELECT total_changes() n").get()?.n);
  }

  // Concurrent queries share one cold scan. A fast timeout must not cancel
  // an explicit search still using the same index.
  private async queryEmbeddings(model: string, signal: AbortSignal) {
    if (this.embCacheLoaded && this.embCacheModel === model) return this.embCache;
    const revision = this.writeCount();
    if (this.warming?.model !== model || this.warming.revision !== revision) {
      const stop = new AbortController();
      this.warming = { model, revision, readers: 0, stop, ready: this.loadQueryIndex(model,revision,stop.signal) };
    }
    const job = this.warming;
    job.readers++;
    const cancelled = Promise.withResolvers<never>();
    const leave = () => cancelled.reject(signal.reason);
    signal.addEventListener("abort", leave, {once:true});
    try {
      return await Promise.race([job.ready, cancelled.promise]);
    } finally {
      signal.removeEventListener("abort", leave);
      if (--job.readers === 0) {
        if (this.warming === job) this.warming = undefined;
        job.stop.abort();
      }
    }
  }

  // Publish only complete indexes that are still current after yielding.
  private async loadQueryIndex(model: string, revision: number, signal: AbortSignal) {
    const index = new Map<string, Float32Array>();
    for (const row of this.activeEmbeddingRows(model)) {
      index.set(row.fact_id, decodeFloat32(row.vec));
      if (index.size % 512 === 0) {
        await yieldToLoop();
        signal.throwIfAborted();
      }
    }
    if (revision === this.writeCount()) {
      this.embCache = index;
      this.embIndex = null;
      this.embCacheModel = model;
      this.embCacheLoaded = true;
    }
    return index;
  }

  private getActiveOrScopedEmbeddings(model: string, scope?: ScopeFilter): Map<string, Float32Array> {
    if (scope?.includeInvalidated || scope?.includeArchived) {
      const rows = this.db
        .prepare(
          `SELECT e.fact_id, e.vec FROM fact_embeddings e
           JOIN facts f ON f.id = e.fact_id
           WHERE e.model = ? AND ${this.scopeSql(scope, "f")}`,
        )
        .all(model) as unknown as Array<{ fact_id: string; vec: Uint8Array }>;
      const scopedMap = new Map<string, Float32Array>();
      for (const r of rows) scopedMap.set(r.fact_id, decodeFloat32(r.vec));
      return scopedMap;
    }

    if (!this.embCacheLoaded || this.embCacheModel !== model) {
      this.embCache.clear();
      this.embIndex = null;
      for (const r of this.activeEmbeddingRows(model)) this.embCache.set(r.fact_id, decodeFloat32(r.vec));
      this.embCacheModel = model;
      this.embCacheLoaded = true;
    }
    return this.embCache;
  }

  private getVectorIndex(model: string, scope?: ScopeFilter): VectorIndex {
    if (scope?.includeInvalidated || scope?.includeArchived) {
      return buildVectorIndex(this.getActiveOrScopedEmbeddings(model, scope));
    }
    const map = this.getActiveOrScopedEmbeddings(model);
    if (!this.embIndex) this.embIndex = buildVectorIndex(map);
    return this.embIndex;
  }

  private backfillVectorScores(candidates: RecallHit[], index: VectorIndex | null, queryVec: Float32Array | null): void {
    if (!index || !queryVec || index.ids.length === 0) return;
    const qUnit = normalizeVector(queryVec);
    if (!qUnit) return;
    for (const cand of candidates) {
      if (cand.vectorScore > 0) continue;
      const sim = cosineInIndex(index, cand.fact.id, qUnit);
      if (sim !== null && sim > 0) cand.vectorScore = sim;
    }
  }

  private fuseCandidatesRrf(
    lexRanked: Array<{ fact: MemoryFact; score: number }>,
    vecRanked: Array<{ fact: MemoryFact; score: number }>,
    hop1Facts: MemoryFact[],
    poolLimit: number,
  ): RecallHit[] {
    const RRF_K = 40;
    const pool = new Map<string, RecallHit>();
    const ensure = (fact: MemoryFact): RecallHit => {
      let hit = pool.get(fact.id);
      if (!hit) {
        hit = { fact, score: 0, lexicalScore: 0, vectorScore: 0, rerankScore: null, via: [] };
        pool.set(fact.id, hit);
      }
      return hit;
    };

    lexRanked.forEach((item, rank) => {
      const h = ensure(item.fact);
      h.lexicalScore = item.score;
      h.score += 1 / (RRF_K + rank + 1);
      if (!h.via.includes("lexical")) h.via.push("lexical");
    });

    vecRanked.forEach((item, rank) => {
      const h = ensure(item.fact);
      h.vectorScore = item.score;
      h.score += 1.2 / (RRF_K + rank + 1);
      if (!h.via.includes("vector")) h.via.push("vector");
    });

    hop1Facts.forEach((fact, rank) => {
      const h = ensure(fact);
      h.score += 0.35 / (RRF_K + rank + 1);
      if (!h.via.includes("hop1")) h.via.push("hop1");
    });

    return [...pool.values()].sort((a, b) => b.score - a.score).slice(0, poolLimit);
  }

  private filterHybridFallback(candidates: RecallHit[], vectorFloor: number, limit: number): RecallHit[] {
    return candidates
      .filter((c) => c.lexicalScore >= 2 || c.vectorScore >= Math.max(vectorFloor + 0.08, 0.42))
      .slice(0, limit);
  }

  private lexicalSearch(
    query: string,
    tagFilter: Set<string> | null,
    topK: number,
    scope?: ScopeFilter,
  ): Array<{ fact: MemoryFact; score: number }> {
    const g = buildGrams(query);
    if (g.fts.length === 0 && g.like.length === 0) return [];

    const scopeCond = this.scopeSql(scope, "f");
    const candidateIds = new Set<string>();

    if (g.fts.length > 0) {
      try {
        const rows = this.db
          .prepare(
            `SELECT f.id FROM facts_fts fts
             JOIN facts f ON f.rid = fts.rowid
             WHERE facts_fts MATCH ? AND ${scopeCond}
             LIMIT 40`,
          )
          .all(ftsExpr(g.fts)) as unknown as Array<{ id: string }>;
        for (const r of rows) candidateIds.add(r.id);
      } catch {
        /* ignore malformed FTS query */
      }
    }

    if (g.like.length > 0) {
      const likeStmt = this.db.prepare(
        `SELECT id FROM facts f WHERE ${scopeCond} AND lower(text) LIKE ? ESCAPE '\\' LIMIT 30`,
      );
      const entStmt = this.db.prepare(
        `SELECT DISTINCT fe.fact_id AS id FROM fact_entities fe
         JOIN facts f ON f.id = fe.fact_id
         WHERE ${scopeCond} AND fe.entity_key LIKE ? ESCAPE '\\' LIMIT 20`,
      );
      for (const gram of g.like) {
        const pat = `%${escapeLike(gram)}%`;
        for (const r of likeStmt.all(pat) as unknown as Array<{ id: string }>) candidateIds.add(r.id);
        for (const r of entStmt.all(pat) as unknown as Array<{ id: string }>) candidateIds.add(r.id);
      }
    }

    if (candidateIds.size === 0) return [];
    const factMap = this.getFactsMap([...candidateIds]);
    const scored: Array<{ fact: MemoryFact; score: number }> = [];
    for (const f of factMap.values()) {
      if (!this.passesScope(f, scope) || !this.passesTags(f, tagFilter)) continue;
      const haystack = `${f.text} ${f.entities.join(" ")}`;
      const sc = scoreText(haystack, g);
      if (sc >= 1) scored.push({ fact: f, score: sc });
    }
    return scored.sort((a, b) => b.score - a.score).slice(0, topK);
  }

  /** Persist lossless user utterances for deep-search provenance and chronological verification. */
  recordRawEpisodes(entries: SessionEntry[]): number {
    const clean = filterSessionForDreaming(entries).filter(
      (e) => e.role === "user" && (e.trust ?? "user") !== "external" && e.text.trim().length > 0,
    );
    if (clean.length === 0) return 0;
    let stored = 0;
    tx(this.db, () => {
      const ins = this.db.prepare(
        "INSERT OR IGNORE INTO raw_episodes (id, ts, source, trust, text) VALUES (?, ?, ?, ?, ?)",
      );
      const insFts = this.db.prepare("INSERT INTO raw_episodes_fts (rowid, text) VALUES (?, ?)");
      for (const e of clean) {
        const text = e.text.trim();
        if (this.matchesNegative(text) || this.layers.hidden("L0/"+e.id)) continue;
        const res = ins.run(e.id, e.ts, e.source, e.trust ?? "user", text);
        if (res.changes > 0) {
          insFts.run(Number(res.lastInsertRowid), text);
          stored++;
        }
      }
    });
    return stored;
  }

  /**
   * Search lossless user utterances by provenance sourceIds + FTS5/LIKE lexical match,
   * optionally reranked to filter noise, and returned in chronological order.
   */
  async searchRawEpisodes(opts: RawEpisodeSearchOptions): Promise<RawEpisode[]> {
    const q = opts.query.trim();
    const limit = Math.max(1, Math.min(opts.limit ?? 4, 8));
    const lanes = [...new Set([q, ...(opts.subQueries ?? []).map((s) => s.trim())].filter(Boolean))].slice(0, 6);
    if (lanes.length === 0 && !(opts.sourceIds?.length)) return [];

    interface RawRow {
      rid: number;
      id: string;
      ts: string;
      source: string;
      trust: string;
      text: string;
    }

    const byId = new Map<string, { ep: RawEpisode; fromProvenance: boolean; lexScore: number }>();
    const addRow = (r: RawRow, fromProvenance: boolean, lexScore: number) => {
      if (this.matchesNegative(r.text)) return;
      const existing = byId.get(r.id);
      if (existing) {
        if (fromProvenance) existing.fromProvenance = true;
        if (lexScore > existing.lexScore) existing.lexScore = lexScore;
        return;
      }
      byId.set(r.id, {
        ep: {
          seq: r.rid,
          id: r.id,
          ts: r.ts,
          source: r.source,
          trust: isTrust(r.trust) ? r.trust : "user",
          text: r.text,
        },
        fromProvenance,
        lexScore,
      });
    };

    // Lane A: direct provenance lookup from recalled facts' source_ids
    const srcIds = [...new Set((opts.sourceIds ?? []).filter(Boolean))].slice(0, 24);
    if (srcIds.length > 0) {
      const ph = srcIds.map(() => "?").join(",");
      const rows = this.db
        .prepare(`SELECT rid, id, ts, source, trust, text FROM raw_episodes WHERE id IN (${ph})`)
        .all(...srcIds) as unknown as RawRow[];
      for (const r of rows) addRow(r, true, 0);
    }

    // Lane B: FTS5 trigram + LIKE lexical scan across all raw_episodes
    const gramsList = lanes.map((l) => buildGrams(l));
    const candRids = new Set<number>();
    const likeStmt = this.db.prepare("SELECT rid FROM raw_episodes WHERE lower(text) LIKE ? ESCAPE '\\' LIMIT 24");
    for (const g of gramsList) {
      if (g.fts.length > 0) {
        try {
          const rows = this.db
            .prepare("SELECT rowid AS rid FROM raw_episodes_fts WHERE raw_episodes_fts MATCH ? LIMIT 32")
            .all(ftsExpr(g.fts)) as unknown as Array<{ rid: number }>;
          for (const r of rows) candRids.add(r.rid);
        } catch {
          /* ignore malformed FTS query */
        }
      }
      for (const gram of g.like.slice(0, 12)) {
        const rows = likeStmt.all(`%${escapeLike(gram)}%`) as unknown as Array<{ rid: number }>;
        for (const r of rows) candRids.add(r.rid);
      }
    }

    if (candRids.size > 0) {
      const rids = [...candRids].slice(0, 60);
      const ph = rids.map(() => "?").join(",");
      const rows = this.db
        .prepare(`SELECT rid, id, ts, source, trust, text FROM raw_episodes WHERE rid IN (${ph})`)
        .all(...rids) as unknown as RawRow[];
      for (const r of rows) {
        let bestSc = 0;
        for (const g of gramsList) {
          const sc = scoreText(r.text, g);
          if (sc > bestSc) bestSc = sc;
        }
        if (bestSc >= 1) addRow(r, false, bestSc);
      }
    }

    if (byId.size === 0) return [];

    // Cap candidate pool before optional reranking
    const pool = [...byId.values()]
      .sort((a, b) => Number(b.fromProvenance) - Number(a.fromProvenance) || b.lexScore - a.lexScore || b.ep.seq - a.ep.seq)
      .slice(0, 12);

    let chosen: RawEpisode[];
    if (this.reranker && q) {
      try {
        const reranked = await this.reranker.rerank(
          q,
          pool.map((p) => p.ep.text),
          Math.min(pool.length, Math.max(limit * 2, 6)),
        );
        const kept: Array<{ ep: RawEpisode; score: number }> = [];
        for (const item of reranked) {
          const cand = pool[item.index];
          if (!cand) continue;
          const floor = cand.fromProvenance ? 0.25 : 0.34;
          if (item.score >= floor) kept.push({ ep: cand.ep, score: item.score });
        }
        chosen = kept
          .sort((a, b) => b.score - a.score)
          .slice(0, limit)
          .map((x) => x.ep);
      } catch (err) {
        this.onDegrade?.("reranker", err);
        chosen = pool.slice(0, limit).map((x) => x.ep);
      }
    } else {
      chosen = pool.slice(0, limit).map((x) => x.ep);
    }

    // Chronological order so the agent can read progression, updates, and ordering directly
    return chosen.sort((a, b) => a.ts.localeCompare(b.ts) || a.seq - b.seq);
  }

  private async vectorSearchWithVec(
    query: string,
    tagFilter: Set<string> | null,
    topK: number,
    floor: number,
    scope?: ScopeFilter,
    precomputedVec?: Float32Array | null,
    precomputedIndex?: VectorIndex | null,
  ): Promise<{ hits: Array<{ fact: MemoryFact; score: number }>; queryVec: Float32Array | null; index: VectorIndex | null }> {
    if (!this.embedder) return { hits: [], queryVec: null, index: null };
    const qVec = precomputedVec ?? (await this.embedQueries([query]))[0] ?? null;
    if (!qVec) return { hits: [], queryVec: null, index: null };

    const index = precomputedIndex ?? this.getVectorIndex(this.embedder.model, scope);
    const rawHits = scanVectorIndex(index, qVec, floor);
    rawHits.sort((a, b) => b.score - a.score);

    const slice = rawHits.slice(0, topK * 3);
    const factMap = this.getFactsMap(slice.map((x) => x.factId));
    const scored: Array<{ fact: MemoryFact; score: number }> = [];
    for (const r of slice) {
      const f = factMap.get(r.factId);
      if (!f || !this.passesScope(f, scope) || !this.passesTags(f, tagFilter)) continue;
      scored.push({ fact: f, score: r.score });
      if (scored.length >= topK) break;
    }
    return { hits: scored, queryVec: qVec, index };
  }

  private async vectorSearch(
    query: string,
    tagFilter: Set<string> | null,
    topK: number,
    floor: number,
    scope?: ScopeFilter,
  ): Promise<Array<{ fact: MemoryFact; score: number }>> {
    return (await this.vectorSearchWithVec(query, tagFilter, topK, floor, scope)).hits;
  }

  private expandOneHop(
    seedIds: string[],
    tagFilter: Set<string> | null,
    limit: number,
    scope?: ScopeFilter,
    queryVec?: Float32Array | null,
    vecIndex?: VectorIndex | null,
  ): MemoryFact[] {
    if (seedIds.length === 0) return [];
    const seen = new Set(seedIds);
    const placeholders = seedIds.map(() => "?").join(",");
    const scopeCond = this.scopeSql(scope, "f");

    const rows = this.db
      .prepare(
        `SELECT DISTINCT fe2.fact_id AS id, fe2.entity_key AS entity_key
         FROM fact_entities fe1
         JOIN fact_entities fe2 ON fe1.entity_key = fe2.entity_key
         JOIN facts f ON f.id = fe2.fact_id
         WHERE fe1.fact_id IN (${placeholders})
           AND ${scopeCond}`,
      )
      .all(...seedIds) as unknown as Array<{ id: string; entity_key: string }>;

    const matchedKeys = [...new Set(rows.map((r) => r.entity_key))];
    if (matchedKeys.length === 0) return [];

    // Hub-node IDF weighting: 1 / log2(2 + degree) penalizes mega-hubs
    const degMap = new Map<string, number>();
    for (let i = 0; i < matchedKeys.length; i += 400) {
      const chunk = matchedKeys.slice(i, i + 400);
      const ph = chunk.map(() => "?").join(",");
      const degRows = this.db
        .prepare(
          `SELECT fe.entity_key, COUNT(*) AS cnt
           FROM fact_entities fe
           JOIN facts f ON f.id = fe.fact_id
           WHERE fe.entity_key IN (${ph}) AND ${scopeCond}
           GROUP BY fe.entity_key`,
        )
        .all(...chunk) as unknown as Array<{ entity_key: string; cnt: number }>;
      for (const d of degRows) degMap.set(d.entity_key, d.cnt);
    }

    const scoreById = new Map<string, number>();
    for (const r of rows) {
      if (seen.has(r.id)) continue;
      const deg = degMap.get(r.entity_key) ?? 1;
      const weight = 1 / Math.log2(2 + deg);
      scoreById.set(r.id, (scoreById.get(r.id) ?? 0) + weight);
    }

    const qUnit = queryVec && vecIndex && vecIndex.ids.length > 0 ? normalizeVector(queryVec) : null;
    const rankedIds = [...scoreById.entries()]
      .map(([id, idfScore]) => {
        if (!qUnit || !vecIndex) return [id, idfScore] as const;
        const sim = cosineInIndex(vecIndex, id, qUnit);
        const combined = sim === null ? idfScore : idfScore * (0.4 + 0.6 * Math.max(0, sim));
        return [id, combined] as const;
      })
      .sort((a, b) => b[1] - a[1])
      .slice(0, limit * 3)
      .map(([id]) => id);
    if (rankedIds.length === 0) return [];

    const factMap = this.getFactsMap(rankedIds);
    const out: MemoryFact[] = [];
    for (const id of rankedIds) {
      const f = factMap.get(id);
      if (!f || !this.passesScope(f, scope) || !this.passesTags(f, tagFilter)) continue;
      out.push(f);
      if (out.length >= limit) break;
    }
    return out;
  }
}
