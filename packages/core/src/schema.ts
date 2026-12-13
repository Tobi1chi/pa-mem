import { mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { DatabaseSync } from "node:sqlite";

export const SCHEMA_VERSION = 6;

const DDL = `
CREATE TABLE IF NOT EXISTS facts (
  rid             INTEGER PRIMARY KEY,
  id              TEXT NOT NULL UNIQUE,
  text            TEXT NOT NULL,
  valid_at        TEXT NOT NULL,
  invalid_at      TEXT,
  created_at      TEXT NOT NULL,
  provenance      TEXT NOT NULL,
  inferred        INTEGER NOT NULL DEFAULT 0,
  invalidated_by  TEXT,
  invalid_reason  TEXT,
  run_id          TEXT,
  kind            TEXT NOT NULL DEFAULT 'fact',
  expires_at      TEXT,
  archived_at     TEXT,
  rescued_count   INTEGER NOT NULL DEFAULT 0,
  last_recalled_at TEXT,
  subject         TEXT,
  aspect          TEXT,
  fact_key        TEXT,
  said_at         TEXT,
  source_ids      TEXT
);
CREATE INDEX IF NOT EXISTS facts_valid ON facts(invalid_at, created_at);

-- Entity nodes: participate in 1-hop expansion
CREATE TABLE IF NOT EXISTS fact_entities (
  fact_id     TEXT NOT NULL,
  entity      TEXT NOT NULL,
  entity_key  TEXT NOT NULL,
  PRIMARY KEY (fact_id, entity_key)
);
CREATE INDEX IF NOT EXISTS fact_entities_key ON fact_entities(entity_key);

-- Generic tags: filter only, never expand
CREATE TABLE IF NOT EXISTS fact_tags (
  fact_id  TEXT NOT NULL,
  tag      TEXT NOT NULL,
  tag_key  TEXT NOT NULL,
  PRIMARY KEY (fact_id, tag_key)
);
CREATE INDEX IF NOT EXISTS fact_tags_key ON fact_tags(tag_key);

-- FTS5 trigram index synced manually with facts.rid
CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(text, tokenize = 'trigram');

-- Float32 embeddings stored directly in SQLite (zero native extension risk)
CREATE TABLE IF NOT EXISTS fact_embeddings (
  fact_id  TEXT NOT NULL,
  model    TEXT NOT NULL,
  dim      INTEGER NOT NULL,
  vec      BLOB NOT NULL,
  PRIMARY KEY (fact_id, model)
);

-- Same-day append-only staging notes (cleared by nightly Dreaming)
CREATE TABLE IF NOT EXISTS staging_notes (
  id          INTEGER PRIMARY KEY AUTOINCREMENT,
  session_id  TEXT NOT NULL,
  ts          TEXT NOT NULL,
  trust       TEXT NOT NULL DEFAULT 'user',
  text        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS staging_notes_ts ON staging_notes(ts, id);

-- Persisted daily snapshots & metadata (e.g. frozen entity directory)
CREATE TABLE IF NOT EXISTS meta_snapshots (
  key         TEXT PRIMARY KEY,
  value       TEXT NOT NULL,
  updated_at  TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dreaming_runs (
  id            TEXT PRIMARY KEY,
  status        TEXT NOT NULL,
  started_at    TEXT NOT NULL,
  finished_at   TEXT,
  consolidated  INTEGER NOT NULL DEFAULT 0,
  new_facts     INTEGER NOT NULL DEFAULT 0,
  error         TEXT,
  window_since  TEXT,
  window_until  TEXT
);

CREATE TABLE IF NOT EXISTS digests (
  id            TEXT PRIMARY KEY,
  date          TEXT NOT NULL,
  items         TEXT NOT NULL,
  created_at    TEXT NOT NULL,
  delivered_at  TEXT,
  run_id        TEXT
);

CREATE TABLE IF NOT EXISTS fact_evidence (
  fact_id TEXT NOT NULL REFERENCES facts(id),
  ref     TEXT NOT NULL,
  quote   TEXT NOT NULL,
  at      TEXT NOT NULL,
  PRIMARY KEY (fact_id, ref, quote, at)
);

CREATE TABLE IF NOT EXISTS negatives (
  id         TEXT PRIMARY KEY,
  text       TEXT NOT NULL,
  embedding  BLOB,
  source     TEXT NOT NULL,
  created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dream_notes (
  date TEXT PRIMARY KEY,
  json TEXT NOT NULL
);

-- Lossless user utterance archive for deep-search provenance & ordering/detail verification
CREATE TABLE IF NOT EXISTS raw_episodes (
  rid     INTEGER PRIMARY KEY AUTOINCREMENT,
  id      TEXT NOT NULL UNIQUE,
  ts      TEXT NOT NULL,
  source  TEXT NOT NULL,
  trust   TEXT NOT NULL DEFAULT 'user',
  text    TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS raw_episodes_ts ON raw_episodes(ts, rid);
CREATE VIRTUAL TABLE IF NOT EXISTS raw_episodes_fts USING fts5(text, tokenize = 'trigram');
`;

export function openMemoryDb(dbPath: string): DatabaseSync {
  if (dbPath !== ":memory:") {
    mkdirSync(dirname(dbPath), { recursive: true });
  }
  const db = new DatabaseSync(dbPath);
  if (dbPath !== ":memory:") {
    db.exec("PRAGMA journal_mode = WAL");
    db.exec("PRAGMA synchronous = NORMAL");
    db.exec("PRAGMA busy_timeout = 5000");
  }
  db.exec(DDL);

  // Safe migration for existing v1/v2 SQLite files missing newer columns
  const cols = new Set(
    (db.prepare("PRAGMA table_info(facts)").all() as unknown as Array<{ name: string }>).map((c) => c.name),
  );
  if (!cols.has("kind")) db.exec("ALTER TABLE facts ADD COLUMN kind TEXT NOT NULL DEFAULT 'fact'");
  if (!cols.has("expires_at")) db.exec("ALTER TABLE facts ADD COLUMN expires_at TEXT");
  if (!cols.has("archived_at")) db.exec("ALTER TABLE facts ADD COLUMN archived_at TEXT");
  if (!cols.has("rescued_count")) db.exec("ALTER TABLE facts ADD COLUMN rescued_count INTEGER NOT NULL DEFAULT 0");
  if (!cols.has("last_recalled_at")) db.exec("ALTER TABLE facts ADD COLUMN last_recalled_at TEXT");
  // v4: what the fact is about (subject + aspect → fact_key, the identity a later version replaces) and when it was said
  for (const c of ["subject", "aspect", "fact_key", "said_at", "source_ids"]) if (!cols.has(c)) db.exec(`ALTER TABLE facts ADD COLUMN ${c} TEXT`);
  db.exec("CREATE INDEX IF NOT EXISTS facts_active ON facts(invalid_at, archived_at, created_at)");
  db.exec("CREATE INDEX IF NOT EXISTS facts_key ON facts(fact_key, invalid_at)");
  db.exec(`
    CREATE TABLE IF NOT EXISTS mobile_memory_requests (
      id TEXT PRIMARY KEY, fact_id TEXT NOT NULL, original_id TEXT NOT NULL, text TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS mobile_dream_batches (
      id TEXT PRIMARY KEY, date TEXT NOT NULL, changes TEXT NOT NULL, undone_at TEXT
    );
  `);

  db.exec(`PRAGMA user_version = ${SCHEMA_VERSION}`);
  return db;
}

export function tx<T>(db: DatabaseSync, fn: () => T): T {
  db.exec("BEGIN IMMEDIATE");
  try {
    const r = fn();
    db.exec("COMMIT");
    return r;
  } catch (e) {
    db.exec("ROLLBACK");
    throw e;
  }
}

export function encodeFloat32(vec: Float32Array): Uint8Array {
  return new Uint8Array(vec.buffer, vec.byteOffset, vec.byteLength);
}

export function decodeFloat32(blob: Uint8Array): Float32Array {
  const copy = new Uint8Array(blob.byteLength);
  copy.set(blob);
  return new Float32Array(copy.buffer);
}
