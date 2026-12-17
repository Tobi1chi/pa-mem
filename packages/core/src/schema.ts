import { fail as invariantFailure } from "node:assert/strict";
import { mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { DatabaseSync } from "node:sqlite";

export const SCHEMA_VERSION = 9;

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
  said_at         TEXT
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

-- PA's own observations and thoughts, separate from user quotes and fact evidence.
CREATE TABLE IF NOT EXISTS journal_entries (
  id        INTEGER PRIMARY KEY,
  day       TEXT NOT NULL,
  ts        TEXT NOT NULL,
  content   TEXT NOT NULL,
  refs      TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS journal_entries_day ON journal_entries(day, id);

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
  start_pos INTEGER NOT NULL DEFAULT 0,
  end_pos INTEGER NOT NULL DEFAULT 0,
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
  author TEXT NOT NULL DEFAULT 'user',
  outcome TEXT NOT NULL DEFAULT 'observed',
  result_ref TEXT,
  saved_result TEXT,
  scope TEXT NOT NULL DEFAULT 'private',
  origin TEXT,
  daylog TEXT,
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
  const version = (db.prepare("PRAGMA user_version").get() ?? invariantFailure("Expected db.prepare")).user_version;
  if (version !== SCHEMA_VERSION && (version !== 0 || db.prepare("SELECT 1 FROM sqlite_master WHERE type='table' LIMIT 1").get())) {
    db.close();
    throw new Error("旧记忆库不能直接打开。保留旧目录，指定新的 PA_RUN 后运行 bin/pa memory-init。");
  }
  if (dbPath !== ":memory:") {
    db.exec("PRAGMA journal_mode = WAL");
    db.exec("PRAGMA synchronous = NORMAL");
    db.exec("PRAGMA busy_timeout = 5000");
  }
  db.exec("PRAGMA foreign_keys=ON");
  db.exec(DDL);

  db.exec(`
    CREATE INDEX IF NOT EXISTS evidence_reverse ON fact_evidence(ref,fact_id);
    CREATE INDEX IF NOT EXISTS facts_order ON facts(valid_at DESC,id);
    CREATE INDEX IF NOT EXISTS facts_revisions ON facts(invalidated_by);
    CREATE INDEX IF NOT EXISTS raw_order ON raw_episodes(ts DESC,id);
    CREATE INDEX IF NOT EXISTS raw_source ON raw_episodes(source,ts DESC,id);
    CREATE INDEX IF NOT EXISTS raw_origin ON raw_episodes(origin);
    CREATE TABLE IF NOT EXISTS episode_logs(id TEXT, ref TEXT, PRIMARY KEY(id,ref));
    CREATE INDEX IF NOT EXISTS log_episodes ON episode_logs(ref,id);
    CREATE TABLE IF NOT EXISTS reply_sources(
      reply TEXT REFERENCES raw_episodes(id) ON DELETE CASCADE, ref TEXT NOT NULL, at TEXT NOT NULL,
      PRIMARY KEY(reply,ref,at));
    CREATE INDEX IF NOT EXISTS reply_sources_by_ref ON reply_sources(ref,at);
    CREATE INDEX IF NOT EXISTS raw_daylog ON raw_episodes(daylog);
    CREATE TABLE IF NOT EXISTS documents(doc TEXT PRIMARY KEY,revision INTEGER NOT NULL DEFAULT 0);
    INSERT OR IGNORE INTO documents(doc) VALUES ('user'),('self'),('revocation');
    CREATE TABLE IF NOT EXISTS understandings(
      doc TEXT NOT NULL CHECK(doc IN ('user','self')), id TEXT NOT NULL, revision INTEGER NOT NULL,
      title TEXT NOT NULL, content TEXT NOT NULL, section TEXT NOT NULL, position INTEGER NOT NULL,
      status TEXT NOT NULL, at TEXT NOT NULL, PRIMARY KEY(doc,id,revision));
    CREATE UNIQUE INDEX IF NOT EXISTS current_entry ON understandings(doc,id) WHERE status='active';
    CREATE TABLE IF NOT EXISTS supports(
      doc TEXT NOT NULL,id TEXT NOT NULL,revision INTEGER NOT NULL,fact_id TEXT NOT NULL REFERENCES facts(id),
      PRIMARY KEY(doc,id,revision,fact_id), FOREIGN KEY(doc,id,revision) REFERENCES understandings(doc,id,revision) ON DELETE CASCADE);
    CREATE INDEX IF NOT EXISTS supports_reverse ON supports(fact_id,doc,id,revision);
    CREATE TABLE IF NOT EXISTS tombstones(ref TEXT PRIMARY KEY,at TEXT NOT NULL);

    CREATE TABLE IF NOT EXISTS cycles(
      batch TEXT UNIQUE NOT NULL, boundary INTEGER NOT NULL, end_time INTEGER NOT NULL,
      journal_end INTEGER NOT NULL, snapshot TEXT NOT NULL, created_at TEXT NOT NULL);
    CREATE TABLE IF NOT EXISTS journal_requests(id TEXT PRIMARY KEY,entry INTEGER NOT NULL REFERENCES journal_entries(id));
    CREATE TABLE IF NOT EXISTS dream_versions(date TEXT PRIMARY KEY,versions TEXT NOT NULL);
  `);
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
