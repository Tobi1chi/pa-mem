#!/usr/bin/env node
// Nightly Dreaming for one store, with a byte checkpoint for date-partitioned day logs.
// Usage: pa-mem-dream <dir>   (store: <dir>/mem.db)
// env: BAILIAN_API_KEY (may be a dummy behind a key-injecting relay), PA_BAILIAN_BASE, PA_EMBED_URL /
//   PA_EMBED_MODEL / PA_EMBED_INSTRUCT (must match the embedder the plugin used for this store),
//   PA_CHAT_PROVIDER (bailian | openai, with PA_CHAT_API_KEY or OPENAI_API_KEY), PA_CHAT_MODEL, PA_CHAT_URL, TZ (default Asia/Shanghai),
//   PA_DAYLOG_DIR, PA_DAYLOG_KEEP_DAYS, PA_DAYLOG_MAX_MB, PA_DAYLOG_REPLY_TOOLS.
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { PaMemory, type DreamingRunSummary, type SessionEntry } from "@pa-mem/core";
import { createDreamingStack } from "@pa-mem/providers";
import { DEFAULT_REPLY_TOOLS } from "../src/daylog-entries.ts";
import { DEFAULT_DAY_LOG, DEFAULT_TIME_ZONE, runDayLogDreaming } from "../src/daylog.ts";

const dir = process.argv[2];
if (!dir) {
  console.error("usage: pa-mem-dream <dir>");
  process.exit(2);
}
const { embedder, chat } = createDreamingStack({
  bailianApiKey: process.env.BAILIAN_API_KEY,
  bailianBaseUrl: process.env.PA_BAILIAN_BASE || undefined,
  embedUrl: process.env.PA_EMBED_URL || undefined,
  embedModel: process.env.PA_EMBED_MODEL || undefined,
  embedInstruct: process.env.PA_EMBED_INSTRUCT || undefined,
  chatProvider: process.env.PA_CHAT_PROVIDER === "openai" ? "openai" : "bailian",
  chatModel: process.env.PA_CHAT_MODEL || undefined,
  openaiChatUrl: process.env.PA_CHAT_URL || undefined,
  openaiApiKey: process.env.PA_CHAT_API_KEY || process.env.OPENAI_API_KEY,
});
const mem = new PaMemory({ dbPath: join(dir, "mem.db"), embedder });
const timeZone = process.env.TZ || DEFAULT_TIME_ZONE;
const legacy = join(dir, "day.jsonl");
const dayLogDir = process.env.PA_DAYLOG_DIR || join(dir, "daylog");

function report(r: DreamingRunSummary | undefined, entries: number, started: number) {
  console.log(JSON.stringify({
    status: r?.status ?? "empty", error: r?.error, ms: Date.now() - started, entries, filtered: r?.filteredEntries ?? 0,
    newFacts: (r?.newFacts ?? []).map(f => ({ id: f.id, text: f.text, kind: f.kind, trust: f.provenance.trust, expiresAt: f.expiresAt, entities: f.entities })),
    invalidated: (r?.invalidatedFactIds ?? []).map(id => ({ id, text: mem.getFact(id)?.text })),
    rejected: r?.rejectedInvalidations ?? null, digest: r?.digest ?? null,
  }));
}

try {
  const hasLegacy = existsSync(legacy);
  const hasDayLog = existsSync(dayLogDir);
  if (hasLegacy || !hasDayLog) {
    const entries: SessionEntry[] = hasLegacy
      ? readFileSync(legacy, "utf8").split("\n").filter(Boolean).map(line => JSON.parse(line))
      : [];
    const started = Date.now();
    const result = await mem.runDreaming(entries, chat, new Date(), { clearStaging: true, timeZone });
    report(result, entries.length, started);
  }
  if (hasDayLog) {
    const started = Date.now();
    const now = new Date();
    const retention = {
      keepDays: Number(process.env.PA_DAYLOG_KEEP_DAYS ?? DEFAULT_DAY_LOG.keepDays),
      maxMB: Number(process.env.PA_DAYLOG_MAX_MB ?? DEFAULT_DAY_LOG.maxMB),
    };
    const replyTools = process.env.PA_DAYLOG_REPLY_TOOLS?.split(",").map(name => name.trim()).filter(Boolean) ?? DEFAULT_REPLY_TOOLS;
    const { entries, result } = await runDayLogDreaming(dayLogDir, now, timeZone, retention, replyTools,
      (batch, earlierContext) => mem.runDreaming(batch, chat, now, { clearStaging: true, timeZone, earlierContext }));
    report(result, entries, started);
  }
} finally {
  mem.close();
}
