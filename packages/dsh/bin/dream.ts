#!/usr/bin/env node
// Nightly Dreaming for one store: read the day log the DSH plugin wrote (<dir>/day.jsonl), run the two-stage
// Dreaming, clear staging notes, print a JSON summary on the last line.
// Usage: pa-mem-dream <dir>   (store: <dir>/mem.db)
// env: BAILIAN_API_KEY (may be a dummy behind a key-injecting relay), PA_BAILIAN_BASE, PA_EMBED_URL /
//   PA_EMBED_MODEL / PA_EMBED_INSTRUCT (must match the embedder the plugin used for this store),
//   PA_CHAT_PROVIDER (bailian | openai, with OPENAI_API_KEY), PA_CHAT_MODEL, TZ (default Asia/Shanghai).
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { PaMemory, type MemoryFact } from "@pa-mem/core";
import { createMemoryStack } from "@pa-mem/providers";

const dir = process.argv[2];
if (!dir) {
  console.error("usage: pa-mem-dream <dir>");
  process.exit(2);
}
const log = join(dir, "day.jsonl");
const entries = existsSync(log) ? readFileSync(log, "utf8").split("\n").filter(Boolean).map((l) => JSON.parse(l)) : [];
const { embedder, chat } = createMemoryStack({
  bailianApiKey: process.env.BAILIAN_API_KEY ?? "dummy",
  bailianBaseUrl: process.env.PA_BAILIAN_BASE || undefined,
  embedUrl: process.env.PA_EMBED_URL || undefined,
  embedModel: process.env.PA_EMBED_MODEL || undefined,
  embedInstruct: process.env.PA_EMBED_INSTRUCT || undefined,
  chatProvider: process.env.PA_CHAT_PROVIDER === "openai" ? "openai" : "bailian",
  chatModel: process.env.PA_CHAT_MODEL || undefined,
  openaiApiKey: process.env.OPENAI_API_KEY,
});
const mem = new PaMemory({ dbPath: join(dir, "mem.db"), embedder });
const t0 = Date.now();
const r = await mem.runDreaming(entries, chat, new Date(), { clearStaging: true, timeZone: process.env.TZ || "Asia/Shanghai" });
const ms = Date.now() - t0;
const invalidated = r.invalidatedFactIds.map((id) => ({ id, text: mem.getFact(id)?.text }));
console.log(JSON.stringify({
  status: r.status, error: r.error, ms, entries: entries.length, filtered: r.filteredEntries,
  newFacts: r.newFacts.map((f: MemoryFact) => ({ id: f.id, text: f.text, kind: f.kind, trust: f.provenance.trust, expiresAt: f.expiresAt, entities: f.entities })),
  invalidated, rejected: r.rejectedInvalidations ?? null, digest: r.digest,
}));
mem.close();
