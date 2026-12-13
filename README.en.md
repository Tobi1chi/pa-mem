<div align="center">

<img src="https://raw.githubusercontent.com/Tobi1chi/DSH-OpenPA/main/brand/A-%E9%9D%9B%E8%93%9D%E5%BA%95%E5%A5%B6%E7%99%BD%E7%8C%AB.png" width="56" alt="DSH-OpenPA" />

# pa-mem

**Local SQLite long-term memory for personal assistants: zero-LLM daytime notes, nightly Dreaming consolidation, and planned hybrid recall.**

[简体中文](README.md) · **English**

[![Ecosystem](https://img.shields.io/badge/Ecosystem-DSH--OpenPA-4150D6?style=flat-square)](https://github.com/Tobi1chi/DSH-OpenPA)
![Node](https://img.shields.io/badge/Node-%3E%3D24.9-339933?style=flat-square)
![DSH](https://img.shields.io/badge/DSH-0.2.2--rc.5-5B6EE1?style=flat-square)
![Status](https://img.shields.io/badge/Status-Default_Assembly-4150D6?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)

[Overview](https://github.com/Tobi1chi/DSH-OpenPA/blob/main/README.en.md) · [App Assembly](https://github.com/Tobi1chi/DSH-OpenPA/blob/main/SERVER.en.md) · [Module Docs](https://github.com/Tobi1chi/DSH-OpenPA/blob/main/docs/modules/pa-mem.md)

</div>

---

## Overview

`pa-mem` is a long-term memory module for personal-assistant agents:

- Users mention facts about themselves in passing (`"我对花生过敏"`, `"下周三搬家"`, `"老王的合同月底前签"`), which `pa-mem` keeps in a local SQLite store.
- Each night, Dreaming consolidates the day's chats into dated facts with valid/invalid timelines.
- When a later question needs some of them, only those relevant facts are handed to the agent.

### Problems Addressed

- **Cross-chat forgetting**: Every new chat starts from zero. A recent-turn window only helps until ordinary work chats push personal facts out.
- **Facts change over time**: People move, switch phones, and reschedule. Old facts must stop counting as current without being deleted, because users ask what they had before.
- **Full recall without fabrication**: One sentence can touch several facts that must all be retrieved; unmentioned facts must return "I don't know" instead of a near match.
- **Selective lookup without overreach**: General technical questions, small talk, or venting should not pull in personal memories, and the agent should never search disk or the web for personal facts.
- **Fast and cheap per turn**: Memory must not add multiple model calls per turn, invalidate prompt caches, or delay the first token.

## Packages & Model Ports

| Package | Contents | Depends on |
|---|---|---|
| [`@pa-mem/core`](packages/core/package.json) | All generic `PaMemory` logic:<br>• Storage: schema, facts with valid/invalid time, entity directory, same-day notes<br>• Retrieval: recall, deep search<br>• Writing: corrections and morning-digest fixes, two-stage Dreaming with write guards<br>• Rerank calibration, query-planner prompt<br>• Host-neutral tool descriptors and memory guide | Node ≥ 24.9 only (`node:sqlite`) |
| [`@pa-mem/providers`](packages/providers/package.json) | Bailian (DashScope) embedding, rerank, and chat; OpenAI chat; `createMemoryStack()`. Embedding and chat speak the OpenAI-compatible format, so llama-server, Ollama, and vLLM work too | `@pa-mem/core` |
| [`@pa-mem/dsh`](packages/dsh/package.json) | Cordis plugin, [`cordis.patch.yml`](packages/dsh/cordis.patch.yml), optional persona section, `pa-mem-dream` CLI, and bundle packer | `@pa-mem/core`, `@pa-mem/providers` |

`@pa-mem/core` talks to models only through four ports:

```ts
interface EmbedderPort { model: string; embed(texts: string[]): Promise<Float32Array[]>; embedQuery?(texts: string[]): Promise<Float32Array[]> }
interface RerankerPort { model: string; rerank(query: string, docs: string[], topN?: number): Promise<{ index: number; score: number }[]> }
interface QueryPlannerPort { model: string; plan(query: string, ctx?: PlannerContext): Promise<QueryPlan> }
interface LlmPort { complete(req: { system: string; user: string; json?: boolean }): Promise<string> }
```

`createLlmQueryPlanner(llm, { model })` turns any `LlmPort` into a query planner.

## Usage

### As a Library

```ts
import { PaMemory } from "@pa-mem/core";
import { createMemoryStack } from "@pa-mem/providers";

const { embedder, reranker, planner, chat } = createMemoryStack({ bailianApiKey: process.env.BAILIAN_API_KEY! });
const mem = new PaMemory({ dbPath: "./mem.db", embedder, reranker, planner });

// during the day: each turn's user text goes to same-day notes, recallable right away
mem.addStagingNote({ sessionId: "s1", text: "我对花生轻微过敏", trust: "user" });
const hits = await mem.recall("今晚吃宫保鸡丁行吗", { sessionId: "s2" });

// nightly: entries are the day's turns ({ id, ts, role, source, trust, text })
await mem.runDreaming(entries, chat, new Date(), { clearStaging: true, timeZone: "Asia/Shanghai" });
```

With the planner, reranker, or embedder left out, recall uses whatever is present, down to lexical search alone. Switching models only requires implementing the matching port.

### With DSH

Build a self-contained bundle directory containing the plugin, Dreaming CLI, and vendored copies of `core` and `providers`:

```bash
npm run pack:dsh -- ./dist/pa-memory-bundle
```

Link it into a DSH profile's `node_modules` and apply its [`cordis.patch.yml`](packages/dsh/cordis.patch.yml). The plugin does three things:

1. **Automatic recall (all sessions)**: Triggered by user messages and `pa-agentmsg` inbox batches by default; appends `<pa-memory-recall>` after the current messages on a hit.
2. **Memory tools**: All sessions can call `memory_deep_search` over long-term memory and same-day notes; only the main session can use `memory_feedback`.
3. **Staging & raw logging**: At turn end, the main session writes user text to same-day notes. With raw logging enabled, incoming messages, assistant text, tool calls, and results are appended as DSH events occur, including turns without a user message.

#### Environment Variables

| Variable | Meaning (default) |
|---|---|
| `BAILIAN_API_KEY` | Needed for any Bailian embedding, rerank, or chat model; a key-injecting relay can use a placeholder |
| `PA_MEMORY_DB` | Store path |
| `PA_DAYLOG_DIR` | Setting this enables raw logging in the plugin; Dreaming reads this directory and defaults to `<dir>/daylog` |
| `PA_DAYLOG_KEEP_DAYS`, `PA_DAYLOG_MAX_MB` | Retention window and size cap (defaults: 365 local dates, 200 MiB); set either to `0` to remove that limit |
| `PA_DAYLOG_REPLY_TOOLS` | Comma-separated names of the tools Dreaming treats as user-visible replies (default: `im_send`) |
| `TZ` | Time zone for log dates and Dreaming (default: `Asia/Shanghai`) |
| `PA_MAIN_SESSION` | DSH session ID with write access (default: `pa-main`); an explicit empty string enables writes and feedback for every session |
| `PA_AUTO_RECALL`, `PA_GUIDE`, `PA_FEEDBACK`, `PA_STAGING` | `0` turns each off (all on by default) |
| `PA_PERSONA` | `1` adds the 小拾 persona section (off by default) |
| `PA_BAILIAN_BASE` | Send Bailian calls to this base URL |
| `PA_EMBED_URL`, `PA_EMBED_MODEL`, `PA_EMBED_INSTRUCT` | Use a local OpenAI-compatible embedder |
| `PA_RERANK_URL`, `PA_RERANK_MODEL` | Use a compatible rerank endpoint, such as a local `llama-server` `/rerank`; default model name is `qwen3-reranker:4b-q8_0` |
| `PA_CHAT_PROVIDER`, `PA_CHAT_MODEL`, `OPENAI_API_KEY` | Planner / Dreaming chat model (`bailian`, `qwen3.8-flash` by default) |
| `PA_CHAT_URL`, `PA_CHAT_API_KEY` | With `PA_CHAT_PROVIDER=openai`, another OpenAI-compatible chat endpoint (e.g. `https://api.deepseek.com/chat/completions`) and its key; the key defaults to `OPENAI_API_KEY` |

- **Cordis config**: Set `recallKinds` (default `["user", "pa-agentmsg"]`) to choose recall triggers. User text comes first when both arrive in one step; queries with an inbox batch are capped at 2,000 characters. Bailian settings can be omitted when embedding and rerank use local endpoints and chat uses `openai`.
- **Raw log & retention**: Writes one `YYYY-MM-DD.jsonl` file per local date (directory mode `0700`, file mode `0600`). Configure `dayLog.keepDays` and `dayLog.maxMB` in Cordis for plugin-side retention. Cleanup runs at date rollover and after a successful Dreaming run; age-based cleanup removes processed files, while size-based cleanup removes from the oldest file and logs a warning if it discards unprocessed records.

#### Nightly Dreaming

Run Dreaming nightly (e.g. via cron) against the store directory (`<dir>/mem.db`):

```bash
node dist/pa-memory-bundle/dream.ts /path/to/store-dir
```

- Dreaming reads new complete lines and saves byte offsets in `.dreamed.json` inside the log directory after success.
- Stage 1 sees user text and successful user-visible replies, with up to 10 previously processed user or assistant messages for context; inbox and other tool content is kept in the raw log.
- `<dir>/day.jsonl` still works with the legacy format. When both formats exist, Dreaming processes them separately; byte offsets and retention apply only to the new log directory.
- Dreaming uses only embedding and chat settings, and embedder settings must match the ones the plugin used for that store.

### Development

```bash
npm install
npm test            # node --test, no network
npm run typecheck   # tsc, strict
```

Node ≥ 24.9 runs `.ts` sources directly with no build step.

[`packages/core/test/leak-guard.test.ts`](packages/core/test/leak-guard.test.ts) checks that no source file contains entities or phrases from the evaluation datasets:
- Reads datasets from [pa-mem-bench](https://github.com/Tobi1chi/pa-mem-bench), via `PA_MEM_BENCH` or a sibling checkout.
- Rules in prompts and code must stay abstract and must never be tuned on hold-out sets.

## How It Works

### Writing: Notes by Day, Dreaming by Night

- **Same-day notes**:
  - Each turn's user text is written without embedding (<1 ms).
  - Enforces a total size cap, refuses untrusted sources, and drops small talk; same-day recall across chats sees these notes immediately.
- **Two-stage Dreaming**:
  1. Draft candidate facts: one aspect per fact; changes written as "originally …, changed to …" with timestamp and source message.
  2. Reconcile candidates against similar stored facts: `ADD / SUPERSEDE / MERGE / NOOP`.
- **Write guards** in code refuse invalidations that would lose a time/weekday/number, rewrites across years, question-only turns, near-duplicates, and merges missing old content.
- **History preservation**: Old versions are closed with `invalid_at` rather than deleted, so queries about earlier states still work.

### Reading: Decide Whether to Look, Then Look per Direction

1. The **query planner (LLM)** decides whether personal memory is needed and splits the query into 1–5 search directions using three inputs:
   - a 2-level entity directory of the store, frozen daily for prompt caching
   - today's notes
   - off-directory tail hints
2. **Per-direction hybrid retrieval**: Each direction runs FTS5 + vector search, IDF-weighted 1-hop entity expansion, RRF fusion, and a calibrated reranker threshold; directions contribute results round-robin so one strong direction cannot crowd out others.
3. **Deterministic backstops**:
   - When the planner refuses but the query names a concrete stored entity, recall searches for that entity anyway.
   - "Am I still using the old X?" follows the supersede chain to the current version.
4. **Graceful degradation**: When a remote stage fails, recall degrades step by step (`planner → hybrid + rerank → hybrid → lexical`) and never throws.

### Agent Side

- On a hit, `<pa-memory-recall>` is appended **after** the user's message so the system prompt remains static and prompt caching keeps working.
- A short memory guide instructs the model to trust that block, call `memory_deep_search` only when it can name the missing personal fact, and never look on disk or the web for personal facts.
- `memory_feedback` is restricted to explicit user corrections, never external content.

## Results

All numbers come from [pa-mem-bench](https://github.com/Tobi1chi/pa-mem-bench), which hosts the datasets, scripts, and per-item results.

### End-to-End Agent Evaluation

Every arm is the same DeepSeek agent in a bubblewrap sandbox with only the memory plugin swapped, and every turn starts a fresh chat. All sets below are hold-outs that `pa-mem` was never tuned on.

| Evaluation | pa-mem | prime | mnemon |
|---|---|---|---|
| Read: H1/H2 hold-outs, 100 items, judged correct | **90** | 87 | 81 |
| Read: harder H3 hold-out, 40 items (partial = 0.5) | **34.5** | 33.5 | 23.5 |
| Write path: S2 hold-out, same-day answers | **10/10** | 8/10 | 5/10 |
| Write path: S2, next-day answers | **9/9** | 8/9 | 3/9 |
| Write path: wrong, useless, or duplicate new entries | **0** | 5 | 2 |
| Write path: background LLM calls | 0 (one nightly Dreaming) | 68 | 0 |

### Work-Noise Interference

3 MemBench scenarios, 26 probes: teach first, insert K real coding-work chats, then probe.

| System | K = 0 | K = 240 (239 actual) |
|---|---|---|
| pa-mem | 22 | **19** |
| dsh-world, 200-turn window | 23 | 13 |
| dsh-world, 20-turn window | 19 | 17 |

For `dsh-world` with a 200-turn window, the largest prompt per probe grew from 9.1k to 36.9k tokens at K = 240. `pa-mem` injects only the few recalled facts, so its prompt does not grow with work volume.

### Memory Module Alone (No Agent)

- **v3, 600 items**: 547/600 (91.2%).
- **H1 hold-out**: 133/138.
- **H2 hold-out**: 74/90.
- **Scale**: from 65 to 5,065 facts, deep search p50 is 0.99 s and auto recall p50 is 3.0 s.
- **60 days of nightly Dreaming**: 0 wrong invalidations; 9 of 11 changes and 10 of 13 new facts recalled.

### Known Weaknesses

- **Behind on MemBench**: On all 140 probes, `pa-mem` scored 90 vs. `mnemon` 120 using code from **before** the Dreaming write-path fixes. After the fixes:
  - Replaying Dreaming over the same chats raises recoverable points from 72/120 to 89/120.
  - On a 3-scenario subset, the agent score went from 14/26 to 22/26 (`mnemon` 20/26).
  - The full end-to-end MemBench run has not been redone yet.
- **Weak on ordering questions**: MemBench ordering is 1/5.
- **Misses long-tail facts outside the directory**: H2 `tail_hint` is 6/12; when the planner cannot see an entity in the directory, it decides no lookup is needed.
- **Near-entity traps**: Abstention items in the 100-item H1/H2 run scored 8/12.
- **Slower turns**: On the same 100 items, turn p50 is 9.0 s for `pa-mem` vs. 6.2 s for `prime`.

## Why pa-mem & Scope

- **Built for Chinese personal assistants**: Rules, data, and evaluation use personal facts in casual Chinese; negatives cover shared-name tech terms and near-entity traps.
- **Accurate writes with history**: Write guards prevent bad invalidations, and old versions remain queryable.
- **Resilient to work noise**: On-demand recall holds steady after ~240 work chats without context bloat.
- **Low cost & cache-friendly**: Daytime notes make no model calls, Dreaming runs once nightly, `<pa-memory-recall>` goes at the end of the conversation to preserve prompt cache, and remote failures degrade gracefully.
- **Local, light, and swappable**: One SQLite file holds all state with no separate vector DB; with local models nothing leaves the machine (cloud models receive only relevant text). Built-in rerank calibration (`Qwen3-Reranker-4B` profiled) avoids re-tuning recall thresholds when swapping rerankers.
- **Reproducible evaluation**: Datasets, sandboxed harness, per-item results, and leak-guard tests are open.

> These comparisons cover only memory plugins in the DSH ecosystem (`prime`, `mnemon`, `dsh-world`). `pa-mem` has not yet been compared with memory solutions for other frameworks.

## License

[MIT](LICENSE)
