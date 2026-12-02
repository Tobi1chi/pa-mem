# pa-mem

[中文](README.md) | **English**

Long-term memory for a personal assistant: it remembers what the user told it.

## What it is

pa-mem is a long-term memory module for personal-assistant agents. Users mention facts about themselves in passing ("我对花生过敏", "下周三搬家", "老王的合同月底前签"). pa-mem keeps them in a local SQLite store and consolidates each day's chat into dated facts overnight. When a later question needs some of them, it hands only those few to the agent.

It ships as three packages:
- `@pa-mem/core`: all the generic logic, with no vendor or host code.
- `@pa-mem/providers`: Bailian and OpenAI-compatible clients; local models work too.
- `@pa-mem/dsh`: the DSH adapter.

## The problem

Memory for a personal assistant is hard in a few specific places:
- **It forgets between chats.** Every new chat starts from zero. A recent-turn window helps only until ordinary work chats push the personal facts out.
- **Things change.** People move, switch phones and reschedule. An old fact must stop counting as current, but it can't be deleted, because the user may ask what they had before.
- **Answer fully when you should, and don't make things up.** One sentence can touch several facts at once, and all of them must be found. A thing never mentioned must get "I don't know", not a near match.
- **Don't look things up when there is no need.** A general technical question, small talk or venting should not pull in personal memories. The agent should also never go looking for personal facts on disk or the web.
- **Stay fast and cheap on every turn.** Memory must not add several model calls per turn or delay the first token.

## How to use it

### As a library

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

With the planner, reranker or embedder left out, recall uses whatever is present, down to lexical search alone. Switching models means implementing the matching port (see "How it works").

### With DSH

```bash
npm run pack:dsh -- ./dist/pa-memory-bundle
```

This writes a self-contained bundle directory: the plugin and the Dreaming CLI, with core and providers vendored next to them. Link it into a DSH profile's `node_modules` and apply its `cordis.patch.yml`. The plugin does three things:
- All sessions can use automatic recall. User messages and pa-agentmsg inbox batches trigger it by default. A hit appends `<pa-memory-recall>` after the current messages.
- All sessions can use `memory_deep_search` to look up long-term memory and same-day notes. Only the main session can use `memory_feedback`.
- At turn end, the main session writes user text to same-day notes. With raw logging enabled, incoming messages, assistant text, tool calls, and results are appended as DSH events occur, including turns without a user message.

It reads its settings from the environment:

| Variable | Meaning (default) |
|---|---|
| `BAILIAN_API_KEY` | needed for any Bailian embedding, rerank, or chat model. A key-injecting relay can use a placeholder |
| `PA_MEMORY_DB` | store path |
| `PA_DAYLOG_DIR` | Setting this enables raw logging in the plugin. Dreaming reads this directory and defaults to `<dir>/daylog` |
| `PA_DAYLOG_KEEP_DAYS`, `PA_DAYLOG_MAX_MB` | Retention window and size cap. Defaults are 365 local dates and 200 MiB. Set either to `0` to remove that limit |
| `PA_DAYLOG_REPLY_TOOLS` | Comma-separated names of the tools Dreaming treats as user-visible replies. Defaults to `im_send` |
| `TZ` | Time zone for log dates and Dreaming. Defaults to `Asia/Shanghai` |
| `PA_MAIN_SESSION` | DSH session ID with write access, default `pa-main`. An explicit empty string enables writes and feedback for every session |
| `PA_AUTO_RECALL`, `PA_GUIDE`, `PA_FEEDBACK`, `PA_STAGING` | `0` turns each off (all on) |
| `PA_PERSONA` | `1` adds the 小拾 persona section (off) |
| `PA_BAILIAN_BASE` | send Bailian calls to this base URL |
| `PA_EMBED_URL`, `PA_EMBED_MODEL`, `PA_EMBED_INSTRUCT` | use a local OpenAI-compatible embedder |
| `PA_RERANK_URL`, `PA_RERANK_MODEL` | use a compatible rerank endpoint, such as a local llama-server `/rerank`. The default model name is `qwen3-reranker:4b-q8_0` |
| `PA_CHAT_PROVIDER`, `PA_CHAT_MODEL`, `OPENAI_API_KEY` | planner / Dreaming chat model (`bailian`, qwen3.8-flash) |
| `PA_CHAT_URL`, `PA_CHAT_API_KEY` | With `PA_CHAT_PROVIDER=openai`, another OpenAI-compatible chat endpoint (e.g. `https://api.deepseek.com/chat/completions`) and its key; the key defaults to `OPENAI_API_KEY` |

Set the `recallKinds` string array in the Cordis config to choose which sources trigger recall. It defaults to `["user", "pa-agentmsg"]`. User text comes first when both sources arrive in one step. A query with an inbox batch is capped at 2,000 characters. Bailian settings can be omitted when both embedding and rerank use local endpoints and chat uses `openai`.

The plugin writes a `YYYY-MM-DD.jsonl` file per local date. The directory mode is `0700` and the file mode is `0600`. Set `dayLog.keepDays` and `dayLog.maxMB` in Cordis to configure plugin-side retention. Cleanup runs at date rollover and after a successful Dreaming run. Age-based cleanup removes processed files. Size-based cleanup starts with the oldest file and logs a warning when it discards unprocessed records.

Run Dreaming nightly (for example from cron) on the store's directory. The database is `<dir>/mem.db`.

```bash
node dist/pa-memory-bundle/dream.ts /path/to/store-dir
```

Dreaming reads new complete lines and saves byte offsets in the log directory's `.dreamed.json` after success. Stage 1 sees user text and successful user-visible replies, with up to 10 previously processed user or assistant messages for context. Inbox and other tool content is kept in the raw log.

`<dir>/day.jsonl` still works with the legacy format. When both formats exist, Dreaming processes them separately. Byte offsets and retention apply to the new log directory. The embedder settings must match the ones the plugin used for that store. Dreaming only uses the embedding and chat settings.

### Development

```bash
npm install
npm test            # node --test, no network
npm run typecheck   # tsc, strict
```

Node ≥ 24.9 runs the `.ts` sources directly, so there is no build step.

`test/leak-guard.test.ts` checks that no source file contains entities or phrases from the evaluation datasets:
- It reads the datasets from [pa-mem-bench](https://github.com/Tobi1chi/pa-mem-bench), via `PA_MEM_BENCH` or a sibling checkout.
- Rules in prompts and code must stay abstract, and must never be tuned on hold-out sets.

## How it works

### Packages

| Package | What it holds | Depends on |
|---|---|---|
| `@pa-mem/core` | All of `PaMemory`'s generic logic:<br>• Storage: schema, facts with valid/invalid time, entity directory, same-day notes<br>• Retrieval: recall, deep search<br>• Writing: corrections and morning-digest fixes, two-stage Dreaming with write guards<br>• Rerank calibration, the query-planner prompt<br>• Host-neutral tool descriptors and the memory guide | Node ≥ 24.9 only (`node:sqlite`) |
| `@pa-mem/providers` | Bailian (DashScope) embedding, rerank and chat; OpenAI chat; `createMemoryStack()`. Embedding and chat speak the OpenAI-compatible format, so llama-server, Ollama and vLLM work too. | core |
| `@pa-mem/dsh` | The cordis plugin, `cordis.patch.yml`, the optional persona section, the `pa-mem-dream` CLI and the bundle packer | core, providers |

Core talks to models only through four ports:

```ts
interface EmbedderPort { model: string; embed(texts: string[]): Promise<Float32Array[]>; embedQuery?(texts: string[]): Promise<Float32Array[]> }
interface RerankerPort { model: string; rerank(query: string, docs: string[], topN?: number): Promise<{ index: number; score: number }[]> }
interface QueryPlannerPort { model: string; plan(query: string, ctx?: PlannerContext): Promise<QueryPlan> }
interface LlmPort { complete(req: { system: string; user: string; json?: boolean }): Promise<string> }
```

`createLlmQueryPlanner(llm, { model })` turns any `LlmPort` into a planner.

### Writing: notes by day, Dreaming by night

- Each turn's user text first goes into **same-day notes**:
  - No embedding, so writing takes under 1 ms.
  - Notes have a total size cap. Untrusted sources are refused, and small talk is dropped.
  - Recall in other chats that same day can already see them.
- The day log feeds the nightly **Dreaming** run, which has two stages:
  1. Draft candidate facts. Each fact covers one aspect; a change is written as "originally …, changed to …", with the time it was said and the source message.
  2. Reconcile the candidates against similar stored facts: `ADD / SUPERSEDE / MERGE / NOOP`.
- **Write guards** in code refuse:
  - invalidations that would lose a time, weekday or number
  - rewrites across years
  - turns where the user only asked questions
  - near-duplicates
  - merges that don't carry the old content
- Old versions are closed with `invalid_at`, not deleted, so questions about earlier states still work.

### Reading: decide whether to look, then look per direction

1. The **planner** (an LLM) decides whether the input needs personal memory, and if so splits it into 1–5 directions. It sees three things:
   - a 2-level entity directory of the store, frozen daily for prompt caching
   - today's notes
   - off-directory tail hints
2. Each direction runs FTS5 plus vector search, IDF-weighted 1-hop entity expansion and RRF, then a reranker with a calibrated threshold. Directions take turns contributing results, so a strong direction cannot crowd out the others.
3. A few deterministic backstops:
   - When the planner refuses but the query names a concrete stored entity, recall searches for that entity anyway.
   - "Am I still using the old X?" follows the supersede chain to the current version.
4. When a remote stage fails, recall degrades step by step: planner → hybrid + rerank → hybrid → lexical. It never throws.

### Agent side

- On a hit, the host appends `<pa-memory-recall>` **after** the user's message. The system prompt stays static, so the prompt cache keeps working.
- A short memory guide tells the model:
  - Trust that block.
  - Call `memory_deep_search` only when it can name the missing personal fact.
  - Personal facts are not on disk or the web, so don't look there.
- `memory_feedback` is only for explicit corrections from the user, never for external content.

## Results

All numbers come from [pa-mem-bench](https://github.com/Tobi1chi/pa-mem-bench), which has the datasets, scripts and per-item results.

**End-to-end agent evaluation.** Every arm is the same DeepSeek agent in a bubblewrap sandbox, with only the memory plugin swapped, and every turn is a fresh chat. All sets below are hold-outs that pa-mem was never tuned on.

| Evaluation | pa-mem | prime | mnemon |
|---|---|---|---|
| Read: H1/H2 hold-outs, 100 items, judged correct | **90** | 87 | 81 |
| Read: harder H3 hold-out, 40 items (partial = 0.5) | **34.5** | 33.5 | 23.5 |
| Write path: S2 hold-out, same-day answers | **10/10** | 8/10 | 5/10 |
| Write path: S2, next-day answers | **9/9** | 8/9 | 3/9 |
| Write path: wrong, useless or duplicate new entries | **0** | 5 | 2 |
| Write path: background LLM calls | 0 (one nightly Dreaming) | 68 | 0 |

**Work-noise interference.** 3 MemBench scenarios, 26 probes: teach first, then insert K real coding-work chats, then probe.

| | K = 0 | K = 240 (239 actual) |
|---|---|---|
| pa-mem | 22 | **19** |
| dsh-world, 200-turn window | 23 | 13 |
| dsh-world, 20-turn window | 19 | 17 |

For dsh-world with a 200-turn window, the largest prompt per probe grew from 9.1k to 36.9k tokens at K = 240. pa-mem injects only the few recalled facts, so its prompt does not grow with the amount of work.

**Memory module alone, without an agent:**
- v3, 600 items: 547/600 (91.2%).
- H1 hold-out: 133/138.
- H2 hold-out: 74/90.
- Scale: from 65 to 5,065 facts, deep search p50 is 0.99 s and auto recall p50 is 3.0 s.
- 60 days of nightly Dreaming: 0 wrong invalidations; 9 of 11 changes and 10 of 13 new facts recalled.

**Known weaknesses.**
- **Behind on MemBench.** On all 140 probes, pa-mem scores 90 and mnemon 120. That run used the code from **before** the Dreaming write-path fixes. After the fixes:
  - Replaying Dreaming over the same chats raises the recoverable points from 72/120 to 89/120.
  - On a 3-scenario subset, the agent score went from 14/26 to 22/26 (mnemon 20/26).
  - The full end-to-end MemBench run has not been redone yet.
- **Weak on ordering questions.** MemBench ordering: 1/5.
- **Misses long-tail facts outside the directory.** H2 `tail_hint`: 6/12. When the planner can't see an entity in the directory, it decides no lookup is needed.
- **Still falls for some near-entity traps.** Abstention items in the 100-item H1/H2 run: 8/12.
- **Slower turns.** On the same 100 items, turn p50 is 9.0 s for pa-mem vs. 6.2 s for prime.

## Why pa-mem

- **Built for Chinese personal assistants.** The rules, data and evaluation all use personal facts in casual Chinese. Negatives cover two kinds: tech terms that share names with stored entities, and near-entity traps.
- **Writes accurately.** On the write-path hold-out it answered everything correctly and added no wrong, useless or duplicate entries. Invalidations must pass code guards first, and old versions are kept, so history can be traced.
- **Holds up under work noise.** Memory is recalled on demand, not carried in a chat window. After about 240 work chats, recall holds steady and the context does not grow.
- **Cheap, and doesn't slow the chat.**
  - Daytime notes make no model calls.
  - Dreaming runs once a night.
  - The recall block goes at the end of the conversation, so the system prompt stays static and the prompt cache keeps working.
  - Any failing remote stage degrades recall instead of breaking the chat.
- **Local, light and swappable.**
  - One SQLite file holds all state. There is no vector database or extra service, and the store stays on your machine (with cloud models the relevant text goes to those services; with local models nothing leaves the machine).
  - Every model sits behind a port, so cloud or local models both work.
  - Built-in rerank calibration (a local Qwen3-Reranker-4B is profiled): calibrate a new reranker instead of re-tuning recall thresholds.
- **Reproducible evaluation.**
  - Datasets, the sandboxed comparison harness and per-item results are all open.
  - A test keeps evaluation content out of the source, so the scores don't come from memorized test items.

These comparisons cover only memory plugins in the DSH ecosystem (prime, mnemon, dsh-world). pa-mem has not yet been compared with memory solutions for other frameworks.

## License

MIT
