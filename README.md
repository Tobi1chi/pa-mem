# pa-mem

Long-term personal memory for agents. A personal assistant hears facts about its user in ordinary chat ("我对花生过敏", "下周三搬家", "老王的合同月底前签"); pa-mem keeps them in a local SQLite store, consolidates each day's chat into facts overnight, and brings the right ones back when a later question needs them.

pa-mem 是给个人助理用的长期记忆模块：白天把用户说过的话记成当日便签，夜间 Dreaming 把当天对话提炼、合并成带时间线的事实，下一次提问时按需召回并附在对话尾部。核心代码与模型厂商、宿主框架无关；DSH 适配是单独的包。

## Packages

| Package | What it holds | Depends on |
|---|---|---|
| `@pa-mem/core` | The store (`PaMemory`): schema, facts with valid/invalid time, entity index, staging notes, recall (planned hybrid + rerank with lexical fallback), deep search, feedback and morning-digest correction, two-stage Dreaming with write guards, rerank calibration, the query-planner prompt, and host-neutral tool descriptors plus the memory guide. | Node ≥ 24.9 only (`node:sqlite`) |
| `@pa-mem/providers` | HTTP clients behind the ports: Bailian (DashScope) embedding, rerank and chat, OpenAI chat, and `createMemoryStack()` to build them all from plain settings. The embedder and chat clients speak the OpenAI-compatible format, so local servers (llama-server, Ollama, vLLM) work too. | core |
| `@pa-mem/dsh` | Adapter for DSH: a cordis plugin (recall injection in `agent/pre-step`, `memory_deep_search` / `memory_feedback` tools, staging and day log at turn end), its `cordis.patch.yml`, the optional persona section, and the `pa-mem-dream` CLI. | core, providers |

Core talks to models only through four ports (`types.ts`), so another vendor or a local model is a new port implementation, not a change to core:

```ts
interface EmbedderPort { model: string; embed(texts: string[]): Promise<Float32Array[]>; embedQuery?(texts: string[]): Promise<Float32Array[]> }
interface RerankerPort { model: string; rerank(query: string, docs: string[], topN?: number): Promise<{ index: number; score: number }[]> }
interface QueryPlannerPort { model: string; plan(query: string, ctx?: PlannerContext): Promise<QueryPlan> }
interface LlmPort { complete(req: { system: string; user: string; json?: boolean }): Promise<string> }
```

`createLlmQueryPlanner(llm, { model })` in core turns any `LlmPort` into a planner.

## How it works

- **Write path.** Each turn's user text goes to same-day *staging notes* (capped, untrusted sources refused), which recall can already see. A day log of the turns feeds the nightly **Dreaming** run: stage 1 drafts candidate facts, stage 2 reconciles them against similar stored facts (`ADD / SUPERSEDE / MERGE / NOOP`). Guards in code refuse invalidations that would lose a time or weekday, cross-year rewrites, question-only turns and near-duplicates. Old versions are closed with `invalid_at`, not deleted, so "以前 / 换之前" questions still work.
- **Read path.** A planner LLM sees a 2-level entity directory of the store (frozen daily for prompt caching), today's notes and off-directory tail hints. It decides whether the input needs personal memory and splits it into 1–5 directions. Each direction runs FTS5 + vector search, IDF-weighted 1-hop entity expansion and RRF, then a reranker with a calibrated threshold. When a remote stage fails, recall degrades step by step: planner → hybrid + rerank → hybrid → lexical. It never throws.
- **Agent side.** On a hit, the host appends a `<pa-memory-recall>` block after the user's message, so the system prompt stays static. A short memory guide in the system prompt tells the model to trust that block, to call `memory_deep_search` only for a named gap, and not to look for personal facts on disk or the web.

## Quick start (library)

```ts
import { PaMemory } from "@pa-mem/core";
import { createMemoryStack } from "@pa-mem/providers";

const { embedder, reranker, planner, chat } = createMemoryStack({ bailianApiKey: process.env.BAILIAN_API_KEY! });
const mem = new PaMemory({ dbPath: "./mem.db", embedder, reranker, planner });

mem.addStagingNote({ sessionId: "s1", text: "我对花生轻微过敏", trust: "user" });
const hits = await mem.recall("今晚吃宫保鸡丁行吗", { sessionId: "s2" });

// nightly: entries are the day's turns ({ id, ts, role, source, trust, text })
await mem.runDreaming(entries, chat, new Date(), { clearStaging: true, timeZone: "Asia/Shanghai" });
```

With the planner, reranker or embedder left out, recall uses whatever is present, down to lexical search alone.

## DSH

```bash
npm run pack:dsh -- ./dist/pa-memory-bundle
```

This writes a self-contained bundle directory: the plugin and the Dreaming CLI, with core and providers vendored next to them. Link it into a DSH profile's `node_modules` and apply its `cordis.patch.yml`. The patch reads its settings from the environment:

| Variable | Meaning (default) |
|---|---|
| `BAILIAN_API_KEY` | required; with a key-injecting relay it may be a dummy |
| `PA_MEMORY_DB` | store path |
| `PA_DAYLOG` | JSONL day log for Dreaming (unset: no day log) |
| `PA_AUTO_RECALL`, `PA_GUIDE`, `PA_FEEDBACK`, `PA_STAGING` | `0` turns each off (all on) |
| `PA_PERSONA` | `1` adds the 小拾 persona section (off) |
| `PA_BAILIAN_BASE` | send Bailian calls to this base URL |
| `PA_EMBED_URL`, `PA_EMBED_MODEL`, `PA_EMBED_INSTRUCT` | use a local OpenAI-compatible embedder |
| `PA_CHAT_PROVIDER`, `PA_CHAT_MODEL`, `OPENAI_API_KEY` | planner / Dreaming chat model (`bailian`, qwen3.8-flash) |

Run Dreaming nightly (cron) on the store's directory. It reads `<dir>/day.jsonl` and `<dir>/mem.db`:

```bash
node dist/pa-memory-bundle/dream.ts /path/to/store-dir
```

The embedder settings must match the ones the plugin used for that store.

## Development

```bash
npm install
npm test            # node --test, no network
npm run typecheck   # tsc, strict
```

Node ≥ 24.9 runs the `.ts` sources directly (type stripping), so there is no build step. `test/leak-guard.test.ts` checks that no source file contains entities or phrases from the evaluation datasets. It reads them from [pa-mem-bench](../pa-mem-bench), via `PA_MEM_BENCH` or a sibling checkout, and skips those checks when the datasets are absent. Rules in prompts and code must stay abstract; never tune them on the bench's hold-out sets.

## Evaluation

Datasets, the comparison harness (pa-mem vs. other agent memories in a sandbox), the MemBench port and reports live in **pa-mem-bench**.

## License

MIT
