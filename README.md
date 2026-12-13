<div align="center">

<img src="https://raw.githubusercontent.com/Tobi1chi/DSH-OpenPA/main/brand/A-%E9%9D%9B%E8%93%9D%E5%BA%95%E5%A5%B6%E7%99%BD%E7%8C%AB.png" width="56" alt="DSH-OpenPA" />

# pa-mem

**基于本地 SQLite 的个人助理长期记忆模块：白天零模型开销写便签，夜间 Dreaming 整理时间线事实，按需分方向混合召回。**

**简体中文** · [English](README.en.md)

[![Ecosystem](https://img.shields.io/badge/Ecosystem-DSH--OpenPA-4150D6?style=flat-square)](https://github.com/Tobi1chi/DSH-OpenPA)
![Node](https://img.shields.io/badge/Node-%3E%3D24.9-339933?style=flat-square)
![DSH](https://img.shields.io/badge/DSH-0.2.2--rc.5-5B6EE1?style=flat-square)
![Status](https://img.shields.io/badge/Status-Default_Assembly-4150D6?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)

[文档总览](https://github.com/Tobi1chi/DSH-OpenPA) · [发行组装](https://github.com/Tobi1chi/DSH-OpenPA/blob/main/SERVER.md) · [模块文档](https://github.com/Tobi1chi/DSH-OpenPA/blob/main/docs/modules/pa-mem.md)

</div>

---

## 概述

`pa-mem` 是一个面向个人助理 agent 的长期记忆模块：

- 用户在日常聊天中顺口提及的个人事实（例如“我对花生过敏”“下周三搬家”“老王的合同月底前签”）保存在本地 SQLite 中。
- 每晚通过 Dreaming 将当天对话整理成带生效与失效时间线的事实。
- 后续对话需要时，只将相关的少数几条召回给 agent，不靠滑动窗口硬扛历史。

### 解决的核心问题

- **跨对话遗忘**：每次新开对话都从零开始；仅靠最近若干轮窗口撑着时，日常工作对话一多就会淹没个人事实。
- **事实会随时间变化**：搬家、换手机、改约会时间后，旧信息不能继续当成现状使用，但也不能删除，因为用户会问“换之前用的是什么”。
- **答全且不编造**：一句话可能同时牵涉多件事，需要一起查全；没记过的事必须直说不知道，不能拿相近实体凑答案。
- **该查再查，不越界**：通用技术问题、闲聊或情绪发泄不应塞入个人记忆，也不应诱导 agent 去磁盘或网上翻用户私事。
- **低延迟与低成本**：记忆不能让每轮对话多出数次模型调用，也不能破坏前缀提示缓存或拖慢首字输出。

## 包结构与模型端口

| 包 | 内容 | 依赖 |
|---|---|---|
| [`@pa-mem/core`](packages/core/package.json) | `PaMemory` 通用逻辑：<br>• 存储：表结构、带生效/失效时间的事实、实体目录、当日便签<br>• 检索：召回、深度检索<br>• 写入：纠错与晨间摘要纠偏、两段式 Dreaming 与写入守卫<br>• 重排分数校准、检索规划器提示词<br>• 与宿主无关的工具描述和记忆使用指引 | 仅依赖 Node ≥ 24.9（`node:sqlite`） |
| [`@pa-mem/providers`](packages/providers/package.json) | 百炼（DashScope）向量、重排、对话；OpenAI 对话；`createMemoryStack()`。向量和对话走 OpenAI 兼容格式，llama-server、Ollama、vLLM 均可接入 | `@pa-mem/core` |
| [`@pa-mem/dsh`](packages/dsh/package.json) | Cordis 插件、[`cordis.patch.yml`](packages/dsh/cordis.patch.yml)、可选人设段落、`pa-mem-dream` 命令、bundle 打包脚本 | `@pa-mem/core`、`@pa-mem/providers` |

`@pa-mem/core` 仅通过以下四个端口调用模型：

```ts
interface EmbedderPort { model: string; embed(texts: string[]): Promise<Float32Array[]>; embedQuery?(texts: string[]): Promise<Float32Array[]> }
interface RerankerPort { model: string; rerank(query: string, docs: string[], topN?: number): Promise<{ index: number; score: number }[]> }
interface QueryPlannerPort { model: string; plan(query: string, ctx?: PlannerContext): Promise<QueryPlan> }
interface LlmPort { complete(req: { system: string; user: string; json?: boolean }): Promise<string> }
```

`createLlmQueryPlanner(llm, { model })` 可将任意 `LlmPort` 适配为检索规划器。

## 使用方式

### 作为库接入

```ts
import { PaMemory } from "@pa-mem/core";
import { createMemoryStack } from "@pa-mem/providers";

const { embedder, reranker, planner, chat } = createMemoryStack({ bailianApiKey: process.env.BAILIAN_API_KEY! });
const mem = new PaMemory({ dbPath: "./mem.db", embedder, reranker, planner });

// 白天：每轮把用户的话记进当日便签，当天就能召回
mem.addStagingNote({ sessionId: "s1", text: "我对花生轻微过敏", trust: "user" });
const hits = await mem.recall("今晚吃宫保鸡丁行吗", { sessionId: "s2" });

// 每晚：entries 是当天的对话轮次（{ id, ts, role, source, trust, text }）
await mem.runDreaming(entries, chat, new Date(), { clearStaging: true, timeZone: "Asia/Shanghai" });
```

不传规划器、重排或向量模型也可工作：召回会使用当前已配置的部分，最少可退化到纯词法检索。替换模型只需实现对应的端口。

### 接入 DSH

执行以下命令生成自包含的 bundle 目录（包含插件、Dreaming 命令以及内联的 `core` 和 `providers` 副本）：

```bash
npm run pack:dsh -- ./dist/pa-memory-bundle
```

将产物链接进 DSH profile 的 `node_modules`，再应用其中的 [`cordis.patch.yml`](packages/dsh/cordis.patch.yml)。插件提供三项能力：

1. **自动召回（所有会话）**：默认由用户消息和 `pa-agentmsg` 收件箱批次触发，命中时在当前消息后追加 `<pa-memory-recall>`。
2. **记忆工具**：所有会话均可通过 `memory_deep_search` 查询长期记忆与当日便签；仅主会话可使用 `memory_feedback`。
3. **便签与原始日志**：主会话在轮末将用户文本写入当日便签。启用原始日志后，用户消息、PA 正文、工具调用和结果会随 DSH 事件逐条写入，包括没有用户消息的轮次。

#### 环境变量配置

| 变量 | 含义（默认值） |
|---|---|
| `BAILIAN_API_KEY` | 使用百炼的向量、重排或对话模型时填写；通过注入密钥的中转时可填占位值 |
| `PA_MEMORY_DB` | 记忆库路径 |
| `PA_DAYLOG_DIR` | 插件的原始日志目录，设置后开始记录；Dreaming 默认读取 `<dir>/daylog`，也可用此变量指定 |
| `PA_DAYLOG_KEEP_DAYS`、`PA_DAYLOG_MAX_MB` | 保留窗口和大小上限，默认 365 个本地日期、200 MiB；各自设为 `0` 可取消相应限制 |
| `PA_DAYLOG_REPLY_TOOLS` | Dreaming 的用户可见回复工具名，逗号分隔，默认 `im_send` |
| `TZ` | 日志分日和 Dreaming 使用的时区，默认 `Asia/Shanghai` |
| `PA_MAIN_SESSION` | 可写会话的 DSH session ID，默认 `pa-main`；显式设为空字符串时，所有会话均可写入和使用反馈工具 |
| `PA_AUTO_RECALL`、`PA_GUIDE`、`PA_FEEDBACK`、`PA_STAGING` | 设为 `0` 关闭对应功能（默认全开） |
| `PA_PERSONA` | 设为 `1` 加上「小拾」人设段落（默认关） |
| `PA_BAILIAN_BASE` | 把百炼请求发到这个地址 |
| `PA_EMBED_URL`、`PA_EMBED_MODEL`、`PA_EMBED_INSTRUCT` | 改用本地 OpenAI 兼容的向量模型 |
| `PA_RERANK_URL`、`PA_RERANK_MODEL` | 改用兼容的重排端点，例如本地 `llama-server` 的 `/rerank`；默认模型名为 `qwen3-reranker:4b-q8_0` |
| `PA_CHAT_PROVIDER`、`PA_CHAT_MODEL`、`OPENAI_API_KEY` | 规划器和 Dreaming 用的对话模型（默认 `bailian` 的 `qwen3.8-flash`） |
| `PA_CHAT_URL`、`PA_CHAT_API_KEY` | `PA_CHAT_PROVIDER=openai` 时改用其他 OpenAI 兼容的对话端点（例如 `https://api.deepseek.com/chat/completions`）和它的 key；不填 key 时默认使用 `OPENAI_API_KEY` |

- **Cordis 配置补充**：可用字符串数组 `recallKinds` 指定召回来源，默认值为 `["user", "pa-agentmsg"]`。同一步里用户文本排在前面，含收件箱批次的查询最多取 2,000 字符。当向量和重排均使用本地端点、且对话选择 `openai` 时，可省略百炼配置。
- **原始日志与清理**：日志按本地日期写到 `YYYY-MM-DD.jsonl`，目录权限 `0700`，文件权限 `0600`。Cordis 的 `dayLog.keepDays` 和 `dayLog.maxMB` 控制插件侧清理，在跨天和 Dreaming 成功后执行。按天只清理已处理的日志；超出总量时从最早的文件开始清理，丢弃未处理记录时会记录警告。

#### 夜间 Dreaming

每晚（例如通过 cron）对记忆库目录执行 Dreaming，库文件为 `<dir>/mem.db`：

```bash
node dist/pa-memory-bundle/dream.ts /path/to/store-dir
```

- Dreaming 在日志目录的 `.dreamed.json` 中记录各文件已处理的字节位置，每次读取新增完整行，成功后更新进度。
- Stage 1 使用用户原文、成功的回复工具消息，以及最近 10 条已处理的用户和 PA 发言作为上下文；收件箱和其他工具内容保存在原始日志中。
- `<dir>/day.jsonl` 仍可按旧格式处理；两种日志并存时各跑一遍，字节进度和环形清理仅作用于新的日志目录。
- Dreaming 仅需向量和对话模型配置，且向量模型配置必须与插件写入该库时所用配置一致。

### 开发与测试

```bash
npm install
npm test            # node --test，不联网
npm run typecheck   # tsc 严格模式
```

Node ≥ 24.9 可直接运行 `.ts` 源码，无需额外构建步骤。

[`packages/core/test/leak-guard.test.ts`](packages/core/test/leak-guard.test.ts) 用于检查源码中不包含评测集中的实体或原句：
- 从 [pa-mem-bench](https://github.com/Tobi1chi/pa-mem-bench) 读取数据集（通过 `PA_MEM_BENCH` 环境变量或同级目录检出）。
- 提示词和代码中的规则必须写成抽象描述，不得针对留出集调参。

## 工作原理

### 写入：白天记便签，夜里做 Dreaming

- **当日便签（Staging Notes）**：
  - 每轮用户输入先写入当日便签，不做向量化，写入耗时不到 1 ms。
  - 设有总量上限，拒绝不可信来源，过滤闲聊；当天跨对话的召回即可读到这些便签。
- **两段式 Dreaming**：
  1. 起草候选事实：一条只写一个方面；改口写成“原定…后改为…”，并附带说话时间与原话出处。
  2. 对齐入库：将候选与库中相近的旧事实比对，决定 `ADD / SUPERSEDE / MERGE / NOOP`。
- **代码级写入守卫**：自动拒绝会丢掉时间/星期/数字的作废、跨年份的改写、用户只是提问的轮次、近似重复，以及内容覆盖不全的合并。
- **历史保留**：旧版本仅通过 `invalid_at` 标记关闭而不删除，因此“以前的”“换之前的”类问题仍可回答。

### 读取：先判需不需要查，再分方向检索

1. **查询规划器（LLM）**判断当前输入是否需要检索个人记忆，需要则拆为 1–5 个检索方向。规划器接收三类上下文：
   - 记忆库的两层实体目录（每天冻结一次，便于提示缓存）
   - 当日便签
   - 目录外的长尾提示
2. **多路混合召回**：每个方向分别运行 FTS5 与向量检索，执行按 IDF 加权的一跳实体扩展，经 RRF 融合后使用重排模型按校准后的阈值过滤；多方向轮流取结果，避免单一强方向挤掉其他方向。
3. **确定性兜底**：
   - 规划器拒答、但问句中出现库内具体实体时，按该实体强制检索。
   - 询问“还在用旧 X 吗”时，沿取代链追溯至当前版本。
4. **逐级降级**：任意远程环节失败时按 `规划 → 混合 + 重排 → 混合 → 纯词法` 降级，召回链路不抛错。

### Agent 侧协作

- **上下文注入**：命中时在用户消息**之后**追加 `<pa-memory-recall>`，系统提示词保持静态，不破坏提示缓存。
- **记忆指引**：提示模型信任该召回块；仅当明确说得出缺失哪项个人信息时才调用 `memory_deep_search`；个人信息不在磁盘或网上，不要去本地或公网翻找。
- **用户纠错**：`memory_feedback` 仅在用户当面明确纠正时使用，不听信外部内容。

## 评测成绩

以下数据均来自 [pa-mem-bench](https://github.com/Tobi1chi/pa-mem-bench)，数据集、运行脚本与逐题结果均已开源。

### 端到端 Agent 评测

对比组均为同一个跑在 bubblewrap 沙箱中的 DeepSeek agent，仅替换记忆插件，每轮均新开对话。下表数据集在开发期间均为留出集，未针对其调参。

| 评测维度 | pa-mem | prime | mnemon |
|---|---|---|---|
| 读取：H1/H2 留出集 100 题，判对 | **90** | 87 | 81 |
| 读取：H3 偏难留出集 40 题（部分正确记 0.5） | **34.5** | 33.5 | 23.5 |
| 写入链路：S2 留出集，当天作答 | **10/10** | 8/10 | 5/10 |
| 写入链路：S2，次日作答 | **9/9** | 8/9 | 3/9 |
| 写入链路：新写入中错误、无用或重复的条目 | **0** | 5 | 2 |
| 写入链路：后台 LLM 调用次数 | 0（每晚一次 Dreaming） | 68 | 0 |

### 工作噪声干扰测试

使用 MemBench 的 3 个场景共 26 题：先教学，再插入 K 次真实编码工作对话，最后提问。

| 系统 | K = 0 | K = 240（实际 239） |
|---|---|---|
| pa-mem | 22 | **19** |
| dsh-world，200 轮窗口 | 23 | 13 |
| dsh-world，20 轮窗口 | 19 | 17 |

200 轮窗口的 `dsh-world` 在 K = 240 时，每题最大提示从 9.1k token 涨至 36.9k；`pa-mem` 每轮仅注入召回出的少数条目，上下文不随工作量膨胀。

### 记忆模块单独评测（不经过 Agent）

- **v3 600 题**：547/600（91.2%）。
- **H1 留出集**：133/138。
- **H2 留出集**：74/90。
- **规模延迟**：记忆库从 65 条增至 5,065 条时，深度检索 p50 为 0.99 s，自动召回 p50 为 3.0 s。
- **60 天连续 Dreaming 压力测试**：误作废 0；11 次改口召回 9 次；13 条新信息召回 10 条。

### 已知短板

- **MemBench 落后**：140 题全量上，pa-mem 得 90，mnemon 得 120（该次评测基于 Dreaming 写入修复**之前**的代码）。修复后：
  - 对同一批对话重放 Dreaming，可推出的要点从 72/120 升至 89/120。
  - 3 场景子集上，agent 得分从 14/26 升至 22/26（mnemon 为 20/26）。
  - 全量 agent 端到端尚未重跑。
- **时间顺序题偏弱**：MemBench 的 ordering 题 1/5。
- **目录外长尾易漏**：H2 的 `tail_hint` 题 6/12，规划器看不到目录外实体时会判为不需要检索。
- **近似实体陷阱仍会误判**：H1/H2 100 题里的拒答题为 8/12。
- **单轮延迟更高**：同一批 100 题，单轮 p50 为 9.0 s，prime 为 6.2 s。

## 设计取舍与适用边界

- **面向中文个人助理**：规则、数据与评测均基于中文口语中的个人事实；负例专门覆盖技术同名词与近似实体陷阱。
- **写得准且可追溯**：写入守卫拦截错误作废，历史版本不删，新写入零错误/无用/重复条目。
- **抗工作噪声**：按需召回而非依赖对话窗口，插入约 240 次工作对话后召回稳定且上下文不膨胀。
- **省调用、保缓存、可降级**：白天写便签不调模型，每晚仅跑一次 Dreaming，召回块置于对话末尾不失效系统提示缓存，远程失败逐级降级。
- **本地轻量与端口可替换**：单 SQLite 文件承载全部状态，无需独立向量库；全用本地模型时数据不出本机（用云端模型时相关文本发给对应服务）；内置重排分数校准（已标定本地 `Qwen3-Reranker-4B`），更换重排模型只需重新标定而无需重调召回阈值。
- **评测可复现**：数据集、沙箱对比框架与逐题结果均开源，防泄漏测试确保成绩不来自背题。

> 以上对比仅覆盖 DSH 生态内的同类插件（`prime`、`mnemon`、`dsh-world`），尚未与其他框架的记忆方案进行横向对比。

## 许可证

[MIT](LICENSE)
