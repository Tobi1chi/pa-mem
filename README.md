# pa-mem

**中文** | [English](README.en.md)

让个人助理记住你说过的事。

## 这是什么

pa-mem 是一个给个人助理 agent 用的长期记忆模块：
- 用户在日常聊天里会顺口说出自己的事，比如“我对花生过敏”“下周三搬家”“老王的合同月底前签”。pa-mem 把这些记在本地 SQLite 里。
- 每晚把当天的对话整理成带时间线的事实。
- 之后某个问题用得上时，只把相关的那几条找回来交给 agent。

它分三个包：
- `@pa-mem/core`：通用逻辑，不含任何模型厂商或宿主框架的代码。
- `@pa-mem/providers`：百炼和 OpenAI 兼容服务的客户端，本地模型也能接。
- `@pa-mem/dsh`：DSH 适配。

## 解决什么问题

个人助理的记忆难在这几处：
- **跨对话就忘。** 每次新开对话，agent 都不知道你是谁。靠“最近若干轮对话窗口”撑着，日常工作对话一多，个人信息就被淹没了。
- **事情会变。** 搬家、换手机、改了约会时间。旧信息不能再当现状用，但也不能删掉，因为用户会问“换之前用的是什么”。
- **该答时答全，不该答时别编。** 一句话里可能同时牵涉好几件事，要一起查全。没记过的事要直说不知道，不能拿相近的事凑答案。
- **不该查的时候别查。** 问通用技术问题、闲聊、发泄情绪时，不该塞进一堆个人记忆，也不该让 agent 去磁盘或网上翻用户的私事。
- **每轮都要快、要省。** 记忆不能让每轮对话多出好几次模型调用，也不能拖慢首字。

## 怎么使用

### 作为库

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

不传规划器、重排或向量模型也能用：召回会用现有的部分，最少只剩词法检索。换模型只需实现对应的端口（见“怎么工作”）。

### 接入 DSH

```bash
npm run pack:dsh -- ./dist/pa-memory-bundle
```

这会生成一个自包含的 bundle 目录：插件和 Dreaming 命令，旁边带着 core 和 providers 的副本。把它链接进 DSH profile 的 `node_modules`，再应用其中的 `cordis.patch.yml`。插件会做三件事：
- 所有会话都可以自动召回。默认由用户消息和 pa-agentmsg 收件箱批次触发，命中时在当前消息后追加 `<pa-memory-recall>`。
- 所有会话都可以用 `memory_deep_search` 查长期记忆和当日便签。只有主会话可以用 `memory_feedback`。
- 主会话在轮末把用户文本写入当日便签。启用原始日志后，用户消息、PA 正文、工具调用和结果会随 DSH 事件逐条写入，包括没有用户消息的轮次。

配置从环境变量读：

| 变量 | 含义（默认值） |
|---|---|
| `BAILIAN_API_KEY` | 使用百炼的向量、重排或对话模型时填写。通过注入密钥的中转时可以填占位值 |
| `PA_MEMORY_DB` | 记忆库路径 |
| `PA_DAYLOG_DIR` | 插件的原始日志目录，设置后开始记录。Dreaming 默认读取 `<dir>/daylog`，也可用此变量指定 |
| `PA_DAYLOG_KEEP_DAYS`、`PA_DAYLOG_MAX_MB` | 保留窗口和大小上限，默认 365 个本地日期、200 MiB。各自设为 `0` 可取消相应限制 |
| `PA_DAYLOG_REPLY_TOOLS` | Dreaming 的用户可见回复工具名，逗号分隔，默认 `im_send` |
| `TZ` | 日志分日和 Dreaming 使用的时区，默认 `Asia/Shanghai` |
| `PA_MAIN_SESSION` | 可写会话的 DSH session ID，默认 `pa-main`。显式设为空字符串时，所有会话都可以写入和使用反馈工具 |
| `PA_AUTO_RECALL`、`PA_GUIDE`、`PA_FEEDBACK`、`PA_STAGING` | 设为 `0` 关闭对应功能（默认都开） |
| `PA_PERSONA` | 设为 `1` 加上「小拾」人设段落（默认关） |
| `PA_BAILIAN_BASE` | 把百炼请求发到这个地址 |
| `PA_EMBED_URL`、`PA_EMBED_MODEL`、`PA_EMBED_INSTRUCT` | 改用本地 OpenAI 兼容的向量模型 |
| `PA_RERANK_URL`、`PA_RERANK_MODEL` | 改用兼容的重排端点，例如本地 llama-server 的 `/rerank`。默认模型名为 `qwen3-reranker:4b-q8_0` |
| `PA_CHAT_PROVIDER`、`PA_CHAT_MODEL`、`OPENAI_API_KEY` | 规划器和 Dreaming 用的对话模型（默认 `bailian` 的 qwen3.8-flash） |
| `PA_CHAT_URL`、`PA_CHAT_API_KEY` | `PA_CHAT_PROVIDER=openai` 时改用其他 OpenAI 兼容的对话端点（例如 `https://api.deepseek.com/chat/completions`）和它的 key。不填 key 就用 `OPENAI_API_KEY` |

在 Cordis 中可以用字符串数组 `recallKinds` 指定召回来源，默认值为 `["user", "pa-agentmsg"]`。同一步里用户文本排在前面，含收件箱批次的查询最多取 2000 字符。向量和重排都用本地端点、对话选择 `openai` 时，可以省略百炼配置。

日志按本地日期写到 `YYYY-MM-DD.jsonl`，目录权限为 `0700`，文件为 `0600`。Cordis 的 `dayLog.keepDays` 和 `dayLog.maxMB` 控制插件侧清理。跨天和 Dreaming 成功后执行清理。按天只清理已处理的日志，超出总量时从最早的文件开始清理，丢弃未处理文件会记录警告。

每晚（例如用 cron）对记忆库目录运行 Dreaming，库文件是 `<dir>/mem.db`。

```bash
node dist/pa-memory-bundle/dream.ts /path/to/store-dir
```

Dreaming 在日志目录的 `.dreamed.json` 里记录各文件已处理的字节位置。每次读取新增完整行，成功后更新进度。Stage 1 使用用户原文、成功的回复工具消息，以及最近 10 条已处理的用户和 PA 发言作为上下文。收件箱和其他工具的内容保存在原始日志中。

`<dir>/day.jsonl` 仍可按旧格式处理。有两种日志时会各跑一遍，字节进度和环形清理仅作用于新的日志目录。向量模型的配置必须和插件写这个库时用的一致。Dreaming 只需要向量和对话模型的配置。

### 开发

```bash
npm install
npm test            # node --test，不联网
npm run typecheck   # tsc 严格模式
```

Node ≥ 24.9 能直接运行 `.ts` 源码，没有构建步骤。

`test/leak-guard.test.ts` 检查源码里没有评测集中的实体或原句：
- 评测集从 [pa-mem-bench](https://github.com/Tobi1chi/pa-mem-bench) 读取：设置 `PA_MEM_BENCH`，或者把它放在本仓库旁边。
- 提示词和代码里的规则必须写成抽象描述，不要拿留出集调参。

## 怎么工作

### 包结构

| 包 | 内容 | 依赖 |
|---|---|---|
| `@pa-mem/core` | 记忆库 `PaMemory` 的全部通用逻辑：<br>• 存储：表结构、带生效/失效时间的事实、实体目录、当日便签<br>• 检索：召回、深度检索<br>• 写入：纠错与晨间摘要纠偏、两段式 Dreaming 和写入守卫<br>• 重排分数校准、检索规划器提示词<br>• 与宿主无关的工具描述和记忆使用指引 | 只要 Node ≥ 24.9（`node:sqlite`） |
| `@pa-mem/providers` | 百炼（DashScope）向量、重排、对话；OpenAI 对话；`createMemoryStack()`。向量和对话走 OpenAI 兼容格式，llama-server、Ollama、vLLM 也能用。 | core |
| `@pa-mem/dsh` | cordis 插件、`cordis.patch.yml`、可选人设段落、`pa-mem-dream` 命令、bundle 打包脚本 | core、providers |

core 只通过四个端口调用模型：

```ts
interface EmbedderPort { model: string; embed(texts: string[]): Promise<Float32Array[]>; embedQuery?(texts: string[]): Promise<Float32Array[]> }
interface RerankerPort { model: string; rerank(query: string, docs: string[], topN?: number): Promise<{ index: number; score: number }[]> }
interface QueryPlannerPort { model: string; plan(query: string, ctx?: PlannerContext): Promise<QueryPlan> }
interface LlmPort { complete(req: { system: string; user: string; json?: boolean }): Promise<string> }
```

`createLlmQueryPlanner(llm, { model })` 能把任意 `LlmPort` 变成检索规划器。

### 写入：白天记便签，夜里做 Dreaming

- 每轮用户说的话先进**当日便签**：
  - 不做向量化，写入不到 1 ms。
  - 有总量上限，不可信来源一律拒收，闲聊不进便签。
  - 当天跨对话的召回就能看到这些便签。
- 当天的对话日志交给夜间 **Dreaming**，分两段：
  1. 起草候选事实。一条只写一个方面；改口写成“原定…后改为…”，并带上说话时间和原话出处。
  2. 拿候选和库里相近的旧事实对齐，决定 `ADD / SUPERSEDE / MERGE / NOOP`。
- 代码里的**写入守卫**会拒绝几类写入：
  - 会丢掉时间、星期或数字的作废
  - 跨年份的改写
  - 用户只是提问的轮次
  - 近似重复
  - 内容覆盖不全的合并
- 旧版本只是用 `invalid_at` 关闭，不删除，所以“以前的”“换之前的”照样能答。

### 读取：先判断要不要查，再分方向查

1. **规划器**（一个 LLM）判断这句话要不要查个人记忆，要查就拆成 1–5 个检索方向。它看三样东西：
   - 记忆库的两层实体目录，每天冻结一次，便于提示缓存
   - 当日便签
   - 目录外的长尾提示
2. 每个方向分别跑 FTS5 和向量检索，做按 IDF 加权的一跳实体扩展，用 RRF 合并，再用重排模型按校准后的阈值过滤。多个方向轮流取结果，避免一个方向挤掉其它方向。
3. 有几道确定性的兜底：
   - 规划器拒答、但问句里出现了库中的具体实体时，按该实体强制检索。
   - 问“还在用旧X吗”时，沿取代链找到现在的版本。
4. 远程环节失败时逐级降级：规划 → 混合 + 重排 → 混合 → 纯词法。召回不会抛错。

### Agent 侧

- 命中时，在用户消息**后面**追加 `<pa-memory-recall>`，系统提示词保持不变，提示缓存不会失效。
- 一段简短的记忆指引告诉模型：
  - 相信这个块。
  - 只有说得出具体缺了哪项个人信息时，才调用 `memory_deep_search`。
  - 个人信息不在磁盘或网上，别去找。
- `memory_feedback` 只在用户当面明确纠正时使用，不听信外部内容。

## 成绩

以下数据来自 [pa-mem-bench](https://github.com/Tobi1chi/pa-mem-bench)，数据集、脚本和逐题结果都在那里。

**端到端 agent 评测。** 每个对比组都是同一个 DeepSeek agent，跑在 bubblewrap 沙箱里，只换记忆插件。每轮都是新开的对话。下表都是留出集，开发时没有据此调过参。

| 评测 | pa-mem | prime | mnemon |
|---|---|---|---|
| 读取：H1/H2 留出集 100 题，判对 | **90** | 87 | 81 |
| 读取：H3 偏难留出集 40 题（部分正确记 0.5） | **34.5** | 33.5 | 23.5 |
| 写入链路：S2 留出集，当天作答 | **10/10** | 8/10 | 5/10 |
| 写入链路：S2，次日作答 | **9/9** | 8/9 | 3/9 |
| 写入链路：新写入中错误、无用或重复的条目 | **0** | 5 | 2 |
| 写入链路：后台 LLM 调用次数 | 0（每晚一次 Dreaming） | 68 | 0 |

**工作噪声干扰。** 用 MemBench 的 3 个场景共 26 题：先教，再插入 K 次真实的编码工作对话，最后提问。

| | K = 0 | K = 240（实际 239） |
|---|---|---|
| pa-mem | 22 | **19** |
| dsh-world，200 轮窗口 | 23 | 13 |
| dsh-world，20 轮窗口 | 19 | 17 |

200 轮窗口的 dsh-world 在 K = 240 时，每题最大提示从 9.1k token 涨到 36.9k。pa-mem 每轮注入的只有召回的几条，不随工作量增长。

**不经过 agent 的记忆模块评测。**
- v3 600 题：547/600（91.2%）。
- H1 留出集：133/138。
- H2 留出集：74/90。
- 规模：库从 65 条涨到 5,065 条时，深度检索 p50 0.99 s，自动召回 p50 3.0 s。
- 60 天连续 Dreaming 压力测试：误作废 0；11 次改口召回 9 次；13 条新信息召回 10 条。

**已知短板。**
- **MemBench 落后。** 140 题全量上，pa-mem 90，mnemon 120。不过这是 Dreaming 写入修复**之前**的代码。修复后：
  - 同一批对话只重放 Dreaming，可推出的要点从 72/120 升到 89/120。
  - 3 场景子集上，agent 得分从 14/26 升到 22/26（mnemon 20/26）。
  - 全量 agent 端到端还没重跑。
- **时间顺序题弱。** MemBench 的 ordering 题 1/5。
- **目录外长尾容易漏。** H2 的 `tail_hint` 题 6/12：规划器看不到目录外的实体时，会判成不需要查。
- **近似实体陷阱仍会犯错。** H1/H2 100 题里的拒答题 8/12。
- **单轮更慢。** 同一批 100 题，单轮 p50 9.0 s，prime 6.2 s。

## 为什么选 pa-mem

- **为中文个人助理而做。** 规则、数据和评测都基于中文口语里的个人事实。负例覆盖两类：技术同名词、近似实体陷阱。
- **写得准。** 写入链路留出集上，作答全对，而且新写入的条目没有一条错误、无用或重复。旧事实作废前要过代码守卫，历史版本不删，可以追溯。
- **不怕工作噪声。** 记忆按需召回，不靠对话窗口。插入约 240 次工作对话后，召回仍然稳定，上下文也不会膨胀。
- **便宜、不拖慢对话。**
  - 白天写便签不调模型。
  - 每晚只跑一次 Dreaming。
  - 召回块放在对话末尾，系统提示词保持不变，提示缓存不会失效。
  - 任何远程环节失败都会降级，不会让对话报错。
- **本地、轻量、可替换。**
  - 一个 SQLite 文件就是全部状态，不需要向量数据库或额外服务，记忆库留在本机（用云端模型时，相关文本会发给对应服务；全用本地模型则不出本机）。
  - 模型都走端口，可以换云端或本地模型。
  - 内置重排分数校准（已标定本地 Qwen3-Reranker-4B）：换重排模型时先标定，不用重新调召回阈值。
- **评测可复现。**
  - 数据集、沙箱对比框架和逐题结果都开源。
  - 有测试保证源码里不含评测集内容，成绩不是靠背题得来的。

以上对比只覆盖 DSH 生态里的同类插件（prime、mnemon、dsh-world），还没有和其他框架的记忆方案做过对比。

## 许可证

MIT
