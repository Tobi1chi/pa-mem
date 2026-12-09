/**
 * Host-neutral pieces an agent host needs around PaMemory: the static memory guide for the system prompt and
 * the two memory tools (memory_deep_search, memory_feedback) as plain descriptors a host registers its own way.
 */
import { factDate, formatPreviousVersions } from "./dreaming.ts";
import type { PaMemory } from "./memory.ts";
import type { FactKind, LlmPort, Trust } from "./types.ts";
export { createDreamTools, type DreamSource } from "./dream-tools.ts";

/**
 * Static system-prompt section telling the main model where personal facts live and when to stop
 * searching. Without it the model, seeing no recall block, tends to look for the user's facts in
 * the working directory, the shell environment or the web.
 */
export const PA_MEMORY_GUIDE = [
  "<pa-memory-guide>",
  "用户的个人信息（经历、物品、人际关系、日程、偏好、身体状况等）只保存在长期记忆里；当前文件夹、文件系统、环境变量和网络上都没有，不要去那些地方找。",
  "- 每轮开始前系统已自动检索过记忆：对话尾部的 <pa-memory-recall> 就是本轮检索结果。先看它够不够：问题需要的个人信息已经在里面，就直接据此回答，不要再调用 memory_deep_search 去“确认一下”或“看看还有没有别的细节”。",
  "- 本轮没有 <pa-memory-recall>，说明已经查过、没有相关记忆。",
  "- 只有说得出具体缺了哪项个人信息时才调用 memory_deep_search 补查：问题涉及的某个人、某天的安排或某个约束在召回里完全没有，用户要列全某一类信息，或用户追问最初原因、先后顺序、改口前旧值、落选方案等摘要可能省去的原话细节（deep_search 会同时回读原始对话记录）。把缺的方面拆成子查询一次查完；每轮最多 2 次。",
  "- 补查后仍然没有，就是记忆里没有：直接说不知道或请用户补充，不要猜，也不要换地方找。",
  "- 只有问题本身需要外部公共信息（地点、营业时间、价格、新闻、技术资料）时才联网或用其他工具。",
  "</pa-memory-guide>",
].join("\n");

/** Same wording as PA_MEMORY_GUIDE minus the auto-recall promise: for hosts that do not inject recall each turn. */
export const PA_MEMORY_GUIDE_TOOL_ONLY = [
  "<pa-memory-guide>",
  "用户的个人信息（经历、物品、人际关系、日程、偏好、身体状况等）只保存在长期记忆里；当前文件夹、文件系统、环境变量和网络上都没有，不要去那些地方找。",
  "- 系统不会自动检索记忆：凡是可能涉及用户个人情况（人、物、日程、偏好、身体状况、约束）的请求，先调用 memory_deep_search，把问题的各个方面拆成子查询一次查完；每轮最多 2 次。",
  "- 查不到就是记忆里没有：直接说不知道或请用户补充，不要猜，也不要换地方找。",
  "- 只有问题本身需要外部公共信息（地点、营业时间、价格、新闻、技术资料）时才联网或用其他工具。",
  "</pa-memory-guide>",
].join("\n");

export interface MemoryToolDescriptor<TArgs = Record<string, unknown>> {
  name: "memory_deep_search" | "memory_feedback";
  effect: "read" | "reversible";
  description: string;
  parameters: Record<string, unknown>;
  execute(args: TArgs): Promise<string>;
}

export function createMemoryTools(
  memory: PaMemory,
  opts: {
    sessionId?: string;
    llm?: LlmPort;
    trust?: Trust;
    /** Provenance source prefix for facts the feedback tool writes (default "pa:feedback"; ":<sessionId>" is appended). */
    sourcePrefix?: string;
  } = {},
): [MemoryToolDescriptor, MemoryToolDescriptor] {
  const deepSearchTool: MemoryToolDescriptor<{
    query: string;
    subQueries?: string[];
    includeHistory?: boolean;
    includeRaw?: boolean;
    limit?: number;
  }> = {
    name: "memory_deep_search",
    effect: "read",
    description:
      "Bypass planner gate to deep-search long-term memory, closed/archived history, same-day staging notes, and lossless chronological raw user utterances (for verifying exact rationale, ordering, prior values, or details compressed away in summaries). Use ONLY when <pa-memory-recall> missed needed personal facts or details.",
    parameters: {
      type: "object",
      properties: {
        query: { type: "string", description: "Primary search query covering the user's question." },
        subQueries: {
          type: "array",
          items: { type: "string" },
          description:
            "Up to 5 short concrete sub-queries covering EVERY missing angle/entity/constraint of the question (one per person, place, object, time or constraint the question involves), not just narrow guesses.",
        },
        includeHistory: {
          type: "boolean",
          description:
            "Set true ONLY when user explicitly asks about past/previous/archived history (e.g. 'before moving', 'previous phone'). Keep false when asking about current active status.",
        },
        includeRaw: {
          type: "boolean",
          description:
            "Set false only if you explicitly want summaries without raw user utterances (default true).",
        },
        limit: { type: "number", description: "Max hits to return (default 12; use 12-15 for multi-intent or aggregation)." },
      },
      required: ["query"],
    },
    async execute(args) {
      const query = String(args.query ?? "");
      const subQueries = Array.isArray(args.subQueries) ? args.subQueries.map(String) : undefined;
      const hits = await memory.deepSearch({
        query,
        subQueries,
        includeHistory: args.includeHistory === true,
        limit: typeof args.limit === "number" ? Math.max(args.limit, 10) : 12,
        sessionId: opts.sessionId,
      });
      const shown = new Set(hits.map((h) => h.fact.id));
      const previous = memory.previousVersions(hits.filter((h) => !h.fact.invalidAt && !h.via.includes("staging")).map((h) => h.fact.id));
      const sourceIds: string[] = [];
      for (const h of hits) {
        if (h.fact.sourceIds?.length) sourceIds.push(...h.fact.sourceIds);
        for (const p of previous.get(h.fact.id) ?? []) {
          if (p.sourceIds?.length) sourceIds.push(...p.sourceIds);
        }
      }
      const rawEpisodes =
        args.includeRaw === false
          ? []
          : await memory.searchRawEpisodes({ query, subQueries, sourceIds, limit: 4 });

      if (hits.length === 0 && rawEpisodes.length === 0) return "未在长期记忆或历史记录中找到相关条目。";

      const sections: string[] = [];
      if (hits.length > 0) {
        sections.push(
          hits
            .map((h) => {
              const f = h.fact;
              const date = factDate(f);
              const status = f.invalidAt ? ` [已失效于 ${f.invalidAt.slice(0, 10)}]` : f.archivedAt ? " [历史归档]" : "";
              const tag = h.via.includes("staging") ? "[今日便签]" : `[${f.id}]`;
              return [`- ${tag} (${date})${status} ${f.text}`, ...formatPreviousVersions(previous.get(f.id), shown)].join("\n");
            })
            .join("\n"),
        );
      }
      if (rawEpisodes.length > 0) {
        const rawLines = rawEpisodes.map((ep) => {
          const tsLabel = ep.ts.slice(0, 16).replace("T", " ");
          const body = [...ep.text].length > 350 ? `${[...ep.text].slice(0, 350).join("")}…` : ep.text;
          return `- [原话 #${ep.seq} · ${tsLabel}] ${body}`;
        });
        sections.push(`相关原始对话记录（按时间从早到晚，供核对原因、细节与先后顺序）：\n${rawLines.join("\n")}`);
      }
      return sections.join("\n\n");
    },
  };

  const feedbackTool: MemoryToolDescriptor<{
    action: "invalidate" | "amend" | "add";
    doNotRecord?: boolean;
    factId?: string;
    targetQuery?: string;
    text?: string;
    replaceFrom?: string;
    entities?: string[];
    tags?: string[];
    kind?: FactKind;
  }> = {
    name: "memory_feedback",
    effect: "reversible",
    description:
      "Immediately invalidate, amend, or add a personal memory fact. Use when the user corrects a memory, asks to remember or forget something, or answers a memory confirmation from the morning report. Leave news, plans, and changes mentioned in passing for nightly Dreaming. Use the user's own words for feedback.",
    parameters: {
      type: "object",
      properties: {
        action: { type: "string", enum: ["invalidate", "amend", "add"] },
        doNotRecord: { type: "boolean", description: "Use with invalidate when the user explicitly says 别记. Pass the fact ID when known, or text alone to stop recording something that has no saved fact." },
        factId: {
          type: "string",
          description:
            "EXACT fact ID shown in brackets like [F01] or [fact_xxx] from <pa-memory-recall>. ALWAYS pass factId verbatim when the target fact is present in recalled memory; do not omit it or substitute another ID.",
        },
        targetQuery: { type: "string", description: "Fallback query to locate target fact when factId is unknown." },
        text: { type: "string", description: "Updated or new fact text (required for amend/add)." },
        replaceFrom: { type: "string", description: "Optional exact substring in old fact to replace." },
        entities: { type: "array", items: { type: "string" } },
        tags: { type: "array", items: { type: "string" } },
        kind: { type: "string", enum: ["profile", "preference", "constraint", "schedule", "episode", "fact"] },
      },
      required: ["action"],
    },
    async execute(args) {
      const res = await memory.applyFeedback(
        {
          action: args.action,
          doNotRecord: args.doNotRecord,
          factId: args.factId,
          targetQuery: args.targetQuery,
          text: args.text,
          replaceFrom: args.replaceFrom,
          entities: args.entities,
          tags: args.tags,
          kind: args.kind,
          trust: opts.trust ?? "user",
          source: opts.sessionId ? `${opts.sourcePrefix ?? "pa:feedback"}:${opts.sessionId}` : (opts.sourcePrefix ?? "pa:feedback"),
        },
        opts.llm,
      );
      if (!res.ok) return `记忆更新被拒绝：${res.reason ?? "未知原因"}`;
      if (res.negativeId) return res.closedFactId ? `已作废 [${res.closedFactId}]，以后别记这件事。` : "以后别记这件事。";
      if (res.action === "invalidate") return `已作废旧记忆 [${res.closedFactId}]。`;
      if (res.action === "amend") return `已将 [${res.closedFactId}] 更新为 [${res.createdFact?.id}]：${res.createdFact?.text}`;
      return `已新增记忆 [${res.createdFact?.id}]：${res.createdFact?.text}`;
    },
  };

  return [deepSearchTool, feedbackTool];
}
