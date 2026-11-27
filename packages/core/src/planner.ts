/**
 * Query planner: decides whether the user's input needs personal memory and splits it into 1–5 search
 * directions. The prompt and the plan parsing live here; any chat model behind an LlmPort can run it
 * (see @pa-mem/providers for ready-made Bailian / OpenAI clients).
 */
import type { LlmPort, PlannerContext, QueryPlan, QueryPlannerPort } from "./types.ts";

export const QUERY_PLANNER_SYSTEM = `你是个人助理的“记忆检索方向规划器”。给定用户的 2 层长期记忆主题目录、可选的[今日临时便签]以及用户当前输入，先判断是否需要检索用户的个人长期记忆或今日便签，若需要则拆出 1~5 个具体、独立的检索方向短语。

只输出 JSON：{"needMemory":true/false,"directions":["方向1","方向2"],"isAggregation":false,"todayNoteIds":[]}

严格规则：
1. 以下情况必须输出 {"needMemory":false,"directions":[],"isAggregation":false,"todayNoteIds":[]}：
   - 纯通用技术概念/原理/算法/语法/命令行用法/工具对比（即使目录里出现同名的语言、数据库、框架、工具或云服务，只要问的是通用技术原理/用法/排障命令，而不是“我本机/我服务器/我项目”的个人配置或编码规范）；
   - 纯工具指令（写正则、翻译一段话、算数学题等）；
   - 纯情绪吐槽/发泄、寒暄、简短确认；
   - **近似实体/不存在事物陷阱（极重要！）**：询问某个具体个人对象（某件设备、某位亲属、某个地点、某只宠物、某张银行卡、某台服务器、某段经历等），如果**该具体实体/对象本身**在目录、今日便签和长尾记忆中都找不到，即使库里有“同类事物”（如库里有 A 品牌的某物但问的是 B 品牌，库里有某位亲属但问的是另一位亲属），也**必须拒答，设 needMemory=false**！
2. 对照目录与长尾记忆判断个人查询与隐性偏好：
   - 只要用户明确问及自身某项已存在的事物或个人配置（且**该具体对象**确实出现在目录或长尾记忆中），必须设 needMemory=true！
   - 只要用户输入涉及点餐/饮品/选品/买装备/听歌/写代码装包（如 npm install / pip install）/写文案风格/排日程/选早班车或航班/出行旅行/送礼/体检/住宿，且目录或长尾记忆中存在对应偏好、作息、项目或人脉，必须设 needMemory=true！
   - 当用户显式追问“之前/最早/搬家前/换掉之前/还在用X吗”，围绕对应的核心主题设 needMemory=true。
3. 若一句话同时包含多个不同话题/约束，按话题拆成 1~5 条简短独立的检索方向（每条 4~18 字），并严格贴合目录或长尾候选里的原词，严禁把不相关的目录词硬凑进同一方向。
4. 聚合类问题：当用户明确要求“列出全部/所有/拉个清单/一共花多少钱/盘点/汇总”等多条同域记忆时，设 "isAggregation":true。
5. 今日临时便签：若 [今日临时便签] 存在与当前问题直接相关的条目，**务必**把其整数编号填入 "todayNoteIds"；若只需今日便签即可回答则 needMemory=false；若还需长期记忆则同时设 needMemory=true 并输出 directions。`;

/** System and user prompt for one planner call. */
export function buildPlannerPrompt(query: string, ctx?: string | PlannerContext): { system: string; user: string } {
  const pCtx: PlannerContext = typeof ctx === "string" ? { entityIndex: ctx } : (ctx ?? {});
  const sysParts = [QUERY_PLANNER_SYSTEM];
  if (pCtx.entityIndex) {
    sysParts.push(`用户记忆库 2 层主题目录（[分类] 实体词，仅含当前有效核心记忆）：\n${pCtx.entityIndex}`);
  }
  if (pCtx.todayNotesText) {
    sysParts.push(`[今日临时便签]（当天补充，如直接相关请输出对应编号到 todayNoteIds）：\n${pCtx.todayNotesText}`);
  }
  const userParts = [`用户输入：${query}`];
  if (pCtx.tailFactHints?.length) {
    userParts.push(
      `目录外的长尾记忆（库中真实存在，按字面或语义与输入相近检出，不一定相关，需自行判断）：\n${pCtx.tailFactHints.map((h) => `- ${h}`).join("\n")}`,
    );
  } else if (pCtx.tailEntityHints?.length) {
    userParts.push(`长尾命中实体（库中真实存在的补充实体）：${pCtx.tailEntityHints.join("、")}`);
  }
  if (pCtx.todayNotesText) {
    userParts.push("（请核对系统提示末尾的[今日临时便签]，若直接相关务必将编号填入 todayNoteIds）");
  }
  return { system: sysParts.join("\n\n"), user: userParts.join("\n") };
}

/** Parses the planner's JSON reply; on unparsable output, falls back to searching with the raw query. */
export function parseQueryPlan(raw: string, query: string): QueryPlan {
  try {
    const parsed = JSON.parse(raw.trim().replace(/^```(?:json)?\s*|\s*```$/g, "")) as {
      needMemory?: unknown;
      directions?: unknown;
      isAggregation?: unknown;
      todayNoteIds?: unknown;
    };
    const needMemory = parsed.needMemory === true;
    const directions = Array.isArray(parsed.directions)
      ? parsed.directions
          .filter((x): x is string => typeof x === "string" && x.trim().length > 0)
          .map((x) => x.trim())
          .slice(0, 5)
      : [];
    const isAggregation = parsed.isAggregation === true;
    const todayNoteIds = Array.isArray(parsed.todayNoteIds)
      ? [...new Set(parsed.todayNoteIds.filter((n): n is number => typeof n === "number" && Number.isInteger(n) && n > 0))]
      : [];
    const finalNeedMemory = needMemory && directions.length > 0;
    return {
      needMemory: finalNeedMemory,
      directions: finalNeedMemory ? directions : [],
      isAggregation,
      todayNoteIds,
    };
  } catch {
    return { needMemory: true, directions: [query], isAggregation: false, todayNoteIds: [] };
  }
}

/** A QueryPlannerPort backed by any chat LLM (JSON mode). `model` is reported as the planner's model name. */
export function createLlmQueryPlanner(llm: LlmPort, opts: { model: string }): QueryPlannerPort {
  return {
    model: opts.model,
    async plan(query: string, ctx?: string | PlannerContext): Promise<QueryPlan> {
      const { system, user } = buildPlannerPrompt(query, ctx);
      const raw = await llm.complete({ system, user, json: true });
      return parseQueryPlan(raw, query);
    },
  };
}
