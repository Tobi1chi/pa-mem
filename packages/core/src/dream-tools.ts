import { fail as invariantFailure } from "node:assert/strict";
import type { Edit, Exclusion } from "./layers.ts";
import { randomUUID } from "node:crypto";
import { evidenceIsNewer, invalidationVerdict, normalizeQuote } from "./dream-guards.ts";
import { TRUST_RANK } from "./dreaming.ts";
import type { PaMemory } from "./memory.ts";
import type { DreamNote, FactEvidence, FactKind, MemoryFact, Trust } from "./types.ts";

export interface DreamSource {
  ref: string; at: string; text: string; trust: Trust;
  kind?: string; title?: string; meta?: Record<string, unknown>;
}
export interface DreamToolResult { tool: string; text: string; observedAt?: string; sources?: DreamSource[] }
interface EvidenceInput { ref: string; quote: string }
interface Proposal {
  level?: "L1";
  op: "add" | "supersede" | "merge" | "invalidate";
  text?: string;
  why?: string;
  targets?: string[];
  subject?: string;
  aspect?: string;
  kind?: FactKind;
  entities?: string[];
  tags?: string[];
  evidence: EvidenceInput[];
}

export interface AcceptedDreamProposal extends Omit<Proposal, "targets" | "text" | "evidence"> {
  id: string;
  text: string;
  targets: MemoryFact[];
  trust: Trust;
  saidAt?: string;
  vector?: Float32Array;
  evidence: (FactEvidence & { trust?: Trust })[];
}

// Bind to text from the retrieved source before staging. The final transaction
// requires a contiguous verbatim span, even if the model varied the whitespace.
function originalQuote(text: string, input: string) {
  const quote = input.trim();
  if (text.includes(quote)) return quote;
  const compact = (s: string) => s.normalize("NFKC").toLowerCase().replace(/\s/gu, "");
  const target = compact(quote);
  const start = compact(text).indexOf(target);
  if (start < 0) return;
  let offset = 0, pos = 0, from = -1;
  for (const ch of text) {
    const size = compact(ch).length;
    if (size && pos === start) from = offset;
    offset += ch.length;
    pos += size;
    if (pos >= start + target.length) {
      const span = text.slice(from, offset);
      if (from >= 0 && compact(span) === target) return span;
      return;
    }
  }
}

export interface DreamLogPort {
  overview(args: { date?: string; from?: string }): string;
  turn(args: { ref: string }): string;
  result(args: { ref: string; part?: number; query?: string }): string;
  search(args: { query: string; from?: string; to?: string }): string;
  unfinished(): NonNullable<DreamNote["unfinished"]>;
}

const required = { type: "string", required: true } as const;
const string = { type: "string" } as const;
const strings = { type: "array", items: string } as const;

function tool<P extends Record<string, unknown>, A>(name: string, description: string, parameters: P, execute: (args: A) => string | Promise<string>) {
  return { name, description, parameters, execute: (args: Record<string, unknown>) => execute(args as A) };
}

function agendaEntries(result: DreamToolResult, clock: Intl.DateTimeFormat): { title: string; times: string[] }[] {
  if (result.tool === "source_search" || result.tool === "source_read") {
    return (result.sources ?? []).flatMap(source => {
      if (!source.ref.startsWith("calendar:") || !source.title || !["event", "todo"].includes(source.kind ?? "")) return [];
      const meta = source.meta;
      const times = (source.kind === "event" ? [meta?.start ?? source.at, meta?.end] : [meta?.due, meta?.doneAt])
        .flatMap(value => {
          if (typeof value !== "string" || !Number.isFinite(Date.parse(value))) return [];
          return [value.length === 10 ? value : clock.format(Date.parse(value))];
        });
      return [{ title: source.title, times }];
    });
  }
  if (result.tool !== "calendar" && result.tool !== "todo") return [];
  return result.text.split("\n").flatMap(line => {
    const match = /^(?:calendar:)?[et]\d+(?:@\S+)? (.+?) · (.+)$/.exec(line);
    if (!match) return [];
    const times = match[2].split(" · ").flatMap(part => {
      const time = /^(?:至 |截止 |完成于 )?(\d{4}-\d{2}-\d{2}(?: \d{2}:\d{2})?)/.exec(part)?.[1];
      return time ? [time] : [];
    });
    return [{ title: match[1], times }];
  });
}

function chineseNumber(value: number): string {
  const digits = "零一二三四五六七八九";
  if (value < 10) return digits[value];
  return `${value < 20 ? "" : digits[Math.floor(value / 10)]}十${value % 10 ? digits[value % 10] : ""}`;
}

function repeatsAgenda(text: string, entries: { title: string; times: string[] }[]): boolean {
  const normalized = normalizeQuote(text);
  return entries.some(({ title, times }) => {
    const key = normalizeQuote(title);
    if (!key || !normalized.includes(key)) return false;
    if (normalized === key) return true;
    let rest = normalized.replace(key, "");
    for (const [index, time] of times.entries()) {
      const parts = /^(\d{4})-(\d{2})-(\d{2})(?: (\d{2}):(\d{2}))?$/.exec(time);
      if (!parts) continue;
      const [, year, month, day, hour, minute] = parts;
      const numeric = (value: string) => `0?${Number(value)}`;
      const months = `(?:${numeric(month)}|${chineseNumber(Number(month))})`;
      const days = `(?:${numeric(day)}|${chineseNumber(Number(day))})`;
      rest = rest.replace(new RegExp(`(?:${year}(?:年)?)?${months}(?:月)?${days}(?:日|号)?`), "");
      if (hour) {
        const h = Number(hour);
        const twelve = h % 12 || 12;
        const clockHour = `(?:${numeric(hour)}|${chineseNumber(h)})`;
        const ampm = h >= 12 ? "下午|晚上|中午" : "上午|早上|凌晨";
        const localHour = `(?:${twelve}|${chineseNumber(twelve)})`;
        const relativeEnd = index > 0 ? `|[到至]${localHour}(?=[点时])` : "";
        const minutePart = `(?:${numeric(minute)}|${chineseNumber(Number(minute))}${minute === "30" ? "|半" : ""})`;
        rest = rest.replace(new RegExp(`(?:(?:${ampm})${localHour}|${clockHour}${relativeEnd})(?:[点时])?(?:${minutePart}分?)?`), "");
      }
    }
    return !rest.replace(/用户|计划|安排|待办|日程|今天|昨天|明天|上午|下午|晚上|早上|中午|全天|截止|到期|已完成|未完成|完成|要|有|于|在|的|是|了|去|到|至|从|参加|进行|举行|召开/g, "");
  });
}

const defaults = { adds: 8, changes: 4 };

export function createDreamTools(memory: PaMemory, log: DreamLogPort, options: {
  date: string; now: Date; timeZone?: string; limits?: typeof defaults;
}) {
  const limits = options.limits ?? defaults;
  const clock = new Intl.DateTimeFormat("sv-SE", { timeZone: options.timeZone ?? "Asia/Shanghai", dateStyle: "short", timeStyle: "short" });
  const results: DreamToolResult[] = [];
  const proposals: AcceptedDreamProposal[] = [];
  const base = memory.layers.versions();
  const edits: Edit[] = [];
  const exclusions: Exclusion[] = [];
  function retainedProposals() {
    const removal = memory.layers.exclusionPlan(exclusions);
    const retained = proposals.filter(p=>!p.evidence.some(e=>memory.layers.excluded(e.ref,e.at,removal)) &&
      !p.targets.some(t=>removal.facts.has(t.id)));
    return { removal, retained };
  }
  function preview(list = edits) {
    const { removal, retained } = retainedProposals();
    const staged = new Map(retained.filter(p=>p.op!=="invalidate").map(p=>[
      p.id, p.evidence.map(e=>memory.layers.evidenceSource(e.ref,e.trust ?? p.trust)),
    ]));
    const discarded = proposals.filter(p=>p.op!=="invalidate" && !retained.includes(p));
    const closed = new Set([...removal.facts,...retained.flatMap(p=>p.targets.map(t=>t.id)),...discarded.map(p=>p.id)]);
    const { budget, entries } = memory.layers.plan(list.filter(e=>!e.refs?.some(r=>closed.has(r.slice(3)))),staged,closed);
    return { base, budget, entries, exclusions, facts: retained.map(p=>({ref:"L1/"+p.id, text:p.text, op:p.op})) };
  }
  let questions: DreamNote["questions"] | undefined;
  let followups: DreamNote["followups"];
  let reflection: string | undefined;
  let finished = false;

  // Evidence belongs to an actual result, with a finer-grained ref and source clock when available.
  function findEvidence(input: EvidenceInput) {
    if (!normalizeQuote(input.quote) || !input.ref.trim()) return;
    for (let i = results.length - 1; i >= 0; i--) {
      const result = results[i];
      if (result.sources) {
        for (const source of result.sources) {
          if (source.ref !== input.ref) continue;
          const quote = originalQuote(source.text,input.quote);
          if (!quote) continue;
          if (source.ref.startsWith("L0/")) {
            const original = memory.layers.evidenceAt(source.ref,quote,source.trust);
            if (original) return { ...source, ...original, quote, dated: true };
            continue;
          }
          if (source.trust !== "external" && source.ref.startsWith("daylog:")) {
            const original = memory.layers.dialogueAt(source.ref,quote,source.trust);
            if (original) return { ...source, ...original, quote, dated: true, independent:source.trust === "user" };
            if (original === null || source.trust === "system") continue;
          }
          return { ...source, quote, dated: result.tool !== "calendar" && result.tool !== "todo", independent:source.trust !== "system" };
        }
      } else if (input.ref === `tool:${result.tool}` || (!/^(?:L[012]\/|daylog:)/.test(input.ref) && result.text.includes(input.ref))) {
        const quote = originalQuote(result.text,input.quote);
        if (quote) return { ref: input.ref, quote, at: result.observedAt ?? options.now.toISOString(), trust: "external" as const, dated: false, independent:true };
      }
    }
  }

  async function propose(input: Proposal | (Edit & {level:"L2"})): Promise<string> {
    const reject = (reason: string) => `未接受：${reason}`;
    if (finished) return reject("本轮已结束。");
    if (input.level === "L2") {
      const edit = { ...input, id: input.id ?? randomUUID() };
      try {
        const plan = preview([...edits,edit]);
        if (!plan.budget.ok) return reject("超额，请合并或精简 " + JSON.stringify(plan.budget));
        edits.push(edit);
        return "已暂存 L2/" + edit.doc + "/" + edit.id;
      } catch (err) { return reject((err as Error).message); }
    }
    if (!["add","supersede","merge","invalidate"].includes(input.op)) return reject("L1 只支持 add、supersede、merge、invalidate。");
    const text = (input.op === "invalidate" ? input.why : input.text)?.trim();
    if (!text || [...text].length > 180) return reject("请写一句不超过 180 字的事实或作废原因。");
    const ids = [...new Set((input.targets ?? []).map(t=>t.replace(/^L1\//,"")))];
    if (input.op === "add" ? ids.length !== 0 : input.op === "merge" ? !ids.length : ids.length !== 1) {
      return reject("操作和目标编号不匹配。");
    }
    const room = (retained: AcceptedDreamProposal[]) => input.op === "add"
      ? retained.filter(p=>p.op==="add").length < limits.adds
      : retained.reduce((total,p)=>total+p.targets.length,ids.length) <= limits.changes;
    const initial = retainedProposals();
    if (!room(initial.retained)) return reject("今晚该类操作已到上限。");
    const evidence = (input.evidence ?? []).map(findEvidence);
    if (!evidence.length || evidence.some(e => !e)) return reject("每个 ref 和原话必须出现在本次已返回的工具结果里。请逐字引用，保留标点。PA 发言须有送达记录。");
    const matched = evidence.filter(e => e !== undefined);
    if (matched.some(e=>memory.layers.excluded(e.ref,e.at,initial.removal))) return reject("来源已排除。");
    // A confirmed reply proves what PA contributed. It cannot raise the rank
    // or timestamp of an external observation, or overturn independent evidence.
    const independent = matched.filter(e => e.independent);
    if (!independent.length && input.op !== "add") return reject("不能仅凭 PA 发言或回执改动旧事实，请核对独立来源。");
    const factSources = independent.length ? independent : matched.filter(e=>e.ref.startsWith("L0/"));
    if (!factSources.length) return reject("PA 回复只能作为上下文，请补用户原话或外部资料。");
    const old = ids.map(id => memory.getFact(id));
    if (old.some(f => !f || f.invalidAt)) return reject("目标不存在或已作废。");
    const prior = old.filter(f => f !== null);
    const strongest = factSources.reduce((a, b) => TRUST_RANK[b.trust] > TRUST_RANK[a.trust] ? b : a);
    const saidAt = factSources.filter(e => e.dated && e.trust === strongest.trust).map(e => e.at)
      .sort((a, b) => Date.parse(b) - Date.parse(a))[0];
    for (const f of prior) {
      if (TRUST_RANK[strongest.trust] < TRUST_RANK[f.provenance.trust]) return reject("来源的可信级别不足以改动旧记忆。");
      if (!evidenceIsNewer(f, saidAt)) return reject("需要比旧记忆更新的原话和来源时间。");
      if (input.op === "supersede" || input.op === "merge") {
        const reason = invalidationVerdict(f, input.op === "merge" ? "MERGE" : "SUPERSEDE", text,
          factSources.filter(e => e.dated && evidenceIsNewer(f, e.at)).map(e => e.quote).join("\n"));
        if (reason) return reject(`新记忆不能取代旧记忆（${reason}）。`);
      }
    }
    if (input.op !== "invalidate" && repeatsAgenda(text, results.flatMap(result => agendaEntries(result, clock)))) {
      return reject("日程或待办已有这一时间和标题。");
    }
    if (input.op !== "invalidate" && memory.matchesNegative(text)) return reject("与别记记录匹配。");
    const vector = input.op === "invalidate" ? undefined : await memory.negativeEmbedding(text);
    if (finished) return reject("本轮已结束。");
    if (input.op !== "invalidate" && memory.matchesNegative(text, vector)) return reject("与别记记录匹配。");
    // Another tool call from the same model step may have been admitted while embedding.
    const { removal, retained } = retainedProposals();
    if (matched.some(e=>memory.layers.excluded(e.ref,e.at,removal))) return reject("来源已排除。");
    if (ids.some(id => removal.facts.has(id) || retained.some(p=>p.targets.some(t=>t.id===id)))) return reject("目标已排除或已提交改动。");
    if (!room(retained)) return reject("今晚该类操作已到上限。");
    if (input.op === "add") {
      // A shared source can support several different statements. Let the
      // author distinguish them instead of deciding by textual similarity.
      const prior = retained.find(p => p.op === "add" && matched.every(e =>
        p.evidence.some(old => old.ref === e.ref && old.at === e.at && old.quote.includes(e.quote))));
      if (prior && (prior.text === text || !input.why?.trim())) {
        return reject(`这些原话已用于 L1/${prior.id}「${prior.text}」。同一事实直接复用该编号。若另有独立事实，用 why 说明区别再提交。`);
      }
    }
    const id = input.op === "invalidate" ? ids[0] : `fact_${randomUUID().slice(0, 12)}`;
    const ordered = [strongest, ...matched.filter(e => e !== strongest)];
    proposals.push({ ...input, text, id, targets: prior, trust: strongest.trust, saidAt, vector,
      evidence: ordered.map(({ ref, quote, at, trust }) => ({ ref, quote, at, trust })) });
    return `已接受 [${id}]，正常结束后保存。可引用 L1/${id}。`;
  }

  const dateRange = { from: { ...string, description: "起点（包含），带时区的 ISO 时间" },
    to: { ...string, description: "终点（不含），带时区的 ISO 时间" } };
  const tools = [
    tool("daylog_overview", "看原始日志的目录。按轮列出用户原话、发给用户的话、PA 做了什么、收件箱和子任务汇报的摘要。无参数从最早没看过的一轮往下列，列出的轮次就算看过；也可按 date 从头列，或用返回的 next 翻页。", {
      date: { ...string, description: "YYYY-MM-DD" }, from: { ...string, description: "上次返回的 next" },
    }, (args: Parameters<DreamLogPort["overview"]>[0]) => finished ? "本轮已结束。" : log.overview(args)),
    tool("daylog_turn", "展开一轮。用户原话和发给用户的话给全文，工具调用和结果合成一条，长内容截断并标 more。", {
      ref: { ...required, description: "目录里的 turn，或这一轮里任一条 daylog ref" },
    }, (args: Parameters<DreamLogPort["turn"]>[0]) => log.turn(args)),
    tool("daylog_result", "读一条记录的全文，比如工具结果、收件箱或子任务汇报。太长时分段，part 从 1 开始。填 query 时只在这条里找关键词，返回每处前后的原文片段。", {
      ref: required, part: { type: "integer" }, query: { ...string, description: "只在这条记录里找的关键词，不分大小写" },
    }, (args: Parameters<DreamLogPort["result"]>[0]) => log.result(args)),
    tool("history_search", "按关键词搜索较早的原始日志，不改变进度。", { query: required, ...dateRange }, log.search),
    tool("memory_search", "查已有的长期记忆。", { query: required }, async ({ query }: { query: string }) =>
      JSON.stringify((await memory.recall(query, { mode: "lexical", limit: 8 })).map(h => h.fact))),
    tool("memory_history", "按 subject 和 aspect 查记忆的各个版本。", { subject: required, aspect: required },
      ({ subject, aspect }: { subject: string; aspect: string }) => JSON.stringify(memory.memoryHistory(subject, aspect))),
    tool("negatives", "检查候选内容是否命中禁止记录规则，不返回被遗忘原文。", { query: string }, ({ query }: { query?: string }) =>
      JSON.stringify({ blocked: !!query && memory.matchesNegative(query) })),
    tool("dream_exclude","按用户要求排除指定经历或撤下事实。target 为 L0/… 或 L1/…，authority 是已读的用户原话 L0/…，quote 为请求原文。仅明确持续排除同一稳定来源时用 origin。", {
      target: required, authority: required, quote: required, scope: {...required,enum:["event","origin"]},
    }, (input:Exclusion & {quote:string}) => {
      if (finished) return "本轮已结束。";
      const source=findEvidence({ref:input.authority,quote:input.quote});
      if (!source || source.trust!=="user") return "未接受：请读取用户明确要求的 L0 依据。";
      const {target,authority,scope}=input;
      try {
        memory.layers.exclusionPlan([{target,authority,scope}]);
        exclusions.push({target,authority,scope});
        return "已暂存排除，正常结束后生效。";
      } catch (err) { return "未接受："+(err as Error).message; }
    }),
    tool("dream_preview","查看本轮暂存 L1、两份 L2 和预算。",{},()=>JSON.stringify(preview())),
    tool("memory_propose", "L1 示例 {\"op\":\"add\",\"text\":\"事实\",\"evidence\":[{\"ref\":\"L0/编号\",\"quote\":\"原文\"}]}。L2 示例 {\"level\":\"L2\",\"doc\":\"self\",\"op\":\"add\",\"baseRevision\":0,\"title\":\"实验\",\"content\":\"我修正了判断\",\"refs\":[\"L1/201\"]}。一次提交一条。逐字引用已读记录。作废时或同段原话另有独立事实时填 why。同一事实复用 L1 编号。", {
      level: { ...string, enum: ["L1","L2"] }, doc: { ...string, enum: ["user","self"] }, baseRevision: { type: "integer" },
      title: string, content: string, section: string, position: { type:"integer" }, refs: strings, id: string,
      op: { ...required, enum: ["add", "supersede", "merge", "invalidate","edit","move","retire"] },
      text: string, why: string, targets: strings, subject: string, aspect: string, entities: strings, tags: strings,
      kind: { ...string, enum: ["profile", "preference", "constraint", "schedule", "episode", "fact"] },
      evidence: { type: "array", items: { type: "object", additionalProperties: false, properties: { ref: required, quote: required } } },
    }, propose),
    tool("dream_note", "写昨晚的整理记录。questions 写值得明早确认的问题，about 填记忆编号。followups 写用户可能要跟进的承诺、截止或约定，refs 填原始来源编号。", {
      reflection: { ...string, description: "可选，最多 2000 字。以第一人称简短记下还想继续思考的事、原因和不确定处。避免重复事实、任务和已解决的事。" },
      questions: { type: "array", items: { type: "object", additionalProperties: false, properties: { text: required, about: strings } } },
      followups: { type: "array", items: { type: "object", additionalProperties: false, properties: {
        text: required, due: { ...string, description: "已知的截止或约定时间，日期或带时区的 ISO 时间" },
        refs: { ...strings, required: true },
      } } },
    }, (args: Pick<Partial<DreamNote>, "questions" | "followups" | "reflection">) => {
      if (finished) return "本轮已结束。";
      const thought = args.reflection?.trim();
      if (thought && [...thought].length > 2000) return "回顾过长，请缩短至 2000 字以内后重写。";
      // The optional semantic check runs at commit, alongside the final opt-out check.
      if (thought && memory.matchesNegative(thought)) return "回顾匹配了用户的别记要求，请去掉相关内容后重写。";
      reflection = thought;
      questions = (args.questions ?? []).filter(q => q.text.trim()).slice(0, 3)
        .map(q => ({ text: [...q.text.trim()].slice(0, 120).join(""),
          about: (q.about ?? []).slice(0, 5).filter(id => proposals.some(p => p.id === id) || memory.getFact(id)) }));
      followups = (args.followups ?? []).flatMap(f => {
        const text = f.text.trim();
        const refs = [...new Set(f.refs.map(ref => ref.trim()).filter(Boolean))];
        const due = f.due?.trim();
        return text && refs.length ? [{ text, refs, ...(due ? { due } : {}) }] : [];
      });
      return "整理记录写好了。";
    }),
    tool("dream_finish", "结束整理。先写 dream_note；尚未读完的原始日志下次接着看。", {}, () => {
      if (!questions) return "请先调用 dream_note。";
      if (!preview().budget.ok) return "文档超额，请精简。";
      finished = true;
      return "整理结束。";
    }),
  ];

  return {
    tools,
    get finished() { return finished; },
    recordToolResult(result: DreamToolResult) {
      if (finished || /^(?:dream_|memory_|journal_)/.test(result.tool)) return;
      if (!result.sources && (result.tool === "calendar" || result.tool === "todo")) {
        const at = result.observedAt ?? options.now.toISOString();
        const sources = result.text.split("\n").flatMap(text => {
          const ref = /^(?:calendar:)?[et]\d+(?:@\S+)?(?= )/.exec(text)?.[0];
          return ref ? [{ref,text,at,trust:"external" as const}] : [];
        });
        result = {...result,sources};
      }
      results.push(result);
    },
    complete() {
      if (!finished) return;
      const note: DreamNote = { date: options.date, added: [], changed: [], invalidated: [], questions: (questions ?? invariantFailure("Expected questions")) };
      if (followups?.length) note.followups = followups;
      if (reflection && !memory.matchesNegative(reflection)) note.reflection = reflection;
      const {retained} = retainedProposals();
      for (const p of retained) {
        if (p.op === "add") note.added.push({ factId: p.id, text: p.text });
        else if (p.op === "invalidate") note.invalidated.push({ factId: p.id, text: p.targets[0].text, why: p.text });
        else note.changed.push({ factId: p.id, before: p.targets.map(f => f.text).join("；"), after: p.text });
      }
      const unfinished = log.unfinished();
      if (unfinished.length) note.unfinished = unfinished;
      // Keep discarded creation IDs for pruning dependent edits at commit.
      // Invalidation has no new ID: its ID belongs to the original fact.
      return { note, proposals:proposals.filter(p=>p.op!=="invalidate" || retained.includes(p)), edits, base, exclusions };
    },
  };
}
