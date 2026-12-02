/**
 * Deterministic guards around Dreaming's LLM output, so a bad Stage 2 call cannot silently
 * destroy or duplicate long-term memory:
 * - in-batch dedupe of near-identical new facts;
 * - an old fact is only invalidated when the replacement keeps (or explicitly replaces) its
 *   time/number details, and a MERGE must actually carry the old content;
 * - restatements of an existing fact (no new detail) become NOOP instead of churn;
 * - question-only days skip extraction (answers to questions are recalled memory, not news).
 */
import type { MemoryFact, SessionEntry } from "./types.ts";

const HAN_RUN = /\p{Script=Han}+/gu;
const WORD_RUN = /[a-z0-9]+/g;
/** Function characters dropped before bigramming so phrasing differences don't dominate overlap. */
const FILLER = /[的了是我把被在和与及且也都就还很呢吗吧啊呀哦嘛之其这那]/gu;

/** Content bigrams of Han runs plus whole latin/digit words. */
export function contentGrams(text: string): Set<string> {
  const lower = text.toLowerCase();
  const out = new Set<string>();
  for (const run of lower.replace(FILLER, " ").match(HAN_RUN) ?? []) {
    const chars = [...run];
    if (chars.length === 1) out.add(chars[0]!);
    for (let i = 0; i + 1 < chars.length; i++) out.add(chars[i]! + chars[i + 1]!);
  }
  for (const w of lower.match(WORD_RUN) ?? []) out.add(w);
  return out;
}

/** |a ∩ b| / |a| : how much of `a` is present in `b`. */
export function coverage(a: Set<string>, b: Set<string>): number {
  if (a.size === 0) return 1;
  let n = 0;
  for (const g of a) if (b.has(g)) n++;
  return n / a.size;
}

/** |a ∩ b| / |a ∪ b|. */
export function jaccard(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 && b.size === 0) return 0;
  let n = 0;
  for (const g of a) if (b.has(g)) n++;
  return n / (a.size + b.size - n);
}

export const normalizeQuote = (text: string): string => text.normalize("NFKC").toLowerCase().replace(/[\p{P}\s]/gu, "");

export function evidenceIsNewer(old: MemoryFact, at?: string): boolean {
  return !!at && Date.parse(at) > Date.parse(old.saidAt ?? old.validAt);
}

export type DetailClass = "num" | "weekday";

const DETAIL_RES: Array<[DetailClass, RegExp]> = [
  ["num", /\d+(?:[.:：]\d+)?|[零一二两三四五六七八九十百千万]+(?=[点号岁月日天年个斤块元万千百次步层楼路]|分钟|小时|公斤)/gu],
  ["weekday", /(?:周|星期|礼拜)[一二三四五六日天末]/gu],
];

/** Time/number details of a sentence, by class (e.g. "每周一上午9点" → weekday 周一, num 9). Dayparts are left out: rewording "早上8点" as "8点" is not a loss. */
export function detailTokens(text: string): Map<DetailClass, Set<string>> {
  const out = new Map<DetailClass, Set<string>>();
  for (const [cls, re] of DETAIL_RES) {
    const found = new Set(text.match(re) ?? []);
    if (found.size) out.set(cls, found);
  }
  return out;
}

/**
 * True when `next` drops a time/number detail of `old` without stating a replacement of the same class
 * (e.g. old "每周一上午9点开例会" → new text with no weekday/time at all).
 */
export function losesDetail(old: string, next: string): boolean {
  const o = detailTokens(old);
  const n = detailTokens(next);
  for (const [cls, toks] of o) {
    const nt = n.get(cls) ?? new Set<string>();
    for (const t of toks) {
      if (next.includes(t)) continue;
      const replaced = [...nt].some((x) => !old.includes(x));
      if (!replaced) return true;
    }
  }
  return false;
}

/** True when `next` says nothing beyond `old`: no new time/number detail, no new entity, and its content is already in `old`. */
export function isRestatement(old: MemoryFact, next: { text: string; entities: string[] }): boolean {
  const oldText = old.text.toLowerCase();
  for (const [, toks] of detailTokens(next.text)) for (const t of toks) if (!old.text.includes(t)) return false;
  for (const e of next.entities) {
    const k = e.toLowerCase();
    if (!oldText.includes(k) && !old.entities.some((x) => x.toLowerCase() === k)) return false;
  }
  return coverage(contentGrams(next.text), contentGrams(old.text)) >= 0.8;
}

export const MERGE_MIN_COVERAGE = 1 / 3;

/**
 * Whether an action may invalidate `old`. SUPERSEDE/MERGE must not drop the old fact's time/number
 * details without a replacement, and a MERGE must carry a real share of the old content.
 */
export function mayInvalidate(old: MemoryFact, op: "ADD" | "SUPERSEDE" | "MERGE" | "NOOP", nextText: string): boolean {
  return invalidationVerdict(old, op, nextText) === null;
}

/**
 * Words that say an existing arrangement itself changed ("不去游泳了，改去上私教课", "改在建邺那家医院打疫苗").
 * After such a change the old time/place is naturally absent from the new fact, so a SUPERSEDE may drop it.
 */
export const CHANGE_CUE_RE =
  /改成|改为|改到|改去|改在|改用|改走|换成|换到|换了|搬到|搬家|推迟|推到|延期|提前到|取消|不再|不去|不做了|不用了|不来了|去不了|转到|调整为|调到|停了|辞职|离职|退了/u;

const YEAR_RE = /(?:19|20)\d{2}(?=\s*年)/gu;

/** Years named in a sentence ("2025年负责过…" → {2025}). */
export function yearsOf(text: string): Set<string> {
  return new Set(text.match(YEAR_RE) ?? []);
}

/**
 * Why an action may not invalidate `old` (null = allowed):
 * - different_event: both name years and share none, i.e. two separate dated events ("2025年…项目" vs "2026年…项目");
 * - would_lose_detail: a time/number detail of `old` is dropped without a replacement, unless a SUPERSEDE states
 *   an explicit change of the arrangement (CHANGE_CUE_RE, in the new text or in `sourceText`, the user message it was
 *   drawn from, since the rewrite often drops the "改" word), or a MERGE carries too little of `old`.
 */
export function invalidationVerdict(
  old: MemoryFact,
  op: "ADD" | "SUPERSEDE" | "MERGE" | "NOOP",
  nextText: string,
  sourceText = "",
): "different_event" | "would_lose_detail" | "not_invalidating" | null {
  if (op !== "SUPERSEDE" && op !== "MERGE") return "not_invalidating";
  const yo = yearsOf(old.text);
  const yn = yearsOf(nextText);
  if (yo.size > 0 && yn.size > 0 && ![...yo].some((y) => yn.has(y))) return "different_event";
  const explicitChange = op === "SUPERSEDE" && (CHANGE_CUE_RE.test(nextText) || CHANGE_CUE_RE.test(sourceText));
  if (!explicitChange && losesDetail(old.text, nextText)) return "would_lose_detail";
  if (op === "MERGE" && coverage(contentGrams(old.text), contentGrams(nextText)) < MERGE_MIN_COVERAGE) return "would_lose_detail";
  return null;
}

/** The user message a Dreaming fact was most likely drawn from (highest share of the fact's content bigrams). */
export function sourceMessage(factText: string, userTexts: string[]): string {
  const g = contentGrams(factText);
  let best = "";
  let bestCov = 0.3;
  for (const t of userTexts) {
    const c = coverage(g, contentGrams(t));
    if (c > bestCov) [best, bestCov] = [t, c];
  }
  return best;
}

/**
 * Kept strict on purpose: a missed duplicate costs one redundant fact, a false merge loses one
 * ("我不吃香菜" vs "我老婆不吃香菜" share most bigrams; two kids' identical class schedules differ
 * only in the name). Paraphrased duplicates are left to the prompt.
 */
export const DEDUPE_MIN_BIGRAM_JACCARD = 0.6;
export const DEDUPE_MIN_CHAR_JACCARD = 0.8;

function hanChars(text: string): Set<string> {
  return new Set((text.toLowerCase().replace(FILLER, "").match(/[\p{Script=Han}a-z0-9]/gu) ?? []));
}

/** Every entity of `a` is mentioned in `b`'s text (or entity list). */
function entitiesShared(a: { entities?: string[] }, b: { text: string; entities?: string[] }): boolean {
  const bt = b.text.toLowerCase();
  const be = new Set((b.entities ?? []).map((e) => e.toLowerCase()));
  return (a.entities ?? []).every((e) => bt.includes(e.toLowerCase()) || be.has(e.toLowerCase()));
}

/**
 * Collapse near-identical candidates within one Dreaming batch (keeps the first, unions supersedes,
 * prefers the longer text). Two candidates are duplicates when their wording is nearly the same,
 * they name the same entities, and one of them adds no time/number detail the other lacks.
 */
export function dedupeBatch<T extends { text: string; supersedes: string[]; entities?: string[] }>(items: T[]): T[] {
  const kept: T[] = [];
  for (const it of items) {
    const g = contentGrams(it.text);
    const c = hanChars(it.text);
    const dup = kept.find((k) => {
      if (jaccard(contentGrams(k.text), g) < DEDUPE_MIN_BIGRAM_JACCARD) return false;
      if (jaccard(hanChars(k.text), c) < DEDUPE_MIN_CHAR_JACCARD) return false;
      if (!entitiesShared(k, it) || !entitiesShared(it, k)) return false;
      return !addsDetail(k.text, it.text) || !addsDetail(it.text, k.text);
    });
    if (!dup) {
      kept.push({ ...it, supersedes: [...it.supersedes] });
      continue;
    }
    dup.supersedes = [...new Set([...dup.supersedes, ...it.supersedes])];
    if ([...it.text].length > [...dup.text].length && !addsDetail(dup.text, it.text)) dup.text = it.text;
  }
  return kept;
}

/** True when `a` has a time/number detail missing from `b`. */
function addsDetail(a: string, b: string): boolean {
  for (const [, toks] of detailTokens(a)) for (const t of toks) if (!b.includes(t)) return true;
  return false;
}

const INTERROGATIVE = /[吗么呢]|什么|哪|几|怎么|怎样|多少|多久|谁|是否|有没有|是不是|能不能|要不要|来着|如何|为啥|为什么/u;

/** A user turn made only of questions (ends with "?" and every clause asks something). */
export function isQuestionOnly(text: string): boolean {
  const t = text.trim();
  if (!/[?？]\s*$/u.test(t)) return false;
  const clauses = t.split(/[，,。！!？?；;\n]+/u).map((c) => c.trim()).filter(Boolean);
  return clauses.length > 0 && clauses.every((c) => INTERROGATIVE.test(c));
}

/** True when the user said nothing but questions today (nothing new to consolidate). */
export function userOnlyAsked(entries: SessionEntry[]): boolean {
  const users = entries.filter((e) => e.role === "user");
  return users.length > 0 && users.every((e) => isQuestionOnly(e.text));
}

/**
 * A fact written with an expiry already in the past ("国庆去了青岛，10月2号到6号" told in November) describes
 * something that happened: keep it as an episode without expiry, so the nightly archival does not hide it at birth.
 */
export function pastDueToEpisode<K extends string>(kind: K, expiresAt: string | null, now: Date): { kind: K | "episode"; expiresAt: string | null } {
  if (!expiresAt) return { kind, expiresAt };
  const t = Date.parse(expiresAt);
  if (Number.isNaN(t) || t >= now.getTime()) return { kind, expiresAt };
  return { kind: kind === "schedule" ? "episode" : kind, expiresAt: null };
}

/** Local wall-clock stamp ("2026-11-26 00:30 周四") for the LLM, so it never reads a UTC date as the user's day. */
export function localStamp(iso: string, timeZone?: string): string {
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  const parts = new Intl.DateTimeFormat("en-CA", {
    timeZone,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
    weekday: "short",
  }).formatToParts(d);
  const p = (t: string) => parts.find((x) => x.type === t)?.value ?? "";
  const i = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"].indexOf(p("weekday"));
  const wd = i >= 0 ? "周" + "日一二三四五六"[i] : "";
  return `${p("year")}-${p("month")}-${p("day")} ${p("hour")}:${p("minute")} ${wd}`.trim();
}

/** Local calendar date (YYYY-MM-DD) of an instant. */
export function localDate(d: Date, timeZone?: string): string {
  return localStamp(d.toISOString(), timeZone).slice(0, 10);
}
