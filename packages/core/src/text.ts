/**
 * Text tokenization, lexical scoring, short-chitchat fast gate, and vector cosine similarity.
 */

export interface QueryGrams {
  /** >= 3 chars for FTS5 trigram MATCH */
  fts: string[];
  /** < 3 chars fallback for SQL LIKE */
  like: string[];
}

const HAN = /\p{Script=Han}/u;
const STOP_CHARS = new Set("的了吗呢吧啊么呀哦嘛是在我你他她它们有这那".split(""));
const STOP_BIGRAMS = new Set([
  "什么", "怎么", "一下", "这个", "那个", "还有", "就是", "可以", "没有", "知道",
  "现在", "时候", "一个", "这些", "那些", "今天", "明天", "昨天", "最近", "然后",
  "因为", "所以", "但是", "如果", "还是", "或者", "这样", "那样", "怎样", "为什",
  "多少", "哪里", "哪个", "一些", "有点", "不过", "需要", "应该", "已经", "记得",
  "告诉", "帮忙", "帮我", "推荐", "一点", "东西", "来着", "看看", "随便", "其实",
  "不太", "是不是", "到底", "啥时候", "怎么样", "行不行", "简单", "说下", "就行",
]);
const MAX_GRAMS = 32;

/** Short acknowledgements / pure chitchat that should never trigger memory recall or remote API calls. */
const TRIVIAL_EXACT = new Set([
  "a", "b", "c", "d", "ok", "okay", "yes", "no", "hi", "hello", "thanks", "thx",
  "你好", "好", "好的", "行", "行吧", "嗯", "嗯嗯", "哦", "哦哦", "哈哈", "哈哈哈",
  "可以", "没问题", "知道了", "收到", "先这样", "算了", "继续",
  "继续吧", "挺对", "挺好", "早安", "晚安", "谢谢", "拜拜",
  "a吧", "b吧", "c吧", "选a", "选b", "好吧", "行啊", "懂了", "明白了",
]);

const PURE_CHITCHAT_RE = /^(?:(?:哈+|呵+|嘿+|呜+|唉+|嗯+|哦+|行吧?|好吧?|挺对|继续吧?|先这样|谢谢|早安|晚安)+|[a-d]吧?)$/i;

export function isTrivialQuery(query: string): boolean {
  const cleaned = query
    .trim()
    .toLowerCase()
    .replace(/[\s，,。！!？?~～…、.]+/gu, "");
  if (!cleaned) return true;
  if (TRIVIAL_EXACT.has(cleaned)) return true;
  if (PURE_CHITCHAT_RE.test(cleaned)) return true;
  // Single non-digit character
  if ([...cleaned].length <= 1) return true;
  return false;
}

function splitRuns(token: string): string[] {
  const runs: string[] = [];
  let cur = "";
  let curHan: boolean | null = null;
  for (const ch of token) {
    const isHan = HAN.test(ch);
    if (curHan === null || isHan === curHan) {
      cur += ch;
    } else {
      runs.push(cur);
      cur = ch;
    }
    curHan = isHan;
  }
  if (cur) runs.push(cur);
  return runs;
}

export function buildGrams(query: string): QueryGrams {
  const fts = new Set<string>();
  const like = new Set<string>();
  const tokens = query.toLowerCase().split(/[\s\p{P}\p{S}]+/u).filter(Boolean);
  for (const token of tokens) {
    for (const run of splitRuns(token)) {
      const chars = [...run];
      if (HAN.test(chars[0])) {
        if (chars.length >= 3) {
          for (let i = 0; i + 3 <= chars.length; i++) {
            const tg = chars.slice(i, i + 3).join("");
            if (!STOP_BIGRAMS.has(tg)) fts.add(tg);
          }
        }
        if (chars.length >= 2) {
          for (let i = 0; i + 2 <= chars.length; i++) {
            const bg = chars.slice(i, i + 2).join("");
            if (STOP_BIGRAMS.has(bg)) continue;
            if (chars.length > 2 && (STOP_CHARS.has(chars[i]) || STOP_CHARS.has(chars[i + 1]))) continue;
            like.add(bg);
          }
        } else if (tokens.length === 1 && !STOP_CHARS.has(run)) {
          like.add(run);
        }
      } else if (chars.length >= 3) {
        fts.add(run);
      } else if (chars.length >= 2 || /^\d+$/.test(run)) {
        like.add(run);
      }
    }
  }
  return { fts: [...fts].slice(0, MAX_GRAMS), like: [...like].slice(0, MAX_GRAMS) };
}

export function scoreText(text: string, g: QueryGrams): number {
  const t = text.toLowerCase();
  let s = 0;
  for (const x of g.fts) if (t.includes(x)) s += 2;
  for (const x of g.like) if (t.includes(x)) s += 1;
  return s;
}

export function ftsExpr(fts: string[]): string {
  return fts.map((x) => `"${x.replace(/"/g, '""')}"`).join(" OR ");
}

export function escapeLike(x: string): string {
  return x.replace(/[\\%_]/g, (m) => `\\${m}`);
}

export function normKey(x: string): string {
  return x.trim().toLowerCase();
}

/** Identity of what a fact states: subject + aspect, ignoring case, spaces and quote marks ("「小站」｜ 上线时间" = "小站|上线时间"). */
export function factKey(subject?: string | null, aspect?: string | null): string | null {
  const n = (x: string) => x.toLowerCase().replace(/[\s"'“”‘’「」《》【】()（）]/gu, "");
  const s = subject ? n(subject) : "";
  const a = aspect ? n(aspect) : "";
  return s && a ? `${s}|${a}` : null;
}

export function cosineSimilarity(a: Float32Array, b: Float32Array): number {
  if (a.length !== b.length || a.length === 0) return 0;
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    const y = b[i];
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom === 0 ? 0 : dot / denom;
}
