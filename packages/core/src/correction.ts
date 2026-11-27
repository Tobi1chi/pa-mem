/**
 * Morning memory digest numbered correction parser (pure function, zero LLM).
 *
 * Supports:
 * - invalidate: "第2条不对 / 错了 / 忘掉第2条吧 / 第3条删掉 / 1和2都不太对"
 * - amend: "第2条改一下，我其实也不太能吃重辣，微辣就行" / "第3条其实是周三" / "不是A是B"
 * - multi-item natural amend: "1和2都不太对，房租涨到7000了，体检推迟到12月12号"
 */
import type { MemoryCorrection, MorningMemoryDigest, Provenance } from "./types.ts";

const NUM = "[0-9０-９]+|[一二两三四五六七八九十]";
const NUMLIST = `(?:${NUM})(?:\\s*[、和跟与及/]\\s*(?:第\\s*)?(?:${NUM}))*`;

const INVALIDATE_SRC =
  "不太对|不对|不正确|错了|错的|有误|不准|搞错|弄错|记错|不是这样|没这回事|没有这回事|忘掉|忘了吧|忘记|别记|不用记|不要记|没说过|没有说过|不是我说|不是真的|删掉|删了|删除|去掉|作废|撤销|不算";
const AMEND_SRC =
  "其实是|实际上是|其实|应该是|应是|应为|应该|改成|改为|换成|更正为|更正成|正确的是|准确地说是|准确说是|改一下|改下|改成了|涨到|降到|推迟到|提前到|改到";

const INVALIDATE = new RegExp(INVALIDATE_SRC);
const AMEND = new RegExp(`(?<!不)(?:${AMEND_SRC})\\s*[:：，,]?`);
const NOT_BUT = /不是(.+?)[，,\s]*(?:而|其实)?是(.+)/;
const NEGATIVE = /没错|没有错|没问题|都对|(?<!不)是对的|没毛病/g;

const ANCHOR_DI = new RegExp(`第\\s*(${NUMLIST})\\s*[条项个点句]?`, "g");
const ANCHOR_START = new RegExp(
  `^\\s*(?:#|＃|No\\.?\\s*)?(${NUMLIST})\\s*(?:([条项号])|[.．、:：)）](?!\\d))?\\s*(?=(?:都|也|还|就)?\\s*(?:${INVALIDATE_SRC}|${AMEND_SRC}|不是))`,
);
const ANCHOR_THIS = /(?:这|那)一?条|这个/;

const CN: Record<string, number> = { 一: 1, 二: 2, 两: 2, 三: 3, 四: 4, 五: 5, 六: 6, 七: 7, 八: 8, 九: 9, 十: 10 };

export const CORRECTION_PROVENANCE: Provenance = { source: "pa:correction", trust: "user" };

function toNum(s: string): number | null {
  const t = s.trim().replace(/[０-９]/g, (d) => String.fromCharCode(d.charCodeAt(0) - 0xfee0));
  if (/^\d+$/.test(t)) return Number(t);
  return CN[t] ?? null;
}

function parseNumList(s: string): number[] {
  return s
    .split(/[、和跟与及/]/)
    .map((x) => toNum(x.replace(/第/g, "")))
    .filter((n): n is number => n !== null);
}

interface Anchor {
  index: number;
  pos: number;
}

function findAnchors(clause: string): Anchor[] {
  const out: Anchor[] = [];
  const start = clause.match(ANCHOR_START);
  if (start) for (const n of parseNumList(start[1]!)) out.push({ index: n, pos: 0 });
  for (const m of clause.matchAll(ANCHOR_DI)) for (const n of parseNumList(m[1]!)) out.push({ index: n, pos: m.index! });
  const th = ANCHOR_THIS.exec(clause);
  if (th) out.push({ index: 0, pos: th.index });
  return out;
}

function cleanPart(s: string): string {
  return s
    .trim()
    .replace(/^[，,：:「『“"'‘]+|[」』”"'’]+$/g, "")
    .replace(/[。.!！~～…]+$/u, "")
    .replace(/(吧|啦|哈|呀|哦|噢|呢|啊|就行)$/u, "")
    .trim();
}

export function composeAmendText(oldText: string, part: string, replaceFrom?: string): string {
  if (replaceFrom && oldText.includes(replaceFrom)) return oldText.replace(replaceFrom, part);

  const partChars = [...part];
  const oldChars = [...oldText];
  if (oldChars.length === 0) return part;

  // Replace only if the correction fragment genuinely covers a large share of the original fact
  const overlap = bigramOverlap(oldText, part);
  const oldBigrams = Math.max(1, oldChars.length - 1);
  if (overlap / oldBigrams >= 0.45 && partChars.length >= oldChars.length * 0.6) {
    return part;
  }

  // If oldText has comma/semicolon-separated clauses and part targets a specific clause, preserve the rest
  const clauses = oldText.split(/([，,；;]+)/);
  if (clauses.length >= 3) {
    let bestIdx = -1;
    let bestScore = 0;
    for (let i = 0; i < clauses.length; i += 2) {
      const cl = clauses[i]!;
      if (!cl.trim()) continue;
      let sc = bigramOverlap(cl, part);
      if (sc > bestScore) {
        bestScore = sc;
        bestIdx = i;
      }
    }
    if (bestIdx >= 0 && bestScore >= 1) {
      const updated = [...clauses];
      const targetClause = updated[bestIdx]!;
      const numUnit = part.match(/^(\d+(?:\.\d+)?)\s*(端口|码|元|块|块钱|号|岁|度|斤|kg)$/iu);
      if (numUnit && targetClause.includes(numUnit[2]!)) {
        const numPat = new RegExp(`\\d+(?:\\.\\d+)?\\s*(?:${numUnit[2]})?$`, "iu");
        if (numPat.test(targetClause)) {
          updated[bestIdx] = targetClause.replace(numPat, part);
          return updated.join("");
        }
      }
      if ([...targetClause].length > [...part].length * 2 && !targetClause.startsWith("但")) {
        updated[bestIdx] = `${targetClause}（更正：${part}）`;
      } else {
        updated[bestIdx] = part;
      }
      return updated.join("");
    }
  }

  return `${oldText}（更正：${part}）`;
}

function splitClausesPreservingNotBut(text: string): string[] {
  const sentences = text.split(/[。；;！!？?\n]+/).map((s) => s.trim()).filter(Boolean);
  const out: string[] = [];
  for (const s of sentences) {
    const parts = s.split(/[，,]+/).map((p) => p.trim()).filter(Boolean);
    for (let i = 0; i < parts.length; i++) {
      const cur = parts[i]!;
      const prev = out[out.length - 1];
      if (prev && /不是/.test(prev) && !/(?:^|[^不])是/.test(prev.replace(/.*不是/, "")) && /^(?:而|其实)?是/.test(cur)) {
        out[out.length - 1] = `${prev}，${cur}`;
      } else {
        out.push(cur);
      }
    }
  }
  return out;
}

function bigramOverlap(a: string, b: string): number {
  const grams = (s: string) => {
    const out = new Set<string>();
    const t = s.toLowerCase().replace(/[\s\p{P}\p{S}]+/gu, "");
    const chars = [...t];
    for (let i = 0; i + 2 <= chars.length; i++) out.add(chars.slice(i, i + 2).join(""));
    return out;
  };
  const ga = grams(a);
  const gb = grams(b);
  let hit = 0;
  for (const g of ga) if (gb.has(g)) hit++;
  return hit;
}

export function parseCorrection(text: string, digest: MorningMemoryDigest): MemoryCorrection[] {
  if (!text || !digest?.items?.length) return [];
  const byIndex = new Map<number, { action: "invalidate" | "amend"; text?: string; amendPart?: string; replaceFrom?: string }>();
  const resolve = (i: number) => (i === 0 ? (digest.items.length === 1 ? 1 : -1) : i);

  // Split by sentence/comma boundaries while keeping "不是X，是Y" intact
  const rawClauses = splitClausesPreservingNotBut(text);

  let activeAnchors: number[] = [];

  for (const raw of rawClauses) {
    const c = raw.replace(NEGATIVE, " ");
    const anchors = findAnchors(c).map((a) => resolve(a.index)).filter((i) => i >= 1);
    const hasExplicitAnchor = anchors.length > 0;
    if (hasExplicitAnchor) activeAnchors = anchors;

    const nb = NOT_BUT.exec(c);
    const am = AMEND.exec(c);
    const isInv = INVALIDATE.test(c);

    // Case 1: Single clause with explicit single anchor + amend phrase
    if (hasExplicitAnchor && anchors.length === 1 && (nb || am)) {
      const idx = anchors[0]!;
      const item = digest.items.find((x) => x.index === idx);
      if (!item) continue;
      let part = "";
      let replaceFrom: string | undefined;
      if (nb && (!am || nb.index <= am.index) && !/^这样/.test(nb[1]!)) {
        replaceFrom = cleanPart(nb[1]!);
        part = cleanPart(nb[2]!);
      } else if (am) {
        const after = cleanPart(c.slice(am.index + am[0].length));
        if (after) part = after;
      }
      if (part) {
        byIndex.set(idx, {
          action: "amend",
          text: composeAmendText(item.text, part, replaceFrom),
          amendPart: part,
          replaceFrom,
        });
        continue;
      }
      // e.g. "第2条改一下" followed by next clause containing the replacement text
      if (!byIndex.has(idx)) byIndex.set(idx, { action: "invalidate" });
      continue;
    }

    // Case 2: Explicit anchor(s) + invalidate verb (e.g. "第2条忘掉吧", "1和2都不太对")
    if (hasExplicitAnchor && isInv) {
      for (const idx of anchors) {
        if (byIndex.get(idx)?.action !== "amend") {
          byIndex.set(idx, { action: "invalidate" });
        }
      }
      continue;
    }

    // Case 3: Follow-up clause with NO explicit anchor, while we have activeAnchors
    if (!hasExplicitAnchor && activeAnchors.length > 0) {
      // Ignore pure reason/explanation clauses after an explicit "忘掉/删掉"
      if (activeAnchors.length === 1) {
        const idx = activeAnchors[0]!;
        const existing = byIndex.get(idx);
        const item = digest.items.find((x) => x.index === idx);
        if (!item) continue;
        // If user said "第2条忘掉吧，他昨天已经还我了", keep invalidate unless this clause has explicit amend phrasing
        const prevWasDelete = /忘掉|忘了吧|忘记|删掉|删了|删除|去掉|作废|撤销|不算/.test(text);
        if (prevWasDelete && !am && !nb) continue;

        let part = cleanPart(c);
        let replaceFrom: string | undefined;
        if (nb && !/^这样/.test(nb[1]!)) {
          replaceFrom = cleanPart(nb[1]!);
          part = cleanPart(nb[2]!);
        } else if (am && /^(?:其实是|实际上是|其实|应该是|改成|改为|换成)/.test(c)) {
          part = cleanPart(c.slice(am.index + am[0].length));
        }
        if (part) {
          const combinedPart = existing?.action === "amend" && existing.amendPart ? `${existing.amendPart}，${part}` : part;
          const prevText =
            existing?.action === "amend" && existing.text
              ? `${existing.text}，${part}`
              : composeAmendText(item.text, part, replaceFrom);
          byIndex.set(idx, {
            action: "amend",
            text: prevText,
            amendPart: combinedPart,
            replaceFrom: existing?.replaceFrom ?? replaceFrom,
          });
        }
      } else {
        // Multiple active anchors (e.g. "1和2都不太对，房租涨到7000了，体检推迟到12月12号")
        // Match this clause to the best un-amended anchor by bigram overlap, falling back to first un-amended
        let bestIdx = -1;
        let bestScore = -1;
        for (const idx of activeAnchors) {
          const item = digest.items.find((x) => x.index === idx);
          if (!item) continue;
          const sc = bigramOverlap(c, item.text);
          if (sc > bestScore) {
            bestScore = sc;
            bestIdx = idx;
          }
        }
        if (bestScore === 0) {
          const unamended = activeAnchors.find((idx) => byIndex.get(idx)?.action !== "amend");
          if (unamended !== undefined) bestIdx = unamended;
        }
        if (bestIdx >= 1) {
          const item = digest.items.find((x) => x.index === bestIdx);
          if (item) {
            const cleaned = cleanPart(c);
            byIndex.set(bestIdx, {
              action: "amend",
              text: composeAmendText(item.text, cleaned),
              amendPart: cleaned,
            });
          }
        }
      }
    }
  }

  const out: MemoryCorrection[] = [];
  for (const [idx, v] of [...byIndex.entries()].sort((a, b) => a[0] - b[0])) {
    const item = digest.items.find((x) => x.index === idx);
    if (!item) continue;
    const corr: MemoryCorrection = { factId: item.factId, action: v.action, provenance: { ...CORRECTION_PROVENANCE } };
    if (v.action === "amend") {
      corr.text = v.text;
      if (v.amendPart) corr.amendPart = v.amendPart;
      if (v.replaceFrom) corr.replaceFrom = v.replaceFrom;
    }
    out.push(corr);
  }
  return out;
}
