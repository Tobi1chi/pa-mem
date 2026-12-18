import type { Doc, Edit } from "./layers.ts";

export interface MemoryPriors {
  version: 1;
  L0: { id: string; kind: "user" | "external" | "fiction"; origin: string; text: string; at?: string }[];
  L1?: { id: string; text: string; evidence: { ref: string; quote: string }[] }[];
  L2?: { doc: Doc; id: string; title: string; content: string; refs: string[] }[];
}

function required(value: string, field: string) {
  if (typeof value !== "string" || !value.trim()) throw new Error(`${field} 需要非空文本`);
}

function keys(row: object, allowed: string[]) {
  for (const key of Object.keys(row)) if (!allowed.includes(key)) throw new Error(`未知先验字段 ${key}`);
}

// Pack references are local. Never let a pack specify a host source, trust level or write operation.
export function preparePriors(pack: MemoryPriors, now: string) {
  keys(pack, ["version","L0","L1","L2"]);
  const { L0, L1 = [], L2 = [] } = pack;
  if (pack.version !== 1 || !Array.isArray(L0) || !L0.length || !Array.isArray(L1) || !Array.isArray(L2))
    throw new Error("需要 version:1、非空 L0 数组和可选 L1、L2 数组");
  const seen = new Set<string>();
  function register(layer: string, id: string) {
    const ref = `${layer}/${id}`;
    if (typeof id !== "string" || !/^[\w-]+$/.test(id) || seen.has(ref)) throw new Error(`无效或重复的编号 ${ref}`);
    seen.add(ref);
    return ref;
  }
  const records = new Map(L0.map(r => {
    keys(r, ["id","kind","origin","text","at"]);
    const ref = register("L0", r.id);
    required(r.text, `${ref}.text`);
    required(r.origin, `${ref}.origin`);
    if (!["user","external","fiction"].includes(r.kind)) throw new Error(`${ref} 需要 kind: user/external/fiction`);
    if (r.at !== undefined && (typeof r.at !== "string" || !(Date.parse(r.at) <= Date.parse(now))))
      throw new Error(`${ref} 需要不晚于当前的时间`);
    const at = r.at === undefined ? now : new Date(r.at).toISOString();
    return [ref, { ...r, at }] as const;
  }));
  const facts = L1.map(f => {
    keys(f, ["id","text","evidence"]);
    const ref = register("L1", f.id);
    required(f.text, `${ref}.text`);
    if (!Array.isArray(f.evidence) || !f.evidence.length) throw new Error(`${ref} 缺少 L0 证据`);
    const evidence = f.evidence.map(e => {
      keys(e, ["ref","quote"]);
      required(e.quote, `${ref}.quote`);
      const record = records.get(e.ref);
      if (!record || !record.text.includes(e.quote)) throw new Error(`${ref} 无法核对 ${e.ref} 的原文`);
      return { ...e, record };
    });
    return { ...f, evidence };
  });
  const edits = L2.map((e, position): Edit => {
    keys(e, ["doc","id","title","content","refs"]);
    if (e.doc !== "user" && e.doc !== "self") throw new Error("L2.doc 需要 user 或 self");
    const ref = register(`L2/${e.doc}`, e.id);
    required(e.title, `${ref}.title`);
    required(e.content, `${ref}.content`);
    if (!Array.isArray(e.refs) || !e.refs.length || e.refs.some(r => typeof r !== "string" || !r.startsWith("L1/") || !seen.has(r)))
      throw new Error(`${ref} 需要本文件中有效的 L1 引用`);
    return { ...e, op: "add", baseRevision: 0, position };
  });
  return { records, facts, edits };
}
