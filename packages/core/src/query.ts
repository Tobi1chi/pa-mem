import { fail as invariantFailure } from "node:assert/strict";
import { parseArgs } from "node:util";
import { setImmediate as yieldToLoop } from "node:timers/promises";
import type { DatabaseSync } from "node:sqlite";
import { cosineSimilarity } from "./text.ts";
import type { EmbedderPort, RerankerPort } from "./types.ts";
import { attributable, type Layers } from "./layers.ts";

export const memoryHelp = {
  ls: "ls / 或 ls L0|L1|L2 [--source voice] [--since 7d] [--at ISO] [--limit 1..50] [--cursor 上一页的meta.nextCursor]。CLI 加 --json 可见游标。L0 可用 --dialogue 只看双方对话，--source delivered 只看 PA 已送达的回复",
  grep: "grep 词 --in L0|L1 [--since 7d|ISO] [--all]，字面检索。L0 可加 --dialogue",
  smartgrep: "smartgrep 词 [--in L1|L0] [--instruct 本次查询意图] [--rerank 0..100，默认 8] [--since 7d|ISO]；L0 按原文字面匹配",
  read: "read L0/id、L1/id、L2/user、L2/self/id。历史版本加 --all",
  refs: "refs L2/self/id 或 refs L1/id [--reverse]，逐级核对证据",
  history: "history L1/id 或 history L2/user/id，按版本链回看",
};

function clock(value: string | undefined, fallback: number) {
  const time = !value ? fallback : /^\d+d$/.test(value) ? Date.now() - Number(value.slice(0,-1))*86400000 :
    /T.*(Z|[+-]\d\d:\d\d)$/.test(value) ? Date.parse(value) : NaN;
  if (!Number.isFinite(time) || time > Date.now()) throw new RangeError();
  return new Date(time).toISOString();
}

export async function queryMemory(argv: string[], signal: AbortSignal, db: DatabaseSync, layers: Layers,
  vectors: () => Map<string, Float32Array> | Promise<Map<string, Float32Array>>, embedder?: EmbedderPort, reranker?: RerankerPort, allowDocs = true) {
  signal.throwIfAborted();
  const epoch = layers.versions().revocation;
  const [op,...args] = argv;
  const { values: v, positionals } = parseArgs({ args, allowPositionals: true, options: {
    limit: {type:"string"}, cursor: {type:"string"}, in: {type:"string"}, source: {type:"string"}, dialogue: {type:"boolean"},
    since: {type:"string"}, at: {type:"string"}, instruct: {type:"string"}, rerank:{type:"string"}, all: {type:"boolean"}, reverse: {type:"boolean"},
  } });
  const q = positionals[0] ?? (op === "ls" ? "/" : "");
  const seek = op === "ls" && v.cursor?.startsWith("[") ? JSON.parse(v.cursor) : undefined;
  const limit = Number(v.limit ?? 10), offset = Number(seek ? 0 : v.cursor ?? 0);
  if (!Object.hasOwn(memoryHelp, op) || !q.trim() || positionals.length > 1 || !Number.isSafeInteger(offset) ||
    offset < 0 || !Number.isInteger(limit) || limit < 1 || limit > 50) throw new RangeError();
  const at = clock(v.at,Date.now()), since = clock(v.since,0);
  const meta = { mode: "lexical", degraded: [] as string[], instructApplied: false, nextCursor: null as string | null };
  function page<T>(rows: T[], base = 0) {
    if (rows.length + base > offset + limit) meta.nextCursor = String(offset + limit);
    return { data: { items: rows.slice(offset-base,offset-base+limit) },meta };
  }
  const [kind,id,entry,extra] = q.split("/");
  const single = (item: unknown) => ({data:{item:item ?? null},meta});
  const all = v.all || op === "history";
  const validity = (alias: string) => `${alias}.valid_at<=:at AND ${alias}.archived_at IS NULL
    AND (${alias}.expires_at IS NULL OR ${alias}.expires_at>:at)
    AND (${alias}.invalid_at IS NULL OR ${alias}.invalid_at>:at ${all ? "OR "+alias+".invalid_reason='superseded'" : ""})`;
  if (op === "ls" && q === "/") {
    const count = (sql: string) => Number((db.prepare(sql).get({at}) ?? invariantFailure("Expected db.prepare")).n);
    return page([{ref:"L0",count:count(`SELECT count(*) n FROM raw_episodes WHERE ts<=:at AND ${attributable}`)},
      {ref:"L1",count:count("SELECT count(*) n FROM facts f WHERE "+validity("f"))},...allowDocs?[{ref:"L2",count:2}]:[]]);
  }
  let selectedRevision: number | undefined;
  if (kind === "L2" && !["grep","smartgrep"].includes(op)) {
    if (!allowDocs) return op === "read" ? single(null) : page([]);
    if (op === "ls" && !id) return page((["user","self"] as const).map(doc => ({ref:"L2/"+doc,revision:layers.document(doc,at).revision})));
    if ((id !== "self" && id !== "user") || extra) throw new RangeError();
    if (!entry && op === "read") return single(layers.document(id,at));
    const entries = layers.entries(id,entry,op === "history",at).filter(r=>r.at<=at && r.at>=since);
    if (op === "history") return page(entries);
    selectedRevision=entries[0]?.revision;
    if (op === "read") return single(entries[0]);
    if (op === "ls") return page(entries);
    if (op !== "refs" || v.reverse || !entries.length) return page([]);
  }
  const lookup = ["read","refs","history"].includes(op);
  let range = lookup ? kind : op === "ls" ? q : v.in ?? "L1";
  const where: string[] = [], params: Record<string, string|number> = { at, since };
  if (lookup && (!id || extra || (entry && kind !== "L2"))) throw new RangeError();
  if (op === "refs") {
    if (kind === "L1" && v.reverse) {
      if (!allowDocs) return page([]);
      return page(db.prepare(`SELECT 'L2/'||s.doc||'/'||s.id ref,s.revision FROM supports s JOIN understandings u USING(doc,id,revision)
        JOIN facts f ON f.id=s.fact_id WHERE s.fact_id=:id AND u.at<=:at AND u.status NOT IN ('retired','excluded')
        AND NOT EXISTS(SELECT 1 FROM understandings n WHERE n.doc=u.doc AND n.id=u.id AND n.revision>u.revision AND n.at<=:at) AND ${validity("f")} ORDER BY ref`).all({id,at}));
    }
    if (kind === "L2") {
      range="L1";
      where.push("f.id IN (SELECT fact_id FROM supports s JOIN understandings u USING(doc,id,revision) WHERE s.doc=:doc AND s.id=:entry AND s.revision=:revision)");
      Object.assign(params,{doc:id,entry,revision:selectedRevision});
    } else if (kind === "L0" && v.reverse) {
      range="L1";params.id=id;
      where.push("f.id IN (SELECT fact_id FROM fact_evidence WHERE ref=:id)");
    } else if (kind === "L1" && !v.reverse) {
      range="L0";params.id=id;
      where.push(`f.id IN (SELECT e.ref FROM fact_evidence e JOIN facts p ON p.id=e.fact_id WHERE e.fact_id=:id AND ${validity("p")})`);
    } else return page([]);
  } else if (op === "history") {
    if (kind !== "L1") throw new RangeError();
    params.id=id;
    where.push(`f.id IN (WITH RECURSIVE chain(id) AS (SELECT id FROM facts WHERE id=:id
      UNION SELECT p.id FROM facts p JOIN chain c ON p.invalidated_by=c.id
      UNION SELECT p.invalidated_by FROM facts p JOIN chain c ON p.id=c.id) SELECT id FROM chain)`);
  } else if (op === "read") { where.push("f.id=:id");params.id=id; }
  if (!["L0","L1"].includes(range)) throw new RangeError();
  const raw = range === "L0",table = raw ? "raw_episodes" : "facts", stamp = raw ? "ts" : "valid_at";
  if (raw) where.push(attributable);
  if (v.dialogue) {
    if (!raw) throw new RangeError();
    where.push("((f.author='user' AND f.trust='user' AND f.source!='verified') OR (f.source='delivered' AND f.outcome='confirmed'))");
  }
  where.push(raw ? "f.ts<=:at" : validity("f"),"f."+stamp+">=:since");
  if (seek) {
    if (!Array.isArray(seek) || seek.length!==2 || seek.some(s=>typeof s!=="string")) throw new RangeError();
    where.push("(f."+stamp+"<:time OR (f."+stamp+"=:time AND f.id>:last))");
    params.time=seek[0];params.last=seek[1];
  }
  if (v.source) { params.source=v.source;where.push((raw?"f.source":"json_extract(f.provenance,'$.source')")+"=:source"); }
  const smart = op === "smartgrep";
  const rerankCount = Number(v.rerank ?? 8);
  if (!Number.isInteger(rerankCount) || rerankCount < 0 || rerankCount > 100) throw new RangeError();
  const take = smart ? Math.max(rerankCount,offset+limit+1) : limit+1;
  const score = new Map<string,number>();
  let candidates = "";
  if (smart || op === "grep") {
    params.q=q;
    const lexical = [...q].length>=3 ? `f.rid IN (SELECT rowid FROM ${table}_fts WHERE ${table}_fts MATCH :phrase) AND instr(lower(f.text),lower(:q))>0`
      : "instr(lower(f.text),lower(:q))>0";
    if ([...q].length>=3) params.phrase='"'+q.replaceAll('"','""')+'"';
    if (smart && !raw) {
      const index = embedder ? await vectors() : undefined;
      signal.throwIfAborted();
      if (!index?.size || !embedder) meta.degraded.push(embedder?"index_unavailable":"vector_unconfigured");
      else try {
        const [vector] = embedder.embedQuery ? await embedder.embedQuery([q],v.instruct,signal) : await embedder.embed([q],signal);
        signal.throwIfAborted();
        // Keep only the best eligible rows across chunks. Match the lexical
        // bonus and tie order below before pruning, including old exact hits.
        const prune = index.size > take + 2048 ? db.prepare(`
          SELECT f.id, s.value AS sim FROM json_each(:batch) s JOIN facts f ON f.id=s.key
          WHERE ${where.join(" AND ")}
          ORDER BY s.value + (instr(lower(f.text),lower(:q))>0) DESC, f.valid_at DESC, f.id LIMIT ?`) : undefined;
        let visited = 0;
        for (const [key,doc] of index) {
          const sim=vector.length===doc.length ? cosineSimilarity(doc,vector) : 0;
          if(sim>=0.32) score.set(key,sim);
          if (++visited % 1024 === 0) {
            if (prune && score.size >= take + 1024) {
              const rows = prune.all({at,since,q,...v.source ? {source:v.source} : {},
                batch: JSON.stringify(Object.fromEntries(score))},take);
              score.clear();
              for (const row of rows) score.set(String(row.id),Number(row.sim));
            }
            await yieldToLoop();
            signal.throwIfAborted();
          }
        }
        meta.mode="hybrid";
        meta.instructApplied=!!(embedder.supportsInstruct && (v.instruct ?? embedder.queryInstruct));
      } catch { signal.throwIfAborted();score.clear();meta.degraded.push("vector_failed"); }
    }
    if (score.size) {
      // Combine both lanes before applying the visibility filters and LIMIT.
      // A recent-first cutoff here discarded older, better semantic matches.
      params.scores = JSON.stringify(Object.fromEntries(score));
      candidates = `WITH ranked AS (
        SELECT id,sum(weight) AS relevance FROM (
          SELECT f.id,1.0 AS weight FROM facts f WHERE ${lexical}
          UNION ALL SELECT key AS id,value AS weight FROM json_each(:scores)
        ) GROUP BY id
      )`;
    } else where.push(lexical);
  }
  const fields = raw ? "source,author,trust,outcome,origin,daylog,result_ref resultRef,CASE WHEN saved_result IS NOT NULL THEN 'saved' WHEN source='action' THEN 'unavailable' END resultStatus" :
    "invalid_at invalidAt,inferred,subject,aspect,json_extract(provenance,'$.source') source,json_extract(provenance,'$.trust') trust";
  const rows = db.prepare(`${candidates} SELECT f.id,f.text excerpt,f.${stamp} at,${fields} FROM ${table} f
    ${candidates ? "JOIN ranked ON ranked.id=f.id" : ""} WHERE ${where.join(" AND ")}
    ORDER BY ${candidates ? "ranked.relevance DESC," : ""} f.${stamp} DESC,f.id LIMIT ? OFFSET ?`)
    .all(params,take,smart?0:offset);
  if (smart) {
    if (!raw && (meta.mode==="hybrid" || v.rerank !== undefined) && rows.length && rerankCount) {
      if (!reranker) meta.degraded.push("rerank_unconfigured");
      else try {
        const pool=rows.slice(0,rerankCount);
        const ranks=await reranker.rerank(q,pool.map(r=>String(r.excerpt)),pool.length,signal);
        const values=new Map(ranks.map(r=>[pool[r.index].id,r.score]));
        rows.splice(0,pool.length,...pool.sort((a,b)=>(values.get(b.id)??-Infinity)-(values.get(a.id)??-Infinity)));
        meta.mode += "_rerank";
      } catch {signal.throwIfAborted();meta.degraded.push("rerank_failed");}
    }
  }
  signal.throwIfAborted();
  if (epoch!==layers.versions().revocation) {
    for (let i=rows.length-1;i>=0;i--) if (layers.hidden(range+"/"+rows[i].id)) rows.splice(i,1);
  }
  const evidence=db.prepare("SELECT ref,start_pos,end_pos FROM fact_evidence WHERE fact_id=? ORDER BY ref");
  const items=rows.map(({id,...row})=>{
    const text=String(row.excerpt),start=op==="grep"?Math.max(0,text.toLowerCase().indexOf(q.toLowerCase())-100):0;
    const spans=raw?[]:evidence.all(id);
    return {...row,ref:range+"/"+id,kind:range,excerpt:op==="read"?text:text.slice(start,start+400),
      evidenceRefs:spans.map(s=>"L0/"+s.ref),...(op==="read"?{spans}:{})};
  });
  if (op==="read") return single(items[0]);
  const result=page(items,smart?0:offset);
  if (op==="ls" && meta.nextCursor) meta.nextCursor=JSON.stringify([rows[limit-1].at,rows[limit-1].id]);
  return result;
}
