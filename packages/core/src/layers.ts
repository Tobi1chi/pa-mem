import { fail as invariantFailure } from "node:assert/strict";
import { randomUUID } from "node:crypto";
import type { DatabaseSync } from "node:sqlite";
import { tx } from "./schema.ts";
import type { Trust } from "./types.ts";

export type Doc = "user" | "self";
export type Versions = { user: number; self: number; revocation: number };
export type CycleCut = { boundary: number; endTime: number; journalEnd: number };
export type Cycle = CycleCut & { batch: string; text: string; versions: Versions };
export interface Edit {
  doc: Doc; op: "add" | "edit" | "move" | "retire"; baseRevision: number;
  id?: string; title?: string; content?: string; section?: string; position?: number; refs?: string[];
}
export interface Entry {
  doc: Doc; id: string; revision: number; title: string; content: string; section: string;
  position: number; status: string; at: string; refs: string[];
}
export interface Observation {
  source: string; event: string; part?: number; at: string; text: string; author: string; trust: Trust;
  outcome?: string; resultRef?: string; origin?: string; daylog?: string;
  consulted?: ReadonlyMap<string,string>;
}
const docs = ["user", "self"] as const;
// Older imports copied the strongest speaker onto every quote in a mixed fact.
// A detached quote from those imports cannot establish a participant's words.
export const attributable = "(source!='verified' OR (author='external' AND trust='external'))";
function independentSource(source: unknown, author: unknown) {
  return source !== "delivered" && source !== "action" && source !== "discussion" &&
    (source !== "voice" || author === "user");
}
// Each extracted span gets its own ID. The event that supplied it retains a
// stable identity across later reads, without placing quote text in a tombstone.
// pa-mail allocates one ID per immutable message. The server's arrival
// timestamp and the sender's Date header can differ for the same message.
const observationKey = (ref: string, at: string) => /^mail:\d+$/.test(ref)
  ? `origin:${ref}`
  : `observation:${JSON.stringify([ref, Date.parse(at)])}`;
export interface Exclusion { target: string; authority: string; scope: "event" | "origin" }
export class Layers {
  private db: DatabaseSync;
  private limits: Record<Doc, number>;
  constructor(db: DatabaseSync, limits: Partial<Record<Doc, number>> = {}) {
    this.db = db;
    this.limits = { user: limits.user ?? 8192, self: limits.self ?? 8192 };
  }
  versions(): Versions {
    return Object.fromEntries(this.db.prepare("SELECT * FROM documents").all().map(r => [r.doc, r.revision])) as Versions;
  }
  observe(input: Observation) {
    const { source, event, text, at, author, trust, origin, daylog } = input;
    if (!source || !event || !text.trim() || (origin && this.excluded(origin,at)) || (daylog && this.hidden(daylog))) return;
    const id = [source,event,String(input.part ?? 0)].map(encodeURIComponent).join(":");
    if (this.hidden("L0/"+id)) {
      if (daylog) this.db.prepare("INSERT OR IGNORE INTO tombstones VALUES(?,?)").run(daylog,new Date().toISOString());
      return;
    }
    const write = () => {
      const row = this.db.prepare("INSERT OR IGNORE INTO raw_episodes(id,ts,source,author,trust,text,outcome,origin,daylog,result_ref) VALUES(?,?,?,?,?,?,?,?,?,?)")
        .run(id, at, source, author, trust, text, input.outcome ?? "observed", origin ?? null, daylog ?? null,input.resultRef ?? null);
      if (row.changes) this.db.prepare("INSERT INTO raw_episodes_fts(rowid,text) VALUES(?,?)").run(row.lastInsertRowid,text);
      else if (daylog) this.db.prepare("UPDATE raw_episodes SET daylog=coalesce(daylog,?) WHERE id=?").run(daylog,id);
      if (daylog) this.db.prepare("INSERT OR IGNORE INTO episode_logs VALUES(?,?)").run(id,daylog);
      if (row.changes && source === "delivered" && input.consulted?.size) {
        const link = this.db.prepare("INSERT OR IGNORE INTO reply_sources VALUES(?,?,?)");
        for (const [ref,at] of input.consulted) if (!this.excluded(ref,at)) link.run(id,ref,at);
      }
      return "L0/" + id;
    };
    return this.db.isTransaction ? write() : tx(this.db, write);
  }
  // Retrieval history is a pointer for verification, never evidence of use.
  consulted(reply: string) {
    return this.db.prepare("SELECT ref,at FROM reply_sources WHERE reply=? ORDER BY rowid DESC").all(reply.slice(3))
      .filter(row=>!this.excluded(String(row.ref),String(row.at))).map(row=>String(row.ref));
  }
  saveResult(ref:string, resultRef:string, quote:string) {
    if (!ref.startsWith("L0/") || !quote.trim() || quote.length>1000) throw new Error("需要行动引用与不超过 1000 字的原始结果片段");
    return tx(this.db,()=>{
      const row=this.db.prepare("SELECT rid,text,saved_result FROM raw_episodes WHERE id=? AND source='action' AND result_ref=?").get(ref.slice(3),resultRef);
      if (!row || row.saved_result) throw new Error("行动不可用或已保存结果");
      const text=String(row.text)+"\n"+quote;
      this.db.prepare("UPDATE raw_episodes SET saved_result=?,text=? WHERE rid=?").run(quote,text,row.rid);
      this.db.prepare("UPDATE raw_episodes_fts SET text=? WHERE rowid=?").run(text,row.rid);
      return {ref,resultRef,saved:true};
    });
  }
  evidenceSource(ref: string, trust: Trust) {
    if (ref.startsWith("L0/")) {
      const row = this.db.prepare("SELECT author,source FROM raw_episodes WHERE id=?").get(ref.slice(3));
      if (!row) throw new Error("证据已撤回");
      return { author:String(row.author), source:String(row.source) };
    }
    return { author:trust === "user" ? "user" : trust === "system" ? "PA" : "external", source:"verified" };
  }
  evidenceAt(ref: string, quote: string, trust: Trust) {
    const row = this.db.prepare(`SELECT ts,source,author,outcome,saved_result FROM raw_episodes WHERE id=? AND trust=? AND instr(text,?)>0
      AND ${attributable} AND (source!='delivered' OR outcome='confirmed')`).get(ref.slice(3),trust,quote);
    if (!row) return;
    const measurement = row.source === "action" && row.outcome === "confirmed"
      && typeof row.saved_result === "string" && row.saved_result.includes(quote);
    return { at:String(row.ts), independent:independentSource(row.source, row.author) || measurement };
  }
  dialogueAt(daylog: string, quote: string, trust: Trust) {
    const rows = this.db.prepare(`SELECT id,ts,trust,author,source,outcome,instr(text,:quote) AS pos FROM raw_episodes
      WHERE daylog=:log OR id IN (SELECT id FROM episode_logs WHERE ref=:log)`).all({log:daylog,quote});
    if (!rows.length) return; // Legacy log without an L0 counterpart.
    const row = rows.find(r=>r.trust === trust && r.pos &&
      ((r.author === "user" && r.source !== "verified") || (r.source === "delivered" && r.outcome === "confirmed")));
    return row ? { ref:`L0/${row.id}`, at:String(row.ts) } : null;
  }
  entries(doc:Doc, id?:string, history=false, at=new Date().toISOString()):Entry[] {
    const rows = this.db.prepare(`SELECT * FROM understandings u WHERE doc=:doc AND at<=:at ${id ? "AND id=:id" : ""}
      AND status!='excluded' ${history ? "" : `AND status!='retired'
      AND NOT EXISTS (SELECT 1 FROM understandings newer WHERE newer.doc=u.doc AND newer.id=u.id
        AND newer.revision>u.revision AND newer.at<=:at)
      AND NOT EXISTS (SELECT 1 FROM supports s JOIN facts f ON f.id=s.fact_id
        WHERE s.doc=u.doc AND s.id=u.id AND s.revision=u.revision AND
        (f.valid_at>:at OR f.invalid_at<=:at OR f.archived_at<=:at OR f.expires_at<=:at))`}
      ORDER BY ${history?"revision DESC,id":"position,id"}`).all({doc,at,...id?{id}:{}}) as unknown as Entry[];
    const refs=this.db.prepare("SELECT fact_id FROM supports WHERE doc=? AND id=? AND revision=? ORDER BY fact_id");
    return rows.map(row=>({...row,status:history?row.status:"active",refs:refs.all(doc,row.id,row.revision).map(r=>"L1/"+r.fact_id)}));
  }
  document(doc:Doc,at=new Date().toISOString()) {
    const rows=this.entries(doc,undefined,false,at);
    const revision = Number((this.db.prepare("SELECT max(revision) rev FROM understandings WHERE doc=? AND at<=?").get(doc,at) ?? invariantFailure("Expected this.db.prepare")).rev ?? 0);
    const markdown=rows.map((r,i)=>(r.section && rows[i-1]?.section!==r.section?"## "+r.section+"\n":"")+
      "### [L2/"+doc+"/"+r.id+" v"+r.revision+"] "+r.title+"\n"+r.content).join("\n\n");
    return {doc,revision,markdown};
  }
  hidden(ref:string) { return !!this.db.prepare("SELECT 1 FROM tombstones WHERE ref=?").get(ref); }
  hasOwnerMessage(channel: string, event: string) {
    const id = [channel,event,"0"].map(encodeURIComponent).join(":");
    return !!this.db.prepare("SELECT 1 FROM raw_episodes WHERE id=? AND author='user' AND trust='user'").get(id);
  }
  excluded(ref: string, at: string, plan?: { origins:Set<string>; events:Map<string,string>; raw:Set<string> }) {
    if (this.hidden(ref)) return true;
    if (ref.startsWith("L0/")) return !!plan?.raw.has(ref.slice(3));
    const key = observationKey(ref,at);
    return !!plan?.origins.has(ref) || !!plan?.events.has(key) || this.hidden(`origin:${ref}`) || this.hidden(key);
  }
  hiddenJournalRef(ref: string, timestamp: string) {
    const l2 = /^L2\/(user|self)\/([\w-]+)$/.exec(ref);
    if (!l2) return this.hidden(ref);
    // The same L2 ID can have different supporting evidence in later revisions.
    const row = this.db.prepare(`SELECT status FROM understandings
      WHERE doc=? AND id=? AND at<=? ORDER BY revision DESC LIMIT 1`).get(l2[1], l2[2], timestamp);
    return row?.status === "excluded";
  }
  exclusionPlan(exclusions: Exclusion[]) {
    const raw = new Set<string>(), facts = new Set<string>(), origins = new Set<string>();
    for (const {target,authority,scope} of exclusions) {
      if (!authority.startsWith("L0/") || !this.db.prepare("SELECT 1 FROM raw_episodes WHERE id=? AND author='user' AND trust='user' AND source!='verified'").get(authority.slice(3))) {
        throw new Error("排除需要可核对的用户原话");
      }
      if (scope !== "event" && scope !== "origin") throw new Error("排除范围无效");
      if (target.startsWith("L0/")) {
        const id=target.slice(3);
        const source=this.db.prepare("SELECT origin FROM raw_episodes WHERE id=?").get(id);
        if (!source) throw new Error("目标经历不可用");
        raw.add(id);
        if (scope === "origin") {
          if (!source.origin) throw new Error("没有可持续排除的稳定来源");
          origins.add(String(source.origin));
          for (const r of this.db.prepare("SELECT id FROM raw_episodes WHERE origin=?").iterate(source.origin)) raw.add(String(r.id));
        }
      } else if (target.startsWith("L1/") && scope === "event" && this.db.prepare("SELECT 1 FROM facts WHERE id=?").get(target.slice(3))) {
        facts.add(target.slice(3));
      } else throw new Error("需要有效 L0 或 L1 目标");
    }
    return {raw,facts,origins,events:this.dependants(raw, facts, origins)};
  }
  private dependants(raw: Set<string>, facts: Set<string>, origins = new Set<string>()) {
    const events = new Map<string,string>();
    if (!raw.size) return events;
    // An old quote can point at a duplicate delivery of the same event.
    const copies = this.db.prepare(`SELECT id FROM raw_episodes WHERE source='verified' AND origin IN
      (SELECT ref FROM episode_logs WHERE id=:id UNION SELECT daylog FROM raw_episodes WHERE id=:id)`);
    const dependants = this.db.prepare("SELECT fact_id FROM fact_evidence WHERE ref=?");
    // A legacy tool receipt can contain several unrelated rows. Only a
    // source item, never the whole tool call, identifies an observation.
    const event = this.db.prepare("SELECT origin,ts FROM raw_episodes WHERE id=? AND origin IS NOT NULL AND origin NOT GLOB 'tool:*'");
    const parts = this.db.prepare("SELECT id,ts FROM raw_episodes WHERE origin=?");
    const scanned = new Set<string>();
    const siblings = new Map<string,string[]>();
    for (const id of raw) {
      for (const row of copies.iterate({id})) raw.add(String(row.id));
      const source=event.get(id);
      // A whole-origin exclusion has already selected every version. For an
      // event exclusion group versions once, even if many spans are revoked.
      if (source && !origins.has(String(source.origin))) {
        const origin = String(source.origin);
        if (!scanned.has(origin)) {
          scanned.add(origin);
          for (const part of parts.iterate(origin)) {
            const key = observationKey(origin,String(part.ts));
            const ids = siblings.get(key) ?? [];
            ids.push(String(part.id));
            siblings.set(key,ids);
          }
        }
        const key = observationKey(origin,String(source.ts));
        if (!events.has(key)) {
          events.set(key,origin);
          for (const sibling of siblings.get(key) ?? []) raw.add(sibling);
        }
      }
      for (const row of dependants.iterate(id)) facts.add(String(row.fact_id));
    }
    return events;
  }
  // Physical deletion is limited to a caller-selected source and its exact dependants.
  remove(plan: ReturnType<Layers["exclusionPlan"]>, changedDocs?: Set<Doc>) {
    const {raw,facts,origins}=plan, db=this.db, at=new Date().toISOString();
    if (!db.isTransaction) throw new Error("来源撤销需要事务");
    const mark=db.prepare("INSERT OR IGNORE INTO tombstones VALUES(?,?)");
    for(const origin of origins) mark.run("origin:"+origin,at);
    for(const key of plan.events.keys()) mark.run(key,at);
    for (const ref of new Set([...origins,...plan.events.values()])) {
      for (const row of db.prepare("SELECT rowid,at FROM reply_sources WHERE ref=?").all(ref)) {
        if (origins.has(ref) || plan.events.has(observationKey(ref,String(row.at))))
          db.prepare("DELETE FROM reply_sources WHERE rowid=?").run(row.rowid);
      }
    }
    for(const id of raw) {
      const row=db.prepare("SELECT rid,daylog,origin FROM raw_episodes WHERE id=?").get(id);
      if(!row) throw new Error("来源不可见");
      mark.run("L0/"+id,at);
      for(const log of db.prepare("SELECT ref FROM episode_logs WHERE id=?").iterate(id)) mark.run(log.ref,at);
      db.prepare("DELETE FROM episode_logs WHERE id=?").run(id);
      if (row.daylog) mark.run(row.daylog,at);
      if (String(row.origin).startsWith("daylog:")) mark.run(row.origin,at);
      db.prepare("DELETE FROM raw_episodes_fts WHERE rowid=?").run(row.rid);
      db.prepare("DELETE FROM raw_episodes WHERE id=?").run(id);
    }
    const affected=new Set<string>();
    for(const id of facts) {
      const row=db.prepare("SELECT rid FROM facts WHERE id=?").get(id);
      if(!row) throw new Error("事实不可见");
      mark.run("L1/"+id,at);
      for(const entry of db.prepare("SELECT doc,id,revision FROM supports WHERE fact_id=?").all(id)) {
        affected.add(String(entry.doc));
        const keys=[entry.doc,entry.id,entry.revision];
        db.prepare("UPDATE understandings SET status='excluded',title='',content='',section='' WHERE doc=? AND id=? AND revision=?").run(...keys);
        db.prepare("DELETE FROM supports WHERE doc=? AND id=? AND revision=?").run(...keys);
      }
      db.prepare("DELETE FROM facts_fts WHERE rowid=?").run(row.rid);
      for(const table of ["fact_evidence","fact_tags","fact_entities","fact_embeddings"])
        db.prepare("DELETE FROM "+table+" WHERE fact_id=?").run(id);
      db.prepare("DELETE FROM facts WHERE id=?").run(id);
    }
    if (facts.size || raw.size) {
      const bump = db.prepare("UPDATE documents SET revision=revision+1 WHERE doc=?");
      bump.run("revocation");
      for (const doc of affected) {
        if (changedDocs) changedDocs.add(doc as Doc);
        else bump.run(doc);
      }
    }
    return {revoked:raw.size,facts:facts.size,versions:this.versions()};
  }
  revoke(ref: string) {
    if (!/^L[01]\/[^/]+$/.test(ref)) throw new RangeError("需要完整来源引用");
    const raw = new Set<string>(), facts = new Set<string>();
    if (ref.startsWith("L0/")) {
      raw.add(ref.slice(3));
    } else facts.add(ref.slice(3));
    return tx(this.db,()=>this.remove({raw,facts,origins:new Set(),events:this.dependants(raw,facts)}));
  }
  pendingNights() {
    return this.db.prepare("SELECT date FROM dream_versions WHERE NOT EXISTS(SELECT 1 FROM meta_snapshots WHERE key='published:'||date) ORDER BY date")
      .all().map(r=>String(r.date));
  }
  published(date: string) {
    this.db.prepare("INSERT OR IGNORE INTO meta_snapshots VALUES(?, 'done', ?)").run("published:"+date,new Date().toISOString());
  }
  private cached?: Cycle;
  // Only cold start can replace a previously read empty snapshot before the first night.
  initializePriors(edits: Edit[]) {
    const versions = this.apply(edits);
    this.cached = undefined;
    return versions;
  }
  cycle(): Cycle {
    const row = this.db.prepare("SELECT batch FROM cycles ORDER BY rowid DESC LIMIT 1").get();
    const batch = String(row?.batch ?? "");
    if (this.cached?.batch === batch) return this.cached;
    if (row) {
      const stored = this.db.prepare("SELECT snapshot FROM cycles WHERE batch=?").get(batch) ?? invariantFailure("Expected this.db.prepare");
      this.cached = Object.freeze<Cycle>(JSON.parse(String(stored.snapshot)));
      return this.cached;
    }
    this.cached = this.renderCycle("",{ boundary:0,endTime:0,journalEnd:0 });
    return this.cached;
  }
  private renderCycle(batch: string, cut: CycleCut, reflection?: string): Cycle {
    const { versions, documents } = this.snapshot();
    const text = [...documents.filter(d => d.markdown).map(d => "# L2/"+d.doc+" v"+d.revision+"\n"+d.markdown),
      reflection && "# 我的反思（资料）\n"+reflection].filter(Boolean).join("\n\n");
    return Object.freeze({ ...cut, batch, versions, text });
  }
  commitCycle(batch:string, cut:CycleCut, reflection?:string) {
    const snapshot = this.renderCycle(batch,cut,reflection);
    this.db.prepare("INSERT INTO cycles VALUES(?,?,?,?,?,?)")
      .run(batch,cut.boundary,cut.endTime,cut.journalEnd,JSON.stringify(snapshot),new Date().toISOString());
  }
  journalWindow() {
    const after = this.cycle().journalEnd;
    const row = this.db.prepare("SELECT max(id) last,min(day) firstDay,max(day) lastDay FROM journal_entries WHERE id>?").get(after) ?? invariantFailure("Expected this.db.prepare");
    return {after, through:Number(row.last ?? after), firstDay:String(row.firstDay ?? ""), lastDay:String(row.lastDay ?? "")};
  }
  snapshot(previous?: Versions) {
    const versions = this.versions();
    const full = !previous || previous.revocation !== versions.revocation || docs.some(doc => previous[doc] > versions[doc]);
    const documents = docs.flatMap(doc => {
      if (!full && previous[doc] === versions[doc]) return [];
      if (full) return [{...this.document(doc),revision:versions[doc],removed:[] as string[]}];
      const rows = this.entries(doc).filter(row => full || row.revision > previous[doc]);
      const removed = full ? [] : this.db.prepare("SELECT DISTINCT id FROM understandings WHERE doc=? AND revision>? AND status='retired'").all(doc,previous[doc]).map(r => "L2/" + doc + "/" + r.id);
      const markdown = rows.map((r,i) => (r.section && r.section !== rows[i-1]?.section ? "## " + r.section + "\n" : "") +
        "### [L2/" + doc + "/" + r.id + " v" + r.revision + "] " + r.title + "\n" + r.content).join("\n\n");
      return [{ doc, revision: versions[doc], markdown, removed }];
    });
    return { versions, full, documents };
  }
  budget(entries: Entry[]) {
    const count = entries.length;
    const tokens = { user: 0, self: 0 };
    for (const r of entries) tokens[r.doc] += Math.ceil(Buffer.byteLength(r.title + "\n" + r.content) / 2);
    return { count, tokens, estimated: true, limits: this.limits,
      ok: count <= 100 && tokens.user + tokens.self <= 16384 && docs.every(d => tokens[d] <= this.limits[d]) };
  }
  plan(edits: Edit[], staged = new Map<string, { author:string; source:string }[]>(), closed = new Set<string>()) {
    const versions = this.versions();
    const rows = docs.flatMap(d => this.entries(d));
    for (const e of edits) if (e.id && e.op !== "add" && !rows.some(r=>r.doc===e.doc && r.id===e.id)) {
      const prior=this.entries(e.doc,e.id,true).find(r=>r.status==="active");
      if (prior?.refs.some(ref=>closed.has(ref.slice(3)))) rows.push(prior);
    }
    const changes = new Map<string, Entry>();
    const current = new Map(rows.map(r => [r.doc + "/" + r.id, r]));
    const at = new Date().toISOString();
    for (const r of rows) if (r.refs.some(ref => closed.has(ref.slice(3)))) {
      changes.set(r.doc + "/" + r.id, { ...r, status: "retired", revision: versions[r.doc]+1, at });
    }
    for (const e of edits) {
      if (!docs.includes(e.doc) || versions[e.doc] !== e.baseRevision) throw new Error("文档版本已变化，请重新读取");
      if (!["add","move","edit","retire"].includes(e.op)) throw new Error("未知文档操作");
      const id = e.id ?? randomUUID(), key = e.doc + "/" + id, prior = current.get(key);
      if (!/^[\w-]+$/.test(id) || (e.op === "add" ? this.entries(e.doc,id,true).length || changes.has(key) : !prior)) throw new Error("条目编号重复或不存在");
      const refs = e.refs ?? prior?.refs ?? [];
      const row: Entry = { doc: e.doc, id, revision: versions[e.doc]+1, at, status: e.op === "retire" ? "retired" : "active",
        title: e.title ?? prior?.title ?? "", content: e.content ?? prior?.content ?? "", section: e.section ?? prior?.section ?? "",
        position: e.position ?? prior?.position ?? current.size, refs: [...new Set(refs)] };
      if (row.status === "active") {
        if (!row.title.trim() || !row.content.trim() || !refs.length) throw new Error("需要标题、正文和可核对的来源");
        let experience = false, independent = false;
        for (const ref of row.refs) {
          const fid = ref.slice(3);
          const sources = staged.get(fid) ?? this.db.prepare(`SELECT r.author,r.source FROM facts f JOIN fact_evidence e ON e.fact_id=f.id JOIN raw_episodes r ON r.id=e.ref AND ${attributable}
            WHERE f.id=? AND f.invalid_at IS NULL AND f.archived_at IS NULL AND f.valid_at<=? AND (f.expires_at IS NULL OR f.expires_at>?)`).all(fid,at,at);
          if (!ref.startsWith("L1/") || closed.has(fid) || !sources.length) throw new Error(`引用无效 ${ref}`);
          experience ||= sources.some(s => s.author !== "user" && (s.source !== "verified" || s.author === "external"));
          independent ||= sources.some(s => independentSource(s.source, s.author) &&
            !(s.source === "verified" && s.author !== "external"));
        }
        if (row.doc === "self" && !experience) throw new Error("自我判断需要实际经历或观测，不能只依据用户评价");
        if (row.doc === "user" && !independent) throw new Error("对用户的判断不能只依据 PA 自己的发言");
      }
      changes.set(key,row);
    }
    for (const [key,r] of changes) current.set(key,r);
    const entries = [...current.values()].filter(r => r.status === "active");
    return { entries, changes: [...changes.values()], budget: this.budget(entries) };
  }
  apply(edits: Edit[], closed = new Set<string>(), changedDocs = new Set<Doc>()) {
    const save = () => {
      const plan = this.plan(edits,new Map(),closed);
      if (!plan.budget.ok) throw new Error("文档超额，请合并或精简 " + JSON.stringify(plan.budget));
      for (const r of plan.changes) {
        this.db.prepare("UPDATE understandings SET status='previous' WHERE doc=? AND id=? AND status='active'").run(r.doc,r.id);
        this.db.prepare("INSERT INTO understandings VALUES(?,?,?,?,?,?,?,?,?)").run(r.doc,r.id,r.revision,r.title,r.content,r.section,r.position,r.status,r.at);
        for (const ref of r.refs) this.db.prepare("INSERT INTO supports VALUES(?,?,?,?)").run(r.doc,r.id,r.revision,ref.slice(3));
      }
      for (const doc of docs) if (changedDocs.has(doc) || plan.changes.some(c => c.doc === doc)) this.db.prepare("UPDATE documents SET revision=revision+1 WHERE doc=?").run(doc);
      return this.versions();
    };
    return this.db.isTransaction ? save() : tx(this.db,save);
  }
}
