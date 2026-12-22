import { logText, replyText, type DayLogRecord } from "./daylog-entries.ts";

/** One raw record with its byte span in the day file. */
export interface Positioned { offset: number; end: number; record: DayLogRecord }

/** Records of one DSH turn, in file order. `start` is the offset of its first record in the scanned span. */
export interface Turn { start: number; records: Positioned[]; bytes: number }

export type Trust = "user" | "system" | "external";

export interface Line {
  ref: string;
  at: string;
  speaker: string;
  text: string;
  trust: Trust;
  kind: "user" | "reply" | "pa" | "tool" | "inbox" | "report" | "note";
  result?: { ref: string; at: string; text: string; isError: boolean };
}

/** Context the runtime injects on every turn. It says nothing about the user's day. */
const NOISE = new Set(["time-context", "model-selection", "runtime-context", "compact-checkpoint", "pa-imgateway"]);
const INBOX_HEADER = /^【助理收件箱】[^\n]*\n+/;
const SUBAGENT = /^Background subagent (\S+)/;

export const clip = (text: string, max: number) => {
  const chars = [...text];
  return chars.length > max ? chars.slice(0, max).join("") + "…" : text;
};

export function groupTurns(records: readonly Positioned[]): Turn[] {
  const open = new Map<string, Turn>();
  const turns: Turn[] = [];
  for (const item of records) {
    const key = `${item.record.sessionId}\u0000${item.record.turn}`;
    let turn = open.get(key);
    if (!turn) {
      turn = { start: item.offset, records: [], bytes: 0 };
      open.set(key, turn);
      turns.push(turn);
    }
    turn.records.push(item);
    turn.bytes += item.end - item.offset;
    if (item.record.type === "turn/end") open.delete(key);
  }
  return turns;
}

/** Compact one-line view of tool arguments. */
export function brief(raw: string, max: number): string {
  let value: unknown;
  try { value = JSON.parse(raw); } catch { return clip(raw, max); }
  if (!value || typeof value !== "object" || Array.isArray(value)) return clip(JSON.stringify(value), max);
  const parts = Object.entries(value as Record<string, unknown>).map(([key, v]) =>
    `${key}=${clip(typeof v === "string" ? v : JSON.stringify(v), 80)}`);
  return clip(parts.join(" "), max);
}

export function recordText(record: DayLogRecord): string {
  switch (record.type) {
    case "user/message": return logText(record.content);
    case "assistant/message": return logText(record.content, "");
    case "tool/result": return logText(record.content);
    case "tool/call": return `${record.name} ${record.arguments}`;
    case "turn/end": return "";
  }
}

export function speakerOf(record: DayLogRecord, replyTools: ReadonlySet<string>): { speaker: string; trust: Trust } {
  switch (record.type) {
    case "user/message":
      if (record.source.kind === "user") return { speaker: "用户", trust: "user" };
      if (record.source.kind === "pa-voice") return { speaker: "PA 通话转述", trust: "system" };
      if (record.source.kind === "pa-fork-result") return { speaker: "PA 分支交接", trust: "system" };
      if (record.source.kind === "pa-agentmsg") return { speaker: "收件箱", trust: "external" };
      if (record.source.kind === "subagent-settled") return { speaker: "子任务汇报", trust: "external" };
      return { speaker: record.source.kind, trust: "external" };
    case "assistant/message": return { speaker: "PA 正文", trust: "system" };
    case "tool/call": return replyTools.has(record.name) ? { speaker: "PA（发给用户）", trust: "system" } : { speaker: "PA 工具", trust: "system" };
    default: return { speaker: "工具结果", trust: "external" };
  }
}

function safeReply(raw: string): string {
  try { return replyText(raw) ?? raw; } catch { return raw; }
}

/** Classify a turn's records. Runtime noise is dropped; a tool call and its result become one line. */
export function turnLines(turn: Turn, date: string, replyTools: ReadonlySet<string>): Line[] {
  const lines: Line[] = [];
  const calls = new Map<string, Line>();
  const ref = (offset: number) => `daylog:${date}:${offset}`;
  for (const { offset, record } of turn.records) {
    const at = record.ts;
    switch (record.type) {
      case "user/message": {
        const kind = record.source.kind;
        if (NOISE.has(kind)) break;
        const text = logText(record.content);
        if (!text.trim()) break;
        if (kind === "user") lines.push({ ref: ref(offset), at, speaker: "用户", text, trust: "user", kind: "user" });
        else if (kind === "pa-voice" || kind === "pa-fork-result")
          lines.push({ ref: ref(offset), at, ...speakerOf(record, replyTools), text, kind: "note" });
        else if (kind === "pa-agentmsg") {
          lines.push({ ref: ref(offset), at, speaker: "收件箱", text: text.replace(INBOX_HEADER, ""), trust: "external", kind: "inbox" });
        } else if (kind === "subagent-settled") {
          const blocks = record.content.flatMap(block => block.type === "text" ? [block.text ?? ""] : []);
          const name = SUBAGENT.exec(blocks[0] ?? "")?.[1];
          const report = blocks.filter((block, index) => !(index === 0 && name) && block !== "Its closing message:").join("\n");
          lines.push({ ref: ref(offset), at, speaker: "子任务汇报", text: name ? `${name}：${report}` : report, trust: "external", kind: "report" });
        } else lines.push({ ref: ref(offset), at, speaker: kind, text, trust: "external", kind: "note" });
        break;
      }
      case "assistant/message": {
        const text = logText(record.content, "");
        if (text.trim()) lines.push({ ref: ref(offset), at, speaker: "PA 正文", text, trust: "system", kind: "pa" });
        break;
      }
      case "tool/call": {
        const reply = replyTools.has(record.name);
        const line: Line = reply
          ? { ref: ref(offset), at, speaker: "PA（发给用户）", text: safeReply(record.arguments), trust: "system", kind: "reply" }
          : { ref: ref(offset), at, speaker: "PA 工具", text: `${record.name} ${record.arguments}`, trust: "system", kind: "tool" };
        lines.push(line);
        calls.set(`${record.step}:${record.callId}`, line);
        break;
      }
      case "tool/result": {
        const result = { ref: ref(offset), at, text: logText(record.content), isError: record.isError };
        const line = calls.get(`${record.step}:${record.callId}`);
        if (line) line.result = result;
        else lines.push({ ref: ref(offset), at, speaker: "工具结果", text: result.text, trust: "external", kind: "note" });
        break;
      }
    }
  }
  return lines;
}

function splitCall(line: Line): [name: string, args: string] {
  const space = line.text.indexOf(" ");
  return space < 0 ? [line.text, ""] : [line.text.slice(0, space), line.text.slice(space + 1)];
}
const toolName = (line: Line) => splitCall(line)[0];
const toolArgs = (line: Line) => splitCall(line)[1];

function resultSummary(result: Line["result"], short: number): string {
  if (!result) return "";
  if (result.isError) return ` → 失败：${clip(result.text, 60)}`;
  const length = [...result.text].length;
  return length <= short ? ` → ${result.text}` : ` → 结果 ${length} 字`;
}

/** One table-of-contents entry. Turns without anything worth reading return undefined. */
export function overviewItem(turn: Turn, lines: Line[], date: string, clock: Intl.DateTimeFormat) {
  const pick = (kind: Line["kind"]) => lines.filter(line => line.kind === kind);
  const user = pick("user").map(line => ({ ref: line.ref, at: line.at, text: clip(line.text, 300) }));
  const reply = pick("reply").map(line => clip(line.text, 120) + (line.result?.isError ? "（发送失败）" : ""));
  const did = pick("tool").map(line => `${toolName(line)} ${brief(toolArgs(line), 80)}${resultSummary(line.result, 40)}`);
  const inbox = pick("inbox").map(line => clip(line.text.replace(/\s*\n+\s*/g, " / ").trim(), 100));
  const report = pick("report").map(line => clip(line.text, 160));
  const note = pick("note").map(line => `${line.speaker}：${clip(line.text, 80)}`);
  if (!user.length && !reply.length && !did.length && !inbox.length && !report.length && !note.length) return;
  const first = turn.records[0].record.ts;
  return {
    turn: `daylog:${date}:${turn.start}`, time: clock.format(Date.parse(first)),
    ...(user.length ? { user } : {}), ...(reply.length ? { reply } : {}), ...(did.length ? { did } : {}),
    ...(inbox.length ? { inbox } : {}), ...(report.length ? { report } : {}), ...(note.length ? { note } : {}),
    size: `${(turn.bytes / 1024).toFixed(1)}KB`,
  };
}

/** Full view of one turn. Long external material is cut and marked `more`. */
export function turnView(turn: Turn, lines: Line[], date: string, clock: Intl.DateTimeFormat) {
  const limits: Record<Line["kind"], number> = { user: Infinity, reply: Infinity, pa: 400, tool: 300, inbox: 1500, report: 2000, note: 300 };
  const records = lines.map(line => {
    const text = line.kind === "tool" ? `${toolName(line)} ${brief(toolArgs(line), limits.tool)}` : line.text;
    const cut = clip(text, limits[line.kind]);
    const out: Record<string, unknown> = { ref: line.ref, at: line.at, speaker: line.speaker, text: cut };
    if (cut !== text) out.more = true;
    if (line.kind === "reply" && line.result?.isError) out.failed = true;
    if (line.kind === "tool" && line.result) {
      const preview = clip(line.result.text, 300);
      out.result = { ref: line.result.ref, chars: [...line.result.text].length, ...(line.result.isError ? { failed: true } : {}), preview };
    }
    return out;
  });
  return { turn: `daylog:${date}:${turn.start}`, time: clock.format(Date.parse(turn.records[0].record.ts)), records };
}

/** Split long text at natural boundaries: search hits, then blank lines, then a hard cut. */
export function splitParts(text: string, max: number): string[] {
  const pieces = text.split(/(?=\n?<external-content )|(?<=\n\n)/);
  const parts: string[] = [];
  let current = "";
  for (const piece of pieces) {
    if ([...current].length + [...piece].length <= max) { current += piece; continue; }
    if (current) parts.push(current);
    current = "";
    const chars = [...piece];
    for (let i = 0; i < chars.length; i += max) {
      const chunk = chars.slice(i, i + max).join("");
      if (i + max < chars.length) parts.push(chunk);
      else current = chunk;
    }
  }
  if (current || !parts.length) parts.push(current);
  return parts;
}

/** Keep a cut from splitting a surrogate pair. */
function edge(text: string, index: number, end: boolean): number {
  const code = text.charCodeAt(end ? index - 1 : index);
  if (!end && index > 0 && code >= 0xdc00 && code <= 0xdfff) return index - 1;
  if (end && index < text.length && code >= 0xd800 && code <= 0xdbff) return index + 1;
  return index;
}

/**
 * Verbatim windows around every case-insensitive match, merged when they touch, each at most `longest` long. Snippets are exact
 * substrings of the record so they can stand as evidence under its ref.
 */
export function findSnippets(text: string, query: string, radius: number, budget: number, longest = radius * 4) {
  const pattern = new RegExp(query.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "giu");
  const windows: [number, number][] = [];
  let matches = 0;
  for (const match of text.matchAll(pattern)) {
    matches++;
    const start = Math.max(0, match.index - radius);
    const end = Math.min(text.length, match.index + match[0].length + radius);
    const last = windows.at(-1);
    // Dense matches would otherwise merge into one window as long as the record.
    if (last && start <= last[1] && end - last[0] <= longest) last[1] = Math.max(last[1], end);
    else windows.push([start, end]);
  }
  const snippets: string[] = [];
  let used = 0;
  for (const [start, end] of windows) {
    const snippet = text.slice(edge(text, start, false), edge(text, end, true));
    if (snippets.length && used + snippet.length > budget) break;
    snippets.push(snippet);
    used += snippet.length;
  }
  return { matches, snippets, hidden: windows.length - snippets.length };
}
