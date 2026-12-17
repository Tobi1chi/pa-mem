import type { SessionEntry } from "@pa-mem/core";

export const DEFAULT_REPLY_TOOLS = ["im_send"];

export interface LogBlock {
  type: string;
  text?: string;
  content?: LogBlock[];
}

interface RecordBase {
  sessionId: string;
  turn: number;
  ts: string;
}

export type DayLogRecord = RecordBase & (
  | { type: "user/message"; id: string; source: { kind: string }; content: LogBlock[] }
  | { type: "assistant/message"; id: string; content: LogBlock[] }
  | { type: "tool/call"; step: number; callId: string; name: string; arguments: string }
  | { type: "tool/result"; step: number; id: string; callId: string; isError: boolean; content: LogBlock[] }
  | { type: "turn/end" }
);

export const logText = (content: readonly LogBlock[], separator = "\n") =>
  content.flatMap(block => block.type === "text" ? [block.text ?? ""] : []).join(separator);

interface PositionedEntry {
  entry: SessionEntry;
  position: number;
  completedAt: number;
}

export function replyText(raw: string): string | undefined {
  // DSH preserves the model's raw arguments, including invalid JSON on a failed call.
  const args = JSON.parse(raw) as { text?: unknown; options?: unknown; to?: unknown };
  if (typeof args?.to === "string" && args.to.trim()) return;
  if (typeof args?.text !== "string" || !args.text.trim()) return undefined;
  const options = Array.isArray(args.options) ? args.options.filter(v => typeof v === "string") : [];
  return options.length ? `${args.text}\n选项：${options.join("、")}` : args.text;
}

// Legacy offline readers discard tool output. Preserve a negative delivery
// receipt before doing so, including the gateway's non-error queue responses.
export function dialogueRecord(record: DayLogRecord): DayLogRecord {
  if (record.type !== "tool/result") return record;
  const pending = /^(?:排队中|发送结果不明|刚发过同样的话)/.test(logText(record.content));
  return { ...record, isError:record.isError || pending, content:[] };
}

/** Project DSH events in record order, with the event that makes each entry eligible for Dreaming. */
export function toDreamingEntries(records: readonly DayLogRecord[], replyTools = DEFAULT_REPLY_TOOLS): PositionedEntry[] {
  const entries: PositionedEntry[] = [];
  const tools = new Set(replyTools);
  type Turn = {
    hasUser?: boolean;
    hasReplyCall?: boolean;
    lastAssistant?: { entry: SessionEntry; position: number };
    calls: Map<string, { record: Extract<DayLogRecord, { type: "tool/call" }>; position: number }>;
  };
  const turns = new Map<string, Turn>();
  function add(entry: SessionEntry, position: number, completedAt = position) {
    entries.push({ entry, position, completedAt });
  }

  for (const [position, record] of records.entries()) {
    const { sessionId, turn, ts } = record;
    const key = JSON.stringify([sessionId, turn]);
    let state = turns.get(key);
    if (!state) { state = { calls: new Map() }; turns.set(key, state); }
    const source = `dsh:${sessionId}`;
    switch (record.type) {
      case "user/message": {
        const text = logText(record.content);
        if (record.source.kind === "user") {
          state.hasUser = true;
          if (text.trim()) add({ id: record.id, ts, role: "user", text, source, trust: "user" }, position);
        } else if (text.trim()) {
          add({ id: record.id, ts, role: "system", text: [...text].slice(0, 200).join(""),
            source: `${source}:${record.source.kind}`, trust: "external" }, position);
        }
        break;
      }
      case "assistant/message": {
        const text = logText(record.content, "");
        if (text.trim()) state.lastAssistant = { entry: { id: record.id, ts, role: "assistant", text, source, trust: "system" }, position };
        break;
      }
      case "tool/call":
        if (tools.has(record.name)) {
          state.hasReplyCall = true;
          state.calls.set(`${record.step}:${record.callId}`, { record, position });
        }
        break;
      case "tool/result": {
        const callKey = `${record.step}:${record.callId}`;
        const call = state.calls.get(callKey);
        state.calls.delete(callKey);
        if (call && !record.isError) {
          const text = replyText(call.record.arguments);
          if (text) add({ id: record.id, ts: call.record.ts, role: "assistant", text, source, trust: "system" }, call.position, position);
        }
        break;
      }
      case "turn/end":
        if (state.hasUser && !state.hasReplyCall && state.lastAssistant) {
          const { entry, position: assistantPosition } = state.lastAssistant;
          add(entry, assistantPosition, position);
        }
        turns.delete(key);
        break;
    }
  }
  return entries.sort((a, b) => a.position - b.position);
}
