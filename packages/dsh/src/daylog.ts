import { randomUUID } from "node:crypto";
import {
  appendFileSync, chmodSync, closeSync, existsSync, fstatSync, ftruncateSync, mkdirSync, openSync, readFileSync, readSync,
  readdirSync, renameSync, statSync, unlinkSync, writeFileSync,
} from "node:fs";
import { join } from "node:path";
import type { SessionEntry } from "@pa-mem/core";
import { DEFAULT_REPLY_TOOLS, logText, toDreamingEntries, type DayLogRecord } from "./daylog-entries.ts";

export const DEFAULT_TIME_ZONE = "Asia/Shanghai";
export const DEFAULT_DAY_LOG = { keepDays: 365, maxMB: 200 };
const progressName = ".dreamed.json";
const dateFile = /^\d{4}-\d{2}-\d{2}\.jsonl$/;
const dayMs = 86_400_000;

export interface DayLogRetention {
  keepDays: number;
  maxMB: number;
}

interface FileProgress {
  offset: number;
  chars?: number;
  dev: number;
  ino: number;
  birthtimeMs: number;
}

type Progress = Record<string, FileProgress>;

function readProgress(dir: string): Progress {
  const path = join(dir, progressName);
  return existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) as Progress : {};
}

function files(dir: string): string[] {
  return existsSync(dir)
    ? readdirSync(dir, { withFileTypes: true }).filter(file => file.isFile() && dateFile.test(file.name)).map(file => file.name).sort()
    : [];
}

function sameFile(cursor: FileProgress | undefined, file: Omit<FileProgress, "offset">): cursor is FileProgress {
  return !!cursor && cursor.dev === file.dev && cursor.ino === file.ino && cursor.birthtimeMs === file.birthtimeMs;
}

const dateFormatter = (timeZone: string) => new Intl.DateTimeFormat("en-CA", {
  timeZone, year: "numeric", month: "2-digit", day: "2-digit",
});

export function pruneDayLog(dir: string, today: string, retention: DayLogRetention): void {
  if (retention.keepDays === 0 && retention.maxMB === 0) return;
  const progress = readProgress(dir);
  const cutoff = Date.parse(today) - retention.keepDays * dayMs;
  const remaining: { name: string; size: number; processed: boolean }[] = [];
  let total = 0;
  for (const name of files(dir)) {
    const path = join(dir, name);
    const stat = statSync(path, { throwIfNoEntry: false });
    if (!stat?.isFile()) continue;
    const cursor = progress[name];
    const processed = sameFile(cursor, stat) && cursor.offset === stat.size;
    if (retention.keepDays > 0 && processed && Date.parse(name.slice(0, 10)) <= cutoff) {
      unlinkDayLog(path);
    } else {
      remaining.push({ name, size: stat.size, processed });
      total += stat.size;
    }
  }
  if (retention.maxMB === 0) return;
  const cap = retention.maxMB * 1024 * 1024;
  for (const { name, size, processed } of remaining) {
    if (total <= cap) break;
    if (unlinkDayLog(join(dir, name)) && !processed) {
      console.warn(`[pa-memory] day log limit removed unprocessed file ${name}`);
    }
    total -= size;
  }
}

function unlinkDayLog(path: string): boolean {
  try {
    unlinkSync(path);
    return true;
  } catch (error) {
    if ((error as { code?: string }).code !== "ENOENT") throw error;
    return false;
  }
}

export function createDayLogWriter(dir: string, timeZone: string, retention: DayLogRetention) {
  const day = dateFormatter(timeZone);
  let lastDate: string | undefined;
  let interruptedAppend = false;
  return (record: DayLogRecord): void => {
    const date = day.format(new Date(record.ts));
    const path = join(dir, `${date}.jsonl`);
    const rollover = date !== lastDate;
    if (rollover) {
      mkdirSync(dir, { recursive: true, mode: 0o700 });
      chmodSync(dir, 0o700);
      if (existsSync(path)) chmodSync(path, 0o600);
    }
    if ((rollover || interruptedAppend) && existsSync(path)) discardUnfinishedLine(path);
    try {
      appendFileSync(path, JSON.stringify(record) + "\n", { mode: 0o600 });
    } catch (error) {
      interruptedAppend = true;
      throw error;
    }
    interruptedAppend = false;
    lastDate = date;
    if (rollover) pruneDayLog(dir, date, retention);
  };
}

/** A restarted writer must not join a new record onto an interrupted append. */
function discardUnfinishedLine(path: string): void {
  const fd = openSync(path, "r+");
  try {
    const { size } = fstatSync(fd);
    const chunk = Buffer.allocUnsafe(64 * 1024);
    for (let end = size; end > 0;) {
      const start = Math.max(0, end - chunk.length);
      const count = readSync(fd, chunk, 0, end - start, start);
      const last = chunk.subarray(0, count).lastIndexOf(10);
      if (last >= 0) {
        const complete = start + last + 1;
        if (complete < size) ftruncateSync(fd, complete);
        return;
      }
      end = start;
    }
    if (size) ftruncateSync(fd, 0);
  } finally {
    closeSync(fd);
  }
}

/** Read the opening snapshot of one file. Offsets always point just after a complete LF. */
function scanFile(path: string, line: (record: DayLogRecord, end: number) => boolean | void,
  from = 0, through = Infinity): FileProgress | undefined {
  let fd: number;
  try {
    fd = openSync(path, "r");
  } catch (error) {
    if ((error as { code?: string }).code === "ENOENT") return;
    throw error;
  }
  try {
    const { size, dev, ino, birthtimeMs } = fstatSync(fd);
    const chunk = Buffer.allocUnsafe(64 * 1024);
    let position = from;
    let offset = from;
    let parts: Buffer[] = [];
    const endOfFile = Math.min(size, through);
    while (position < endOfFile) {
      const count = readSync(fd, chunk, 0, Math.min(chunk.length, endOfFile - position), position);
      if (count === 0) break;
      const bytes = chunk.subarray(0, count);
      let start = 0;
      for (let end = bytes.indexOf(10); end >= 0; end = bytes.indexOf(10, start)) {
        const tail = bytes.subarray(start, end);
        const text = (parts.length ? Buffer.concat([...parts, tail]) : tail).toString("utf8");
        offset = position + end + 1;
        if (text.trim() && line(JSON.parse(text) as DayLogRecord, offset) === false) return { offset, dev, ino, birthtimeMs };
        parts = [];
        start = end + 1;
      }
      if (start < count) parts.push(Buffer.from(bytes.subarray(start)));
      position += count;
    }
    return { offset, dev, ino, birthtimeMs };
  } finally {
    closeSync(fd);
  }
}

export function searchRecentDialogue(dir: string, queries: string[], timeZone: string, now = Date.now()) {
  const terms = queries.map(q => q.trim().toLowerCase()).filter(Boolean);
  if (!terms.length) return [];
  const since = now - 7 * dayMs;
  const from = dateFormatter(timeZone).format(since);
  const records: DayLogRecord[] = [];
  for (const name of files(dir).filter(name => name.slice(0, 10) >= from)) {
    scanFile(join(dir, name), record => {
      if (record.type === "assistant/message") return; // Only confirmed sends count as PA dialogue here.
      if (record.type === "tool/call" && !DEFAULT_REPLY_TOOLS.includes(record.name)) return;
      records.push(record.type === "tool/result" ? { ...record, content: [] } : record);
    });
  }
  return toDreamingEntries(records).reverse().map(({ entry }) => entry)
    .filter(entry => entry.trust !== "external" && Date.parse(entry.ts) >= since
      && terms.some(term => entry.text.toLowerCase().includes(term)))
    .slice(0, 8).map(entry => ({ at: entry.ts, speaker: entry.role === "user" ? "用户" : "PA",
      text: [...entry.text].slice(0, 300).join("") }));
}

function writeProgress(dir: string, progress: Progress) {
  if (!existsSync(dir)) return;
  const temp = join(dir, `${progressName}.${randomUUID()}.tmp`);
  writeFileSync(temp, JSON.stringify(progress) + "\n", { mode: 0o600, flush: true });
  renameSync(temp, join(dir, progressName));
}

export function restoreDreamProgress(dir: string, checkpoint: string) {
  const current = readProgress(dir);
  const saved = JSON.parse(checkpoint) as Progress;
  for (const name of files(dir)) {
    const actual = statSync(join(dir, name), { throwIfNoEntry: false });
    const cursor = saved[name];
    if (!actual || !sameFile(cursor, actual) || cursor.offset > actual.size) continue;
    const old = current[name];
    if (!sameFile(old, actual) || old.offset < cursor.offset
      || (old.offset === cursor.offset && (old.chars ?? 0) < (cursor.chars ?? 0))) current[name] = cursor;
  }
  writeProgress(dir, current);
}

const rawPageChars = 6000;
function rawEntry(record: DayLogRecord, date: string, offset: number) {
  const { ts: at, sessionId } = record;
  const ref = `daylog:${date}:${offset}`;
  switch (record.type) {
    case "user/message":
      return { ref, at, speaker: record.source.kind === "user" ? "用户" : record.source.kind, sessionId, text: logText(record.content) };
    case "assistant/message":
      return { ref, at, speaker: "PA", sessionId, text: logText(record.content, "") };
    case "tool/result":
      return { ref, at, speaker: "历史工具结果", sessionId, text: logText(record.content), callId: record.callId };
    case "tool/call":
      return { ref, at, speaker: "PA 工具调用", sessionId, text: `${record.name} ${record.arguments}`, callId: record.callId };
    case "turn/end":
      return;
  }
}

export function createDreamDayLog(dir: string, date: string) {
  const previous = readProgress(dir);
  const days = files(dir).filter(name => name.slice(0, 10) < date).flatMap(name => {
    const stat = statSync(join(dir, name), { throwIfNoEntry: false });
    if (!stat) return [];
    const saved = previous[name];
    const offset = sameFile(saved, stat) && saved.offset <= stat.size ? saved.offset : 0;
    const chars = offset === saved?.offset && sameFile(saved, stat) ? saved.chars : undefined;
    return [{ date: name.slice(0, 10), path: join(dir, name), size: stat.size,
      cursor: { offset, chars, dev: stat.dev, ino: stat.ino, birthtimeMs: stat.birthtimeMs },
      seen: new Map<number, number>(), boundaries: new Set([0, offset]) }];
  });
  const partial = new Map(days.flatMap(day => day.cursor.chars ? [[day.date, {
    offset: day.cursor.offset, chars: day.cursor.chars,
  }] as const] : []));
  const pages = new Map<string, () => void>();
  const unfinished = () => days.filter(day => day.cursor.offset < day.size)
    .map(day => ({ date: day.date, from: day.cursor.offset, ...(day.cursor.chars ? { chars: day.cursor.chars } : {}) }));

  function page(args: { date?: string; offset?: number; chars?: number; from?: string; to?: string }, query?: string) {
    const from = args.from ? Date.parse(args.from) : -Infinity;
    const to = args.to ? Date.parse(args.to) : Infinity;
    if (Number.isNaN(from) || Number.isNaN(to) || from >= to) return "请提供有效的起止时间。";
    const sequential = !query && !args.date && !args.from && !args.to;
    const selected = args.date || (sequential ? unfinished()[0]?.date : undefined);
    const rows: NonNullable<ReturnType<typeof rawEntry>>[] = [];
    let chars = 0;
    let next: { date: string; offset: number; chars?: number } | undefined;
    const acknowledge: (() => void)[] = [];
    for (const day of days) {
      if (selected && day.date !== selected) continue;
      // Offsets are only accepted at known line boundaries.
      const start = args.offset ?? (sequential ? day.cursor.offset : 0);
      if (!day.boundaries.has(start)) return "请用工具返回的 offset 续读。";
      let position = start;
      const fragment = partial.get(day.date);
      const atStart = start === fragment?.offset ? fragment.chars : 0;
      if (args.chars && args.chars !== atStart) return "请用工具返回的 chars 续读。";
      const cursor = scanFile(day.path, (record, end) => {
        const offset = position;
        position = end;
        const timestamp = Date.parse(record.ts);
        const entry = rawEntry(record, day.date, offset);
        if (timestamp < from || timestamp >= to || (query && !entry?.text.toLowerCase().includes(query))) return;
        if (entry) {
          const skip = offset === start ? args.chars ?? (sequential ? atStart : 0) : 0;
          const text = entry.text.slice(skip);
          const overhead = JSON.stringify({ ...entry, text: "" }).length;
          const size = JSON.stringify(text).length + overhead;
          if (chars && chars + size > rawPageChars) {
            next = { date: day.date, offset };
            return false;
          }
          if (!query && size > rawPageChars) {
            // Keep a single unusually long raw record resumable without advancing past it.
            const chunk = [...text].slice(0, 700).join("");
            rows.push({ ...entry, text: chunk });
            const continuation = { date: day.date, offset, chars: skip + chunk.length };
            acknowledge.push(() => {
              partial.set(day.date, continuation);
              if (day.cursor.offset === offset) day.cursor.chars = continuation.chars;
            });
            next = continuation;
            return false;
          }
          rows.push({ ...entry, text: query && size > rawPageChars ? text.slice(0, 700) : text });
          chars += size;
        }
        day.boundaries.add(end);
        if (!query) acknowledge.push(() => {
          if (offset < day.cursor.offset) return;
          day.seen.set(offset, end);
          while (day.seen.has(day.cursor.offset)) {
            const current = day.cursor.offset;
            day.cursor.offset = day.seen.get(current)!;
            day.seen.delete(current);
            const pending = partial.get(day.date);
            day.cursor.chars = pending?.offset === day.cursor.offset ? pending.chars : undefined;
          }
          if (partial.get(day.date)?.offset === offset) partial.delete(day.date);
        });
      }, start, day.size);
      if (cursor && !sameFile(day.cursor, cursor)) throw new Error("原始日志在整理期间被替换。");
      if (next) {
        day.boundaries.add(next.offset);
        break;
      }
      // A trailing partial line was not returned. Leave it for the next night.
    }
    const text = JSON.stringify({ records: rows, next });
    if (!query) pages.set(text, () => acknowledge.forEach(advance => advance()));
    return text;
  }

  return {
    read: page,
    search: (args: { query: string; from?: string; to?: string }) => {
      const query = args.query.trim().toLowerCase();
      return query ? page(args, query) : "请填写搜索词。";
    },
    unfinished,
    acknowledge(text: string) {
      pages.get(text)?.();
      pages.delete(text);
    },
    checkpoint: () => JSON.stringify(Object.fromEntries(days.map(day => [`${day.date}.jsonl`, day.cursor]))),
  };
}

function readDayLog(dir: string, replyTools: string[], before?: string) {
  const previous = readProgress(dir);
  const names = files(dir).filter(name => !before || name.slice(0, 10) < before);
  if (names.every(name => {
    const stat = statSync(join(dir, name), { throwIfNoEntry: false });
    const saved = previous[name];
    return !stat || (sameFile(saved, stat) && saved.offset === stat.size);
  })) return { entries: [], earlier: [], next: previous, hasNew: false };

  const next: Progress = {};
  const records: DayLogRecord[] = [];
  const processed: boolean[] = [];
  const replies = new Set(replyTools);
  let hasNew = false;

  for (const name of names) {
    const offsets: number[] = [];
    const cursor = scanFile(join(dir, name), (record, end) => {
      if (record.type === "tool/call" && !replies.has(record.name)) return;
      // Result content remains in the raw log. Only call identity and success affect the projection.
      records.push(record.type === "tool/result" ? { ...record, content: [] } : record);
      offsets.push(end);
    });
    if (!cursor) continue;
    const old = previous[name];
    const last = sameFile(old, cursor) ? old.offset : 0;
    if (cursor.offset > last) hasNew = true;
    next[name] = cursor;
    for (const end of offsets) processed.push(end <= last);
  }

  const entries: SessionEntry[] = [];
  const earlier: SessionEntry[] = [];
  for (const { entry, completedAt } of toDreamingEntries(records, replyTools)) {
    // The core's trust cap is session-wide. Keep external previews out of extraction.
    if (entry.trust === "external") continue;
    (processed[completedAt] ? earlier : entries).push(entry);
  }
  return { entries, earlier: earlier.slice(-10), next, hasNew };
}

export async function runDayLogDreaming<R extends { status: string }>(
  dir: string,
  now: Date,
  timeZone: string,
  retention: DayLogRetention,
  replyTools: string[],
  dream: (entries: SessionEntry[], earlier: SessionEntry[]) => Promise<R>,
  before?: string,
): Promise<{ entries: number; result?: R }> {
  const batch = readDayLog(dir, replyTools, before);
  if (!batch.hasNew) {
    pruneDayLog(dir, dateFormatter(timeZone).format(now), retention);
    return { entries: 0 };
  }
  const result = await dream(batch.entries, batch.earlier);
  if (result.status !== "failed" && existsSync(dir)) {
    writeProgress(dir, batch.next);
    pruneDayLog(dir, dateFormatter(timeZone).format(now), retention);
  }
  return { entries: batch.entries.length, result };
}
