import { randomUUID } from "node:crypto";
import {
  appendFileSync, chmodSync, closeSync, existsSync, fstatSync, ftruncateSync, mkdirSync, openSync, readFileSync, readSync,
  readdirSync, renameSync, statSync, unlinkSync, writeFileSync,
} from "node:fs";
import { join } from "node:path";
import type { SessionEntry } from "@pa-mem/core";
import { toDreamingEntries, type DayLogRecord } from "./daylog-entries.ts";

export const DEFAULT_TIME_ZONE = "Asia/Shanghai";
export const DEFAULT_DAY_LOG = { keepDays: 3, maxMB: 200 };
const progressName = ".dreamed.json";
const dateFile = /^\d{4}-\d{2}-\d{2}\.jsonl$/;
const dayMs = 86_400_000;

export interface DayLogRetention {
  keepDays: number;
  maxMB: number;
}

interface FileProgress {
  offset: number;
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
function scanFile(path: string, line: (record: DayLogRecord, end: number) => void): FileProgress | undefined {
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
    let position = 0;
    let offset = 0;
    let parts: Buffer[] = [];
    while (position < size) {
      const count = readSync(fd, chunk, 0, Math.min(chunk.length, size - position), position);
      if (count === 0) break;
      const bytes = chunk.subarray(0, count);
      let start = 0;
      for (let end = bytes.indexOf(10); end >= 0; end = bytes.indexOf(10, start)) {
        const tail = bytes.subarray(start, end);
        const text = (parts.length ? Buffer.concat([...parts, tail]) : tail).toString("utf8");
        offset = position + end + 1;
        if (text.trim()) line(JSON.parse(text) as DayLogRecord, offset);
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

function readDayLog(dir: string, replyTools: string[]) {
  const previous = readProgress(dir);
  const names = files(dir);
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
): Promise<{ entries: number; result?: R }> {
  const batch = readDayLog(dir, replyTools);
  if (!batch.hasNew) {
    pruneDayLog(dir, dateFormatter(timeZone).format(now), retention);
    return { entries: 0 };
  }
  const result = await dream(batch.entries, batch.earlier);
  if (result.status !== "failed" && existsSync(dir)) {
    const temp = join(dir, `${progressName}.${randomUUID()}.tmp`);
    writeFileSync(temp, JSON.stringify(batch.next) + "\n", { mode: 0o600, flush: true });
    renameSync(temp, join(dir, progressName));
    pruneDayLog(dir, dateFormatter(timeZone).format(now), retention);
  }
  return { entries: batch.entries.length, result };
}
