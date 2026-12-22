import { randomUUID } from "node:crypto";
import {
  appendFileSync, chmodSync, closeSync, existsSync, fstatSync, mkdirSync, openSync, readFileSync, readSync,
  readdirSync, renameSync, statSync, writeFileSync,
} from "node:fs";
import { join } from "node:path";
import { buildGrams, scoreText, type SessionEntry } from "@pa-mem/core";
import { DEFAULT_REPLY_TOOLS, dialogueRecord, replyText, toDreamingEntries, type DayLogRecord } from "./daylog-entries.ts";
import { findSnippets, groupTurns, overviewItem, recordText, speakerOf, splitParts, turnLines, turnView, type Positioned } from "./daylog-view.ts";

export const DEFAULT_TIME_ZONE = "Asia/Shanghai";
export const DEFAULT_DAY_LOG = { keepDays: 365, maxMB: 200 };
const progressName = ".dreamed.json";
const dateFile = /^\d{4}-\d{2}-\d{2}(?:\.initial)?\.jsonl$/;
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
  if (!existsSync(path)) return {};
  try {
    const value = JSON.parse(readFileSync(path, "utf8"));
    if (value && typeof value === "object" && !Array.isArray(value)) return value;
  } catch (error) {
    if (!(error instanceof SyntaxError)) throw error;
  }
  console.warn("[pa-memory] 日志游标副本损坏，按已提交进度恢复。");
  return {};
}

function files(dir: string): string[] {
  return existsSync(dir)
    ? readdirSync(dir, { withFileTypes: true }).filter(file => file.isFile() && dateFile.test(file.name)).map(file => file.name).sort()
    : [];
}

function sameFile(cursor: FileProgress | undefined, file: Omit<FileProgress, "offset">): cursor is FileProgress {
  return !!cursor && Number.isSafeInteger(cursor.offset) && cursor.offset >= 0 &&
    cursor.dev === file.dev && cursor.ino === file.ino && cursor.birthtimeMs === file.birthtimeMs;
}

const dateFormatter = (timeZone: string) => new Intl.DateTimeFormat("en-CA", {
  timeZone, year: "numeric", month: "2-digit", day: "2-digit",
});

export function pruneDayLog(dir: string, today: string, retention: DayLogRetention, activeFile?: string): void {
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
    const processed = name !== activeFile && sameFile(cursor, stat) && cursor.offset === stat.size;
    if (retention.keepDays > 0 && processed && Date.parse(name.slice(0, 10)) <= cutoff) {
      recycleDayLog(dir, name);
    } else {
      remaining.push({ name, size: stat.size, processed });
      total += stat.size;
    }
  }
  if (retention.maxMB === 0) return;
  const cap = retention.maxMB * 1024 * 1024;
  for (const { name, size, processed } of remaining) {
    if (total <= cap) break;
    if (processed && recycleDayLog(dir, name)) total -= size;
  }
  if (total > cap) console.warn("[pa-memory] 日志超出容量目标，当前周期和未读记录已保留。");
}

function recycleDayLog(dir: string, name: string): boolean {
  const trash = join(dir, ".trash");
  mkdirSync(trash, { recursive: true, mode: 0o700 });
  const moved = name + "." + randomUUID();
  try {
    renameSync(join(dir, name), join(trash, moved));
    console.warn("[pa-memory] 已移入日志回收站 %s → .trash/%s", name, moved);
    return true;
  } catch (error) {
    if ((error as { code?: string }).code !== "ENOENT") throw error;
    return false;
  }
}

/**
 * A managed host supplies the committed Dream batch. Before the first success the
 * initial file survives restarts and midnight, even if the first Dream is today.
 * The standalone reader/writer API without a cycle keeps calendar semantics.
 */
export function createDayLogWriter(dir: string, timeZone: string, retention: DayLogRetention, committedCycle?: () => string) {
  const day = dateFormatter(timeZone);
  let initial: string | undefined;
  let lastDate: string | undefined;
  let interruptedAppend = false;
  return (record: DayLogRecord) => {
    let date = committedCycle ? committedCycle() : day.format(new Date(record.ts));
    if (!date) {
      initial ??= files(dir).find(name => name.endsWith(".initial.jsonl"))?.slice(0, -6)
        ?? day.format(new Date(record.ts)) + ".initial";
      date = initial;
    }
    if (!dateFile.test(date + ".jsonl")) throw new RangeError("无效的整理周期");
    const path = join(dir, `${date}.jsonl`);
    const rollover = date !== lastDate;
    if (rollover) {
      mkdirSync(dir, { recursive: true, mode: 0o700 });
      chmodSync(dir, 0o700);
      if (existsSync(path)) chmodSync(path, 0o600);
    }
    if ((rollover || interruptedAppend) && existsSync(path)) sealUnfinishedLine(path);
    const offset = statSync(path, { throwIfNoEntry: false })?.size ?? 0;
    try {
      appendFileSync(path, JSON.stringify(record) + "\n", { mode: 0o600 });
    } catch (error) {
      interruptedAppend = true;
      throw error;
    }
    interruptedAppend = false;
    lastDate = date;
    if (rollover) {
      try { pruneDayLog(dir, date.slice(0, 10), retention, date + ".jsonl"); }
      catch { console.warn("[pa-memory] 日志已追加，留存清理待重试。"); }
    }
    return "daylog:" + date + ":" + offset;
  };
}

// Append JSON whitespace before the LF. A complete record missing just the LF
// stays valid. Only a malformed line sealed this way is treated as a torn append.
const tornSuffix = "\t \t\t ";
function sealUnfinishedLine(path: string): void {
  const fd = openSync(path, "r");
  try {
    const { size } = fstatSync(fd);
    const last = Buffer.alloc(1);
    if (size && readSync(fd, last, 0, 1, size - 1) === 1 && last[0] !== 10)
      appendFileSync(path, tornSuffix + "\n");
  } finally {
    closeSync(fd);
  }
}

type Visitor<T> = (record: DayLogRecord, end: number, start: number) => T;
/** Read the opening snapshot of one file. Offsets always point just after a complete LF. */
function scanFile(path: string, line: Visitor<boolean> | Visitor<void>,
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
        const lineStart = offset;
        offset = position + end + 1;
        parts = [];
        start = end + 1;
        if (!text.trim()) continue;
        let record: DayLogRecord;
        try { record = JSON.parse(text); } catch (error) {
          if (!text.endsWith(tornSuffix)) throw error;
          console.warn("[pa-memory] 跳过写入中断的残行，原字节仍保留在偏移 %d。", lineStart);
          continue;
        }
        if (line(record, offset, lineStart) === false) return { offset, dev, ino, birthtimeMs };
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
  const gramsList = terms.map(t => buildGrams(t));
  const since = now - 7 * dayMs;
  const from = dateFormatter(timeZone).format(since);
  const records: DayLogRecord[] = [];
  // A cycle can span several dates. Include the file that was active when
  // the lookback window opened, then filter by individual event timestamps.
  const logs = files(dir);
  const start = logs.findLastIndex(name => name.slice(0, 10) < from);
  for (const name of logs.slice(Math.max(0, start))) {
    scanFile(join(dir, name), record => {
      if (record.type === "assistant/message") return; // Only confirmed sends count as PA dialogue here.
      if (record.type === "tool/call" && !DEFAULT_REPLY_TOOLS.includes(record.name)) return;
      records.push(dialogueRecord(record));
    });
  }
  const scored = toDreamingEntries(records).reverse().map(({ entry }) => entry)
    .filter(entry => entry.trust !== "external" && Date.parse(entry.ts) >= since)
    .map(entry => {
      const lower = entry.text.toLowerCase();
      let best = 0;
      for (let i = 0; i < terms.length; i++) {
        let sc = scoreText(entry.text, gramsList[i]);
        if (lower.includes(terms[i])) sc += 6;
        if (sc > best) best = sc;
      }
      return { entry, score: best };
    })
    .filter(x => x.score >= 1)
    .sort((a, b) => b.score - a.score || Date.parse(b.entry.ts) - Date.parse(a.entry.ts))
    .slice(0, 8);
  return scored.map(({ entry }) => ({ at: entry.ts, speaker: entry.role === "user" ? "用户" : "PA",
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

const overviewChars = 9000;
const searchChars = 6000;
const resultChars = 6000;
const refPattern = /^daylog:(\d{4}-\d{2}-\d{2}(?:\.initial)?):(0|[1-9]\d*)$/;

function isLineStart(path: string, offset: number): boolean {
  if (offset === 0) return true;
  const fd = openSync(path, "r");
  try {
    const byte = Buffer.alloc(1);
    return readSync(fd, byte, 0, 1, offset - 1) === 1 && byte[0] === 10;
  } finally {
    closeSync(fd);
  }
}

/**
 * The night's view of the raw day log, by turns. The overview lists turns and moves the progress
 * cursor; turn and result reads expand what the overview listed. Refs stay raw byte offsets.
 */
export function createDreamDayLog(dir: string, date: string,
  options: { timeZone?: string; replyTools?: readonly string[]; visible?(ref:string,record:DayLogRecord):boolean } = {}) {
  const replyTools = new Set(options.replyTools ?? DEFAULT_REPLY_TOOLS);
  const clock = new Intl.DateTimeFormat("sv-SE", {
    timeZone: options.timeZone ?? DEFAULT_TIME_ZONE, hour: "2-digit", minute: "2-digit",
  });
  const previous = readProgress(dir);
  const days = files(dir).filter(name => name.slice(0, 10) < date || name === date + ".initial.jsonl").flatMap(name => {
    const stat = statSync(join(dir, name), { throwIfNoEntry: false });
    if (!stat) return [];
    const saved = previous[name];
    const offset = sameFile(saved, stat) && saved.offset <= stat.size ? saved.offset : 0;
    return [{ date: name.slice(0, -6), path: join(dir, name), size: stat.size,
      cursor: { offset, dev: stat.dev, ino: stat.ino, birthtimeMs: stat.birthtimeMs } as FileProgress }];
  });
  type Day = (typeof days)[number];
  const pages = new Map<string, () => void>();
  const unfinished = () => days.filter(day => day.cursor.offset < day.size)
    .map(day => ({ date: day.date, from: day.cursor.offset }));

  function scan(day: Day, from = 0) {
    const records: Positioned[] = [];
    const cursor = scanFile(day.path, (record, end, position) => {
      if (!options.visible || options.visible("daylog:"+day.date+":"+position,record)) records.push({ offset: position, end, record });
    }, from, day.size);
    if (cursor && !sameFile(day.cursor, cursor)) throw new Error("原始日志在整理期间被替换。");
    return { records, scanned: cursor?.offset ?? from };
  }

  function locate(ref: string): { day: Day; offset: number } | undefined {
    const match = refPattern.exec(ref.trim());
    const day = match && days.find(d => d.date === match[1]);
    const offset = Number(match?.[2]);
    return day && offset < day.size && isLineStart(day.path, offset) ? { day, offset } : undefined;
  }

  function overview(args: { date?: string; from?: string }): string {
    let day: Day | undefined;
    let start = 0;
    if (args.from) {
      const found = locate(args.from);
      if (!found) return "from 请填 daylog_overview 返回的 next。";
      ({ day, offset: start } = found);
    } else if (args.date) {
      day = days.find(d => d.date === args.date) ?? days.find(d => d.date === args.date + ".initial");
      if (!day) return `没有 ${args.date} 之前可读的日志。`;
    } else {
      day = days.find(d => d.cursor.offset < d.size);
      if (!day) return "日志都看过了。";
      start = day.cursor.offset;
    }
    const { records, scanned } = scan(day, start);
    const turns = groupTurns(records);
    const items: NonNullable<ReturnType<typeof overviewItem>>[] = [];
    let listed = 0;
    let size = 0;
    let next: number | undefined;
    for (const turn of turns) {
      const item = overviewItem(turn, turnLines(turn, day.date, replyTools), day.date, clock);
      const cost = item ? JSON.stringify(item).length : 0;
      if (items.length && size + cost > overviewChars) {
        next = turn.start;
        break;
      }
      if (item) items.push(item);
      size += cost;
      listed++;
    }
    const current = day;
    const later = days.filter(d => d !== current && d.cursor.offset < d.size).map(d => d.date);
    const quiet = listed - items.length;
    const text = JSON.stringify({
      date: day.date, turns: items,
      ...(quiet ? { quiet } : {}),
      ...(next !== undefined ? { next: `daylog:${day.date}:${next}`, left: turns.length - listed } : {}),
      ...(later.length ? { unread: later } : {}),
    });
    // Include hidden spans, even on an entirely hidden page. A jump to a later
    // page must never acknowledge a visible turn the reader skipped.
    const through = next ?? scanned;
    pages.set(text, () => {
      if (start <= current.cursor.offset && through > current.cursor.offset) current.cursor.offset = through;
    });
    return text;
  }

  function turn(args: { ref: string }): string {
    const found = locate(args.ref ?? "");
    if (!found) return "ref 请填日志目录里的 turn 或任一条 daylog ref。";
    const whole = groupTurns(scan(found.day).records).find(t => t.records.some(r => r.offset === found.offset));
    if (!whole) return "找不到这条 ref 所在的一轮。";
    return JSON.stringify(turnView(whole, turnLines(whole, found.day.date, replyTools), found.day.date, clock));
  }

  function result(args: { ref: string; part?: number; query?: string }): string {
    const found = locate(args.ref ?? "");
    let hit: DayLogRecord | undefined;
    if (found) scanFile(found.day.path, (record, _end, start) => {
      if (start === found.offset) hit = record;
      return false;
    }, found.offset, found.day.size);
    if (!found || !hit || (options.visible && !options.visible(args.ref.trim(), hit)) || hit.type === "turn/end") return "找不到这条记录。";
    const record = hit;
    const text = record.type === "tool/call" && replyTools.has(record.name)
      ? (() => { try { return replyText(record.arguments) ?? record.arguments; } catch { return record.arguments; } })()
      : recordText(record);
    const head = { ref: args.ref.trim(), at: record.ts, speaker: speakerOf(record, replyTools).speaker };
    const query = args.query?.trim();
    if (query) {
      const { matches, snippets, hidden } = findSnippets(text, query, 200, resultChars);
      return JSON.stringify({ ...head, query, chars: text.length, matches, snippets, ...(hidden ? { hidden } : {}) });
    }
    const parts = splitParts(text, resultChars);
    const part = Math.max(1, Math.floor(args.part ?? 1));
    if (part > parts.length) return `这条只有 ${parts.length} 段。`;
    return JSON.stringify({ ...head, part, parts: parts.length, text: parts[part - 1] });
  }

  function search(args: { query: string; from?: string; to?: string }): string {
    const query = args.query?.trim().toLowerCase();
    if (!query) return "请填写搜索词。";
    const from = args.from ? Date.parse(args.from) : -Infinity;
    const to = args.to ? Date.parse(args.to) : Infinity;
    if (Number.isNaN(from) || Number.isNaN(to) || from >= to) return "请提供有效的起止时间。";
    const rows: { ref: string; at: string; speaker: string; text: string }[] = [];
    let size = 0;
    let more = false;
    outer: for (const day of days) {
      for (const turn of groupTurns(scan(day).records)) {
        for (const line of turnLines(turn, day.date, replyTools)) {
          const at = Date.parse(line.at);
          if (at < from || at >= to) continue;
          const candidates = [{ ref: line.ref, at: line.at, speaker: line.speaker, text: line.text }];
          if (line.result) candidates.push({ ref: line.result.ref, at: line.result.at, speaker: "工具结果", text: line.result.text });
          for (const candidate of candidates) {
            const index = candidate.text.toLowerCase().indexOf(query);
            if (index < 0) continue;
            const text = candidate.text.length <= 300 ? candidate.text
              : (index > 120 ? "…" : "") + candidate.text.slice(Math.max(0, index - 120), index + query.length + 120) + "…";
            const row = { ...candidate, text };
            size += JSON.stringify(row).length;
            if (rows.length && size > searchChars) {
              more = true;
              break outer;
            }
            rows.push(row);
          }
        }
      }
    }
    return JSON.stringify({ records: rows, ...(more ? { more } : {}) });
  }

  return {
    overview, turn, result, search, unfinished,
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
      records.push(dialogueRecord(record));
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
