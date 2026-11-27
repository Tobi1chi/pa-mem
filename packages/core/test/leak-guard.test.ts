/**
 * Eval-leak guard: no package's src/ (or bin/) may contain entities or phrases taken from the eval datasets.
 * The datasets live in pa-mem-bench (datasets/): set PA_MEM_BENCH to its checkout, or keep it next to this repo
 * as ../pa-mem-bench. Without it only the previously-leaked trap list is checked.
 *
 * Prompts, regexes and keyword lists in src/ are what the model / matcher actually sees,
 * so anything copied there from eval cases inflates scores without generalising.
 * Comments are stripped before checking (they never reach a model).
 *
 * If this test fails: rewrite the rule in abstract terms instead of naming the eval item.
 * Only add to GENERIC_ALLOW for genuine category words / generic cue phrases, never for
 * concrete names, brands, places, or full user sentences.
 */
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { describe, it } from "node:test";
import assert from "node:assert/strict";

const ROOT = new URL("../../../", import.meta.url).pathname;

/** Category / dimension words and generic cue phrases that legitimately appear both in src and in data. */
const GENERIC_ALLOW = new Set([
  "ACK", "FTS5", "SQLite", "dsh", "qwen3-rerank", "text-embedding-v4",
  "个人助理", "会议", "体检", "作息", "宠物", "尺码", "旅行", "服务器", "项目", "编码规范", "文案风格",
  // persona style rule (product design, not tuned on eval)
  "客服腔",
  // generic aggregation cue phrases in the planner rule
  "一共花多少", "共花多少钱", "一二三八股", "二三八股汇",
  // env var the DSH adapter and Dreaming CLI read (a dataset fact mentions it as a config name)
  "BAILIAN_API_KEY",
]);

/** Trap entities that once leaked into the planner prompt; must never come back. */
const PREVIOUSLY_LEAKED = [
  "Switch", "Steam Deck", "iPad", "表姐夫", "三亚", "冰岛", "新疆", "哈尔滨", "金毛", "博美", "乌龟",
  "工行", "建行", "交行", "农行", "Oracle Cloud", "Mac mini", "威联通", "富士", "大疆", "华为手机", "B&O",
  "狗粮", "红围巾", "真丝围巾", "绿联", "招行", "龟背竹", "机械表", "山崎", "润肤乳", "CentOS", "Kuzu",
  "静音红轴", "零外部依赖", "大学室友", "高血压", "元旦", "房租", "还款日", "羽毛球", "吃辣", "鞋码",
  "10点半", "哈哈行吧", "早点休息", "home address", "NAS/backup",
];

function stripComments(code: string): string {
  return code.replace(/\/\*[\s\S]*?\*\//g, "").replace(/(?<![:"'`\\])\/\/[^\n]*/g, "");
}

const srcCode = readdirSync(join(ROOT, "packages")).flatMap((pkg) =>
  ["src", "bin"].flatMap((sub) => {
    const dir = join(ROOT, "packages", pkg, sub);
    if (!existsSync(dir)) return [];
    return readdirSync(dir)
      .filter((f) => f.endsWith(".ts"))
      .sort()
      .map((f) => ({ file: `${pkg}/${sub}/${f}`, code: stripComments(readFileSync(join(dir, f), "utf8")) }));
  }),
);

interface AnyDataset {
  seedFacts?: Array<{ text: string; entities?: string[] }>;
  facts?: Array<{ text: string; entities?: string[] }>;
  cases?: Array<Record<string, unknown>>;
}

const benchDir = process.env.PA_MEM_BENCH ?? join(ROOT, "..", "pa-mem-bench");
const evalDir = join(benchDir, "datasets");
const haveDatasets = existsSync(evalDir);
const datasets = (haveDatasets ? readdirSync(evalDir) : [])
  .filter((f) => f.endsWith(".json") && !f.includes("report") && !f.startsWith("."))
  .map((f) => JSON.parse(readFileSync(join(evalDir, f), "utf8")) as AnyDataset);

const entities = new Set<string>();
const evalTexts: string[] = [];
for (const d of datasets) {
  for (const f of d.seedFacts ?? d.facts ?? []) {
    evalTexts.push(f.text);
    for (const e of f.entities ?? []) entities.add(e);
  }
  for (const c of d.cases ?? []) {
    for (const k of ["query", "userReply", "followUpQuery", "sessionBQuery"]) {
      if (typeof c[k] === "string") evalTexts.push(c[k] as string);
    }
  }
}
const evalBlob = evalTexts.join("\n");

describe("eval leak guard", () => {
  it("loads eval datasets", { skip: haveDatasets ? false : `no datasets at ${evalDir}` }, () => {
    assert.ok(datasets.length >= 3, "expected eval datasets to be present");
    assert.ok(entities.size > 100);
  });

  it("src contains no dataset entities (except generic category words)", { skip: !haveDatasets }, () => {
    const hits: string[] = [];
    for (const e of entities) {
      if ([...e].length < 2 || GENERIC_ALLOW.has(e)) continue;
      for (const { file, code } of srcCode) if (code.includes(e)) hits.push(`${file}: ${e}`);
    }
    assert.deepEqual(hits, []);
  });

  it("src contains no 5-char Chinese phrase copied from eval queries or facts", { skip: !haveDatasets }, () => {
    const hits = new Set<string>();
    for (const { file, code } of srcCode) {
      for (const m of code.matchAll(/\p{Script=Han}{5,}/gu)) {
        const chars = [...m[0]];
        for (let i = 0; i + 5 <= chars.length; i++) {
          const g = chars.slice(i, i + 5).join("");
          if (!GENERIC_ALLOW.has(g) && evalBlob.includes(g)) hits.add(`${file}: ${g}`);
        }
      }
    }
    assert.deepEqual([...hits], []);
  });

  it("previously leaked trap terms stay out of src", () => {
    const hits: string[] = [];
    for (const t of PREVIOUSLY_LEAKED) {
      for (const { file, code } of srcCode) if (code.includes(t)) hits.push(`${file}: ${t}`);
    }
    assert.deepEqual(hits, []);
  });
});
