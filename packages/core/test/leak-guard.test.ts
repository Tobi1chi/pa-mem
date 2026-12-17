/**
 * Eval-leak guard: no package's src/ (or bin/) may contain entities or phrases taken from the eval datasets.
 * Set PA_MEM_BENCH to opt into scanning its datasets/ directory.
 * The default unit suite uses synthetic data and checks the previously-leaked trap list.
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

function scan(dataset: string, data: AnyDataset, sources: typeof srcCode): string[] {
  const facts = data.seedFacts ?? data.facts ?? [];
  const entities = [...new Set(facts.flatMap(fact => fact.entities ?? []))]
    .filter(entity => [...entity].length >= 2 && !GENERIC_ALLOW.has(entity));
  const queries = (data.cases ?? []).flatMap(c => ["query", "userReply", "followUpQuery", "sessionBQuery"]
    .map(key => c[key]).filter((value): value is string => typeof value === "string"));
  const corpus = [...facts.map(fact => fact.text), ...queries].join("\n");
  return sources.flatMap(({ file, code }) => {
    const phrases = new Set<string>();
    for (const m of code.matchAll(/\p{Script=Han}{5,}/gu)) {
      const chars = [...m[0]];
      for (let i = 0; i + 5 <= chars.length; i++) {
        const phrase = chars.slice(i, i + 5).join("");
        if (!GENERIC_ALLOW.has(phrase) && corpus.includes(phrase)) phrases.add(phrase);
      }
    }
    const entityCount = entities.filter(entity => code.includes(entity)).length;
    return entityCount || phrases.size ? [`${dataset} · ${file} · entities=${entityCount}, phrases=${phrases.size}`] : [];
  });
}

function verifyDataset(dataset: string, read: () => string, sources = srcCode): string[] {
  try { return scan(dataset, JSON.parse(read()) as AnyDataset, sources); }
  catch { throw new Error(`${dataset} · dataset errors=1`); }
}

function assertClean(hits: string[]) {
  assert.ok(!hits.length, hits.join("\n"));
}

describe("eval leak guard", () => {
  it("reports only synthetic file names and match counts, including on parse errors", () => {
    const sources = [{ file: "core/src/fixture.ts", code: "Some private name 合成样例词" }];
    const fixture = JSON.stringify({ seedFacts: [{ text: "合成样例词", entities: ["Some private name"] }] });
    assert.throws(() => assertClean(verifyDataset("sample.json", () => fixture, sources)), {
      message: "sample.json · core/src/fixture.ts · entities=1, phrases=1",
    });
    assert.throws(() => verifyDataset("invalid.json", () => "{Synthetic text"), {
      message: "invalid.json · dataset errors=1",
    });
  });

  it("src contains no dataset entities or copied phrases", { skip: !process.env.PA_MEM_BENCH }, () => {
    const dir = join((process.env.PA_MEM_BENCH ?? assert.fail("Expected process.env.PA_MEM_BENCH")), "datasets");
    const files = readdirSync(dir).filter(file => file.endsWith(".json") && !file.includes("report") && !file.startsWith("."));
    assert.ok(files.length, "No JSON datasets");
    assertClean(files.flatMap(dataset => verifyDataset(dataset, () => readFileSync(join(dir, dataset), "utf8"))));
  });

  it("previously leaked trap terms stay out of src", () => {
    assertClean(srcCode.flatMap(({ file, code }) => {
      const count = PREVIOUSLY_LEAKED.filter(term => code.includes(term)).length;
      return count ? [`previously leaked terms · ${file} · entities=${count}`] : [];
    }));
  });
});
