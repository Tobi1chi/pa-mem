import assert from "node:assert/strict";
import { test } from "node:test";
import { recallRefs } from "../src/recall.ts";

test("Recall accepts only an empty standalone verdict after prose, never prose as evidence", () => {
  const seen = new Set(["L1/seen", "L0/msg", "L2/private"]);
  const parse = (s: string) => recallRefs(s, seen);
  assert.deepEqual(parse('无需补充。\n\n{"refs":[]}'), []);
  assert.deepEqual(parse('没有相关证据。\r\n { "refs" : [ ] }\n'), []);
  assert.deepEqual(parse('{"refs":["L1/seen","L0/msg","L1/unseen","L1/seen","L2/private"]}'), [
    "L1/seen",
    "L0/msg",
  ]);
  for (const s of [
    '内容\n{"refs":["L1/seen"]}',
    '{"refs":["L1/seen"]}\n{"refs":[]}',
    '{"refs":[]}\n内容',
    "没有结果",
    '{"refs":[false]}',
    '内容 {"refs":[]}',
    '[{"refs":[]}]',
    '内容\n{"refs":[],"other":1}',
    '内容\n{"refs":["L1/unseen"]}',
  ])
    assert.throws(() => parse(s), SyntaxError);
});
