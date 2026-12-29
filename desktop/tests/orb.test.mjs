// Run with node --test desktop/tests/orb.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

test("the orb moves only while the app works, and never against the reduced motion setting", () => {
  const css = readFileSync(new URL("../src/shared/orb.css", import.meta.url), "utf8");
  const start = css.indexOf("@media (prefers-reduced-motion: no-preference) {");
  const end = css.indexOf("\n}", start);
  assert.ok(start >= 0 && end > start);
  const moving = css.slice(start, end);
  assert.match(moving, /\{\s*\.orb-visual:is\(\.listening, \.transcribing, \.running\) \{/);
  assert.equal(moving.match(/animation:/g).length, 3);
  assert.doesNotMatch(css.slice(0, start) + css.slice(end), /animation(-name)?:/);
});
