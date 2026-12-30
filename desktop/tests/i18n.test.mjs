// Run with node --experimental-strip-types desktop/tests/i18n.test.mjs
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import test from "node:test";
import { LANGUAGES, listOf, sentences, t } from "../src/shared/i18n.ts";

const root = new URL("../", import.meta.url);
const read = path => readFileSync(new URL(path, root), "utf8");
const sources = [
  "electron/main.cjs", ...readdirSync(new URL("src/", root), { recursive: true })
    .filter(name => /\.tsx?$/.test(name)).map(name => `src/${name.replaceAll("\\", "/")}`),
];
const catalogs = readdirSync(new URL("locales/", root)).map(name => name.replace(".json", ""));
const placeholders = text => [...text.matchAll(/\{\w+\}/g)].map(match => match[0]).sort();

function usedMessages() {
  const used = new Set();
  for (const path of sources) {
    const text = read(path);
    for (const match of text.matchAll(/(?<![\w.])t\(("(?:[^"\\]|\\.)*")/g)) used.add(JSON.parse(match[1]));
    // A template literal would build a key that no catalog can hold.
    assert.doesNotMatch(text, /(?<![\w.])t\(`/, `${path} hides a message from translators`);
  }
  for (const page of ["settings", "welcome"]) used.add(read(`${page}.html`).match(/<title>(.*)<\/title>/)[1]);
  return used;
}

test("every language offered in Settings has a catalog", () => {
  assert.deepEqual(Object.keys(LANGUAGES).sort(), ["en", ...catalogs].sort());
});

test("every message is translated with the same values", () => {
  const used = usedMessages();
  assert.ok(used.size > 500);
  for (const id of catalogs) {
    const catalog = JSON.parse(read(`locales/${id}.json`));
    assert.deepEqual([...used].filter(text => !catalog[text]), [], `${id} lacks messages`);
    for (const [text, translation] of Object.entries(catalog)) {
      assert.deepEqual(placeholders(translation), placeholders(text), `${id}: ${text}`);
    }
    // The local service writes these and the client translates them.
    const agent = readFileSync(new URL("../openskydive/agent.py", root), "utf8");
    const served = ["Enter the full name of the control to click.",
      "Only the model's suggested mark is shown. The desktop was not touched. Check the position.",
      "Undone. Say “redo” to change it back.",
      "There is nothing to undo.",
      "Restored the drawing.",
      "There is nothing to restore.",
      "Cleared the drawings. Say “undo” to bring them back.",
      "Cleared the desktop annotations.",
      "Dismissed the answer.",
      "Dismissed all answers.",
      "OK. The drawing stays.",
      "There is no drawing on the screen.",
      "The drawing already fills the screen.",
      "The drawing can't get any smaller.",
      "There is nothing left to remove.",
      "The drawing is already there.",
      "Changed the drawing. Say “undo” to go back.",
      "Removed the last stroke. Say “undo” to bring it back.",
      "Removed the drawing. Say “undo” to bring it back.",
      "Made it bigger. Say “undo” to go back.",
      "Made it smaller. Say “undo” to go back.",
      "Moved it. Say “undo” to go back.",
    ];
    for (const text of served) assert.ok(agent.includes(`"${text}"`) && catalog[text], `${id}: ${text}`);
    const stale = Object.keys(catalog).filter(text => !used.has(text) && !served.includes(text));
    assert.deepEqual(stale, ["The task has ended."], `${id} has unused messages`);
  }
});

test("English source text stays out of other scripts", () => {
  // Spoken commands and language names are the only exceptions.
  for (const path of [...sources, "hud.html", "settings.html", "welcome.html", "overlay.html"]) {
    const lines = read(path).split("\n").filter(line => /[\u3000-\u303f\u4e00-\u9fff]/.test(line));
    const allowed = path === "src/shared/audio.ts" ? /CONTROL_REQUEST|HESITATION|STOP_ZH|\.test\(text\)|raw\.|words\.split/
      : /简体中文|SPOKEN|en: "English"|\/\[\.。\]/;
    assert.deepEqual(lines.filter(line => !allowed.test(line)), [], path);
  }
});

test("messages fill in values and keep unknown text unchanged", () => {
  assert.equal(t("Step {step} of {steps}", { step: 2, steps: 4 }), "Step 2 of 4");
  assert.equal(t("Loaded {value}", { value: false }), "Loaded ");
  assert.equal(t("Model text with {braces}"), "Model text with {braces}");
  assert.equal(sentences("One.", "", "Two."), "One. Two.");
  assert.equal(listOf(["a", "b", "c"]), "a, b, and c");
});
