// Run with node --experimental-strip-types desktop/tests/confirm.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { confirmAction, confirmReason } from "../src/shared/confirm.ts";

const ask = (category, describe, action, reason = "") => ({ request_id: "1", step: 1, decision: "confirm", category, describe, action, reason });

test("a confirmation names the step without hiding what the service reported", () => {
  const cases = [
    ["Click “Delete roadmap.md”", ask("destructive", "click (968, 168) — Delete roadmap.md", { type: "click", label: "Delete roadmap.md" })],
    ["Double-click “Send”", ask("external", "double click (1, 2) — Send", { type: "double_click", label: "Send" })],
    ["Type “rm -rf build”", ask("destructive", 'type "rm -rf build"', { type: "type", text: "rm -rf build" })],
    ["Press ctrl+alt+delete", ask("system", "press ctrl+alt+delete", { type: "key", keys: "ctrl+alt+delete" })],
    ["Open “regedit”", ask("system", 'open "regedit"', { type: "open_app", text: "regedit" })],
  ];
  for (const [expected, request] of cases) assert.equal(confirmAction(request), expected);

  // The whole text is shown, where the service's summary stops at 60 characters.
  const long = "x".repeat(90);
  assert.equal(confirmAction(ask("strict", `type "${long.slice(0, 57)}…"`, { type: "type", text: long })), `Type “${long}”`);

  // Unusual clicks, unlabeled positions and target checks keep the exact wording.
  for (const request of [
    ask("strict", "right click ×1 (4, 5) — Menu", { type: "click", label: "Menu", button: "right", click_count: 1 }),
    ask("strict", "left click ×3 (4, 5) — Line", { type: "click", label: "Line", click_count: 3 }),
    ask("strict", "click (4, 5)", { type: "click" }),
    ask("unverified_target", "click (4, 5) — Save", { type: "click", label: "Save" }),
    ask("destructive", "Replace the note", { type: "type", text: "hello" }),
    ask("strict", "drag (1, 2) → (3, 4)", { type: "drag" }),
  ]) assert.equal(confirmAction(request), request.describe);
});

test("a confirmation explains the risk and keeps the evidence", () => {
  const reason = (category, text) => confirmReason(ask(category, "", {}, text));
  assert.equal(reason("destructive", "This click looks destructive (delete); confirm before continuing."),
    "This may delete or lose something for good. It mentions “delete”.");
  assert.equal(reason("strict", "Strict policy: every key press needs confirmation."), "You chose to be asked at every step.");
  assert.match(reason("sensitive_app", "The active window looks like a sensitive app (Bank); confirm before acting."), /Bank/);
  assert.match(reason("financial", "The page is about to charge the saved card."), /spend money\. The page is about to charge/);
  assert.equal(reason("model_request", "Model requested a client safety review."), "Model requested a client safety review.");
});
