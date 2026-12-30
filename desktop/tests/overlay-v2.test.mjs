// Run with node --experimental-strip-types desktop/tests/overlay-v2.test.mjs
import assert from "node:assert/strict";
import { EventEmitter } from "node:events";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import test from "node:test";
import vm from "node:vm";
import { DaemonClient } from "../src/shared/client.ts";
import {
  ACCENT,
  DEFAULT_OVERLAY_STYLE,
  PEN_COLORS,
  SELECTION_COLOR,
  composeOverlayScene,
  createOverlayMapper,
  legacyAnnotationItem,
  legacyVisualFromAnnotation,
  legacyVisualFromAutoOverlay,
  legacyVisualFromOverlayAction,
  normalizeEpochMs,
  normalizeSnapshot,
  OverlayPaintSequence,
  parseColor,
  parseColorOrNull,
  renderSnapshot,
  rgbaColor,
  snapshotExpiryInfo,
  activeSnapshotItems,
} from "../src/shared/overlayScene.ts";

const noop = () => {};

class FakeCtx {
  constructor() {
    this.fillStyle = "#000000";
    this.strokeStyle = "#000000";
    this.lineWidth = 1;
    this.lineCap = "butt";
    this.lineJoin = "miter";
    this.globalAlpha = 1;
    this.font = "10px sans-serif";
    this.textAlign = "start";
    this.textBaseline = "alphabetic";
    this.dash = [];
    this.path = [];
    this.ops = [];
    this.stack = [];
  }

  save() {
    this.stack.push({
      fillStyle: this.fillStyle,
      strokeStyle: this.strokeStyle,
      lineWidth: this.lineWidth,
      lineCap: this.lineCap,
      lineJoin: this.lineJoin,
      globalAlpha: this.globalAlpha,
      font: this.font,
      textAlign: this.textAlign,
      textBaseline: this.textBaseline,
      dash: [...this.dash],
    });
  }

  restore() {
    const saved = this.stack.pop();
    if (saved) Object.assign(this, saved, { dash: saved.dash });
  }

  setTransform() {}

  clearRect(x, y, w, h) {
    this.ops.push({ method: "clearRect", x, y, w, h });
  }

  beginPath() {
    this.path = [];
  }

  moveTo(x, y) {
    this.path.push({ type: "moveTo", x, y });
  }

  lineTo(x, y) {
    this.path.push({ type: "lineTo", x, y });
  }

  quadraticCurveTo(cx, cy, x, y) {
    this.path.push({ type: "quadraticCurveTo", cx, cy, x, y });
  }

  closePath() {
    this.path.push({ type: "closePath" });
  }

  ellipse(x, y, rx, ry, angle, start, end) {
    this.path.push({ type: "ellipse", x, y, rx, ry, angle, start, end });
  }

  arc(x, y, r, start, end, counterclockwise) {
    this.path.push({ type: "arc", x, y, r, start, end, counterclockwise: Boolean(counterclockwise) });
  }

  snapshotPath() {
    return this.path.map((point) => ({ ...point }));
  }

  fill() {
    this.ops.push({
      method: "fill",
      fillStyle: this.fillStyle,
      globalAlpha: this.globalAlpha,
      path: this.snapshotPath(),
    });
  }

  stroke() {
    this.ops.push({
      method: "stroke",
      strokeStyle: this.strokeStyle,
      lineWidth: this.lineWidth,
      lineCap: this.lineCap,
      lineJoin: this.lineJoin,
      dash: [...this.dash],
      globalAlpha: this.globalAlpha,
      path: this.snapshotPath(),
    });
  }

  fillRect(x, y, w, h) {
    this.ops.push({
      method: "fillRect",
      x,
      y,
      w,
      h,
      fillStyle: this.fillStyle,
      globalAlpha: this.globalAlpha,
    });
  }

  fillText(text, x, y) {
    this.ops.push({
      method: "fillText",
      text,
      x,
      y,
      font: this.font,
      fillStyle: this.fillStyle,
      textAlign: this.textAlign,
      textBaseline: this.textBaseline,
      globalAlpha: this.globalAlpha,
    });
  }

  strokeText(text, x, y) {
    this.ops.push({
      method: "strokeText",
      text,
      x,
      y,
      font: this.font,
      strokeStyle: this.strokeStyle,
      lineWidth: this.lineWidth,
      globalAlpha: this.globalAlpha,
    });
  }

  measureText(text) {
    const match = /(\d+(?:\.\d+)?)px/.exec(this.font || "");
    const size = match ? Number(match[1]) : 12;
    return { width: String(text).length * size * 0.6 };
  }

  setLineDash(dash) {
    this.dash = Array.isArray(dash) ? [...dash] : [];
  }
}

function opsOf(ctx, method) {
  return ctx.ops.filter((op) => op.method === method);
}

function findOp(ctx, method, predicate) {
  return opsOf(ctx, method).find(predicate);
}

function renderItems(items, { screen = [200, 100], width = 200, height = 100, now, legacy } = {}) {
  const ctx = new FakeCtx();
  renderSnapshot(
    ctx,
    { screen, items },
    width,
    height,
    now ?? Date.now(),
    { clear: false, legacy },
  );
  return ctx;
}

// ---------------------------------------------------------------------------
// DaemonClient forwarding
// ---------------------------------------------------------------------------

test("DaemonClient forwards overlay snapshots/actions and skips snapshot-managed annotations", () => {
  const overlay = [];
  const timeline = [];
  const client = new DaemonClient("", "", {
    onConnectionChange: noop,
    onSnapshot: noop,
    onSettings: noop,
    onStatusPatch: noop,
    onConfirmRequest: noop,
    onTimeline: (item) => timeline.push(item),
    onOverlay: (msg) => overlay.push(msg),
    onFrame: noop,
  });
  const emit = (type, data) => client.handleMessage({ type: "event", event: { type, data } });

  const snapshot = {
    screen: [1920, 1080],
    active_canvas: "default",
    canvases: [{ id: "default", title: "Default", active: true, item_count: 1 }],
    items: [{ id: "a1", kind: "annotation", shape: "circle", x: 10, y: 20, radius: 30 }],
  };
  emit("overlay_snapshot", {
    snapshot,
    expires_at_epoch: 1700000000,
    step: 7,
  });
  assert.equal(overlay.at(-1).kind, "overlay_snapshot");
  assert.deepEqual(overlay.at(-1).snapshot, snapshot);
  assert.equal(overlay.at(-1).expires_at_epoch, 1700000000);
  assert.equal(overlay.at(-1).step, 7);

  const action = { type: "annotate", shape: "circle", x: 100, y: 200, radius: 10 };
  const normAction = { type: "annotate", shape: "circle", x: 100, y: 200, radius: 10 };
  emit("overlay_action", { step: 8, action, norm_action: normAction });
  assert.equal(overlay.at(-1).kind, "overlay_action");
  assert.deepEqual(overlay.at(-1).action, action);
  assert.deepEqual(overlay.at(-1).norm_action, normAction);
  assert.equal(overlay.at(-1).step, 8);

  // Agent annotations covered by a snapshot must not be double-drawn.
  const beforeManaged = overlay.length;
  emit("annotation", {
    annotation: { shape: "rect", x: 1, y: 2, ttl_ms: 4000 },
    snapshot_managed: true,
    expires_at: 1700000004,
  });
  emit("annotation", {
    annotation: { shape: "rect", x: 1, y: 2, ttl_ms: 4000, snapshot_managed: true },
    expires_at: 1700000004,
  });
  assert.equal(overlay.length, beforeManaged);

  // Manual /api/annotate events lack the flag and remain legacy.
  emit("annotation", {
    annotation: { shape: "rect", x: 1, y: 2, ttl_ms: 4000 },
    expires_at: 1700000004,
  });
  assert.equal(overlay.at(-1).kind, "annotation");
  assert.equal(overlay.at(-1).annotation.shape, "rect");

  emit("auto_overlay", { step: 9, action_type: "click", shape: "circle", x: 1, y: 2, ttl_ms: 900 });
  assert.equal(overlay.at(-1).kind, "auto_overlay");

  emit("annotation_clear", {});
  assert.equal(overlay.at(-1).kind, "clear");
  assert.equal(timeline.length, 0);
});

test("finished replies keep their original text and only explicit dismissal clears a card", () => {
  const timeline = [], spoken = [], overlay = [], patches = [];
  const client = new DaemonClient("", "", {
    onTimeline: item => timeline.push(item), onOverlay: msg => overlay.push(msg),
    onSpokenMessage: text => spoken.push(text), onStatusPatch: patch => patches.push(patch),
  });
  const emit = (type, data) => client.handleMessage({ type: "event", event: { type, data } });
  const text = "译文\n" + "a".repeat(1000);
  emit("message", { text });
  emit("ask", { text });
  emit("done", { text });
  assert.ok(timeline.every(item => !item.answer));
  emit("done", { text, answer: true, verification: "unknown" });
  assert.equal(timeline.at(-1).answer, true);
  assert.deepEqual(overlay.pop(), { kind: "answer", text, id: timeline.at(-1).id });
  assert.equal(spoken.at(-1), "Result needs checking · " + text);
  assert.deepEqual(overlay, []);
  emit("done", { text: "Dismissed all answers.", reason: "answer_clear", all: true, verification: "unknown" });
  assert.deepEqual(overlay.pop(), { kind: "answer_clear", all: true });
  assert.equal(timeline.at(-1).text, "Dismissed all answers.");
  const before = Date.now();
  emit("overlay_snapshot", { snapshot: { screen: [800, 600], items: [] }, drawing_focus_ms: 60_000 });
  assert.ok(patches.at(-1).drawing_focus_until >= before + 60_000);
});

// ---------------------------------------------------------------------------
// Normalization / expiry
// ---------------------------------------------------------------------------

function heldSnapshot(count) {
  return normalizeSnapshot({
    screen: [800, 600], active_canvas: "default",
    items: Array.from({ length: count }, (_, i) => ({
      id: String(i), expires_at_epoch: null,
      ...(i % 2 ? { kind: "ink", tool: "pen" } : { kind: "annotation", shape: "ellipse" }),
    })),
  });
}

test("coalesced marks appear in order and use the final expiry without delaying isolated marks", () => {
  const paint = new OverlayPaintSequence();
  const now = 1_700_000_000_000;
  paint.update(heldSnapshot(1), 1, now);
  assert.equal(paint.frame(now), paint.snapshot);
  for (let i = 2; i <= 5; i++) paint.update(heldSnapshot(i), i, now + 50);
  const final = heldSnapshot(5);
  for (const item of final.items) item.expires_at_epoch = now + 4000;
  paint.update(final, 6, now + 51);
  for (let i = 2; i <= 5; i++) {
    const frame = paint.frame(now + 20 * i + 15);
    assert.deepEqual(frame.items, final.items.slice(0, i));
    assert.equal(paint.snapshot, final);
    assert.equal(frame === final, i === 5);
  }
  assert.equal(paint.frame(now + 200), final);
});

test("a blocked renderer catches up within the bound and never replays cleared or superseded marks", () => {
  const paint = new OverlayPaintSequence();
  const burst = () => {
    paint.update(null, undefined, 0);
    for (let n = 1; n <= 8; n++) paint.update(heldSnapshot(n), n, n);
    assert.equal(paint.frame(12).items.length, 1);
  };
  burst();
  assert.equal(paint.frame(121), paint.snapshot);
  burst();
  assert.equal(paint.frame(13, true), paint.snapshot); // reduced motion or an expired item
  burst();
  paint.update(null, undefined, 13);
  assert.equal(paint.frame(14), null);
  assert.equal(paint.frame(15), null);
  for (const [step, scene] of [
    [9, heldSnapshot(4)], [9, heldSnapshot(8)], [11, heldSnapshot(9)], [undefined, heldSnapshot(9)],
    [9, { ...heldSnapshot(9), active_canvas: "new" }], [9, { ...heldSnapshot(9), screen: [900, 600] }],
    [9, { ...heldSnapshot(9), items: heldSnapshot(9).items.reverse() }],
  ]) {
    burst();
    paint.update(scene, step, 13);
    assert.equal(paint.frame(14), scene);
  }
});

test("initial snapshots, timed annotations, text and classic style paint immediately", () => {
  const paint = new OverlayPaintSequence();
  paint.update(heldSnapshot(6), 6, 0);
  assert.equal(paint.frame(1), paint.snapshot);
  for (const change of [s => { s.render_style = "classic"; }, s => { s.items.at(-1).text = "label"; },
    s => { s.items.at(-1).expires_at_epoch = 1_700_000_004_000; }]) {
    for (let n = 1; n <= 3; n++) {
      const scene = heldSnapshot(n);
      change(scene);
      paint.update(scene, n, n);
    }
    assert.equal(paint.frame(4), paint.snapshot);
  }
});

test("snapshot normalization, expiry filtering and persistent items", () => {
  const now = 1_700_000_000_000;
  assert.equal(normalizeEpochMs(1700000000), 1700000000000);
  assert.equal(normalizeEpochMs(1700000000123), 1700000000123);
  assert.equal(normalizeEpochMs(null), null);
  assert.equal(normalizeEpochMs("bad"), null);
  assert.equal(normalizeSnapshot(null), null);
  assert.equal(normalizeSnapshot({ items: [] }), null);
  assert.equal(normalizeSnapshot({ screen: [0, 100], items: [] }), null);
  assert.equal(normalizeSnapshot({ screen: [100, 100], items: "nope" }).items.length, 0);

  const snap = normalizeSnapshot({
    screen: [1000, 500],
    active_canvas: "c1",
    canvases: [{ id: "c1", active: true }],
    items: [
      { id: "expired", kind: "annotation", shape: "circle", x: 10, y: 10, radius: 5, expires_at_epoch: now / 1000 - 1 },
      { id: "future", kind: "annotation", shape: "rect", x: 1, y: 2, to_x: 30, to_y: 40, expires_at_epoch: (now + 5000) / 1000 },
      { id: "persist", kind: "bg", mode: "tint", color: "red" },
      { id: "bad", kind: "ink", points: [[1, 2], [3, "x"], [4, 5]], color: "#abcdef80", expires_at_epoch: null },
      { id: "shapeOnly", shape: "line", x: 0, y: 0, to_x: 5, to_y: 5, expires_at_epoch: now + 1000 },
    ],
  });
  assert.ok(snap);
  assert.deepEqual(snap.screen, [1000, 500]);
  assert.equal(snap.active_canvas, "c1");
  assert.equal(snap.canvases[0].id, "c1");
  assert.equal(snap.items[0].expires_at_epoch, now - 1000);
  assert.equal(snap.items[1].expires_at_epoch, now + 5000);
  assert.equal("expires_at_epoch" in snap.items[2], false);
  assert.equal(snap.items[3].expires_at_epoch, null);
  assert.deepEqual(snap.items[3].points, [[1, 2], [4, 5]]);
  assert.equal(snap.items[4].kind, "annotation");

  const active = activeSnapshotItems(snap, now);
  assert.deepEqual(active.map((item) => item.id), ["future", "persist", "bad", "shapeOnly"]);

  const info = snapshotExpiryInfo(snap, now);
  assert.equal(info.hasItems, true);
  assert.equal(info.activeCount, 4);
  assert.equal(info.persistent, true);
  assert.equal(info.hideAtMs, null);
  assert.ok(info.maxExpiresAtMs >= now + 5000);

  const expiring = {
    screen: [100, 100],
    items: [
      { id: "a", kind: "ink", points: [[0, 0]], expires_at_epoch: (now + 3000) / 1000 },
      { id: "b", kind: "ink", points: [[1, 1]], expires_at_epoch: (now + 1000) / 1000 },
    ],
  };
  const expInfo = snapshotExpiryInfo(expiring, now);
  assert.equal(expInfo.hasItems, true);
  assert.equal(expInfo.persistent, false);
  assert.equal(expInfo.hideAtMs, now + 3000);

  assert.equal(snapshotExpiryInfo({ screen: [100, 100], items: [] }, now).hasItems, false);
  assert.equal(snapshotExpiryInfo({
    screen: [100, 100],
    items: [{ kind: "ink", points: [[0, 0]], expires_at_epoch: now / 1000 - 1 }],
  }, now).hasItems, false);

  const scene = composeOverlayScene(snap, [], now);
  assert.ok(scene.snapshot);
  assert.equal(scene.items.length, 4);
});

// ---------------------------------------------------------------------------
// Coordinate mapping
// ---------------------------------------------------------------------------

test("coordinate mapping scales snapshot pixels to the overlay canvas", () => {
  const mapper = createOverlayMapper([1000, 500], 2000, 1000);
  assert.equal(mapper.x(100), 200);
  assert.equal(mapper.y(250), 500);
  assert.equal(mapper.len(10), 20);
  assert.deepEqual(mapper.point([25, 75]), [50, 150]);

  const nonUniform = createOverlayMapper([1000, 1000], 2000, 1000);
  assert.equal(nonUniform.x(500), 1000);
  assert.equal(nonUniform.y(500), 500);
  assert.equal(nonUniform.scale, 1);
  assert.equal(nonUniform.len(10), 10);

  const ctx = new FakeCtx();
  renderSnapshot(
    ctx,
    {
      screen: [1000, 500],
      items: [{ id: "c", kind: "annotation", shape: "circle", x: 100, y: 50, radius: 20, color: "#ff0000" }],
    },
    2000,
    1000,
    Date.now(),
  );
  const main = findOp(ctx, "stroke", (op) =>
    op.strokeStyle === "rgba(255, 0, 0, 1)" && op.path.some((p) => p.type === "arc" && p.r === 40));
  assert.ok(main, "circle should scale center and radius");
  assert.equal(main.lineWidth, 10);
  assert.equal(main.path.find((p) => p.type === "arc").x, 200);
  assert.equal(main.path.find((p) => p.type === "arc").y, 100);
  const halo = findOp(ctx, "stroke", (op) =>
    op.strokeStyle === "rgba(2, 6, 23, 1)" && op.path.some((p) => p.type === "arc" && p.r === 44));
  assert.ok(halo, "circle halo should scale radius and stroke width");
  assert.equal(halo.lineWidth, 18);
});

// ---------------------------------------------------------------------------
// Color parsing
// ---------------------------------------------------------------------------

test("ellipse scales the unrotated box before applying its clockwise angle", () => {
  const ctx = new FakeCtx();
  renderSnapshot(ctx, {
    screen: [1000, 500],
    items: [{
      kind: "annotation", shape: "ellipse", x: 230, y: 100, to_x: 30, to_y: 40,
      rotation_degrees: 30, fill: "#ff0000", stroke: "#00ff00", width: 4,
    }],
  }, 2000, 1000, Date.now());
  for (const operation of ["fill", "stroke"]) {
    const op = findOp(ctx, operation, (op) => op[operation + "Style"] ===
      (operation === "fill" ? "rgba(255, 0, 0, 1)" : "rgba(0, 255, 0, 1)"));
    assert.deepEqual(op.path[0], {
      type: "ellipse", x: 260, y: 140, rx: 200, ry: 60, angle: Math.PI / 6, start: 0, end: 2 * Math.PI,
    });
  }
});

test("color parsing supports hex, alpha and common CSS names", () => {
  assert.deepEqual(parseColor("#ff0000"), { r: 255, g: 0, b: 0, a: 255 });
  assert.deepEqual(parseColor("#11223380"), { r: 17, g: 34, b: 51, a: 128 });
  assert.deepEqual(parseColor("#f00"), { r: 255, g: 0, b: 0, a: 255 });
  assert.deepEqual(parseColor("red"), { r: 255, g: 0, b: 0, a: 255 });
  assert.deepEqual(parseColor("skyblue"), { r: 135, g: 206, b: 235, a: 255 });
  assert.deepEqual(parseColor("rebeccapurple"), { r: 102, g: 51, b: 153, a: 255 });
  assert.deepEqual(parseColor("transparent"), { r: 0, g: 0, b: 0, a: 0 });
  assert.deepEqual(parseColor("not-a-color", "#00ff00"), { r: 0, g: 255, b: 0, a: 255 });
  assert.equal(parseColorOrNull("not-a-color"), null);
  assert.equal(parseColorOrNull(42), null);
  assert.equal(rgbaColor({ r: 255, g: 0, b: 0, a: 128 }), "rgba(255, 0, 0, 0.502)");
  assert.equal(rgbaColor({ r: 2, g: 6, b: 23, a: 238 }), "rgba(2, 6, 23, 0.933)");
});

// ---------------------------------------------------------------------------
// Full shape/style coverage
// ---------------------------------------------------------------------------

test("all ten v2 annotate shapes and style fields render", () => {
  const items = [
    { id: "circle", kind: "annotation", shape: "circle", x: 50, y: 50, radius: 20, fill: "#ff000080", stroke: "#00ff00", width: 6 },
    { id: "arrow", kind: "annotation", shape: "arrow", x: 10, y: 10, to_x: 100, to_y: 10, color: "#0000ff", width: 4 },
    { id: "rect", kind: "annotation", shape: "rect", x: 10, y: 20, to_x: 60, to_y: 40, fill: "#00ff00", color: "#ff0000", width: 3 },
    { id: "highlight", kind: "annotation", shape: "highlight", x: 10, y: 20, to_x: 60, to_y: 40, color: "#fbbf24" },
    { id: "arc", kind: "annotation", shape: "arc", x: 100, y: 50, radius: 30, start_degrees: 0, end_degrees: 180, color: "#ff0000", width: 4 },
    { id: "poly", kind: "annotation", shape: "polyline", points: [[10, 10], [20, 20], [30, 10]], fill: "#ffff00", color: "#ff0000", width: 3 },
    { id: "label", kind: "annotation", shape: "label", x: 10, y: 60, text: "Label", color: "#38bdf8" },
    { id: "platter", kind: "annotation", shape: "platter", x: 10, y: 10, to_x: 100, to_y: 40, tint: "#ff000080", color: "#ffffff", width: 2, radius: 12 },
    { id: "text", kind: "annotation", shape: "text", x: 5, y: 6, text: "Title", color: "#ffffff", style: "largetitle" },
    { id: "line", kind: "annotation", shape: "line", x: 0, y: 90, to_x: 200, to_y: 90, color: "lime", width: 2 },
    { id: "box", kind: "annotation", shape: "box", x: 120, y: 60, to_x: 150, to_y: 80, text: "Note", color: "#ff00ff" },
  ];
  const ctx = renderItems(items);

  // circle: fill alpha + stroked outline with halo
  assert.ok(findOp(ctx, "fill", (op) =>
    op.fillStyle === "rgba(255, 0, 0, 0.502)" && op.path.some((p) => p.type === "arc" && p.r === 20)));
  assert.ok(findOp(ctx, "stroke", (op) =>
    op.strokeStyle === "rgba(0, 255, 0, 1)" && op.lineWidth === 6 && op.path.some((p) => p.type === "arc" && p.r === 20)));

  // arrow: shaft + two barbs (halo and main)
  const arrowStrokes = opsOf(ctx, "stroke").filter((op) => op.strokeStyle === "rgba(0, 0, 255, 1)" && op.lineWidth === 4);
  assert.equal(arrowStrokes.length, 3);
  assert.ok(arrowStrokes[0].path.some((p) => p.type === "moveTo" && p.x === 10 && p.y === 10));
  assert.ok(arrowStrokes[0].path.some((p) => p.type === "lineTo" && p.x === 100 && p.y === 10));
  assert.ok(findOp(ctx, "stroke", (op) =>
    op.strokeStyle === "rgba(2, 6, 23, 1)" && op.lineWidth === 8 && op.path.some((p) => p.type === "lineTo" && p.x === 100)));

  // rect: rounded fill and halo/main stroke
  assert.ok(findOp(ctx, "fill", (op) =>
    op.fillStyle === "rgba(0, 255, 0, 1)" && op.path.some((p) => p.type === "quadraticCurveTo")));
  assert.ok(findOp(ctx, "stroke", (op) =>
    op.strokeStyle === "rgba(255, 0, 0, 1)" && op.lineWidth === 3 && op.path.some((p) => p.type === "quadraticCurveTo")));

  // highlight: alpha capped at 96, no halo, default width 2
  assert.ok(findOp(ctx, "fill", (op) => op.fillStyle === "rgba(251, 191, 36, 0.376)"));
  assert.ok(findOp(ctx, "stroke", (op) =>
    op.strokeStyle === "rgba(251, 191, 36, 1)" && op.lineWidth === 2 && op.path.some((p) => p.type === "quadraticCurveTo")));

  // arc: degrees converted to radians with halo
  const arcMain = findOp(ctx, "stroke", (op) =>
    op.strokeStyle === "rgba(255, 0, 0, 1)" && op.lineWidth === 4 &&
    op.path.some((p) => p.type === "arc" && p.r === 30 && p.start === 0 && Math.abs(p.end - Math.PI) < 1e-9));
  assert.ok(arcMain);
  assert.ok(findOp(ctx, "stroke", (op) =>
    op.strokeStyle === "rgba(2, 6, 23, 1)" && op.lineWidth === 8 &&
    op.path.some((p) => p.type === "arc" && p.r === 32)));

  // polyline: polygon fill + open round-joined stroke with halo
  assert.ok(findOp(ctx, "fill", (op) =>
    op.fillStyle === "rgba(255, 255, 0, 1)" && op.path.some((p) => p.type === "closePath")));
  assert.ok(findOp(ctx, "stroke", (op) =>
    op.strokeStyle === "rgba(255, 0, 0, 1)" && op.lineWidth === 3 &&
    op.lineJoin === "round" && op.lineCap === "round" && !op.path.some((p) => p.type === "closePath")));

  // label: dark pill + colored border/text, bold
  assert.ok(findOp(ctx, "fill", (op) => op.fillStyle === "rgba(2, 6, 23, 0.933)"));
  assert.ok(findOp(ctx, "stroke", (op) =>
    op.strokeStyle === "rgba(56, 189, 248, 1)" && op.lineWidth === 2));
  assert.ok(findOp(ctx, "fillText", (op) =>
    op.text === "Label" && op.fillStyle === "rgba(56, 189, 248, 1)" && /^700 /.test(op.font)));

  // platter: tint fill + border with radius
  assert.ok(findOp(ctx, "fill", (op) =>
    op.fillStyle === "rgba(255, 0, 0, 0.502)" && op.path.some((p) => p.type === "quadraticCurveTo")));
  assert.ok(findOp(ctx, "stroke", (op) =>
    op.strokeStyle === "rgba(255, 255, 255, 1)" && op.lineWidth === 2 &&
    op.path.some((p) => p.type === "quadraticCurveTo")));

  // text: style size and bold weight
  assert.ok(findOp(ctx, "fillText", (op) =>
    op.text === "Title" && op.fillStyle === "rgba(255, 255, 255, 1)" && /^700 34px /.test(op.font)));

  // line: lime color resolves via CSS name, default halo width 6
  assert.ok(findOp(ctx, "stroke", (op) =>
    op.strokeStyle === "rgba(0, 255, 0, 1)" && op.lineWidth === 2 &&
    op.path.some((p) => p.type === "moveTo" && p.y === 90) &&
    op.path.some((p) => p.type === "lineTo" && p.x === 200 && p.y === 90)));

  // box alias + extra text label pill
  assert.ok(findOp(ctx, "fillText", (op) =>
    op.text === "Note" && op.fillStyle === "rgba(255, 0, 255, 1)"));
  assert.ok(findOp(ctx, "stroke", (op) =>
    op.strokeStyle === "rgba(255, 0, 255, 1)" && op.lineWidth === 5));
});

test("ink, selection, fill, text and bg render with alpha, dashes and round strokes", () => {
  const items = [
    { id: "ink", kind: "ink", points: [[1, 1], [5, 5], [9, 1]], color: "#ff00ff", width: 7 },
    { id: "dot", kind: "ink", points: [[20, 20]], color: "#ff0000", width: 8 },
    { id: "sel", kind: "selection", points: [[10, 10], [50, 10], [30, 40]], color: "#00ff00" },
    { id: "selFill", kind: "selection", points: [[60, 10], [90, 10], [75, 40]], fill: "#ff000080", color: "#ffffff" },
    { id: "fill", kind: "fill", points: [[100, 10], [150, 10], [150, 50], [100, 50]], fill: "#00ffff80", stroke: "#ffffff", width: 3 },
    { id: "text", kind: "text", x: 15, y: 25, text: "Body", color: "#ff0000", size: 20, style: "headline" },
    { id: "bgTint", kind: "bg", mode: "tint", color: "#00ff00" },
    { id: "bgMarker", kind: "bg", mode: "marker", points: [[0, 0], [50, 50]], color: "#ff0000", width: 10 },
  ];
  const ctx = renderItems(items);

  // ink polyline: round joins/caps
  assert.ok(findOp(ctx, "stroke", (op) =>
    op.strokeStyle === "rgba(255, 0, 255, 1)" && op.lineWidth === 7 &&
    op.lineJoin === "round" && op.lineCap === "round" &&
    op.path.some((p) => p.type === "moveTo" && p.x === 1 && p.y === 1) &&
    op.path.some((p) => p.type === "lineTo" && p.x === 9 && p.y === 1)));

  // single point ink: round dot
  assert.ok(findOp(ctx, "fill", (op) =>
    op.fillStyle === "rgba(255, 0, 0, 1)" && op.path.some((p) => p.type === "arc" && p.r === 4 && p.x === 20 && p.y === 20)));

  // selection: translucent fill + dashed closed outline
  assert.ok(findOp(ctx, "fill", (op) => op.fillStyle === "rgba(0, 255, 0, 0.11)"));
  const selStroke = findOp(ctx, "stroke", (op) =>
    op.strokeStyle === "rgba(0, 255, 0, 1)" && op.lineWidth === 2 && op.path.some((p) => p.type === "closePath"));
  assert.ok(selStroke);
  assert.deepEqual(selStroke.dash, [8, 5]);
  assert.equal(selStroke.lineCap, "butt");

  // explicit selection fill overrides translucent tint
  assert.ok(findOp(ctx, "fill", (op) => op.fillStyle === "rgba(255, 0, 0, 0.502)"));
  assert.ok(findOp(ctx, "stroke", (op) =>
    op.strokeStyle === "rgba(255, 255, 255, 1)" && op.dash.length === 2));

  // fill polygon: fill + closed outline
  assert.ok(findOp(ctx, "fill", (op) => op.fillStyle === "rgba(0, 255, 255, 0.502)"));
  const fillOutline = findOp(ctx, "stroke", (op) =>
    op.strokeStyle === "rgba(255, 255, 255, 1)" && op.lineWidth === 3 &&
    op.path.some((p) => p.type === "closePath"));
  assert.ok(fillOutline);
  assert.equal(fillOutline.lineJoin, "round");

  // text1 item: halo stroke behind filled text, style bold
  assert.ok(findOp(ctx, "strokeText", (op) =>
    op.text === "Body" && op.strokeStyle === "rgba(2, 6, 23, 0.902)" && op.lineWidth === 2));
  assert.ok(findOp(ctx, "fillText", (op) =>
    op.text === "Body" && op.fillStyle === "rgba(255, 0, 0, 1)" && /^700 20px /.test(op.font)));

  // bg tint: full canvas with default alpha 80 when opaque
  assert.ok(findOp(ctx, "fillRect", (op) =>
    op.fillStyle === "rgba(0, 255, 0, 0.314)" && op.x === 0 && op.y === 0 && op.w === 200 && op.h === 100));

  // bg marker: default alpha 170 and round stroke
  assert.ok(findOp(ctx, "stroke", (op) =>
    op.strokeStyle === "rgba(255, 0, 0, 0.667)" && op.lineWidth === 10 && op.lineCap === "round"));
});

test("renderSnapshot filters expired items and merges legacy fallback visuals", () => {
  const now = 1_700_000_000_000;
  const snapshot = {
    screen: [100, 100],
    items: [
      { id: "active", kind: "annotation", shape: "circle", x: 50, y: 50, radius: 10, color: "#ff0000", expires_at_epoch: (now + 5000) / 1000 },
      { id: "expired", kind: "annotation", shape: "circle", x: 50, y: 50, radius: 10, color: "#ff00ff", expires_at_epoch: now / 1000 - 5 },
      { id: "persistent", kind: "annotation", shape: "rect", x: 5, y: 5, to_x: 20, to_y: 20, color: "#00ff00" },
    ],
  };
  const legacy = [
    legacyVisualFromAutoOverlay({ action_type: "click", x: 20, y: 20, ttl_ms: 1000 }, 100, 100, now - 100),
    legacyVisualFromAnnotation({ shape: "rect", x: 30, y: 30, to_x: 45, to_y: 45, color: "#ffffff", ttl_ms: 4000 }, 100, 100, { nowMs: now, id: "manual" }),
    { ...legacyVisualFromAnnotation({ shape: "circle", x: 1, y: 1, radius: 2, color: "#00ffff" }, 100, 100, { nowMs: now, id: "gone" }), expiresAtMs: now - 1 },
  ];
  const ctx = new FakeCtx();
  renderSnapshot(ctx, snapshot, 100, 100, now, { legacy });

  assert.ok(findOp(ctx, "stroke", (op) => op.strokeStyle === "rgba(255, 0, 0, 1)"));
  assert.ok(findOp(ctx, "stroke", (op) => op.strokeStyle === "rgba(0, 255, 0, 1)"));
  assert.equal(findOp(ctx, "stroke", (op) => op.strokeStyle === "rgba(255, 0, 255, 1)"), undefined);
  assert.equal(findOp(ctx, "stroke", (op) => op.strokeStyle === "rgba(0, 255, 255, 1)"), undefined);
  // legacy click ripple + legacy manual annotation
  assert.ok(findOp(ctx, "stroke", (op) => op.strokeStyle === "#38bdf8"));
  assert.ok(findOp(ctx, "stroke", (op) => op.strokeStyle === "rgba(255, 255, 255, 1)"));

  const scene = composeOverlayScene(snapshot, legacy, now);
  assert.deepEqual(scene.items.map((item) => item.id), ["active", "persistent"]);
  assert.deepEqual(scene.legacy.map((visual) => visual.id).slice(-1), ["manual"]);
  assert.ok(ctx.ops.some((op) => op.method === "clearRect"));
});

// ---------------------------------------------------------------------------
// Legacy conversion helpers
// ---------------------------------------------------------------------------

test("legacy annotation, auto_overlay and overlay_action fallback geometry", () => {
  const now = 1_700_000_000_000;
  const ann = legacyAnnotationItem({
    shape: "box",
    x: 10,
    y: 20,
    to_x: 30,
    to_y: 40,
    norm: { x: 500, y: 250, to_x: 1000, to_y: 500 },
    color: "red",
    text: "hello",
    style: "title2",
  }, 1001, 1001);
  assert.equal(ann.kind, "annotation");
  assert.equal(ann.shape, "rect");
  assert.equal(ann.x, 500);
  assert.equal(ann.y, 250);
  assert.equal(ann.to_x, 1000);
  assert.equal(ann.to_y, 500);
  assert.equal(ann.color, "red");
  assert.equal(ann.text, "hello");
  assert.equal(ann.style, "title2");

  const pixelAnn = legacyAnnotationItem({ shape: "circle", x: 10, y: 20, radius: 5 }, 200, 100);
  assert.equal(pixelAnn.x, 10);
  assert.equal(pixelAnn.y, 20);
  assert.equal(pixelAnn.radius, 5);

  const visual = legacyVisualFromAnnotation({ shape: "circle", x: 1, y: 1, radius: 2, ttl_ms: 1500 }, 100, 100, { nowMs: now, id: "m" });
  assert.equal(visual.kind, "annotation");
  assert.equal(visual.id, "m");
  assert.equal(visual.expiresAtMs, now + 1500);

  const click = legacyVisualFromAutoOverlay({
    action_type: "click", shape: "circle", x: 15, y: 25, norm: { x: 500, y: 500 }, label: "Click", ttl_ms: 900,
  }, 200, 100, now);
  assert.equal(click.kind, "click");
  assert.equal(click.screenW, 200);
  assert.equal(click.expiresAtMs, now + 900);
  assert.deepEqual(click.norm, { x: 500, y: 500 });
  const drag = legacyVisualFromAutoOverlay({ action_type: "drag", x: 0, y: 0, to_x: 10, to_y: 10, ttl_ms: 1000 }, 200, 100, now);
  assert.equal(drag.kind, "drag");
  const scroll = legacyVisualFromAutoOverlay({ action_type: "scroll", x: 0, y: 0, norm: { amount: -1 }, ttl_ms: 1000 }, 200, 100, now);
  assert.equal(scroll.kind, "scroll");

  const annotateAction = legacyVisualFromOverlayAction({
    step: 2,
    action: { type: "annotate", shape: "rect", x: 100, y: 50, to_x: 200, to_y: 150, color: "red", width: 3, ttl_ms: 2000 },
    norm_action: { type: "annotate", shape: "rect", x: 500, y: 500, to_x: 1000, to_y: 1000 },
  }, 1001, 1001, now);
  assert.ok(annotateAction);
  assert.equal(annotateAction.kind, "annotation");
  assert.equal(annotateAction.expiresAtMs, now + 2000);
  assert.equal(annotateAction.item.kind, "annotation");
  assert.equal(annotateAction.item.shape, "rect");
  assert.equal(annotateAction.item.x, 500);
  assert.equal(annotateAction.item.y, 500);
  assert.equal(annotateAction.item.to_x, 1000);
  assert.equal(annotateAction.item.to_y, 1000);
  assert.equal(annotateAction.item.color, "red");
  assert.equal(annotateAction.item.width, 3);

  const pixelAction = legacyVisualFromOverlayAction({
    step: 3,
    action: { type: "annotate", shape: "circle", x: 10, y: 20, radius: 5, ttl_ms: 1000 },
  }, 200, 100, now);
  assert.equal(pixelAction.item.x, 10);
  assert.equal(pixelAction.item.y, 20);

  const inkAction = legacyVisualFromOverlayAction({
    step: 4,
    action: { type: "ink", tool: "pen2", points: [[0, 0], [10, 10]], ttl_ms: 3000 },
    norm_action: { type: "ink", tool: "pen2", points: [[0, 0], [500, 500]] },
  }, 1001, 1001, now);
  assert.ok(inkAction);
  assert.equal(inkAction.item.kind, "ink");
  assert.deepEqual(inkAction.item.points, [[0, 0], [500, 500]]);
  assert.equal(inkAction.item.color, PEN_COLORS.pen2);
  assert.equal(inkAction.item.width, 4);
  assert.equal(inkAction.expiresAtMs, now + 3000);

  const text1Action = legacyVisualFromOverlayAction({
    action: { type: "ink", tool: "text1", x: 5, y: 6, text: "Hi", color: "white", size: 22 },
  }, 100, 100, now);
  assert.equal(text1Action.item.kind, "text");
  assert.equal(text1Action.item.text, "Hi");
  assert.equal(text1Action.item.x, 5);
  assert.equal(text1Action.item.y, 6);
  assert.equal(text1Action.item.size, 22);

  const bgAction = legacyVisualFromOverlayAction({
    action: { type: "ink", tool: "bg", op: "on", color: "#00ff00" },
  }, 100, 100, now);
  assert.equal(bgAction.item.kind, "bg");
  assert.equal(bgAction.item.mode, "tint");

  assert.equal(legacyVisualFromOverlayAction({
    action: { type: "ink", tool: "eraser", points: [[0, 0]] },
  }, 100, 100, now), null);
  assert.equal(legacyVisualFromOverlayAction({ action: { type: "canvas_list" } }, 100, 100, now), null);
  assert.equal(legacyVisualFromOverlayAction(null, 100, 100, now), null);
  assert.equal(ACCENT, "#fbbf24");
  assert.equal(SELECTION_COLOR, "#38bdf8");
});

// ---------------------------------------------------------------------------
// Electron main.cjs overlay visibility lifecycle (vm harness)
// ---------------------------------------------------------------------------

const main = readFileSync(new URL("../electron/main.cjs", import.meta.url), "utf8");
const require = createRequire(import.meta.url);
const bounds = { x: 0, y: 0, width: 1920, height: 1080 };

function desktop() {
  const ipcMain = new EventEmitter();
  ipcMain.handle = (name, handler) => { ipcMain[name] = handler; };
  class Window extends EventEmitter {
    constructor() {
      super();
      this.visible = false;
      this.focused = false;
      this.protected = false;
      this.received = [];
      this.visibleAtSend = [];
      this.webContents = Object.assign(new EventEmitter(), {
        send: (channel, payload) => {
          if (channel === "overlay:event") {
            this.received.push(payload);
            this.visibleAtSend.push(this.visible);
          }
        },
        setWindowOpenHandler: noop,
      });
    }
    removeMenu() {}
    setIgnoreMouseEvents() {}
    setVisibleOnAllWorkspaces() {}
    setAlwaysOnTop() {}
    isAlwaysOnTop() { return true; }
    isDestroyed() { return false; }
    isVisible() { return this.visible; }
    isFocused() { return this.focused; }
    blur() { this.focused = false; }
    focus() { this.focused = true; }
    show() { this.visible = true; }
    showInactive() { this.visible = true; }
    hide() { this.focused = false; this.visible = false; }
    setContentProtection(value) { this.protected = value; }
    setBounds(value) { this.bounds = value; }
    loadURL() { this.emit("ready-to-show"); }
  }
  const electron = {
    app: { requestSingleInstanceLock: () => false, quit: noop },
    BrowserWindow: Window,
    ipcMain,
    nativeImage: { createFromBuffer: noop },
    screen: { getPrimaryDisplay: () => ({ bounds, workArea: { ...bounds, height: 1032 } }) },
  };
  const windows = vm.runInNewContext(main + `
    uiBaseUrl = "http://localhost";
    setupIpc();
    createOverlayWindow(uiBaseUrl);
    ({ overlayWin });
  `, {
    process: { platform: "win32", env: {} },
    Buffer,
    __dirname: ".",
    Date,
    setTimeout,
    clearTimeout,
    require: (name) => (name === "electron" ? electron : require(name)),
  });
  const client = new DaemonClient("", "", {
    onConnectionChange: noop,
    onSnapshot: noop,
    onSettings: noop,
    onStatusPatch: noop,
    onConfirmRequest: noop,
    onTimeline: noop,
    onOverlay: (payload) => ipcMain.emit("overlay:push", {}, payload),
    onFrame: noop,
  });
  const event = (type, data) => client.handleMessage({ type: "event", event: { type, data } });
  return { windows: { overlayWin: windows.overlayWin }, ipcMain, client, event };
}

test("Electron overlay shows for snapshot items and hides after expiry", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { event, windows: { overlayWin } } = desktop();
  const now = Date.now();
  const expirySeconds = (now + 3000) / 1000;
  event("overlay_snapshot", {
    snapshot: {
      screen: [1920, 1080],
      active_canvas: "default",
      items: [{ id: "a", kind: "annotation", shape: "circle", x: 100, y: 100, radius: 20, expires_at_epoch: expirySeconds }],
    },
    expires_at_epoch: expirySeconds,
    step: 1,
  });
  assert.equal(overlayWin.received.length, 1);
  assert.equal(overlayWin.received[0].kind, "overlay_snapshot");
  assert.equal(overlayWin.visibleAtSend[0], false, "event is delivered before the window is shown");
  assert.equal(overlayWin.visible, true);
  assert.equal(overlayWin.bounds.height, 1080);
  t.mock.timers.tick(3000);
  assert.equal(overlayWin.visible, true);
  t.mock.timers.tick(500);
  assert.equal(overlayWin.visible, false);
});

test("Electron overlay keeps persistent snapshots visible until an empty snapshot or clear", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { event, client, windows: { overlayWin } } = desktop();
  event("overlay_snapshot", {
    snapshot: {
      screen: [1920, 1080],
      items: [{ id: "expiring", kind: "ink", points: [[1, 1]], expires_at_epoch: Date.now() / 1000 + 2 }],
    },
    step: 1,
  });
  assert.equal(overlayWin.visible, true);
  event("overlay_snapshot", {
    snapshot: {
      screen: [1920, 1080],
      items: [{ id: "bg", kind: "bg", mode: "tint", color: "#fbbf24" }],
    },
    expires_at_epoch: null,
    step: 2,
  });
  assert.equal(overlayWin.visible, true);
  t.mock.timers.tick(120000);
  assert.equal(overlayWin.visible, true, "persistent bg has no expiry timer");
  event("overlay_snapshot", {
    snapshot: { screen: [1920, 1080], active_canvas: "default", canvases: [], items: [] },
    expires_at_epoch: null,
    step: 3,
  });
  assert.equal(overlayWin.visible, false, "empty snapshot hides the overlay");

  event("overlay_snapshot", {
    snapshot: { screen: [1920, 1080], items: [{ id: "p", kind: "annotation", shape: "circle", x: 1, y: 1, radius: 4 }] },
    step: 4,
  });
  assert.equal(overlayWin.visible, true);
  client.handleMessage({ type: "event", event: { type: "annotation_clear", data: {} } });
  assert.equal(overlayWin.visible, false);
  assert.equal(overlayWin.received.at(-1).kind, "clear");
});

test("a finished drawing outlives later tasks, failures and Stop until it is cleared", () => {
  const { event, client, windows: { overlayWin } } = desktop();
  const mark = (id, more) => ({ id, kind: "annotation", shape: "circle", x: 9, y: 9, radius: 4, expires_at_epoch: null, ...more });
  const scene = (...items) => ({ screen: [1920, 1080], items });
  const shown = () => {
    const last = overlayWin.received.findLast((msg) => msg.kind !== "state");
    assert.equal(last.kind, "clear");
    return (last.snapshot?.items ?? []).map((item) => item.id);
  };
  const start = (session_id) => event("state", { state: "running", session_id, task: "next" });

  // Marks of an unfinished drawing leave with their task.
  event("overlay_snapshot", { snapshot: scene(mark("a")), step: 1 });
  event("state", { state: "idle", session_id: "1", status: "stopped" });
  assert.deepEqual(shown(), []);
  assert.equal(overlayWin.visible, false);

  event("overlay_snapshot", { snapshot: scene(mark("a", { kept: true })), step: 1 });
  event("state", { state: "idle", session_id: "2", status: "done" });
  assert.equal(overlayWin.received.at(-1).kind, "state");
  start("3");
  assert.deepEqual(shown(), ["a"]);
  event("overlay_snapshot", { snapshot: scene(mark("a", { kept: true }), mark("b")), step: 1 });
  client.stop();
  assert.deepEqual(shown(), ["a"]);
  event("error", { message: "failed" });
  event("state", { state: "idle", session_id: "3", status: "error" });
  assert.deepEqual(shown(), ["a"]);
  assert.equal(overlayWin.visible, true);

  event("annotation_clear", {});
  assert.deepEqual(shown(), []);
  assert.equal(overlayWin.visible, false);
  start("4");
  assert.deepEqual(shown(), []);

  // The service repeats the scene for a window that reconnects.
  client.handleMessage({ type: "snapshot", data: {
    status: { state: "idle" }, settings: { connection_revision: 1 }, overlay: scene(mark("a", { kept: true })),
  } });
  assert.equal(overlayWin.visible, true);
  start("5");
  assert.deepEqual(shown(), ["a"]);
});

test("only the authoritative drawing reaches the renderer and brief hints cannot hide it", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout", "Date"], now: 1700000000000 });
  const { event, windows: { overlayWin } } = desktop();
  const mark = { id: "p", kind: "annotation", shape: "ellipse", x: 120, y: 90, to_x: 360, to_y: 480,
                 rotation_degrees: 55 };
  const snapshot = { screen: [1920, 1080], items: [mark] };
  event("overlay_snapshot", { step: 1, snapshot });
  event("overlay_action", { step: 1, action: { type: "annotate", ...mark } });
  assert.deepEqual(overlayWin.received.map(item => item.kind), ["overlay_snapshot"]);
  event("annotation", { annotation: { shape: "circle", x: 30, y: 50, ttl_ms: 1200 } });
  t.mock.timers.tick(3000);
  assert.ok(overlayWin.visible, "a held drawing stays visible when a transient marker expires");

  mark.expires_at_epoch = Date.now() / 1000 + 4;
  event("overlay_snapshot", { step: 2, snapshot });
  event("auto_overlay", { item: { ttl_ms: 900 } });
  t.mock.timers.tick(2000);
  assert.ok(overlayWin.visible, "the drawing has two seconds remaining");
  t.mock.timers.tick(2500);
  assert.equal(overlayWin.visible, false);
  event("overlay_action", { step: 2, action: { type: "annotate", ...mark } });
  assert.equal(overlayWin.visible, false, "an action receipt cannot resurrect an expired scene");

  event("annotation", { annotation: { shape: "circle", x: 30, y: 50, ttl_ms: 5000 } });
  event("overlay_snapshot", { step: 3, snapshot: { screen: [1920, 1080], items: [] } });
  t.mock.timers.tick(2600);
  assert.ok(overlayWin.visible, "manual markers have an independent expiry");
  event("annotation_clear", {});
  assert.equal(overlayWin.visible, false);
});

test("Electron overlay handles snapshot-managed annotations and standalone overlay_action fallback", (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const { event, windows: { overlayWin } } = desktop();
  // Snapshot-managed agent annotation must not show a duplicate legacy marker.
  event("annotation", {
    annotation: { shape: "circle", x: 1, y: 1, ttl_ms: 4000 },
    snapshot_managed: true,
    expires_at: Date.now() / 1000 + 4,
  });
  assert.equal(overlayWin.received.length, 0);
  assert.equal(overlayWin.visible, false);

  // Defensive fallback when a daemon emits overlay_action without snapshots yet.
  event("overlay_action", {
    step: 1,
    action: { type: "annotate", shape: "circle", x: 10, y: 10, radius: 5, ttl_ms: 1000 },
    norm_action: { type: "annotate", shape: "circle", x: 100, y: 100, radius: 50 },
  });
  assert.equal(overlayWin.received.at(-1).kind, "overlay_action");
  assert.equal(overlayWin.visible, true);
  t.mock.timers.tick(1300);
  assert.equal(overlayWin.visible, false);
});


// ---------------------------------------------------------------------------
// Frosted-glass / rough-brush default style and pointer-move playback
// ---------------------------------------------------------------------------

test("explicit washes have a single alpha layer with no frosted backing", () => {
  const items = [
    { kind: "ink", tool: "pen", points: [[10, 20], [60, 30], [100, 80]] },
    { kind: "annotation", shape: "ellipse", x: 40, y: 30, to_x: 180, to_y: 90, rotation_degrees: 37 },
    { kind: "annotation", shape: "line", x: 40, y: 30, to_x: 180, to_y: 90 },
    { kind: "annotation", shape: "circle", x: 70, y: 30, radius: 15 },
    { kind: "annotation", shape: "polyline", points: [[10, 20], [60, 30], [100, 80]] },
  ];
  for (const item of items) {
    const ctx = renderItems([{ ...item, width: 12, color: "#1484c060" }]);
    const strokes = opsOf(ctx, "stroke");
    assert.equal(strokes.length, 1);
    assert.equal(strokes[0].strokeStyle, "rgba(20, 132, 192, 0.376)");
    assert.equal(opsOf(ctx, "fill").length, 0);
  }
});

test("a solid freehand brush lifts at the endpoint without tapering loops", () => {
  const pen = { kind: "ink", tool: "pen", color: "#c23131", width: 10 };
  for (const closed of [false, true]) {
    const points = [[10, 20], [100, 20], [180, 20]];
    if (closed) points.push(points[0]);
    const cores = opsOf(renderItems([{ ...pen, points }]), "stroke")
      .filter(op => op.strokeStyle === "rgba(194, 49, 49, 1)");
    assert.equal(cores.at(-1).lineWidth, 10);
    assert.equal(cores[0].lineWidth, closed ? 10 : 4);
    assert.ok(cores[0].path.some(p => p.type === "lineTo" && p.x === 180));
    assert.equal(cores.at(-1).path.some(p => p.type === "lineTo" && p.x === 180), closed);
  }
});

test("glass_brush is default, deterministic and adds frosted layers around core strokes", () => {
  assert.equal(DEFAULT_OVERLAY_STYLE, "glass_brush");
  const items = [
    { id: "ink1", kind: "ink", points: [[10, 20], [60, 30], [100, 80]], color: "#3b82f6", width: 8 },
    { id: "rect1", kind: "annotation", shape: "rect", x: 10, y: 40, to_x: 90, to_y: 80, color: "#22c55e", fill: "#22c55e55", width: 4 },
  ];
  const a = renderItems(items);
  const b = renderItems(items);
  assert.deepEqual(a.ops, b.ops, "glass brush rendering must be deterministic across frames");

  const classic = new FakeCtx();
  renderSnapshot(classic, { screen: [200, 100], items }, 200, 100, Date.now(), { clear: false, style: "classic" });
  assert.ok(a.ops.length > classic.ops.length + 10, "glass style draws extra frost/bristle/grain ops");

  // Solid core ink stroke stays exact and is drawn after the translucent layers.
  const coreIdx = a.ops.findIndex((op) => op.method === "stroke" && op.strokeStyle === "rgba(59, 130, 246, 1)" && op.lineWidth === 8);
  const frostIdx = a.ops.findIndex((op) => op.method === "stroke" && op.lineWidth > 8 && op.strokeStyle !== "rgba(59, 130, 246, 1)");
  assert.ok(coreIdx >= 0 && frostIdx >= 0 && frostIdx < coreIdx);
  assert.ok(opsOf(a, "stroke").some((op) => op.strokeStyle.startsWith("rgba(232, 242, 255")), "pale specular frost filament");
  assert.ok(opsOf(a, "fill").length > opsOf(classic, "fill").length, "grain and sheen dots");

  // Filled panel: translucent top sheen band is layered over the base fill.
  const baseFillIdx = a.ops.findIndex((op) => op.method === "fill" && op.fillStyle === "rgba(34, 197, 94, 0.333)");
  const sheenIdx = a.ops.findIndex((op) => op.method === "fill" &&
    op.fillStyle !== "rgba(34, 197, 94, 0.333)" && op.path.some((p) => p.type === "quadraticCurveTo"));
  assert.ok(baseFillIdx >= 0 && sheenIdx > baseFillIdx);
});

test("a sketch shows only the requested paint", () => {
  const marks = [
    { kind: "annotation", shape: "line", x: 10, y: 20, to_x: 90, to_y: 60 },
    { kind: "annotation", shape: "arrow", x: 10, y: 20, to_x: 90, to_y: 60 },
    { kind: "annotation", shape: "circle", x: 50, y: 50, radius: 30, fill: "#3b82f6" },
    { kind: "annotation", shape: "arc", x: 50, y: 50, radius: 30, start_degrees: 0, end_degrees: 160 },
    { kind: "annotation", shape: "ellipse", x: 10, y: 20, to_x: 90, to_y: 60 },
    { kind: "annotation", shape: "rect", x: 10, y: 20, to_x: 90, to_y: 60, fill: "#3b82f6" },
    { kind: "annotation", shape: "polyline", points: [[10, 20], [60, 30], [100, 80]] },
    { kind: "ink", tool: "pen", points: [[10, 20], [60, 30], [100, 80]] },
  ].map((mark, i) => ({ id: `m${i}`, color: "#3b82f6", width: 6, ...mark }));
  const paints = (mark) => new Set(renderItems([mark]).ops
    .filter((op) => op.method === "stroke" || op.method === "fill")
    .map((op) => op.method === "stroke" ? op.strokeStyle : op.fillStyle));
  for (const mark of marks) {
    assert.deepEqual([...paints({ ...mark, sketch: true })], ["rgba(59, 130, 246, 1)"], mark.shape ?? mark.kind);
    assert.ok(paints(mark).size > 2, "marks on controls keep their edge and frost");
  }
});

test("auto_overlay move visual renders a frosted glass cursor trail", () => {
  const now = 1_700_000_000_000;
  const visual = legacyVisualFromAutoOverlay({
    action_type: "move", x: 80, y: 60, from_x: 20, from_y: 30,
    norm: { x: 400, y: 600 }, label: "move cursor", ttl_ms: 1200,
  }, 100, 100, now);
  assert.equal(visual.kind, "move");
  assert.equal(visual.from_x, 20);
  assert.equal(visual.from_y, 30);
  assert.equal(visual.norm.x, 400);

  const ctx = new FakeCtx();
  renderSnapshot(ctx, { screen: [100, 100], items: [] }, 100, 100, now + 200, { clear: false, legacy: [visual] });
  assert.ok(findOp(ctx, "stroke", (op) => op.strokeStyle.startsWith("rgba(232, 242, 255")), "frosted lane/ring");
  assert.ok(findOp(ctx, "stroke", (op) => op.strokeStyle.startsWith("rgba(251, 191, 36")), "glass cursor rim");
  assert.ok(findOp(ctx, "fill", (op) => op.fillStyle === "rgba(248, 250, 252, 0.941)"), "cursor core dot");
  assert.ok(findOp(ctx, "fillText", (op) => op.text === "move cursor"), "inline label pill");

  const classic = new FakeCtx();
  renderSnapshot(classic, { screen: [100, 100], items: [] }, 100, 100, now + 200, { clear: false, legacy: [visual], style: "classic" });
  assert.ok(ctx.ops.length > classic.ops.length);
});

test("glass click/drag/scroll visuals keep semantic core ops and add glass layers", () => {
  const now = 1_700_000_000_000;
  const click = legacyVisualFromAutoOverlay({ action_type: "click", x: 50, y: 50, click_count: 2, ttl_ms: 1000 }, 100, 100, now);
  const drag = legacyVisualFromAutoOverlay({ action_type: "drag", x: 10, y: 10, to_x: 80, to_y: 60, ttl_ms: 1000 }, 100, 100, now);
  const scroll = legacyVisualFromAutoOverlay({ action_type: "scroll", x: 50, y: 50, norm: { amount: -1 }, ttl_ms: 1000 }, 100, 100, now);
  const ctx = new FakeCtx();
  renderSnapshot(ctx, { screen: [100, 100], items: [] }, 100, 100, now + 150, { clear: false, legacy: [click, drag, scroll] });
  assert.ok(findOp(ctx, "stroke", (op) => op.strokeStyle === "#38bdf8"));
  assert.ok(findOp(ctx, "stroke", (op) => op.strokeStyle === "#fbbf24"));
  assert.ok(findOp(ctx, "fill", (op) => op.fillStyle === "rgba(56, 189, 248, 0.32)"));
  assert.ok(opsOf(ctx, "stroke").length > 20);
});
