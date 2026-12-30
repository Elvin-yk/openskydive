/**
 * Renderer-agnostic overlay scene model and Canvas 2D drawing helpers.
 *
 * The Python OverlayEngine owns the authoritative overlay state. This module
 * mirrors its v2 snapshot rendering semantics (annotate shapes, ink, selection,
 * fill, text, bg and canvases) while remaining free of DOM creation so it can be
 * tested directly under `node --experimental-strip-types`.
 */

export type OverlayPoint = [number, number];

export interface OverlayCanvasInfo {
  id: string;
  title?: string;
  created_at?: number;
  active?: boolean;
  item_count?: number;
  [key: string]: unknown;
}

export interface OverlayItem {
  id?: string;
  kept?: boolean;
  group_id?: string;
  kind?: string;
  shape?: string;
  canvas_id?: string;
  tool?: string;
  mode?: string;
  op?: string;
  x?: number | null;
  y?: number | null;
  to_x?: number | null;
  to_y?: number | null;
  radius?: number | null;
  rotation_degrees?: number | null;
  start_degrees?: number | null;
  end_degrees?: number | null;
  points?: OverlayPoint[];
  text?: string | null;
  color?: string | null;
  fill?: string | null;
  stroke?: string | null;
  tint?: string | null;
  style?: string | null;
  font?: string | null;
  size?: number | null;
  width?: number | null;
  emphasized?: boolean;
  active?: boolean;
  closed?: boolean;
  /** Part of a free sketch: show only the requested paint, without a dark edge or frost. */
  sketch?: boolean;
  speed?: number | null;
  created_at?: number;
  expires_at?: number | null;
  expires_at_epoch?: number | null;
  [key: string]: unknown;
}

export interface OverlaySnapshot {
  screen: [number, number];
  active_canvas?: string;
  render_style?: OverlayRenderStyle;
  canvases?: OverlayCanvasInfo[];
  items: OverlayItem[];
  [key: string]: unknown;
}

export interface Rgba {
  r: number;
  g: number;
  b: number;
  a: number;
}

export interface OverlayMapper {
  screenW: number;
  screenH: number;
  canvasW: number;
  canvasH: number;
  scaleX: number;
  scaleY: number;
  scale: number;
  x: (value: number) => number;
  y: (value: number) => number;
  len: (value: number) => number;
  point: (value: OverlayPoint) => OverlayPoint;
}

export interface OverlayExpiryInfo {
  hasItems: boolean;
  activeCount: number;
  persistent: boolean;
  maxExpiresAtMs: number | null;
  hideAtMs: number | null;
}

export interface LegacyNormCoords {
  x?: number;
  y?: number;
  to_x?: number;
  to_y?: number;
  path?: OverlayPoint[];
  amount?: number;
  points?: OverlayPoint[];
  radius?: number;
  [key: string]: unknown;
}

export interface LegacyVisual {
  id: string;
  kind: "click" | "drag" | "scroll" | "move" | "annotation";
  shape?: string;
  item?: OverlayItem;
  norm?: LegacyNormCoords;
  x?: number;
  y?: number;
  to_x?: number;
  to_y?: number;
  from_x?: number;
  from_y?: number;
  path?: OverlayPoint[];
  count?: number;
  button?: string;
  screenW: number;
  screenH: number;
  label?: string;
  createdAtMs: number;
  expiresAtMs: number;
}

export type OverlayRenderStyle = "glass_brush" | "classic";
export const DEFAULT_OVERLAY_STYLE: OverlayRenderStyle = "glass_brush";

export interface RenderOptions {
  clear?: boolean;
  legacy?: LegacyVisual[];
  style?: OverlayRenderStyle;
  drag?: { group: string; x: number; y: number };
}

export interface OverlayScene {
  snapshot: OverlaySnapshot | null;
  items: OverlayItem[];
  legacy: LegacyVisual[];
}

export const ACCENT = "#fbbf24";
export const HALO = "#020617";
export const SELECTION_COLOR = "#38bdf8";

export const PEN_COLORS: Record<string, string> = {
  pen: "#fbbf24",
  pen2: "#ef4444",
  pen3: "#3b82f6",
  pen4: "#22c55e",
  pen5: "#a855f7",
  pen6: "#ec4899",
  pen7: "#f97316",
};

export const PEN_TOOLS = ["pen", "pen2", "pen3", "pen4", "pen5", "pen6", "pen7"];

export const TEXT_STYLE_SIZES: Record<string, number> = {
  largetitle: 34,
  title1: 28,
  title2: 24,
  title3: 20,
  headline: 22,
  body: 18,
  callout: 18,
  subheadline: 16,
  footnote: 13,
  caption1: 12,
  caption2: 11,
};

export const TEXT_BOLD_STYLES = new Set([
  "largetitle",
  "title1",
  "title2",
  "title3",
  "headline",
]);

const DEFAULT_FONT_SIZE = 18;
const DEFAULT_LABEL_SIZE = 16;
const DEFAULT_STROKE_WIDTH = 5;
const DEFAULT_PEN_WIDTH = 4;
const DEFAULT_BG_WIDTH = 8;
const DEFAULT_CIRCLE_RADIUS = 68;
const DEFAULT_RECT_WIDTH = 160;
const DEFAULT_RECT_HEIGHT = 80;
const DEFAULT_PLATTER_RADIUS = 14;
const DEFAULT_FONT_FAMILY = "\"Segoe UI\", -apple-system, BlinkMacSystemFont, Arial, sans-serif";

// Same basic CSS name table as the Python overlay engine, plus a few common
// aliases so model-provided colors render predictably in both clients.
const CSS_COLORS: Record<string, string> = {
  black: "#000000",
  white: "#ffffff",
  red: "#ff0000",
  green: "#008000",
  lime: "#00ff00",
  blue: "#0000ff",
  yellow: "#ffff00",
  cyan: "#00ffff",
  aqua: "#00ffff",
  magenta: "#ff00ff",
  fuchsia: "#ff00ff",
  gray: "#808080",
  grey: "#808080",
  silver: "#c0c0c0",
  maroon: "#800000",
  olive: "#808000",
  purple: "#800080",
  teal: "#008080",
  navy: "#000080",
  orange: "#ffa500",
  pink: "#ffc0cb",
  brown: "#a52a2a",
  gold: "#ffd700",
  limegreen: "#32cd32",
  skyblue: "#87ceeb",
  lightblue: "#add8e6",
  lightgreen: "#90ee90",
  darkred: "#8b0000",
  darkblue: "#00008b",
  darkgreen: "#006400",
  rebeccapurple: "#663399",
  indigo: "#4b0082",
  violet: "#ee82ee",
  coral: "#ff7f50",
  salmon: "#fa8072",
  turquoise: "#40e0d0",
  beige: "#f5f5dc",
  ivory: "#fffff0",
  khaki: "#f0e68c",
  plum: "#dda0dd",
  orchid: "#da70d6",
  tan: "#d2b48c",
  chocolate: "#d2691e",
  darkgray: "#a9a9a9",
  darkgrey: "#a9a9a9",
  lightgray: "#d3d3d3",
  lightgrey: "#d3d3d3",
  dimgray: "#696969",
  dimgrey: "#696969",
  crimson: "#dc143c",
  tomato: "#ff6347",
  royalblue: "#4169e1",
  steelblue: "#4682b4",
  seagreen: "#2e8b57",
  slategray: "#708090",
  slategrey: "#708090",
  whitesmoke: "#f5f5f5",
};

// ---------------------------------------------------------------------------
// Small validation helpers
// ---------------------------------------------------------------------------

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === "object" && !Array.isArray(value);
}

function asNumber(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

function asPoint(value: unknown): OverlayPoint | null {
  if (!Array.isArray(value) || value.length !== 2) return null;
  const x = asNumber(value[0]);
  const y = asNumber(value[1]);
  return x !== undefined && y !== undefined ? [x, y] : null;
}

function safeScreen(screen: unknown): [number, number] | null {
  if (!Array.isArray(screen) || screen.length !== 2) return null;
  const w = asNumber(screen[0]);
  const h = asNumber(screen[1]);
  return w !== undefined && h !== undefined && w > 0 && h > 0 ? [w, h] : null;
}

// ---------------------------------------------------------------------------
// Epochs and snapshot normalization
// ---------------------------------------------------------------------------

/**
 * Normalize an epoch timestamp to milliseconds.
 *
 * Python emits epoch seconds (`time.time()`), while JS uses epoch ms. Values
 * with magnitude below 1e11 are treated as seconds; this conversion is
 * idempotent for millisecond timestamps. Missing/invalid values become null.
 */
export function normalizeEpochMs(value: unknown): number | null {
  const num = asNumber(value);
  if (num === null || num === undefined) return null;
  return Math.abs(num) < 1e11 ? num * 1000 : num;
}

export function itemExpiresAtMs(item: OverlayItem): number | null {
  if (!("expires_at_epoch" in item)) return null;
  return normalizeEpochMs(item.expires_at_epoch);
}

function normalizeItem(raw: unknown): OverlayItem | null {
  if (!isRecord(raw)) return null;
  const out = { ...raw } as OverlayItem;
  for (const key of [
    "x", "y", "to_x", "to_y", "radius", "rotation_degrees", "start_degrees", "end_degrees",
    "size", "width", "created_at", "speed",
  ]) {
    if (!(key in out)) continue;
    const num = asNumber(out[key]);
    if (num === undefined) delete out[key];
    else out[key] = num;
  }
  if ("points" in out) {
    const rawPoints = Array.isArray(out.points) ? out.points : [];
    const points: OverlayPoint[] = [];
    for (const point of rawPoints) {
      const mapped = asPoint(point);
      if (mapped) points.push(mapped);
    }
    if (points.length) out.points = points;
    else delete out.points;
  }
  if ("expires_at_epoch" in out) {
    out.expires_at_epoch = normalizeEpochMs(out.expires_at_epoch);
  }
  if (out.id !== undefined && out.id !== null) out.id = String(out.id);
  if (out.kind !== undefined && out.kind !== null) out.kind = String(out.kind);
  if (out.shape !== undefined && out.shape !== null) out.shape = String(out.shape);
  if (out.kind === undefined && typeof out.shape === "string") out.kind = "annotation";
  for (const key of ["color", "fill", "stroke", "tint"] as const) {
    if (!(key in out)) continue;
    if (typeof out[key] !== "string") out[key] = null;
  }
  if ("text" in out && out.text !== null && out.text !== undefined) {
    out.text = typeof out.text === "string" ? out.text : String(out.text);
  }
  if ("emphasized" in out) out.emphasized = Boolean(out.emphasized);
  return out;
}

export function normalizeSnapshot(raw: unknown): OverlaySnapshot | null {
  if (!isRecord(raw)) return null;
  const screen = safeScreen(raw.screen);
  if (!screen) return null;
  const rawItems = Array.isArray(raw.items) ? raw.items : [];
  const items: OverlayItem[] = [];
  for (const item of rawItems) {
    const normalized = normalizeItem(item);
    if (normalized) items.push(normalized);
  }
  const canvases: OverlayCanvasInfo[] = [];
  if (Array.isArray(raw.canvases)) {
    for (const canvas of raw.canvases) {
      if (!isRecord(canvas)) continue;
      const id = canvas.id !== undefined && canvas.id !== null ? String(canvas.id) : "";
      canvases.push({ ...canvas, id } as OverlayCanvasInfo);
    }
  }
  return {
    ...raw,
    screen,
    active_canvas: typeof raw.active_canvas === "string" ? raw.active_canvas : "default",
    ...(raw.render_style === "classic" || raw.render_style === "glass_brush" ? { render_style: raw.render_style } : {}),
    canvases,
    items,
  } as OverlaySnapshot;
}

/** Filter a normalized scene without copying its point arrays on each refresh. */
export function activeSnapshotItems(snapshot: OverlaySnapshot | null | undefined, nowMs = Date.now()): OverlayItem[] {
  if (!snapshot) return [];
  return snapshot.items.filter((item) => {
    const expiresAt = itemExpiresAtMs(item);
    return expiresAt === null || expiresAt > nowMs;
  });
}

const MAX_REVEAL_MS = 120;

/**
 * Preserve paint order when several validated marks arrive before one refresh.
 * Only retain the newest normalized scene. A pending count can reveal a prefix
 * of that scene, so a removed or replaced mark never comes back from a queue.
 */
export class OverlayPaintSequence {
  snapshot: OverlaySnapshot | null = null;
  private step?: number;
  private pending = 0;
  private deadline = 0;

  update(next: OverlaySnapshot | null, step: number | undefined, nowMs: number) {
    const prev = this.snapshot;
    const prevStep = this.step;
    this.snapshot = next;
    this.step = step;
    const last = next?.items.at(-1);
    if (!next || !last?.id || !Number.isSafeInteger(step) || next.render_style === "classic") {
      this.pending = 0;
      return;
    }
    const consecutive = prevStep !== undefined && step === prevStep + 1;
    const sameSurface = prev && prev.active_canvas === next.active_canvas
      && prev.render_style === next.render_style
      && prev.screen[0] === next.screen[0] && prev.screen[1] === next.screen[1];
    const samePrefix = sameSurface && prev.items.every((item, i) => item.id && item.id === next.items[i]?.id);
    // Finishing the drawing gives the same marks a common expiry, sometimes
    // before the first paint. Keep the reveal only while there is time for it.
    if (this.pending && samePrefix && (consecutive || step === prevStep)
        && next.items.length === prev.items.length && prev.items.at(-1)?.expires_at_epoch === null
        && (itemExpiresAtMs(last) ?? 0) > this.deadline) return;

    const held = last.expires_at_epoch === null && !last.text && (last.kind === "annotation"
      || (last.kind === "ink" && PEN_TOOLS.includes(last.tool ?? "")));
    const appended = consecutive && samePrefix && next.items.length === prev.items.length + 1;
    if (!held || (!appended && next.items.length !== 1)) {
      this.pending = 0;
      return;
    }
    if (!appended || !this.pending) this.deadline = nowMs + MAX_REVEAL_MS;
    this.pending = appended ? Math.min(8, this.pending + 1) : 1;
  }

  frame(nowMs: number, immediate = false): OverlaySnapshot | null {
    if (this.snapshot && !immediate && this.pending > 1 && nowMs < this.deadline) {
      this.pending -= 1;
      return { ...this.snapshot, items: this.snapshot.items.slice(0, -this.pending) };
    }
    this.pending = 0;
    return this.snapshot;
  }
}

export function snapshotExpiryInfo(snapshot: OverlaySnapshot | null | undefined, nowMs = Date.now()): OverlayExpiryInfo {
  const normalized = snapshot ? normalizeSnapshot(snapshot) : null;
  if (!normalized) {
    return { hasItems: false, activeCount: 0, persistent: false, maxExpiresAtMs: null, hideAtMs: null };
  }
  let activeCount = 0;
  let persistent = false;
  let maxExpiresAtMs: number | null = null;
  for (const item of normalized.items) {
    const expiresAt = itemExpiresAtMs(item);
    if (expiresAt === null) {
      activeCount += 1;
      persistent = true;
      continue;
    }
    if (expiresAt <= nowMs) continue;
    activeCount += 1;
    if (maxExpiresAtMs === null || expiresAt > maxExpiresAtMs) maxExpiresAtMs = expiresAt;
  }
  const hasItems = activeCount > 0;
  return {
    hasItems,
    activeCount,
    persistent,
    maxExpiresAtMs,
    hideAtMs: hasItems && !persistent ? maxExpiresAtMs : null,
  };
}

// ---------------------------------------------------------------------------
// Colors
// ---------------------------------------------------------------------------

function clampChannel(value: number): number {
  return Math.max(0, Math.min(255, Math.round(value)));
}

export function parseColorOrNull(value: unknown): Rgba | null {
  if (typeof value !== "string") return null;
  const text = value.trim();
  if (!text) return null;
  const low = text.toLowerCase();
  if (low === "transparent") return { r: 0, g: 0, b: 0, a: 0 };
  if (text.startsWith("#")) {
    const hex = text.slice(1);
    if (!/^[0-9a-fA-F]+$/.test(hex)) return null;
    if (hex.length === 3 || hex.length === 4) {
      const r = parseInt(hex[0] + hex[0], 16);
      const g = parseInt(hex[1] + hex[1], 16);
      const b = parseInt(hex[2] + hex[2], 16);
      const a = hex.length === 4 ? parseInt(hex[3] + hex[3], 16) : 255;
      return { r, g, b, a };
    }
    if (hex.length === 6 || hex.length === 8) {
      const r = parseInt(hex.slice(0, 2), 16);
      const g = parseInt(hex.slice(2, 4), 16);
      const b = parseInt(hex.slice(4, 6), 16);
      const a = hex.length === 8 ? parseInt(hex.slice(6, 8), 16) : 255;
      return { r, g, b, a };
    }
    return null;
  }
  const named = CSS_COLORS[low];
  return named ? parseColorOrNull(named) : null;
}

export function parseColor(value: unknown, fallback = ACCENT): Rgba {
  return parseColorOrNull(value) ?? parseColorOrNull(fallback) ?? { r: 251, g: 191, b: 36, a: 255 };
}

export function rgbaColor(color: Rgba, alphaOverride?: number): string {
  const a = alphaOverride !== undefined ? alphaOverride : color.a;
  const clamped = Math.max(0, Math.min(255, a));
  const alpha = clamped >= 255 ? 1 : clamped <= 0 ? 0 : Number((clamped / 255).toFixed(3));
  return `rgba(${clampChannel(color.r)}, ${clampChannel(color.g)}, ${clampChannel(color.b)}, ${alpha})`;
}

export function cssColor(value: unknown, fallback = ACCENT): string {
  return rgbaColor(parseColor(value, fallback));
}

// ---------------------------------------------------------------------------
// Coordinate mapping
// ---------------------------------------------------------------------------

export function createOverlayMapper(
  screen: unknown,
  canvasWidth: number,
  canvasHeight: number,
): OverlayMapper {
  const canvasW = Number.isFinite(canvasWidth) && canvasWidth > 0 ? canvasWidth : 0;
  const canvasH = Number.isFinite(canvasHeight) && canvasHeight > 0 ? canvasHeight : 0;
  const src = safeScreen(screen);
  const screenW = src ? src[0] : canvasW > 0 ? canvasW : 1;
  const screenH = src ? src[1] : canvasH > 0 ? canvasH : 1;
  const scaleX = canvasW / screenW;
  const scaleY = canvasH / screenH;
  const scale = Math.max(0, Math.min(scaleX, scaleY));
  return {
    screenW,
    screenH,
    canvasW,
    canvasH,
    scaleX,
    scaleY,
    scale,
    x: (value: number) => value * scaleX,
    y: (value: number) => value * scaleY,
    len: (value: number) => value * scale,
    point: (value: OverlayPoint): OverlayPoint => [value[0] * scaleX, value[1] * scaleY],
  };
}

export function normToScreen(value: number, extent: number): number {
  return (value / 1000) * Math.max(0, extent - 1);
}

// ---------------------------------------------------------------------------
// Legacy event conversion (auto_overlay / annotation / overlay_action fallback)
// ---------------------------------------------------------------------------

function legacyPoints(points: unknown, screenW: number, screenH: number, normed: boolean): OverlayPoint[] {
  if (!Array.isArray(points)) return [];
  const out: OverlayPoint[] = [];
  for (const item of points) {
    const point = asPoint(item);
    if (!point) continue;
    if (normed) out.push([normToScreen(point[0], screenW), normToScreen(point[1], screenH)]);
    else out.push(point);
  }
  return out;
}

export function legacyAnnotationItem(annotation: unknown, screenW: number, screenH: number): OverlayItem {
  const src = isRecord(annotation) ? annotation : {};
  const norm = isRecord(src.norm) ? src.norm : {};
  const coord = (normKey: string, pxKey: string, extent: number): number | undefined => {
    const normValue = asNumber(norm[normKey]);
    if (normValue !== undefined) return normToScreen(normValue, extent);
    return asNumber(src[pxKey]);
  };
  const out = { ...src } as OverlayItem;
  delete out.norm;
  out.kind = "annotation";
  const rawShape = typeof src.shape === "string" && src.shape ? src.shape : "circle";
  out.shape = rawShape === "box" ? "rect" : rawShape;

  const x = coord("x", "x", screenW);
  const y = coord("y", "y", screenH);
  const toX = coord("to_x", "to_x", screenW);
  const toY = coord("to_y", "to_y", screenH);
  if (x === undefined) delete out.x; else out.x = x;
  if (y === undefined) delete out.y; else out.y = y;
  if (toX === undefined) delete out.to_x; else out.to_x = toX;
  if (toY === undefined) delete out.to_y; else out.to_y = toY;

  const normRadius = asNumber(norm.radius);
  const explicitRadius = asNumber(src.radius);
  if (explicitRadius !== undefined) out.radius = explicitRadius;
  else if (normRadius !== undefined) out.radius = normToScreen(normRadius, screenW);
  else delete out.radius;

  const normPoints = legacyPoints(norm.points, screenW, screenH, true);
  const pixelPoints = legacyPoints(src.points, screenW, screenH, false);
  if (normPoints.length) out.points = normPoints;
  else if (pixelPoints.length) out.points = pixelPoints;
  else delete out.points;

  return out;
}

export interface LegacyAnnotationOptions {
  id?: string;
  nowMs?: number;
  expiresAtMs?: number;
}

export function legacyVisualFromAnnotation(
  annotation: unknown,
  screenW: number,
  screenH: number,
  options: LegacyAnnotationOptions = {},
): LegacyVisual {
  const src = isRecord(annotation) ? annotation : {};
  const now = asNumber(options.nowMs) ?? Date.now();
  const ttl = Math.max(500, asNumber(src.ttl_ms) ?? 4000);
  const expiresAtMs = asNumber(options.expiresAtMs) ?? now + ttl;
  const item = legacyAnnotationItem(src, screenW, screenH);
  return {
    id: options.id ?? `ann-${now}`,
    kind: "annotation",
    item,
    screenW,
    screenH,
    createdAtMs: now,
    expiresAtMs,
  };
}

export function legacyVisualFromAutoOverlay(
  item: unknown,
  screenW: number,
  screenH: number,
  nowMs = Date.now(),
): LegacyVisual {
  const src = isRecord(item) ? item : {};
  const now = asNumber(nowMs) ?? Date.now();
  const ttl = Math.max(500, asNumber(src.ttl_ms) ?? 1400);
  const actionType = typeof src.action_type === "string" ? src.action_type : "click";
  const kind: LegacyVisual["kind"] =
    actionType === "drag" ? "drag"
      : actionType === "scroll" ? "scroll"
        : actionType === "move" || actionType === "mouse_move" || actionType === "mousemove" ? "move"
          : "click";
  const label = typeof src.label === "string" ? src.label : undefined;
  const norm = isRecord(src.norm) ? (src.norm as LegacyNormCoords) : undefined;
  const rawPath = Array.isArray(src.path) ? src.path : norm && Array.isArray(norm.path) ? norm.path : undefined;
  const path: OverlayPoint[] | undefined = rawPath
    ? legacyPoints(rawPath, screenW, screenH, rawPath === norm?.path)
    : undefined;
  return {
    id: `ao-${now}`,
    kind,
    shape: typeof src.shape === "string" ? src.shape : "circle",
    item: undefined,
    norm,
    x: asNumber(src.x),
    y: asNumber(src.y),
    to_x: asNumber(src.to_x),
    to_y: asNumber(src.to_y),
    from_x: asNumber(src.from_x),
    from_y: asNumber(src.from_y),
    path: path && path.length ? path : undefined,
    count: asNumber(src.click_count) ?? asNumber(src.count),
    button: typeof src.button === "string" ? src.button : undefined,
    screenW,
    screenH,
    label,
    createdAtMs: now,
    expiresAtMs: now + ttl,
  };
}

export function legacyVisualFromOverlayAction(
  payload: unknown,
  screenW: number,
  screenH: number,
  nowMs = Date.now(),
): LegacyVisual | null {
  if (!isRecord(payload)) return null;
  const action = isRecord(payload.action) ? payload.action : {};
  const norm = isRecord(payload.norm_action) ? payload.norm_action : {};
  const type = String(action.type || norm.type || "");
  if (!type) return null;
  const now = asNumber(nowMs) ?? Date.now();
  const step = asNumber(payload.step) ?? 0;
  const ttl = Math.max(500, asNumber(action.ttl_ms) ?? asNumber(norm.ttl_ms) ?? 4000);
  const id = `act-${step}-${Math.round(now)}`;
  const coord = (key: string, extent: number): number | undefined => {
    const normValue = asNumber(norm[key]);
    if (normValue !== undefined) return normToScreen(normValue, extent);
    return asNumber(action[key]);
  };
  const points = (): OverlayPoint[] | undefined => {
    const normPoints = legacyPoints(norm.points, screenW, screenH, true);
    if (normPoints.length) return normPoints;
    const pixelPoints = legacyPoints(action.points, screenW, screenH, false);
    return pixelPoints.length ? pixelPoints : undefined;
  };
  const radius = (): number | undefined => {
    const normRadius = asNumber(norm.radius);
    if (normRadius !== undefined) return normToScreen(normRadius, screenW);
    return asNumber(action.radius);
  };
  const pick = (key: string): unknown => {
    const fromAction = action[key];
    if (fromAction !== undefined && fromAction !== null) return fromAction;
    const fromNorm = norm[key];
    return fromNorm !== undefined && fromNorm !== null ? fromNorm : undefined;
  };
  const color = (fallback: string): string => {
    const value = pick("color");
    return typeof value === "string" ? value : fallback;
  };
  const base = {
    id,
    screenW,
    screenH,
    createdAtMs: now,
    expiresAtMs: now + ttl,
  };

  if (type === "annotate") {
    const rawShape = typeof action.shape === "string" && action.shape
      ? action.shape
      : typeof norm.shape === "string" && norm.shape ? norm.shape : "circle";
    const item: OverlayItem = {
      id: typeof action.id === "string" ? action.id : typeof norm.id === "string" ? norm.id : undefined,
      kind: "annotation",
      shape: rawShape === "box" ? "rect" : rawShape,
    };
    const x = coord("x", screenW);
    const y = coord("y", screenH);
    const toX = coord("to_x", screenW);
    const toY = coord("to_y", screenH);
    if (x !== undefined) item.x = x;
    if (y !== undefined) item.y = y;
    if (toX !== undefined) item.to_x = toX;
    if (toY !== undefined) item.to_y = toY;
    const r = radius();
    if (r !== undefined) item.radius = r;
    const pts = points();
    if (pts) item.points = pts;
    for (const key of [
      "text", "color", "fill", "stroke", "tint", "style", "font",
      "size", "width", "emphasized",
    ]) {
      const value = pick(key);
      if (value !== undefined) (item as Record<string, unknown>)[key] = value;
    }
    return { ...base, kind: "annotation", item };
  }

  if (type === "ink") {
    let tool = String(action.tool || norm.tool || "pen");
    if (tool === "pen1") tool = "pen";
    const op = String(action.op || norm.op || "");
    if (tool === "text1") {
      const x = coord("x", screenW);
      const y = coord("y", screenH);
      const text = pick("text");
      if (x === undefined || y === undefined || typeof text !== "string" || !text) return null;
      const item: OverlayItem = {
        kind: "text",
        tool,
        x,
        y,
        text,
        color: color(ACCENT),
        size: asNumber(pick("size")) ?? DEFAULT_FONT_SIZE,
      };
      return { ...base, kind: "annotation", item };
    }
    if (tool === "bg") {
      if (op !== "on") return null;
      return {
        ...base,
        kind: "annotation",
        item: { kind: "bg", mode: "tint", op: "on", color: color(ACCENT) },
      };
    }
    if (tool === "selection") {
      if (op !== "select") return null;
      const pts = points();
      if (!pts || pts.length < 3) return null;
      return {
        ...base,
        kind: "annotation",
        item: { kind: "selection", tool, points: pts, color: SELECTION_COLOR, fill: null, width: 2 },
      };
    }
    if (PEN_TOOLS.includes(tool)) {
      const pts = points();
      if (!pts || !pts.length) return null;
      const item: OverlayItem = {
        kind: "ink",
        tool,
        points: pts,
        color: color(PEN_COLORS[tool] ?? ACCENT),
        width: asNumber(pick("width")) ?? DEFAULT_PEN_WIDTH,
      };
      return { ...base, kind: "annotation", item };
    }
    return null;
  }

  return null;
}

export function pruneLegacyVisuals(visuals: LegacyVisual[] | undefined, nowMs = Date.now()): LegacyVisual[] {
  if (!Array.isArray(visuals)) return [];
  return visuals.filter((visual) => Boolean(visual) && visual.expiresAtMs > nowMs);
}

export function composeOverlayScene(
  snapshot: unknown,
  legacy: LegacyVisual[] | undefined,
  nowMs = Date.now(),
): OverlayScene {
  const normalized = normalizeSnapshot(snapshot);
  const items = normalized ? activeSnapshotItems(normalized, nowMs) : [];
  return {
    snapshot: normalized,
    items,
    legacy: pruneLegacyVisuals(legacy, nowMs),
  };
}

// ---------------------------------------------------------------------------
// Canvas 2D drawing helpers
// ---------------------------------------------------------------------------

interface Box {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

function normalizeBox(xa: number, ya: number, xb: number, yb: number): Box {
  let x0 = Math.min(xa, xb);
  let x1 = Math.max(xa, xb);
  let y0 = Math.min(ya, yb);
  let y1 = Math.max(ya, yb);
  if (x1 <= x0) x1 = x0 + 1;
  if (y1 <= y0) y1 = y0 + 1;
  return { x0, y0, x1, y1 };
}

function roundedRectPath(ctx: CanvasRenderingContext2D, box: Box, radius: number): void {
  const w = Math.max(0, box.x1 - box.x0);
  const h = Math.max(0, box.y1 - box.y0);
  const r = Math.max(0, Math.min(radius, w / 2, h / 2));
  ctx.beginPath();
  if (w <= 0 || h <= 0) return;
  ctx.moveTo(box.x0 + r, box.y0);
  ctx.lineTo(box.x1 - r, box.y0);
  ctx.quadraticCurveTo(box.x1, box.y0, box.x1, box.y0 + r);
  ctx.lineTo(box.x1, box.y1 - r);
  ctx.quadraticCurveTo(box.x1, box.y1, box.x1 - r, box.y1);
  ctx.lineTo(box.x0 + r, box.y1);
  ctx.quadraticCurveTo(box.x0, box.y1, box.x0, box.y1 - r);
  ctx.lineTo(box.x0, box.y0 + r);
  ctx.quadraticCurveTo(box.x0, box.y0, box.x0 + r, box.y0);
  ctx.closePath();
}

function drawRoundedBox(
  ctx: CanvasRenderingContext2D,
  box: Box,
  radius: number,
  style: { fill?: Rgba; stroke?: Rgba; strokeWidth?: number },
): void {
  if (style.fill) {
    roundedRectPath(ctx, box, radius);
    ctx.fillStyle = rgbaColor(style.fill);
    ctx.fill();
  }
  if (style.stroke) {
    const minDim = Math.min(box.x1 - box.x0, box.y1 - box.y0);
    const maxWidth = Math.max(1, minDim / 2);
    const width = Math.max(1, Math.min(style.strokeWidth ?? 1, maxWidth));
    roundedRectPath(ctx, box, radius);
    ctx.strokeStyle = rgbaColor(style.stroke);
    ctx.lineWidth = width;
    ctx.stroke();
  }
}

function drawDot(ctx: CanvasRenderingContext2D, x: number, y: number, radius: number, color: Rgba): void {
  ctx.beginPath();
  ctx.arc(x, y, Math.max(0.5, radius), 0, Math.PI * 2);
  ctx.fillStyle = rgbaColor(color);
  ctx.fill();
}

function strokeArc(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  radius: number,
  color: Rgba,
  width: number,
  startRadians = 0,
  endRadians = Math.PI * 2,
): void {
  if (!(radius > 0)) return;
  ctx.beginPath();
  ctx.arc(cx, cy, radius, startRadians, endRadians, false);
  ctx.strokeStyle = rgbaColor(color);
  ctx.lineWidth = Math.max(0.5, width);
  ctx.lineCap = "butt";
  ctx.stroke();
}

function fillPolygon(ctx: CanvasRenderingContext2D, points: OverlayPoint[], color: Rgba): void {
  if (points.length < 3) return;
  ctx.beginPath();
  ctx.moveTo(points[0][0], points[0][1]);
  for (let i = 1; i < points.length; i += 1) {
    ctx.lineTo(points[i][0], points[i][1]);
  }
  ctx.closePath();
  ctx.fillStyle = rgbaColor(color);
  ctx.fill();
}

function strokePolyline(
  ctx: CanvasRenderingContext2D,
  points: OverlayPoint[],
  color: Rgba,
  width: number,
  options: {
    closed?: boolean;
    lineCap?: CanvasLineCap;
    lineJoin?: CanvasLineJoin;
    dash?: number[];
  } = {},
): void {
  if (!points.length) return;
  const lineWidth = Math.max(0.5, width);
  if (points.length === 1) {
    drawDot(ctx, points[0][0], points[0][1], lineWidth / 2, color);
    return;
  }
  let hasLength = false;
  for (let i = 1; i < points.length; i += 1) {
    if (Math.hypot(points[i][0] - points[i - 1][0], points[i][1] - points[i - 1][1]) > 1e-6) {
      hasLength = true;
      break;
    }
  }
  if (!hasLength && !options.closed) {
    drawDot(ctx, points[0][0], points[0][1], lineWidth / 2, color);
    return;
  }
  ctx.save();
  ctx.beginPath();
  ctx.moveTo(points[0][0], points[0][1]);
  for (let i = 1; i < points.length; i += 1) {
    ctx.lineTo(points[i][0], points[i][1]);
  }
  if (options.closed) ctx.closePath();
  ctx.strokeStyle = rgbaColor(color);
  ctx.lineWidth = lineWidth;
  ctx.lineJoin = options.lineJoin ?? "round";
  ctx.lineCap = options.lineCap ?? "round";
  if (options.dash && options.dash.length && typeof ctx.setLineDash === "function") {
    ctx.setLineDash(options.dash);
  }
  ctx.stroke();
  if (options.dash && options.dash.length && typeof ctx.setLineDash === "function") {
    ctx.setLineDash([]);
  }
  ctx.restore();
}

// ---------------------------------------------------------------------------
// Frosted-glass / rough-brush decoration (default ``glass_brush`` style)
// ---------------------------------------------------------------------------
//
// The core geometry, colors and widths stay exactly as rendered before; these
// helpers add the default material treatment around core strokes: a milky
// glass halo, a translucent glass body, deterministic dry-brush bristles, a
// pale specular filament and grain speckles. Randomness is seeded from the
// item so repeated animation frames are identical (no flicker).

const FROST_TINT: Rgba = { r: 232, g: 242, b: 255, a: 255 };
const WHITE: Rgba = { r: 255, g: 255, b: 255, a: 255 };

function fnv1aSeed(parts: unknown[]): number {
  let h = 2166136261 >>> 0;
  const text = parts
    .map((part) => (part === undefined || part === null ? "" : String(part)))
    .join("|");
  for (let i = 0; i < text.length; i += 1) {
    h ^= text.charCodeAt(i);
    h = Math.imul(h, 16777619) >>> 0;
  }
  return h >>> 0;
}

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function withAlpha(color: Rgba, alpha: number): Rgba {
  return { r: color.r, g: color.g, b: color.b, a: clampChannel(alpha) };
}

function mixColor(a: Rgba, b: Rgba, t: number): Rgba {
  const u = Math.max(0, Math.min(1, t));
  return {
    r: clampChannel(a.r * (1 - u) + b.r * u),
    g: clampChannel(a.g * (1 - u) + b.g * u),
    b: clampChannel(a.b * (1 - u) + b.b * u),
    a: clampChannel(a.a * (1 - u) + b.a * u),
  };
}

function itemSeed(item: OverlayItem, salt = ""): number {
  const pts = Array.isArray(item.points) ? item.points : [];
  const ptsKey = pts
    .slice(0, 8)
    .map((p) => `${Number(p[0]).toFixed(1)},${Number(p[1]).toFixed(1)}`)
    .join(";");
  return fnv1aSeed([
    salt, item.id, item.kind, item.shape, item.tool, item.color, item.fill, item.stroke,
    item.x, item.y, item.to_x, item.to_y, item.radius, item.width, ptsKey,
  ]);
}

function polylineLength(points: OverlayPoint[], closed = false): number {
  if (points.length < 2) return 0;
  let total = 0;
  for (let i = 0; i < points.length - 1; i += 1) {
    total += Math.hypot(points[i + 1][0] - points[i][0], points[i + 1][1] - points[i][1]);
  }
  if (closed) {
    total += Math.hypot(points[0][0] - points[points.length - 1][0], points[0][1] - points[points.length - 1][1]);
  }
  return total;
}

function samplePolyline(points: OverlayPoint[], count: number, closed = false): OverlayPoint[] {
  const n = Math.max(1, Math.floor(count));
  if (!points.length) return [];
  if (points.length === 1) return Array.from({ length: n }, () => [points[0][0], points[0][1]] as OverlayPoint);
  const loop = closed ? [...points, points[0]] : points;
  const total = polylineLength(points, closed);
  if (total <= 1e-9) return Array.from({ length: n }, () => [points[0][0], points[0][1]] as OverlayPoint);
  const out: OverlayPoint[] = [];
  for (let k = 0; k < n; k += 1) {
    const target = total * ((k + 0.5) / n);
    let acc = 0;
    let placed = false;
    for (let i = 0; i < loop.length - 1; i += 1) {
      const ax = loop[i][0];
      const ay = loop[i][1];
      const bx = loop[i + 1][0];
      const by = loop[i + 1][1];
      const seg = Math.hypot(bx - ax, by - ay);
      if (seg <= 0) continue;
      if (acc + seg >= target) {
        const t = (target - acc) / seg;
        out.push([ax + (bx - ax) * t, ay + (by - ay) * t]);
        placed = true;
        break;
      }
      acc += seg;
    }
    if (!placed) out.push([loop[loop.length - 1][0], loop[loop.length - 1][1]]);
  }
  return out;
}

function offsetPolyline(
  points: OverlayPoint[],
  offset: number,
  closed: boolean,
  rng: () => number,
  wobble = 0,
): OverlayPoint[] {
  const n = points.length;
  if (!n) return [];
  const out: OverlayPoint[] = [];
  for (let i = 0; i < n; i += 1) {
    const prev = closed ? points[(i - 1 + n) % n] : points[Math.max(0, i - 1)];
    const next = closed ? points[(i + 1) % n] : points[Math.min(n - 1, i + 1)];
    const tx = next[0] - prev[0];
    const ty = next[1] - prev[1];
    const mag = Math.hypot(tx, ty);
    const nx = mag > 1e-9 ? -ty / mag : 0;
    const ny = mag > 1e-9 ? tx / mag : 1;
    let off = offset;
    if (wobble > 0) off += (rng() * 2 - 1) * wobble;
    out.push([points[i][0] + nx * off, points[i][1] + ny * off]);
  }
  return out;
}

function circlePoints(
  cx: number,
  cy: number,
  radius: number,
  startRadians = 0,
  endRadians = Math.PI * 2,
  steps = 56,
): OverlayPoint[] {
  const n = Math.max(2, Math.floor(steps));
  const span = endRadians - startRadians;
  const out: OverlayPoint[] = [];
  for (let i = 0; i <= n; i += 1) {
    const ang = startRadians + span * (i / n);
    out.push([cx + radius * Math.cos(ang), cy + radius * Math.sin(ang)]);
  }
  return out;
}

function roundedBoxPoints(box: Box, radius: number, perCorner = 5): OverlayPoint[] {
  const w = box.x1 - box.x0;
  const h = box.y1 - box.y0;
  const r = Math.max(0, Math.min(radius, w / 2, h / 2));
  if (r <= 0.5) {
    return [[box.x0, box.y0], [box.x1, box.y0], [box.x1, box.y1], [box.x0, box.y1]];
  }
  const n = Math.max(1, Math.floor(perCorner));
  const corners: Array<[number, number, number, number]> = [
    [box.x0 + r, box.y0 + r, Math.PI, Math.PI * 1.5],
    [box.x1 - r, box.y0 + r, Math.PI * 1.5, Math.PI * 2],
    [box.x1 - r, box.y1 - r, 0, Math.PI * 0.5],
    [box.x0 + r, box.y1 - r, Math.PI * 0.5, Math.PI],
  ];
  const pts: OverlayPoint[] = [];
  for (const [cx, cy, start, end] of corners) {
    for (let i = 0; i <= n; i += 1) {
      const ang = start + (end - start) * (i / n);
      pts.push([cx + r * Math.cos(ang), cy + r * Math.sin(ang)]);
    }
  }
  return pts;
}

function drawRoughPolyline(
  ctx: CanvasRenderingContext2D,
  points: OverlayPoint[],
  color: Rgba,
  width: number,
  options: { closed?: boolean; skip?: number; lineCap?: CanvasLineCap; lineJoin?: CanvasLineJoin },
  rng: () => number,
): void {
  if (!points.length) return;
  const seq = options.closed && points.length > 1 ? [...points, points[0]] : [...points];
  if (seq.length < 2) {
    strokePolyline(ctx, seq, color, width, { lineCap: options.lineCap ?? "round", lineJoin: options.lineJoin ?? "round" });
    return;
  }
  const skip = options.skip ?? 0.22;
  let run: OverlayPoint[] = [];
  const flush = () => {
    if (run.length >= 2) {
      strokePolyline(ctx, run, color, width, {
        lineCap: options.lineCap ?? "round",
        lineJoin: options.lineJoin ?? "round",
      });
    }
    run = [];
  };
  for (let i = 0; i < seq.length - 1; i += 1) {
    if (rng() < skip) {
      flush();
    } else {
      if (!run.length) run.push(seq[i]);
      run.push(seq[i + 1]);
    }
  }
  flush();
}

function drawGlassBrushPath(
  ctx: CanvasRenderingContext2D,
  rawPoints: OverlayPoint[],
  color: Rgba,
  width: number,
  seed: number,
  options: { closed?: boolean } = {},
): void {
  if (!rawPoints.length) return;
  const closed = Boolean(options.closed);
  const points: OverlayPoint[] = rawPoints.map((p) => [p[0], p[1]]);
  const w = Math.max(1, width);
  const rng = mulberry32(seed);
  const alphaScale = Math.max(0.25, Math.min(1, color.a / 255));
  const frost = mixColor(color, FROST_TINT, 0.64);
  const body = mixColor(color, FROST_TINT, 0.46);
  const length = polylineLength(points, closed);
  if (points.length === 1 || length <= 1e-6) {
    const [x, y] = points[0];
    const r = Math.max(1, w / 2);
    for (const [grow, alpha] of [[Math.max(6, w * 1.2), 34], [Math.max(2.5, w * 0.45), 62]] as Array<[number, number]>) {
      drawDot(ctx, x, y, r + grow, withAlpha(frost, alpha * alphaScale));
    }
    drawDot(ctx, x, y, r + 1, withAlpha(body, Math.min(205, Math.max(110, color.a * 0.75))));
    for (let i = 0; i < 3; i += 1) {
      const gx = x + (rng() * 2 - 1) * (w * 1.6 + 3);
      const gy = y + (rng() * 2 - 1) * (w * 1.6 + 3);
      const gr = 0.6 + rng() * 1.1;
      drawDot(ctx, gx, gy, gr, withAlpha(mixColor(color, FROST_TINT, 0.25 + rng() * 0.35), (90 + rng() * 80) * alphaScale));
    }
    return;
  }
  // 1. Milky frosted-glass diffusion.
  strokePolyline(ctx, points, withAlpha(frost, 34 * alphaScale), w + Math.max(11, w * 2.5), {
    closed, lineCap: "round", lineJoin: "round",
  });
  strokePolyline(ctx, points, withAlpha(frost, 60 * alphaScale), w + Math.max(4.5, w * 1.1), {
    closed, lineCap: "round", lineJoin: "round",
  });
  // 2. Translucent tinted glass body (covers the dark halo already drawn).
  strokePolyline(ctx, points, withAlpha(body, Math.min(200, Math.max(115, color.a * 0.45 + 52))), w + Math.max(4.6, w * 0.55), {
    closed, lineCap: "round", lineJoin: "round",
  });
  // 3. Dry-brush bristles following the path with deterministic wobble.
  const bristles = w >= 2 ? 3 : 2;
  for (let i = 0; i < bristles; i += 1) {
    const side = i % 2 === 0 ? -1 : 1;
    const frac = 0.27 + 0.2 * Math.floor(i / 2) + rng() * 0.12;
    const bpts = offsetPolyline(points, side * w * frac, closed, rng, w * 0.12);
    const bcol = mixColor(color, FROST_TINT, 0.12 + 0.38 * rng());
    const bw = Math.max(0.9, w * (0.16 + 0.13 * rng()));
    drawRoughPolyline(
      ctx, bpts, withAlpha(bcol, (125 + rng() * 85) * alphaScale), bw,
      { closed, lineCap: "round", lineJoin: "round", skip: 0.24 }, rng,
    );
  }
  // 4. Pale specular frost filament near one edge.
  const spec = offsetPolyline(points, -w * 0.2, closed, rng, w * 0.05);
  drawRoughPolyline(
    ctx, spec, withAlpha(FROST_TINT, 155 * alphaScale), Math.max(0.8, w * 0.16),
    { closed, lineCap: "round", lineJoin: "round", skip: 0.12 }, rng,
  );
  // 5. Frosted grain speckles scattered along the stroke.
  const n = Math.min(32, Math.max(4, Math.floor(length / Math.max(16, w * 6))));
  const samples = samplePolyline(points, n * 2, closed);
  if (samples.length) {
    for (let i = 0; i < n; i += 1) {
      const s = samples[Math.floor(rng() * samples.length)];
      const jitter = w * 0.85 + 2;
      const gx = s[0] + (rng() * 2 - 1) * jitter;
      const gy = s[1] + (rng() * 2 - 1) * jitter;
      const gr = 0.5 + rng() * 1.2;
      drawDot(ctx, gx, gy, gr, withAlpha(mixColor(color, FROST_TINT, 0.22 + rng() * 0.38), (80 + rng() * 90) * alphaScale));
    }
  }
}

function drawGlassPanelSheen(
  ctx: CanvasRenderingContext2D,
  box: Box,
  radius: number,
  fill: Rgba,
  seed: number,
): void {
  const bw = box.x1 - box.x0;
  const bh = box.y1 - box.y0;
  if (bw < 3 || bh < 3 || fill.a <= 0) return;
  const rng = mulberry32((seed ^ 0x9e3779b9) >>> 0);
  const sheen = mixColor(fill, WHITE, 0.3);
  const sheenAlpha = Math.min(255, Math.max(70, Math.round(fill.a * 0.72)));
  const band = Math.max(3, bh * 0.32);
  const bandBox: Box = {
    x0: box.x0 + 1.5,
    y0: box.y0 + 1.5,
    x1: box.x1 - 1.5,
    y1: Math.min(box.y1 - 1.5, box.y0 + band),
  };
  drawRoundedBox(ctx, bandBox, Math.max(1, Math.min(radius - 1, band / 2)), {
    fill: withAlpha(sheen, sheenAlpha),
  });
  drawRoundedBox(
    ctx,
    { x0: box.x0 + 2.5, y0: box.y0 + 2.5, x1: box.x1 - 2.5, y1: box.y1 - 2.5 },
    Math.max(1, radius - 2),
    { stroke: withAlpha(FROST_TINT, 105), strokeWidth: 1 },
  );
  const n = Math.min(36, Math.max(4, Math.floor((bw * bh) / 2600)));
  for (let i = 0; i < n; i += 1) {
    const gx = box.x0 + 3 + rng() * Math.max(1, bw - 6);
    const gy = box.y0 + 3 + rng() * Math.max(1, bh - 6);
    const gr = 0.5 + rng() * 0.9;
    drawDot(ctx, gx, gy, gr, withAlpha(FROST_TINT, 42 + rng() * 56));
  }
}

function drawGlassDotGlow(ctx: CanvasRenderingContext2D, x: number, y: number, radius: number, color: Rgba): void {
  const frost = mixColor(color, FROST_TINT, 0.64);
  drawDot(ctx, x, y, radius + Math.max(5, radius * 1.2), withAlpha(frost, 40));
  drawDot(ctx, x, y, radius + Math.max(2, radius * 0.5), withAlpha(frost, 66));
  drawDot(ctx, x, y, radius + 1, withAlpha(mixColor(color, FROST_TINT, 0.4), 150));
}

function fontString(fontSizePx: number, bold: boolean, fontName?: unknown): string {
  let family = DEFAULT_FONT_FAMILY;
  if (typeof fontName === "string" && fontName.trim()) {
    let cleaned = fontName.trim().replace(/\.(ttf|ttc|otf)$/i, "");
    cleaned = cleaned.replace(/["'\\{};]/g, "").trim();
    if (cleaned) family = `"${cleaned}", ${DEFAULT_FONT_FAMILY}`;
  }
  return `${bold ? 700 : 400} ${Math.max(1, fontSizePx)}px ${family}`;
}

function measureTextWidth(ctx: CanvasRenderingContext2D, text: string, fontSizePx: number): number {
  if (typeof ctx.measureText === "function") {
    const metrics = ctx.measureText(text);
    if (metrics && typeof metrics.width === "number" && Number.isFinite(metrics.width)) {
      return metrics.width;
    }
  }
  return text.length * fontSizePx * 0.6;
}

function measureTextBlock(
  ctx: CanvasRenderingContext2D,
  text: string,
  fontSizePx: number,
): { lines: string[]; width: number; height: number; lineHeight: number } {
  const lines = text.split("\n");
  const lineHeight = Math.max(1, fontSizePx * 1.2);
  let width = 0;
  for (const line of lines) {
    width = Math.max(width, measureTextWidth(ctx, line, fontSizePx));
  }
  return { lines, width, height: Math.max(lineHeight, lines.length * lineHeight), lineHeight };
}

function drawTextBlock(
  ctx: CanvasRenderingContext2D,
  text: string,
  x: number,
  y: number,
  options: {
    fontSizePx: number;
    bold: boolean;
    fontName?: unknown;
    color: Rgba;
    halo?: Rgba;
    haloWidth?: number;
  },
): void {
  if (!text) return;
  ctx.font = fontString(options.fontSizePx, options.bold, options.fontName);
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  const lines = text.split("\n");
  const lineHeight = Math.max(1, options.fontSizePx * 1.2);
  if (options.halo) {
    ctx.strokeStyle = rgbaColor(options.halo);
    ctx.lineWidth = Math.max(1, options.haloWidth ?? 2);
    ctx.lineJoin = "round";
    if (typeof ctx.strokeText === "function") {
      for (let i = 0; i < lines.length; i += 1) {
        ctx.strokeText(lines[i], x, y + i * lineHeight);
      }
    }
  }
  ctx.fillStyle = rgbaColor(options.color);
  for (let i = 0; i < lines.length; i += 1) {
    ctx.fillText(lines[i], x, y + i * lineHeight);
  }
}

function drawLabelPill(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  text: string,
  border: Rgba,
  options: {
    fontSizePx: number;
    fontName?: unknown;
    bold: boolean;
    scale: number;
    glass?: boolean;
    seed?: number;
  },
): void {
  const scale = options.scale > 0 ? options.scale : 1;
  ctx.font = fontString(options.fontSizePx, options.bold, options.fontName);
  const metrics = measureTextBlock(ctx, text, options.fontSizePx);
  const padX = 8 * scale;
  const padY = 5 * scale;
  const box: Box = {
    x0: x,
    y0: y,
    x1: x + metrics.width + 2 * padX,
    y1: y + metrics.height + 2 * padY,
  };
  roundedRectPath(ctx, box, 9 * scale);
  ctx.fillStyle = rgbaColor({ r: 2, g: 6, b: 23, a: 238 });
  ctx.fill();
  if (options.glass) {
    drawGlassPanelSheen(
      ctx, box, 9 * scale, { r: 2, g: 6, b: 23, a: 238 },
      options.seed ?? fnv1aSeed(["label", text, Math.round(x), Math.round(y)]),
    );
  }
  ctx.strokeStyle = rgbaColor(border);
  ctx.lineWidth = Math.max(1, 2 * scale);
  ctx.stroke();
  ctx.textAlign = "left";
  ctx.textBaseline = "top";
  ctx.fillStyle = rgbaColor(border);
  for (let i = 0; i < metrics.lines.length; i += 1) {
    ctx.fillText(metrics.lines[i], x + padX, y + padY + i * metrics.lineHeight);
  }
}

function itemTextSize(item: OverlayItem, fallback: number): number {
  const size = asNumber(item.size);
  if (size !== undefined) return Math.max(0.1, size);
  const style = typeof item.style === "string" ? item.style.toLowerCase() : "";
  const mapped = TEXT_STYLE_SIZES[style];
  return mapped !== undefined ? mapped : fallback;
}

function itemIsBold(item: OverlayItem): boolean {
  if (item.emphasized) return true;
  const style = typeof item.style === "string" ? item.style.toLowerCase() : "";
  return TEXT_BOLD_STYLES.has(style);
}

function stringField(item: OverlayItem, key: string): string | null {
  const value = item[key];
  return typeof value === "string" && value.length > 0 ? value : null;
}

function colorField(item: OverlayItem, key: string): Rgba | null {
  const value = item[key];
  return typeof value === "string" ? parseColorOrNull(value) : null;
}

function scaledWidth(mapper: OverlayMapper, raw: number | undefined, fallback: number): number {
  return Math.max(1, mapper.len(raw ?? fallback));
}

function pointsCanvas(item: OverlayItem, mapper: OverlayMapper): OverlayPoint[] {
  if (!Array.isArray(item.points)) return [];
  const out: OverlayPoint[] = [];
  for (const point of item.points) {
    const mapped = asPoint(point);
    if (mapped) out.push(mapper.point(mapped));
  }
  return out;
}

function shapeBoxCanvas(item: OverlayItem, mapper: OverlayMapper): Box {
  const x = asNumber(item.x) ?? 0;
  const y = asNumber(item.y) ?? 0;
  const toX = asNumber(item.to_x) ?? x + DEFAULT_RECT_WIDTH;
  const toY = asNumber(item.to_y) ?? y + DEFAULT_RECT_HEIGHT;
  return normalizeBox(mapper.x(x), mapper.y(y), mapper.x(toX), mapper.y(toY));
}

function ellipseCanvas(item: OverlayItem, mapper: OverlayMapper) {
  const { x0, y0, x1, y1 } = shapeBoxCanvas(item, mapper);
  const angle = (asNumber(item.rotation_degrees) ?? 0) * Math.PI / 180;
  return {
    cx: (x0 + x1) / 2, cy: (y0 + y1) / 2,
    rx: (x1 - x0) / 2, ry: (y1 - y0) / 2,
    angle, cos: Math.cos(angle), sin: Math.sin(angle),
  };
}

function circleCanvas(item: OverlayItem, mapper: OverlayMapper): { cx: number; cy: number; r: number } {
  const cx = mapper.x(asNumber(item.x) ?? 0);
  const cy = mapper.y(asNumber(item.y) ?? 0);
  const explicit = asNumber(item.radius);
  if (explicit !== undefined) return { cx, cy, r: mapper.len(explicit) };
  const toX = asNumber(item.to_x);
  const toY = asNumber(item.to_y);
  if (toX !== undefined && toY !== undefined) {
    return { cx, cy, r: Math.hypot(mapper.x(toX) - cx, mapper.y(toY) - cy) };
  }
  return { cx, cy, r: mapper.len(DEFAULT_CIRCLE_RADIUS) };
}

function boundsOfPoints(points: OverlayPoint[]): Box | null {
  if (!points.length) return null;
  let x0 = points[0][0];
  let x1 = points[0][0];
  let y0 = points[0][1];
  let y1 = points[0][1];
  for (const point of points) {
    x0 = Math.min(x0, point[0]);
    x1 = Math.max(x1, point[0]);
    y0 = Math.min(y0, point[1]);
    y1 = Math.max(y1, point[1]);
  }
  return { x0, y0, x1, y1 };
}

function itemBoundsCanvas(item: OverlayItem, mapper: OverlayMapper): Box | null {
  const kind = typeof item.kind === "string" ? item.kind : "";
  if (kind === "annotation") {
    const shape = item.shape === "box" ? "rect" : String(item.shape ?? "circle");
    if (shape === "ellipse") {
      const { cx, cy, rx, ry, cos, sin } = ellipseCanvas(item, mapper);
      const dx = Math.hypot(rx * cos, ry * sin);
      const dy = Math.hypot(rx * sin, ry * cos);
      return { x0: cx - dx, y0: cy - dy, x1: cx + dx, y1: cy + dy };
    }
    if (shape === "circle" || shape === "arc") {
      const { cx, cy, r } = circleCanvas(item, mapper);
      return { x0: cx - r, y0: cy - r, x1: cx + r, y1: cy + r };
    }
    if (shape === "rect" || shape === "highlight" || shape === "platter") {
      return shapeBoxCanvas(item, mapper);
    }
    if (shape === "line" || shape === "arrow") {
      const x1 = mapper.x(asNumber(item.x) ?? 0);
      const y1 = mapper.y(asNumber(item.y) ?? 0);
      const x2 = mapper.x(asNumber(item.to_x) ?? 0);
      const y2 = mapper.y(asNumber(item.to_y) ?? 0);
      return { x0: Math.min(x1, x2), y0: Math.min(y1, y2), x1: Math.max(x1, x2), y1: Math.max(y1, y2) };
    }
    if (shape === "polyline" || Array.isArray(item.points)) {
      return boundsOfPoints(pointsCanvas(item, mapper));
    }
  }
  if (Array.isArray(item.points)) return boundsOfPoints(pointsCanvas(item, mapper));
  return null;
}

// ---------------------------------------------------------------------------
// Item renderers (mirrors OverlayEngine._render_*)
// ---------------------------------------------------------------------------

function renderAnnotationItem(
  ctx: CanvasRenderingContext2D,
  item: OverlayItem,
  mapper: OverlayMapper,
  scale: number,
  style: OverlayRenderStyle = DEFAULT_OVERLAY_STYLE,
): void {
  const sketch = item.sketch === true;
  const glass = style === "glass_brush" && !sketch;
  const seed = itemSeed(item);
  const rawShape = typeof item.shape === "string" && item.shape ? item.shape : "circle";
  const shape = rawShape === "box" ? "rect" : rawShape;
  const color = colorField(item, "color");
  const stroke = colorField(item, "stroke");
  const fill = colorField(item, "fill");
  const tint = colorField(item, "tint");
  const widthRaw = asNumber(item.width);
  // Explicit alpha is a single wash. Opaque halos and layered frost would
  // change it even when the requested color is fully transparent.
  const solid = !sketch && ((stroke ?? color)?.a ?? 255) === 255;

  if (shape === "circle") {
    const { cx, cy, r } = circleCanvas(item, mapper);
    if (fill && r > 0) {
      ctx.beginPath();
      ctx.arc(cx, cy, r, 0, Math.PI * 2);
      ctx.fillStyle = rgbaColor(fill);
      ctx.fill();
      if (glass && fill.a === 255) {
        const lw = scaledWidth(mapper, widthRaw, DEFAULT_STROKE_WIDTH);
        const inner = Math.max(1, r - Math.max(2.5 * scale, lw * 1.4));
        strokeArc(ctx, cx, cy, inner, withAlpha(mixColor(fill, WHITE, 0.58), 150), Math.max(1, lw * 0.3), 3.58, 5.55);
      }
    }
    let outline = stroke ?? color;
    if (!outline && !fill) outline = parseColor(ACCENT);
    if (r <= 0) {
      const dotColor = fill ?? outline ?? parseColor(ACCENT);
      if (glass && dotColor.a === 255) drawGlassDotGlow(ctx, cx, cy, Math.max(1, scale), dotColor);
      drawDot(ctx, cx, cy, Math.max(1, scale), dotColor);
    } else if (outline) {
      const lineWidth = scaledWidth(mapper, widthRaw, DEFAULT_STROKE_WIDTH);
      if (solid) strokeArc(ctx, cx, cy, r + 2 * scale, parseColor(HALO), lineWidth + 4 * scale);
      if (glass && solid) {
        drawGlassBrushPath(
          ctx,
          circlePoints(cx, cy, r, 0, Math.PI * 2, Math.max(28, Math.round(r))),
          outline,
          lineWidth,
          seed,
          { closed: true },
        );
        strokeArc(
          ctx, cx, cy, Math.max(1, r - Math.max(1, lineWidth * 0.2)),
          withAlpha(FROST_TINT, 150), Math.max(1, lineWidth * 0.22), -2.45, -1.25,
        );
      }
      strokeArc(ctx, cx, cy, r, outline, lineWidth);
    }
  } else if (shape === "ellipse") {
    const { cx, cy, rx, ry, angle, cos, sin } = ellipseCanvas(item, mapper);
    if (rx <= 0 || ry <= 0) return;
    const path = () => {
      ctx.beginPath();
      ctx.ellipse(cx, cy, rx, ry, angle, 0, 2 * Math.PI);
    };
    path();
    if (fill) {
      ctx.fillStyle = rgbaColor(fill);
      ctx.fill();
    }
    const outline = stroke ?? color ?? (fill ? null : parseColor(ACCENT));
    if (outline) {
      const w = scaledWidth(mapper, widthRaw, DEFAULT_STROKE_WIDTH);
      if (solid) {
        ctx.strokeStyle = rgbaColor(parseColor(HALO));
        ctx.lineWidth = w + 4 * scale;
        ctx.stroke();
      }
      if (glass && solid) {
        const points = circlePoints(0, 0, 1, 0, 2 * Math.PI, 96).slice(0, -1)
          .map(([x, y]): OverlayPoint => [cx + x * rx * cos - y * ry * sin, cy + x * rx * sin + y * ry * cos]);
        drawGlassBrushPath(ctx, points, outline, w, seed, { closed: true });
        path();
      }
      ctx.strokeStyle = rgbaColor(outline);
      ctx.lineWidth = w;
      ctx.stroke();
    }
  } else if (shape === "rect" || shape === "highlight") {
    const box = shapeBoxCanvas(item, mapper);
    if (shape === "highlight") {
      const base = fill ?? color ?? parseColor(ACCENT);
      const alpha = base.a > 0 ? Math.min(base.a, 96) : 0;
      drawRoundedBox(ctx, box, 8 * scale, { fill: { ...base, a: alpha } });
      if (glass) {
        drawGlassPanelSheen(ctx, box, 8 * scale, alpha > 0 ? { ...base, a: alpha } : { r: 251, g: 191, b: 36, a: 96 }, seed);
      }
      const outline = stroke ?? color ?? parseColor(ACCENT);
      const lineWidth = scaledWidth(mapper, widthRaw, 2);
      if (glass) {
        drawGlassBrushPath(ctx, roundedBoxPoints(box, 8 * scale), outline, lineWidth, seed, { closed: true });
      }
      drawRoundedBox(ctx, box, 8 * scale, { stroke: outline, strokeWidth: lineWidth });
    } else {
      if (fill) {
        drawRoundedBox(ctx, box, 10 * scale, { fill });
        if (glass) drawGlassPanelSheen(ctx, box, 10 * scale, fill, seed);
      }
      let outline = stroke ?? color;
      if (!outline && !fill) outline = parseColor(ACCENT);
      if (outline) {
        const lineWidth = scaledWidth(mapper, widthRaw, DEFAULT_STROKE_WIDTH);
        const haloBox: Box = {
          x0: box.x0 - 2 * scale,
          y0: box.y0 - 2 * scale,
          x1: box.x1 + 2 * scale,
          y1: box.y1 + 2 * scale,
        };
        if (solid) drawRoundedBox(ctx, haloBox, 12 * scale, {
          stroke: parseColor(HALO),
          strokeWidth: lineWidth + 4 * scale,
        });
        if (glass && solid) {
          drawGlassBrushPath(ctx, roundedBoxPoints(box, 10 * scale), outline, lineWidth, seed, { closed: true });
        }
        drawRoundedBox(ctx, box, 10 * scale, { stroke: outline, strokeWidth: lineWidth });
      }
    }
  } else if (shape === "line" || shape === "arrow") {
    const x1 = mapper.x(asNumber(item.x) ?? 0);
    const y1 = mapper.y(asNumber(item.y) ?? 0);
    const x2 = mapper.x(asNumber(item.to_x) ?? 0);
    const y2 = mapper.y(asNumber(item.to_y) ?? 0);
    const outline = stroke ?? color ?? parseColor(ACCENT);
    const lineWidth = scaledWidth(mapper, widthRaw, DEFAULT_STROKE_WIDTH);
    const haloWidth = lineWidth + 4 * scale;
    const segment: OverlayPoint[] = [[x1, y1], [x2, y2]];
    if (solid) strokePolyline(ctx, segment, parseColor(HALO), haloWidth);
    if (glass && solid) drawGlassBrushPath(ctx, segment, outline, lineWidth, seed);
    strokePolyline(ctx, segment, outline, lineWidth);
    if (shape === "arrow") {
      const dx = x2 - x1;
      const dy = y2 - y1;
      if (Math.hypot(dx, dy) > 0) {
        const angle = Math.atan2(dy, dx);
        const head = Math.max(12 * scale, Math.min(60 * scale, lineWidth * 3.5 + 6 * scale));
        let idx = 0;
        for (const delta of [Math.PI + 0.45, Math.PI - 0.45]) {
          idx += 1;
          const hx = x2 + head * Math.cos(angle + delta);
          const hy = y2 + head * Math.sin(angle + delta);
          const barb: OverlayPoint[] = [[x2, y2], [hx, hy]];
          if (solid) strokePolyline(ctx, barb, parseColor(HALO), haloWidth);
          if (glass && solid) drawGlassBrushPath(ctx, barb, outline, lineWidth, seed ^ Math.imul(idx, 0x85ebca6b));
          strokePolyline(ctx, barb, outline, lineWidth);
        }
      }
    }
  } else if (shape === "arc") {
    const cx = mapper.x(asNumber(item.x) ?? 0);
    const cy = mapper.y(asNumber(item.y) ?? 0);
    const r = mapper.len(asNumber(item.radius) ?? 0);
    const start = asNumber(item.start_degrees) ?? 0;
    let end = asNumber(item.end_degrees) ?? 360;
    if (end < start) end += 360;
    const outline = stroke ?? color ?? parseColor(ACCENT);
    const lineWidth = scaledWidth(mapper, widthRaw, DEFAULT_STROKE_WIDTH);
    if (r > 0) {
      const startRad = (start * Math.PI) / 180;
      const endRad = (end * Math.PI) / 180;
      if (solid) strokeArc(ctx, cx, cy, r + 2 * scale, parseColor(HALO), lineWidth + 4 * scale, startRad, endRad);
      if (glass && solid) {
        drawGlassBrushPath(
          ctx,
          circlePoints(cx, cy, r, startRad, endRad, 48),
          outline,
          lineWidth,
          seed,
          { closed: Math.abs(endRad - startRad) >= Math.PI * 2 - 1e-6 },
        );
      }
      strokeArc(ctx, cx, cy, r, outline, lineWidth, startRad, endRad);
    } else {
      if (glass && solid) drawGlassDotGlow(ctx, cx, cy, Math.max(1, scale), outline);
      drawDot(ctx, cx, cy, Math.max(1, scale), outline);
    }
  } else if (shape === "polyline") {
    const points = pointsCanvas(item, mapper);
    if (points.length) {
      if (fill && points.length >= 3) fillPolygon(ctx, points, fill);
      let outline = stroke ?? color;
      if (!outline && !fill) outline = parseColor(ACCENT);
      if (outline) {
        const lineWidth = scaledWidth(mapper, widthRaw, DEFAULT_STROKE_WIDTH);
        if (solid) strokePolyline(ctx, points, parseColor(HALO), lineWidth + 4 * scale);
        if (glass && solid) drawGlassBrushPath(ctx, points, outline, lineWidth, seed);
        strokePolyline(ctx, points, outline, lineWidth);
      }
    }
  } else if (shape === "text") {
    const text = typeof item.text === "string" ? item.text : "";
    if (text) {
      const fontSizePx = Math.max(1, mapper.len(itemTextSize(item, DEFAULT_FONT_SIZE)));
      const bold = itemIsBold(item);
      const textColor = color ?? parseColor(ACCENT);
      const ix = asNumber(item.x);
      const iy = asNumber(item.y);
      let x: number;
      let y: number;
      if (ix !== undefined && iy !== undefined) {
        x = mapper.x(ix);
        y = mapper.y(iy);
      } else {
        ctx.font = fontString(fontSizePx, bold, item.font);
        const metrics = measureTextBlock(ctx, text, fontSizePx);
        x = (mapper.canvasW - metrics.width) / 2;
        y = (mapper.canvasH - metrics.height) / 2;
      }
      drawTextBlock(ctx, text, x, y, {
        fontSizePx,
        bold,
        fontName: item.font,
        color: textColor,
      });
    }
  } else if (shape === "label") {
    const text = typeof item.text === "string" ? item.text : "";
    if (text) {
      const fontSizePx = Math.max(1, mapper.len(itemTextSize(item, DEFAULT_LABEL_SIZE)));
      const border = color ?? parseColor(ACCENT);
      drawLabelPill(
        ctx,
        mapper.x(asNumber(item.x) ?? 0),
        mapper.y(asNumber(item.y) ?? 0),
        text,
        border,
        { fontSizePx, fontName: item.font, bold: true, scale, glass: style === "glass_brush", seed },
      );
    }
  } else if (shape === "platter") {
    const box = shapeBoxCanvas(item, mapper);
    const radius = mapper.len(asNumber(item.radius) ?? DEFAULT_PLATTER_RADIUS);
    const fillSpec = tint ?? fill ?? { r: 251, g: 191, b: 36, a: 110 };
    drawRoundedBox(ctx, box, radius, { fill: fillSpec });
    if (glass) drawGlassPanelSheen(ctx, box, radius, fillSpec, seed);
    const border = stroke ?? color;
    if (border) {
      const lineWidth = scaledWidth(mapper, widthRaw, 2);
      if (glass) drawGlassBrushPath(ctx, roundedBoxPoints(box, radius), border, lineWidth, seed, { closed: true });
      drawRoundedBox(ctx, box, radius, { stroke: border, strokeWidth: lineWidth });
    }
  }

  const extraText = typeof item.text === "string" ? item.text : "";
  if (extraText && shape !== "text" && shape !== "label") {
    const box = itemBoundsCanvas(item, mapper);
    if (box) {
      const fontSizePx = Math.max(1, mapper.len(itemTextSize(item, DEFAULT_LABEL_SIZE)));
      const bold = itemIsBold(item);
      ctx.font = fontString(fontSizePx, bold, item.font);
      const metrics = measureTextBlock(ctx, extraText, fontSizePx);
      const x = box.x0;
      const y = Math.max(4 * scale, box.y0 - metrics.height - 14 * scale);
      const border = color ?? stroke ?? parseColor(ACCENT);
      drawLabelPill(ctx, x, y, extraText, border, {
        fontSizePx,
        fontName: item.font,
        bold,
        scale,
        glass: style === "glass_brush",
        seed: seed ^ 0x51ed270b,
      });
    }
  }
}

function renderInkItem(
  ctx: CanvasRenderingContext2D,
  item: OverlayItem,
  mapper: OverlayMapper,
  style: OverlayRenderStyle = DEFAULT_OVERLAY_STYLE,
): void {
  const points = pointsCanvas(item, mapper);
  if (!points.length) return;
  const color = parseColor(item.color, ACCENT);
  const lineWidth = scaledWidth(mapper, asNumber(item.width), DEFAULT_PEN_WIDTH);
  if (style === "glass_brush" && color.a === 255) {
    if (item.sketch !== true) drawGlassBrushPath(ctx, points, color, lineWidth, itemSeed(item));
    // Mirror the pen lift in OverlayEngine. A closed loop has no tip.
    const first = points[0], last = points[points.length - 1];
    if (points.length > 2 && (item.width ?? DEFAULT_PEN_WIDTH) >= 4 &&
        (first[0] !== last[0] || first[1] !== last[1])) {
      const length = polylineLength(points);
      if (length >= lineWidth * 4) {
        const lift = Math.min(2 * lineWidth, length / 4);
        strokePolyline(ctx, points, color, lineWidth * 0.4);
        for (let band = 1; band <= 4; band++) {
          const end = 1 - (lift * band) / (4 * length);
          strokePolyline(ctx, slicePolyline(points, end), color, lineWidth * (0.4 + 0.15 * band));
        }
        return;
      }
    }
  }
  strokePolyline(ctx, points, color, lineWidth);
}

function renderSelectionItem(
  ctx: CanvasRenderingContext2D,
  item: OverlayItem,
  mapper: OverlayMapper,
  scale: number,
  style: OverlayRenderStyle = DEFAULT_OVERLAY_STYLE,
): void {
  const points = pointsCanvas(item, mapper);
  if (!points.length) return;
  const color = parseColor(item.color, SELECTION_COLOR);
  const explicitFill = typeof item.fill === "string" && item.fill.length > 0;
  if (explicitFill) {
    if (points.length >= 3) fillPolygon(ctx, points, parseColor(item.fill, SELECTION_COLOR));
  } else if (points.length >= 3) {
    fillPolygon(ctx, points, { ...color, a: Math.max(0, Math.min(color.a, 28)) });
  }
  const lineWidth = scaledWidth(mapper, asNumber(item.width), 2);
  if (style === "glass_brush") {
    drawGlassBrushPath(ctx, points, color, lineWidth, itemSeed(item), { closed: true });
  }
  const dash = [Math.max(1, 8 * scale), Math.max(1, 5 * scale)];
  strokePolyline(ctx, points, color, lineWidth, {
    closed: true,
    lineCap: "butt",
    lineJoin: "round",
    dash,
  });
}

function renderFillItem(
  ctx: CanvasRenderingContext2D,
  item: OverlayItem,
  mapper: OverlayMapper,
  scale: number,
  style: OverlayRenderStyle = DEFAULT_OVERLAY_STYLE,
): void {
  const points = pointsCanvas(item, mapper);
  if (!points.length) return;
  const fillValue = stringField(item, "fill") ?? stringField(item, "color") ?? ACCENT;
  const fillColor = parseColor(fillValue, ACCENT);
  if (points.length >= 3) fillPolygon(ctx, points, fillColor);
  const outlineValue = stringField(item, "stroke") ?? stringField(item, "color");
  const lineWidth = scaledWidth(mapper, asNumber(item.width), 2);
  if (style === "glass_brush") {
    drawGlassBrushPath(ctx, points, parseColor(outlineValue ?? fillValue, ACCENT), lineWidth, itemSeed(item), { closed: true });
  }
  if (outlineValue) {
    strokePolyline(ctx, points, parseColor(outlineValue, ACCENT), lineWidth, {
      closed: true,
      lineJoin: "round",
    });
  }
  void scale;
}

function renderTextItem(
  ctx: CanvasRenderingContext2D,
  item: OverlayItem,
  mapper: OverlayMapper,
  scale: number,
): void {
  const text = typeof item.text === "string" ? item.text : "";
  if (!text) return;
  const fontSizePx = Math.max(1, mapper.len(itemTextSize(item, DEFAULT_FONT_SIZE)));
  const color = parseColor(item.color, ACCENT);
  const x = mapper.x(asNumber(item.x) ?? 0);
  const y = mapper.y(asNumber(item.y) ?? 0);
  drawTextBlock(ctx, text, x, y, {
    fontSizePx,
    bold: itemIsBold(item),
    fontName: item.font,
    color,
    halo: { r: 2, g: 6, b: 23, a: 230 },
    haloWidth: Math.max(1, 2 * scale),
  });
}

function renderBgItem(
  ctx: CanvasRenderingContext2D,
  item: OverlayItem,
  mapper: OverlayMapper,
  style: OverlayRenderStyle = DEFAULT_OVERLAY_STYLE,
): void {
  if (item.mode === "tint" || item.op === "on") {
    const color = parseColor(item.color, ACCENT);
    const alpha = color.a < 255 ? color.a : 80;
    ctx.fillStyle = rgbaColor({ ...color, a: alpha });
    ctx.fillRect(0, 0, mapper.canvasW, mapper.canvasH);
    return;
  }
  const points = pointsCanvas(item, mapper);
  if (!points.length) return;
  const color = parseColor(item.color, ACCENT);
  const alpha = color.a < 255 ? color.a : 170;
  const lineWidth = scaledWidth(mapper, asNumber(item.width), DEFAULT_BG_WIDTH);
  if (style === "glass_brush") {
    drawGlassBrushPath(ctx, points, color, lineWidth, itemSeed(item));
  }
  strokePolyline(ctx, points, { ...color, a: alpha }, lineWidth);
}

export function renderOverlayItem(
  ctx: CanvasRenderingContext2D,
  rawItem: OverlayItem,
  mapper: OverlayMapper,
  style: OverlayRenderStyle = DEFAULT_OVERLAY_STYLE,
): void {
  if (!isRecord(rawItem)) return;
  const item = normalizeItem(rawItem);
  if (!item) return;
  const kind = typeof item.kind === "string" && item.kind
    ? item.kind
    : typeof item.shape === "string" ? "annotation" : "";
  if (!kind) return;
  const scale = mapper.scale > 0 ? mapper.scale : 1;
  ctx.save();
  try {
    if (kind === "annotation") renderAnnotationItem(ctx, item, mapper, scale, style);
    else if (kind === "ink") renderInkItem(ctx, item, mapper, style);
    else if (kind === "selection") renderSelectionItem(ctx, item, mapper, scale, style);
    else if (kind === "fill") renderFillItem(ctx, item, mapper, scale, style);
    else if (kind === "text") renderTextItem(ctx, item, mapper, scale);
    else if (kind === "bg") renderBgItem(ctx, item, mapper, style);
  } finally {
    ctx.restore();
  }
}

// ---------------------------------------------------------------------------
// Legacy fallback visuals (auto_overlay clicks / manual annotations)
// ---------------------------------------------------------------------------

function drawArrowHead(
  ctx: CanvasRenderingContext2D,
  x1: number,
  y1: number,
  x2: number,
  y2: number,
  color: string,
): void {
  const angle = Math.atan2(y2 - y1, x2 - x1);
  const head = 14;
  ctx.fillStyle = color;
  ctx.beginPath();
  ctx.moveTo(x2, y2);
  ctx.lineTo(x2 - head * Math.cos(angle - Math.PI / 6), y2 - head * Math.sin(angle - Math.PI / 6));
  ctx.lineTo(x2 - head * Math.cos(angle + Math.PI / 6), y2 - head * Math.sin(angle + Math.PI / 6));
  ctx.closePath();
  ctx.fill();
}

function drawLegacyLabelPill(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  text: string,
  canvasWidth: number,
  glass = false,
  seed = 0,
): void {
  const clipped = text.length > 48 ? `${text.slice(0, 45)}…` : text;
  ctx.font = fontString(12, true, undefined);
  const metrics = ctx.measureText(clipped);
  const width = metrics && typeof metrics.width === "number" ? metrics.width : clipped.length * 7;
  const padX = 8;
  const pillW = width + padX * 2;
  const pillH = 22;
  const rx = Math.min(x, Math.max(0, canvasWidth - pillW - 12));
  const box: Box = { x0: rx, y0: y - pillH / 2, x1: rx + pillW, y1: y + pillH / 2 };
  roundedRectPath(ctx, box, 7);
  ctx.fillStyle = "rgba(2, 6, 23, 0.88)";
  ctx.fill();
  if (glass) {
    drawGlassPanelSheen(
      ctx, box, 7, { r: 2, g: 6, b: 23, a: Math.round(0.88 * 255) },
      seed || fnv1aSeed(["pill", clipped]),
    );
  }
  ctx.strokeStyle = "rgba(56, 189, 248, 0.7)";
  ctx.lineWidth = 1.5;
  ctx.stroke();
  ctx.fillStyle = "#f8fafc";
  ctx.textAlign = "left";
  ctx.textBaseline = "middle";
  ctx.fillText(clipped, rx + padX, y);
}

function pointAlongPolyline(points: OverlayPoint[], t: number): OverlayPoint {
  if (!points.length) return [0, 0];
  if (points.length === 1) return [points[0][0], points[0][1]];
  const total = polylineLength(points, false);
  if (total <= 1e-9) return [points[0][0], points[0][1]];
  const target = Math.max(0, Math.min(1, t)) * total;
  let acc = 0;
  for (let i = 0; i < points.length - 1; i += 1) {
    const ax = points[i][0];
    const ay = points[i][1];
    const bx = points[i + 1][0];
    const by = points[i + 1][1];
    const seg = Math.hypot(bx - ax, by - ay);
    if (seg <= 0) continue;
    if (acc + seg >= target) {
      const u = (target - acc) / seg;
      return [ax + (bx - ax) * u, ay + (by - ay) * u];
    }
    acc += seg;
  }
  const last = points[points.length - 1];
  return [last[0], last[1]];
}

function slicePolyline(points: OverlayPoint[], t: number): OverlayPoint[] {
  if (points.length < 2) return points.slice();
  const total = polylineLength(points, false);
  if (total <= 1e-9 || t >= 1) return points.slice();
  const target = Math.max(0, Math.min(1, t)) * total;
  const out: OverlayPoint[] = [[points[0][0], points[0][1]]];
  let acc = 0;
  for (let i = 0; i < points.length - 1; i += 1) {
    const ax = points[i][0];
    const ay = points[i][1];
    const bx = points[i + 1][0];
    const by = points[i + 1][1];
    const seg = Math.hypot(bx - ax, by - ay);
    if (seg <= 0) continue;
    if (acc + seg >= target) {
      const u = (target - acc) / seg;
      out.push([ax + (bx - ax) * u, ay + (by - ay) * u]);
      return out;
    }
    out.push([bx, by]);
    acc += seg;
  }
  return out;
}

function drawLegacyActionVisual(
  ctx: CanvasRenderingContext2D,
  visual: LegacyVisual,
  canvasWidth: number,
  canvasHeight: number,
  progress: number,
  style: OverlayRenderStyle = DEFAULT_OVERLAY_STYLE,
): void {
  const glass = style === "glass_brush";
  const normToCanvas = (value: number, extent: number): number =>
    (value / 1000) * Math.max(0, extent - 1);
  const mapCoord = (
    normVal: number | undefined,
    pxVal: number | undefined,
    srcExtent: number,
    dstExtent: number,
  ): number => {
    if (typeof normVal === "number") return normToCanvas(normVal, dstExtent);
    if (typeof pxVal === "number" && srcExtent > 1) {
      return (pxVal / (srcExtent - 1)) * Math.max(0, dstExtent - 1);
    }
    return dstExtent / 2;
  };
  const mapPixelPoint = (pt: OverlayPoint): OverlayPoint => [
    mapCoord(undefined, pt[0], visual.screenW, canvasWidth),
    mapCoord(undefined, pt[1], visual.screenH, canvasHeight),
  ];
  const norm = visual.norm;
  const x = mapCoord(norm?.x, visual.x, visual.screenW, canvasWidth);
  const y = mapCoord(norm?.y, visual.y, visual.screenH, canvasHeight);
  let labelX = x + 14;
  let labelY = Math.max(28, y - 22);
  const seed = fnv1aSeed([
    visual.kind, visual.x, visual.y, visual.to_x, visual.to_y, visual.from_x, visual.from_y, visual.label,
  ]);

  if (visual.kind === "click") {
    const rippleR = 14 + progress * 38;
    if (glass) {
      // Frosted glass ripple: diffuse rings, rough segmented arc bristles, glint.
      const rng = mulberry32(seed);
      strokeArc(ctx, x, y, rippleR * 1.22, withAlpha(FROST_TINT, 52), 9 + progress * 5);
      strokeArc(ctx, x, y, rippleR, withAlpha(mixColor(parseColor("#38bdf8"), FROST_TINT, 0.45), 138), 5);
      for (let i = 0; i < 12; i += 1) {
        if (rng() < 0.32) continue;
        const a0 = (i / 12) * Math.PI * 2 + rng() * 0.12;
        const a1 = a0 + (Math.PI * 2 / 12) * (0.42 + rng() * 0.4);
        strokeArc(
          ctx, x, y, rippleR + (rng() * 2 - 1) * 2.2,
          withAlpha(parseColor("#7dd3fc"), 140 + rng() * 70), 1.5 + rng() * 1.5, a0, a1,
        );
      }
      drawDot(ctx, x, y, 14, withAlpha(FROST_TINT, 46));
      drawDot(ctx, x, y, 10, withAlpha(parseColor("#38bdf8"), 72));
    }
    // Core click ripple (semantic colors preserved).
    ctx.beginPath();
    ctx.arc(x, y, rippleR, 0, Math.PI * 2);
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 3;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(x, y, 7, 0, Math.PI * 2);
    ctx.fillStyle = "rgba(56, 189, 248, 0.32)";
    ctx.fill();
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 2;
    ctx.stroke();
    if (glass) {
      strokeArc(ctx, x, y, 11.5, withAlpha(WHITE, 170), 1.5, -2.5, -1.1);
      const count = Math.max(1, Math.min(3, Math.round(visual.count ?? 1)));
      for (let i = 1; i < count; i += 1) {
        strokeArc(ctx, x, y, rippleR + i * 7, withAlpha(FROST_TINT, 130 - i * 32), 2, 0, Math.PI * 2);
      }
    }
  } else if (visual.kind === "drag") {
    const tx = mapCoord(norm?.to_x, visual.to_x, visual.screenW, canvasWidth);
    const ty = mapCoord(norm?.to_y, visual.to_y, visual.screenH, canvasHeight);
    let pathPoints: OverlayPoint[] = [[x, y], [tx, ty]];
    if (Array.isArray(norm?.path) && norm.path.length >= 2) {
      const mapped: OverlayPoint[] = [];
      for (const raw of norm.path) {
        const pt = asPoint(raw);
        if (pt) mapped.push([normToCanvas(pt[0], canvasWidth), normToCanvas(pt[1], canvasHeight)]);
      }
      if (mapped.length >= 2) pathPoints = mapped;
    } else if (Array.isArray(visual.path) && visual.path.length >= 2) {
      pathPoints = visual.path.map(mapPixelPoint);
    }
    const reveal = Math.min(1, progress / 0.42);
    const shown = slicePolyline(pathPoints, Math.max(0.08, reveal));
    const head = pointAlongPolyline(pathPoints, Math.max(0.08, reveal));
    if (glass) {
      // Frosted glass drag lane + rough brush trail + moving glass brush head.
      strokePolyline(ctx, pathPoints, withAlpha(FROST_TINT, 44), 15, { lineCap: "round", lineJoin: "round" });
      strokePolyline(ctx, pathPoints, withAlpha(parseColor("#1e3a5f"), 120), 7, { lineCap: "round", lineJoin: "round" });
      strokePolyline(ctx, shown, withAlpha(mixColor(parseColor("#fbbf24"), FROST_TINT, 0.45), 150), 7.5, {
        lineCap: "round", lineJoin: "round",
      });
      drawGlassBrushPath(ctx, shown, parseColor("#fbbf24"), 4, seed);
      drawDot(ctx, head[0], head[1], 12, withAlpha(FROST_TINT, 62));
      strokeArc(ctx, head[0], head[1], 8.5, withAlpha(WHITE, 175), 2);
      drawDot(ctx, head[0], head[1], 4.4, withAlpha(parseColor("#fbbf24"), 235));
    }
    // Core drag path (dashed) + arrowhead.
    ctx.beginPath();
    ctx.moveTo(pathPoints[0][0], pathPoints[0][1]);
    for (let i = 1; i < pathPoints.length; i += 1) {
      ctx.lineTo(pathPoints[i][0], pathPoints[i][1]);
    }
    ctx.strokeStyle = "#fbbf24";
    ctx.lineWidth = 4;
    if (typeof ctx.setLineDash === "function") ctx.setLineDash([8, 16]);
    ctx.stroke();
    if (typeof ctx.setLineDash === "function") ctx.setLineDash([]);
    drawArrowHead(ctx, x, y, tx, ty, "#fbbf24");
  } else if (visual.kind === "scroll") {
    const dir = (norm?.amount ?? 1) >= 0 ? 1 : -1;
    const startY = y - 18 * dir;
    const endY = y + 18 * dir;
    if (glass) {
      strokePolyline(ctx, [[x, startY], [x, endY]], withAlpha(FROST_TINT, 52), 15, { lineCap: "round" });
      strokePolyline(ctx, [[x, startY], [x, endY]], withAlpha(mixColor(parseColor("#38bdf8"), FROST_TINT, 0.45), 140), 8, {
        lineCap: "round",
      });
      drawDot(ctx, x, y, 16, withAlpha(FROST_TINT, 42));
      strokeArc(ctx, x, y, 13, withAlpha(parseColor("#7dd3fc"), 150), 1.8, 0, Math.PI * 2);
      for (let i = 0; i < 3; i += 1) {
        const yy = startY + ((endY - startY) * (i + 0.5)) / 3;
        strokeArc(ctx, x, yy, 4.5, withAlpha(parseColor("#e0f2fe"), 150), 1.2, dir > 0 ? 0.2 : Math.PI + 0.2, dir > 0 ? Math.PI - 0.2 : Math.PI * 2 - 0.2);
      }
    }
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(x, startY);
    ctx.lineTo(x, endY);
    ctx.stroke();
    drawArrowHead(ctx, x, startY, x, endY, "#38bdf8");
  } else if (visual.kind === "move") {
    // Mouse-move playback: frosted glass cursor glides along the path leaving
    // a soft dry-brush trail that fades with the TTL.
    const sxFromNorm = asNumber(norm?.from_x);
    const syFromNorm = asNumber(norm?.from_y);
    const hasFrom = typeof sxFromNorm === "number" || typeof syFromNorm === "number"
      || typeof visual.from_x === "number" || typeof visual.from_y === "number";
    const sx = mapCoord(sxFromNorm, visual.from_x, visual.screenW, canvasWidth);
    const sy = mapCoord(syFromNorm, visual.from_y, visual.screenH, canvasHeight);
    let pathPoints: OverlayPoint[] = hasFrom ? [[sx, sy], [x, y]] : [[x, y], [x, y]];
    if (Array.isArray(visual.path) && visual.path.length >= 2) {
      pathPoints = visual.path.map(mapPixelPoint);
    }
    const reveal = Math.min(1, progress / 0.32);
    const shown = slicePolyline(pathPoints, Math.max(0.04, reveal));
    const head = pointAlongPolyline(pathPoints, Math.max(0.04, reveal));
    const hx = head[0];
    const hy = head[1];
    labelX = hx + 16;
    labelY = Math.max(28, hy - 24);
    if (glass) {
      const rng = mulberry32(seed);
      // Frosted lane + soft glass beam.
      strokePolyline(ctx, pathPoints, withAlpha(FROST_TINT, 40), 16, { lineCap: "round", lineJoin: "round" });
      strokePolyline(ctx, shown, withAlpha(FROST_TINT, 72), 10, { lineCap: "round", lineJoin: "round" });
      strokePolyline(ctx, shown, withAlpha(mixColor(parseColor("#38bdf8"), FROST_TINT, 0.42), 176), 5.2, {
        lineCap: "round", lineJoin: "round",
      });
      drawGlassBrushPath(ctx, shown, parseColor("#7dd3fc"), 3, seed);
      // Dry-brush motion streaks flanking the path.
      for (let i = 0; i < 4; i += 1) {
        const side = i % 2 === 0 ? -1 : 1;
        const streak = offsetPolyline(shown, side * (4.5 + i * 1.4), false, rng, 1.4);
        drawRoughPolyline(
          ctx, streak, withAlpha(parseColor("#bae6fd"), 110 + rng() * 60), 1.1 + rng() * 1.2,
          { lineCap: "round", lineJoin: "round", skip: 0.34 }, rng,
        );
      }
      // Frosted glass cursor head.
      drawDot(ctx, hx, hy, 17, withAlpha(FROST_TINT, 48));
      drawDot(ctx, hx, hy, 12.5, withAlpha(parseColor("#38bdf8"), 88));
      strokeArc(ctx, hx, hy, 11.5, withAlpha(FROST_TINT, 198), 3.2);
      strokeArc(ctx, hx, hy, 11.5, withAlpha(parseColor("#fbbf24"), 235), 1.7);
      strokeArc(ctx, hx, hy, 14.5, withAlpha(WHITE, 140), 1.2, -2.45, -1.15);
      drawDot(ctx, hx, hy, 4.2, { r: 248, g: 250, b: 252, a: 240 });
      // Residual sparkles along the path.
      for (let i = 0; i < 5; i += 1) {
        const sp = pointAlongPolyline(pathPoints, rng());
        drawDot(ctx, sp[0], sp[1], 0.8 + rng() * 1.3, withAlpha(FROST_TINT, 80 + rng() * 90));
      }
    } else {
      strokePolyline(ctx, shown, parseColor("#38bdf8"), 3, { lineCap: "round", lineJoin: "round" });
      strokeArc(ctx, hx, hy, 10, parseColor("#fbbf24"), 2);
      drawDot(ctx, hx, hy, 4, parseColor("#f8fafc"));
    }
  }

  if (visual.label) {
    drawLegacyLabelPill(ctx, labelX, labelY, visual.label, canvasWidth, glass, fnv1aSeed(["label", visual.kind, visual.label, visual.x, visual.y]));
  }
}

export function renderLegacyVisuals(
  ctx: CanvasRenderingContext2D,
  visuals: LegacyVisual[],
  canvasWidth: number,
  canvasHeight: number,
  nowMs = Date.now(),
  style: OverlayRenderStyle = DEFAULT_OVERLAY_STYLE,
): void {
  if (!Array.isArray(visuals)) return;
  for (const visual of visuals) {
    if (!visual || visual.expiresAtMs <= nowMs) continue;
    const duration = Math.max(1, visual.expiresAtMs - visual.createdAtMs);
    const progress = Math.min(1, Math.max(0, (nowMs - visual.createdAtMs) / duration));
    const fade = progress > 0.75 ? (1 - progress) / 0.25 : 1;
    if (fade <= 0) continue;
    ctx.save();
    ctx.globalAlpha = fade;
    if (visual.kind === "annotation" && visual.item) {
      const mapper = createOverlayMapper([visual.screenW, visual.screenH], canvasWidth, canvasHeight);
      renderOverlayItem(ctx, visual.item, mapper, style);
    } else {
      drawLegacyActionVisual(ctx, visual, canvasWidth, canvasHeight, progress, style);
    }
    ctx.restore();
  }
}

// ---------------------------------------------------------------------------
// Top-level scene renderer
// ---------------------------------------------------------------------------

export function renderSnapshot(
  ctx: CanvasRenderingContext2D,
  snapshot: OverlaySnapshot | null | undefined,
  canvasWidth: number,
  canvasHeight: number,
  nowMs: number = Date.now(),
  options: RenderOptions = {},
): void {
  const now = typeof nowMs === "number" && Number.isFinite(nowMs) ? nowMs : Date.now();
  const style = options.style ?? DEFAULT_OVERLAY_STYLE;
  if (options.clear !== false && typeof ctx.clearRect === "function") {
    ctx.clearRect(0, 0, canvasWidth, canvasHeight);
  }
  const scene = composeOverlayScene(snapshot, options.legacy, now);
  const mapper = createOverlayMapper(scene.snapshot?.screen, canvasWidth, canvasHeight);
  if (scene.snapshot) {
    for (const item of scene.items) {
      const drag = options.drag;
      if (drag && item.kept && item.group_id === drag.group) {
        ctx.save();
        ctx.translate(drag.x, drag.y);
        renderOverlayItem(ctx, item, mapper, style);
        ctx.restore();
      } else {
        renderOverlayItem(ctx, item, mapper, style);
      }
    }
  }
  if (scene.legacy.length) {
    renderLegacyVisuals(ctx, scene.legacy, canvasWidth, canvasHeight, now, style);
  }
}
