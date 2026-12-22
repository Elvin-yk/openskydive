"""Generic quality audit and dependency-aware pruning for video-derived datasets.

The audit is deliberately rule-based and frame-neighbourhood based (no hard-coded
timestamps):

* burned-in caption/title boxes (dark/light box with text) and unboxed corner
  text overlays;
* large tutorial-style graphics overlaid on the canvas (e.g. stylus + arrow);
* global canvas zoom/pan via robust feature-tracked affine motion;
* canvas-rectangle jumps and UI-panel changes outside the canvas;
* layer visibility show/hide or whole-canvas content jumps outside the action bbox;
* grey/ambiguous video-heuristic eraser labels;
* unobserved stroke direction (no temporal direction cue);
* low confidence.

Each record is evaluated on observation / action / next frames (prev/next
recheck).  Flagged single-step records, their history dependants, records sharing
their observation image (as ``image``/``prev_image``), and every chunk depending
on them are removed; every removal is written with a reason.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .clean import detect_canvas_rect, detect_vector_canvas_rect, pad_canvas_rect
from .config import PipelineConfig
from .video_io import iter_rgb_frames, probe_video

# ---------------------------------------------------------------------------
# Low-level image detectors (work on a small 480-wide frame for speed)
# ---------------------------------------------------------------------------


def _work_rgb(rgb: np.ndarray, width: int = 480) -> np.ndarray:
    h, w = rgb.shape[:2]
    if w <= 0 or h <= 0:
        return rgb
    if w == width:
        return rgb
    nh = max(2, int(round(width * h / float(w))))
    interp = cv2.INTER_AREA if w > width else cv2.INTER_LINEAR
    return cv2.resize(rgb, (width, nh), interpolation=interp)


def _gray_sat(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mx = rgb.max(axis=2).astype(np.int16)
    mn = rgb.min(axis=2).astype(np.int16)
    return g, (mx - mn)


def _is_corner_band(cx: float, cy: float, w: int, h: int) -> bool:
    # Burned-in boxed captions are overwhelmingly bottom subtitles/chapters.
    # Restricting to the lower half avoids flagging top menu/toolbars in editor
    # screencasts (top unboxed text is handled by detect_corner_text_overlay).
    return cy > 0.55 * h


def detect_caption_box(rgb: np.ndarray) -> list[dict[str, Any]]:
    """Detect a burned-in caption/title box (flat dark/light box + text)."""
    work = _work_rgb(rgb)
    h, w = work.shape[:2]
    gray, sat = _gray_sat(work)
    out: list[dict[str, Any]] = []
    height = float(h)
    width = float(w)
    for polarity, base_mask in (
        # Near-black caption boxes (Krita/editor UI chrome is dark gray ~50-65,
        # so 72 merged the caption with the surrounding UI frame).
        ("dark", ((gray < 38) & (sat < 45)).astype(np.uint8)),
        ("light", ((gray > 192) & (sat < 50)).astype(np.uint8)),
    ):
        closed = cv2.morphologyEx(
            base_mask, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (11, 7)),
        )
        n, _labels, stats, _ = cv2.connectedComponentsWithStats(closed, 8)
        for i in range(1, n):
            x, y, bw, bh, area = (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                                  int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]),
                                  int(stats[i, cv2.CC_STAT_AREA]))
            if bw <= 0 or bh <= 0:
                continue
            if not (0.004 <= area / (width * height) <= 0.12):
                continue
            if not (0.055 * width <= bw <= 0.75 * width):
                continue
            if not (0.018 * height <= bh <= 0.16 * height):
                continue
            aspect = bw / float(bh)
            if not (1.4 <= aspect <= 14.0):
                continue
            cx, cy = x + bw / 2.0, y + bh / 2.0
            if not _is_corner_band(cx, cy, w, h):
                continue
            crop_g = gray[y:y + bh, x:x + bw]
            crop_base = base_mask[y:y + bh, x:x + bw]
            fill = float(crop_base.mean())
            if fill < 0.42:
                continue
            if polarity == "dark":
                text_mask = ((crop_g > 160) & (sat[y:y + bh, x:x + bw] < 65)).astype(np.uint8)
            else:
                text_mask = ((crop_g < 90) & (sat[y:y + bh, x:x + bw] < 65)).astype(np.uint8)
            text_frac = float(text_mask.mean())
            if not (0.004 <= text_frac <= 0.38):
                continue
            # Count small text-like components inside the box.
            ncomp, _l2, st2, _ = cv2.connectedComponentsWithStats(text_mask, 8)
            small = 0
            for j in range(1, ncomp):
                a = int(st2[j, cv2.CC_STAT_AREA])
                if 2 <= a <= max(12, int(0.02 * bw * bh)):
                    small += 1
            if small < 3 and text_frac < 0.012:
                continue
            out.append({
                "type": "caption_box", "polarity": polarity,
                "bbox": [x, y, bw, bh], "fill": round(fill, 3),
                "text_frac": round(text_frac, 3), "text_components": small,
            })
            break
    return out


def detect_corner_text_overlay(
    rgb: np.ndarray, canvas_rect: tuple[float, float, float, float] | None = None
) -> list[dict[str, Any]]:
    """Detect unboxed burned-in text clusters in a corner band (tutorial captions)."""
    work = _work_rgb(rgb)
    h, w = work.shape[:2]
    gray, sat = _gray_sat(work)
    bright = ((gray > 185) & (sat < 55)).astype(np.uint8)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, _labels, stats, _ = cv2.connectedComponentsWithStats(bright, 8)
    comps: list[tuple[int, int, int, int, int]] = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                              int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]),
                              int(stats[i, cv2.CC_STAT_AREA]))
        if 2 <= area <= 0.0015 * w * h and 0.006 * h <= bh <= 0.075 * h and bw <= 0.12 * w:
            comps.append((x, y, bw, bh, area))
    out: list[dict[str, Any]] = []
    zones = {
        "bottom_left": (0, int(0.72 * h), int(0.34 * w), int(0.94 * h)),
        "bottom_right": (int(0.66 * w), int(0.72 * h), w, int(0.94 * h)),
        "top_left": (0, int(0.05 * h), int(0.34 * w), int(0.20 * h)),
        "top_right": (int(0.66 * w), int(0.05 * h), w, int(0.20 * h)),
    }
    for name, (x0, y0, x1, y1) in zones.items():
        inside = [c for c in comps if x0 <= c[0] <= x1 and y0 <= c[1] <= y1
                  and c[0] + c[2] <= x1 and c[1] + c[3] <= y1]
        if len(inside) < 9:
            continue
        total = sum(c[4] for c in inside)
        if total < 0.00025 * w * h:
            continue
        xs = [c[0] for c in inside] + [c[0] + c[2] for c in inside]
        ys = [c[1] for c in inside]
        span_x = max(xs) - min(xs)
        span_y = max(c[1] + c[3] for c in inside) - min(ys)
        if span_x < 0.045 * w or span_y > 0.16 * h:
            continue
        # one or two text lines, not scattered UI icons everywhere
        if len(inside) > 160:
            continue
        # Tool palettes often have many bright icons in a small grid. Require
        # a line of glyphs with a common baseline and horizontal extent.
        if canvas_rect is not None:
            left, top, right, bottom = canvas_rect
            if (max(xs) < left*w or min(xs) > right*w or
                    max(c[1]+c[3] for c in inside) < top*h or min(ys) > bottom*h):
                continue
        if not _has_text_line(inside, w):
            continue
        out.append({"type": "corner_text", "zone": name, "components": len(inside),
                    "span": [span_x, span_y]})
        break
    return out


def _has_text_line(components: list[tuple[int, int, int, int, int]], width: int) -> bool:
    for _, y, _, height, _ in components:
        baseline = y + height
        line = [c for c in components if abs(c[1] + c[3] - baseline) <= 1
                and 0.5 * height <= c[3] <= 2 * height]
        if len(line) >= 5:
            extent = max(c[0]+c[2] for c in line) - min(c[0] for c in line)
            if extent >= max(0.06 * width, 4 * height):
                return True
    return False


def detect_tutorial_graphic(rgb: np.ndarray, canvas_rect: tuple[float, float, float, float] | None = None) -> list[dict[str, Any]]:
    """Detect large tutorial graphics overlaid on the canvas (e.g. stylus + arrow)."""
    work = _work_rgb(rgb)
    h, w = work.shape[:2]
    mx = work.max(axis=2)
    mn = work.min(axis=2)
    sat = mx.astype(np.int16) - mn.astype(np.int16)
    very_dark = ((mx < 48) & (sat < 48)).astype(np.uint8)
    very_dark = cv2.morphologyEx(very_dark, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _labels, stats, _ = cv2.connectedComponentsWithStats(very_dark, 8)
    # vivid orange/red accent (arrow) pixels
    r = work[:, :, 0].astype(np.int16)
    g = work[:, :, 1].astype(np.int16)
    b = work[:, :, 2].astype(np.int16)
    accent = ((r > 165) & (g > 45) & (g < 190) & (b < 95) & (r > g + 45)).astype(np.uint8)
    out: list[dict[str, Any]] = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                              int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]),
                              int(stats[i, cv2.CC_STAT_AREA]))
        if bw <= 0 or bh <= 0:
            continue
        af = area / float(w * h)
        if not (0.0018 <= af <= 0.08):
            continue
        hf, wf = bh / float(h), bw / float(w)
        fill = area / float(bw * bh)
        aspect = bh / float(bw)
        cx, cy = (x + bw / 2.0) / w, (y + bh / 2.0) / h
        if canvas_rect is not None:
            rx0, ry0, rx1, ry1 = canvas_rect
            if not (rx0 - 0.05 <= cx <= rx1 + 0.05 and ry0 - 0.05 <= cy <= ry1 + 0.05):
                continue
        # tall solid dark object (stylus-like) or horizontal dark banner
        tall = (hf >= 0.20 and wf <= 0.30 and aspect >= 1.8 and fill >= 0.30)
        banner = (wf >= 0.22 and hf >= 0.07 and fill >= 0.45)
        if not (tall or banner):
            continue
        # require nearby vivid accent or another text cluster for tutorial graphics
        pad_x, pad_y = int(0.10 * w), int(0.08 * h)
        ax0, ay0 = max(0, x - pad_x), max(0, y - pad_y)
        ax1, ay1 = min(w, x + bw + pad_x), min(h, y + bh + pad_y)
        accent_near = int(accent[ay0:ay1, ax0:ax1].sum())
        if tall and accent_near < 12 and af < 0.012:
            continue
        if banner and accent_near < 8 and af < 0.02:
            continue
        score = min(1.0, fill * max(hf, wf) * (1.0 + accent_near / 100.0))
        out.append({
            "type": "tutorial_graphic", "bbox": [x, y, bw, bh], "area_frac": round(af, 4),
            "bbox_h_frac": round(hf, 3), "bbox_w_frac": round(wf, 3),
            "fill": round(fill, 3), "accent_near": accent_near, "score": round(score, 3),
        })
        break
    return out


def detect_overlays(rgb: np.ndarray, canvas_rect: tuple[float, float, float, float] | None = None) -> list[dict[str, Any]]:
    issues: list[dict[str, Any]] = []
    issues.extend(detect_caption_box(rgb))
    issues.extend(detect_corner_text_overlay(rgb, canvas_rect))
    issues.extend(detect_tutorial_graphic(rgb, canvas_rect))
    return issues


def rect_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])
    iw, ih = max(0.0, x1 - x0), max(0.0, y1 - y0)
    inter = iw * ih
    ua = max(0.0, (a[2] - a[0]) * (a[3] - a[1])) + max(0.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return float(inter / ua) if ua > 0 else 0.0


def estimate_global_motion(
    prev_gray: np.ndarray,
    cur_gray: np.ndarray,
    *,
    max_shift_px: float = 4.0,
    max_scale_dev: float = 0.015,
    work_width: int = 480,
) -> dict[str, Any]:
    """Feature-tracked similarity motion between two frames (scale + translation)."""
    ph, pw = prev_gray.shape[:2]
    scale_to_work = work_width / float(pw)
    a = cv2.resize(prev_gray, (work_width, max(2, int(round(ph * scale_to_work)))), interpolation=cv2.INTER_AREA)
    b = cv2.resize(cur_gray, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    out = {"shift_px": 0.0, "scale": 1.0, "inlier_ratio": 0.0, "flagged": False, "method": "none"}
    try:
        p0 = cv2.goodFeaturesToTrack(a, maxCorners=250, qualityLevel=0.01, minDistance=8)
    except Exception:
        p0 = None
    if p0 is not None and len(p0) >= 12:
        p1, st, _err = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=3)
        ok = (st.reshape(-1) == 1) if st is not None else np.zeros(len(p0), dtype=bool)
        src = p0.reshape(-1, 2)[ok]
        dst = p1.reshape(-1, 2)[ok] if p1 is not None else np.zeros((0, 2))
        if len(src) >= 10:
            mat, inliers = cv2.estimateAffinePartial2D(
                src, dst, method=cv2.RANSAC, ransacReprojThreshold=2.0, maxIters=2000,
            )
            if mat is not None:
                mm = mat[:, :2]
                scale = float(math.sqrt(abs(np.linalg.det(mm))))
                tx, ty = float(mat[0, 2]), float(mat[1, 2])
                inlier_ratio = float(inliers.mean()) if inliers is not None else 0.0
                shift_ref = math.hypot(tx, ty) / max(scale_to_work, 1e-6)
                out.update({
                    "shift_px": round(shift_ref, 3), "scale": round(scale, 4),
                    "inlier_ratio": round(inlier_ratio, 3), "method": "lk_affine",
                })
                if inlier_ratio >= 0.25 and (abs(scale - 1.0) > max_scale_dev or shift_ref > max_shift_px):
                    out["flagged"] = True
                return out
    # fallback: phase correlation translation
    try:
        pa = a.astype(np.float32)
        pb = b.astype(np.float32)
        (dx, dy), resp = cv2.phaseCorrelate(pa, pb)
        if math.isfinite(dx) and math.isfinite(dy) and math.isfinite(resp) and resp >= 0.15:
            shift_ref = math.hypot(dx, dy) / max(scale_to_work, 1e-6)
            out.update({"shift_px": round(shift_ref, 3), "inlier_ratio": round(float(resp), 3),
                        "method": "phase"})
            if shift_ref > max_shift_px:
                out["flagged"] = True
    except Exception:
        pass
    return out


def _crop_gray_rect(gray: np.ndarray, rect: tuple[float, float, float, float] | None) -> np.ndarray:
    """Crop a gray frame to a normalized canvas rectangle (fallback: full frame)."""
    if rect is None:
        return gray
    h, w = gray.shape[:2]
    x0 = max(0, min(w - 1, int(rect[0] * w)))
    y0 = max(0, min(h - 1, int(rect[1] * h)))
    x1 = max(x0 + 1, min(w, int(rect[2] * w)))
    y1 = max(y0 + 1, min(h, int(rect[3] * h)))
    if x1 - x0 < 24 or y1 - y0 < 24:
        return gray
    return gray[y0:y1, x0:x1]


def ui_change_frac(
    prev_gray: np.ndarray,
    cur_gray: np.ndarray,
    canvas_rect: tuple[float, float, float, float] | None = None,
    *,
    work_width: int = 240,
) -> float:
    """Fraction of pixels changed outside the canvas rectangle."""
    ph, pw = prev_gray.shape[:2]
    s = work_width / float(pw)
    wh = max(2, int(round(ph * s)))
    a = cv2.resize(prev_gray, (work_width, wh), interpolation=cv2.INTER_AREA)
    b = cv2.resize(cur_gray, (work_width, wh), interpolation=cv2.INTER_AREA)
    changed = np.abs(a.astype(np.int16) - b.astype(np.int16)) > 25
    if canvas_rect is not None:
        x0 = max(0, min(work_width - 1, int((canvas_rect[0] - 0.01) * work_width)))
        y0 = max(0, min(wh - 1, int((canvas_rect[1] - 0.01) * wh)))
        x1 = max(x0 + 1, min(work_width, int((canvas_rect[2] + 0.01) * work_width)))
        y1 = max(y0 + 1, min(wh, int((canvas_rect[3] + 0.01) * wh)))
        changed[y0:y1, x0:x1] = False
    return float(changed.mean())


def _action_bbox_small(
    rec: dict[str, Any],
    w: int,
    h: int,
    *,
    native_width: int,
    pad_extra: float = 4.0,
) -> tuple[int, int, int, int] | None:
    """Approximate action region in the small audit frame (norm1000 input)."""
    action = ((rec.get("target") or {}).get("action") or {})
    meta = rec.get("meta") or {}
    pts: list[tuple[float, float]] = []

    def _norm(x: Any, y: Any) -> tuple[float, float]:
        return float(x) / 1000.0 * (w - 1), float(y) / 1000.0 * (h - 1)

    raw_pts = action.get("points") or (meta.get("pixel") or {}).get("points") or []
    if raw_pts:
        pts = [_norm(p[0], p[1]) for p in raw_pts if len(p) >= 2]
    elif action.get("type") == "annotate":
        shape = str(action.get("shape") or "")
        if shape in {"rect", "box", "line", "arrow"} and "x" in action and "to_x" in action:
            pts = [_norm(action["x"], action["y"]), _norm(action["to_x"], action["to_y"])]
        elif "x" in action and "y" in action and "radius" in action:
            cx, cy = _norm(action["x"], action["y"])
            r = float(action["radius"]) / 1000.0 * max(w, h)
            pts = [(cx - r, cy - r), (cx + r, cy + r)]
        elif "x" in action and "y" in action and "to_x" in action:
            pts = [_norm(action["x"], action["y"]), _norm(action["to_x"], action["to_y"])]
    if not pts:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    thick_full = float(action.get("width") or 0.0)
    thick_small = thick_full * (w / float(max(1, native_width)))
    pad = max(3.0, thick_small * 2.0 + 3.0) + pad_extra
    return (
        max(0, int(min(xs) - pad)),
        max(0, int(min(ys) - pad)),
        min(w, int(max(xs) + pad + 1)),
        min(h, int(max(ys) + pad + 1)),
    )


def layer_change_metrics(
    rgb_obs: np.ndarray,
    rgb_act: np.ndarray,
    rgb_next: np.ndarray,
    rec: dict[str, Any],
    *,
    native_width: int,
    diff_threshold: int = 24,
    pad_extra: float = 4.0,
) -> dict[str, Any] | None:
    """Detect a layer show/hide / whole-canvas change outside the action region.

    A layer visibility toggle changes a large coherent part of the canvas while
    the recorded single-action path only covers a small bbox. Compare the
    observation/action/next frames and measure RGB-max-channel change outside
    an action-bbox allowance. Ordinary strokes/fills stay inside the allowance;
    a layer toggle (or canvas-content jump) leaves a large outside fraction.
    """
    if rgb_obs.shape != rgb_act.shape or rgb_obs.shape != rgb_next.shape:
        return None
    h, w = rgb_obs.shape[:2]
    bbox = _action_bbox_small(rec, w, h, native_width=native_width, pad_extra=pad_extra)
    if bbox is None:
        return None
    allow = np.zeros((h, w), dtype=bool)
    x0, y0, x1, y1 = bbox
    allow[y0:y1, x0:x1] = True
    pairs = {
        "obs_to_act": (rgb_obs, rgb_act),
        "act_to_next": (rgb_act, rgb_next),
        "obs_to_next": (rgb_obs, rgb_next),
    }
    metrics: dict[str, Any] = {"action_bbox_small": list(bbox), "pairs": {}, "max_outside_action_frac": 0.0}
    best_pair = None
    for name, (fa, fb) in pairs.items():
        diff = np.max(np.abs(fa.astype(np.int16) - fb.astype(np.int16)), axis=2) > int(diff_threshold)
        total_frac = float(diff.mean())
        outside = diff & ~allow
        outside_frac = float(outside.mean())
        outside_px = int(outside.sum())
        metrics["pairs"][name] = {
            "total_changed_frac": round(total_frac, 5),
            "outside_action_frac": round(outside_frac, 5),
            "outside_action_px": outside_px,
        }
        if outside_frac > metrics["max_outside_action_frac"]:
            metrics["max_outside_action_frac"] = round(outside_frac, 5)
            best_pair = name
    metrics["max_pair"] = best_pair
    return metrics


# ---------------------------------------------------------------------------
# Dataset-level audit (streams the source video once at audit_fps)
# ---------------------------------------------------------------------------


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _single_compact(rec: dict[str, Any]) -> str:
    meta = rec.get("meta") or {}
    if meta.get("compact"):
        return str(meta["compact"])
    target = rec.get("target") or {}
    compact = str(target.get("compact") or "")
    if " conf=" in compact:
        compact = compact.rsplit(" conf=", 1)[0].strip()
    return compact


def _canvas_path_issue(
    rec: dict[str, Any], frames: dict[str, Any], size: tuple[int, int], details: dict[str, Any],
) -> str | None:
    """Compare path length, not vertex counts, with unpadded document edges."""
    meta = rec.get("meta") or {}
    action = (rec.get("target") or {}).get("action") or {}
    if action.get("type") != "ink" or meta.get("action_source") == "input_log":
        return None
    obs, act, after = [(frames.get(k) or {}).get("document") for k in ("i_obs", "i_act", "i_next")]
    if obs is None or act is None:
        return None
    # Prefer the original polyline. Older datasets retain only norm1000.
    points = (meta.get("pixel") or {}).get("points")
    w, h = size
    if not points:
        if rec.get("coord_space", "norm1000") != "norm1000":
            return None
        points = action.get("points")
        if not points:
            return None
        points = np.asarray(points, dtype=float) * [(w - 1) / 1000, (h - 1) / 1000]
    path = np.asarray(points, dtype=float)
    if len(path) < 2:
        return None
    # One detector cell covers rounding and downsampling at the source scale.
    cell = max(1.0, w / 320)
    lengths = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    if lengths[-1] < cell:
        return None
    samples = np.linspace(0, lengths[-1], max(2, int(np.ceil(lengths[-1] * 2 / cell))))
    xy = np.column_stack([np.interp(samples, lengths, axis) for axis in path.T])
    boxes = np.asarray([box for box in (obs, act, after) if box is not None]) * [w, h, w, h]
    # A stray endpoint is not enough. Require most of the path to be
    # outside even the union of the plausible document positions.
    lo, hi = boxes[:, :2].min(axis=0), boxes[:, 2:].max(axis=0)
    outside = ((xy < lo - cell) | (xy >= hi + cell)).any(axis=1)
    details["canvas"] = {
        "boxes_px": np.rint(boxes).astype(int).tolist(),
        "outside_length_fraction": round(float(outside.mean()), 3),
    }
    if after is not None and outside.mean() > 0.5:
        return "stroke_outside_canvas"
    # A narrow moving edge barely changes whole-document IoU. Check if
    # the path follows that same edge during the observation-to-action pair.
    for edge, name in enumerate(("left", "top", "right", "bottom")):
        a, b = boxes[:2, edge]
        if abs(b - a) < 2 * cell:
            continue
        axis = edge % 2
        near = (xy[:, axis] >= min(a, b) - 2 * cell) & (xy[:, axis] <= max(a, b) + 2 * cell)
        if near.mean() > 0.5 and np.ptp(xy[near, 1 - axis]) >= 4 * cell:
            details["canvas"]["moving_edge"] = name
            return "stroke_tracks_moving_canvas_border"
    return None



def _action_bbox_norm(action: dict[str, Any], aspect: float) -> tuple[float, float, float, float] | None:
    """Return normalized (x0, y0, x1, y1) bbox for a vector/annotation action.

    ``aspect`` is frame width / height, used to convert the norm1000 radius
    (normalized to width) into a height-normalized extent for circles.
    """
    if not isinstance(action, dict):
        return None
    shape = str(action.get("shape") or "").lower()
    typ = str(action.get("type") or "").lower()
    if typ == "ink" or shape == "polyline":
        pts = action.get("points") or []
        xy: list[tuple[float, float]] = []
        for item in pts:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                try:
                    xy.append((float(item[0]) / 1000.0, float(item[1]) / 1000.0))
                except (TypeError, ValueError):
                    continue
        if not xy:
            return None
        xs = [pt[0] for pt in xy]
        ys = [pt[1] for pt in xy]
        return (min(xs), min(ys), max(xs), max(ys))
    if shape in {"rect", "box", "line", "arrow"} and "x" in action and "to_x" in action:
        try:
            x, y = float(action["x"]) / 1000.0, float(action["y"]) / 1000.0
            tx, ty = float(action["to_x"]) / 1000.0, float(action["to_y"]) / 1000.0
        except (TypeError, ValueError):
            return None
        return (min(x, tx), min(y, ty), max(x, tx), max(y, ty))
    if shape == "circle" and action.get("radius") is not None:
        try:
            cx, cy = float(action["x"]) / 1000.0, float(action["y"]) / 1000.0
            r = abs(float(action["radius"])) / 1000.0
        except (TypeError, ValueError):
            return None
        ry = r * max(0.1, float(aspect))
        return (cx - r, cy - ry, cx + r, cy + ry)
    return None


def vector_bbox_in_canvas(
    bbox: tuple[float, float, float, float],
    canvas_rect: tuple[float, float, float, float] | None,
    *,
    slack: float = 0.015,
    min_inside_frac: float = 0.70,
) -> tuple[bool, float, bool]:
    """Check whether a shape's bbox lies inside the detected canvas rectangle.

    Returns ``(ok, inside_fraction_of_bbox_area, center_inside)``. Desktop
    selection boxes, toolbars and title-bar rectangles fall outside the canvas
    and are rejected here.
    """
    if canvas_rect is None:
        return False, 0.0, False
    x0, y0, x1, y1 = bbox
    c0x, c0y, c1x, c1y = canvas_rect
    cx0, cy0 = max(0.0, c0x - slack), max(0.0, c0y - slack)
    cx1, cy1 = min(1.0, c1x + slack), min(1.0, c1y + slack)
    bw = max(1e-6, x1 - x0)
    bh = max(1e-6, y1 - y0)
    ix0, iy0 = max(x0, cx0), max(y0, cy0)
    ix1, iy1 = min(x1, cx1), min(y1, cy1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    inside = inter / (bw * bh)
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    center_inside = bool(cx0 <= cx <= cx1 and cy0 <= cy <= cy1)
    return bool(inside >= min_inside_frac and center_inside), float(inside), center_inside


def vector_persistence_metrics(
    rgb_obs: np.ndarray,
    rgb_act: np.ndarray,
    rgb_persist: np.ndarray,
    bbox: tuple[float, float, float, float],
    *,
    change_thr: float = 12.0,
    margin: float = 0.012,
) -> dict[str, Any]:
    """Measure whether changed pixels inside ``bbox`` persist >=0.6s later.

    A transient mouse marquee/dashed selection rectangle vanishes after mouse
    release; a fitted real shape (rect/circle/line/polyline) keeps its changed
    pixels in the later frame.
    """
    if rgb_obs.shape != rgb_act.shape or rgb_obs.shape != rgb_persist.shape:
        return {"ok": False, "ratio": 0.0, "changed_px": 0, "reason": "shape_mismatch"}
    th, tw = rgb_obs.shape[:2]
    x0 = max(0, int(round((bbox[0] - margin) * tw)))
    y0 = max(0, int(round((bbox[1] - margin) * th)))
    x1 = min(tw, int(round((bbox[2] + margin) * tw)) + 1)
    y1 = min(th, int(round((bbox[3] + margin) * th)) + 1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return {"ok": False, "ratio": 0.0, "changed_px": 0, "reason": "bbox_too_small"}
    o = rgb_obs[y0:y1, x0:x1].astype(np.int16)
    a = rgb_act[y0:y1, x0:x1].astype(np.int16)
    pr = rgb_persist[y0:y1, x0:x1].astype(np.int16)
    changed = np.max(np.abs(a - o), axis=2) > change_thr
    changed_px = int(changed.sum())
    if changed_px < 3:
        return {"ok": False, "ratio": 0.0, "changed_px": changed_px, "reason": "no_changed_pixels"}
    kept = np.max(np.abs(pr - o), axis=2) > max(4.0, change_thr * 0.6)
    ratio = float((changed & kept).sum()) / float(changed_px)
    same_as_act = np.max(np.abs(pr - a), axis=2) <= max(20.0, change_thr * 1.6)
    act_ratio = float((changed & kept & same_as_act).sum()) / float(changed_px)
    ok = bool(ratio >= 0.50 and act_ratio >= 0.35)
    return {
        "ok": ok,
        "ratio": round(ratio, 3),
        "same_as_act_ratio": round(act_ratio, 3),
        "changed_px": changed_px,
        "reason": "ok" if ok else "vanished_or_changed",
    }


def audit_dataset_quality(
    dataset_dir: Path,
    cfg: PipelineConfig,
    *,
    logger: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Audit single-step records against the source video using generic rules.

    Returns ``{"flags": {single_id: [reasons]}, "details": {...}, "report": ...}``.
    """
    dataset_dir = Path(dataset_dir)
    source = _load_json(dataset_dir / "source.json")
    video = Path(source.get("video") or cfg.video)
    probe = probe_video(video)
    rows: list[dict[str, Any]] = []
    for name in ("train.jsonl", "eval.jsonl"):
        p = dataset_dir / name
        if p.is_file():
            rows.extend(json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip())
    singles = [r for r in rows if r.get("target_kind", "single") == "single"]
    if not singles:
        return {"flags": {}, "details": {}, "report": {"singles": 0}}

    fps = float(cfg.audit_fps)
    vector_mode = bool(getattr(cfg, "vector_mode", False))
    persist_s = float(getattr(cfg, "vector_shape_min_persist_s", 0.6) or 0.6)
    persist_delta = max(1, int(math.ceil(persist_s * fps)))
    # Build audit indices per single (observation, action, next, persistence).
    per_single: dict[str, dict[str, Any]] = {}
    needed: set[int] = set()
    for rec in singles:
        meta = rec.get("meta") or {}
        t_act = float(meta.get("timestamp_s") if meta.get("timestamp_s") is not None else 0.0)
        t_obs = float(meta.get("obs_timestamp_s") if meta.get("obs_timestamp_s") is not None else max(0.0, t_act - 1.0 / fps))
        i_obs = int(round(t_obs * fps))
        i_act = int(round(t_act * fps))
        if i_act <= i_obs:
            i_act = i_obs + 1
        i_next = i_act + 1
        i_persist = i_act + persist_delta
        per_single[rec["id"]] = {
            "rec": rec, "i_obs": i_obs, "i_act": i_act, "i_next": i_next, "i_persist": i_persist,
        }
        needed.update({i_obs, i_act, i_next})
        if vector_mode:
            needed.add(i_persist)

    width = int(cfg.audit_width)
    height = max(2, int(round(width * probe["height"] / float(probe["width"]))))
    feats: dict[int, dict[str, Any]] = {}
    last_needed = max(needed) if needed else -1
    for idx, _ts, rgb in iter_rgb_frames(video, fps, width, height, max_frames=cfg.max_frames):
        if idx in needed:
            if getattr(cfg, "vector_mode", False):
                document = None
                rect = detect_vector_canvas_rect(rgb, work_width=320, margin=float(getattr(cfg, "canvas_margin", 0.0) or 0.0))
            else:
                document = detect_canvas_rect(rgb, work_width=320, margin=0.0)
                rect = pad_canvas_rect(document) if document is not None else None
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            overlays = detect_overlays(rgb, rect)
            small_h = max(2, int(round(240 * height / float(width))))
            feats[idx] = {
                "rect": rect,
                "document": document if cfg.per_frame_canvas_filter else None,
                "overlays": overlays,
                "gray": cv2.resize(gray, (240, small_h), interpolation=cv2.INTER_AREA),
                "rgb": cv2.resize(rgb, (240, small_h), interpolation=cv2.INTER_AREA),
            }
        if idx > last_needed + 2:
            break

    flags: dict[str, list[str]] = {}
    details: dict[str, dict[str, Any]] = {}
    for sid, info in per_single.items():
        rec = info["rec"]
        meta = rec.get("meta") or {}
        reasons: list[str] = []
        det: dict[str, Any] = {}
        frames = {k: feats.get(info[k]) for k in ("i_obs", "i_act", "i_next")}
        if any(frame is None for frame in frames.values()):
            reasons.append("missing_audit_frame")
        # 1) overlays (obs/action/next recheck)
        ov_hits: list[str] = []
        for label, fr in frames.items():
            if fr is None:
                continue
            for issue in fr["overlays"]:
                ov_hits.append(f"{label}:{issue['type']}")
        if ov_hits:
            issue_types = sorted({h.split(":", 1)[1] for h in ov_hits})
            reasons.append("observed_overlay:" + ",".join(issue_types))
            det["overlay_hits"] = ov_hits
        # 2) global motion + UI + rect stability on [obs->act, act->next]
        pairs = [(info["i_obs"], info["i_act"]), (info["i_act"], info["i_next"])]
        motion_any = False
        ui_any = False
        rect_any = False
        for a_i, b_i in pairs:
            fa, fb = feats.get(a_i), feats.get(b_i)
            if fa is None or fb is None:
                continue
            rect_a, rect_b = fa.get("rect"), fb.get("rect")
            motion_rect = rect_b or rect_a
            mot = estimate_global_motion(
                _crop_gray_rect(fa["gray"], motion_rect),
                _crop_gray_rect(fb["gray"], motion_rect),
                max_shift_px=cfg.audit_max_shift_px,
                max_scale_dev=cfg.audit_max_scale_dev,
            )
            if mot["flagged"]:
                motion_any = True
                det.setdefault("motion", []).append(mot)
            rect_use = rect_b or rect_a
            ui_frac = ui_change_frac(fa["gray"], fb["gray"], rect_use)
            det.setdefault("ui_change_frac", []).append(round(ui_frac, 5))
            if ui_frac > cfg.audit_max_ui_change_frac:
                ui_any = True
            ra, rb = fa.get("rect"), fb.get("rect")
            if ra is not None and rb is not None:
                iou = rect_iou(ra, rb)
                area_a = max(1e-6, (ra[2] - ra[0]) * (ra[3] - ra[1]))
                area_b = max(1e-6, (rb[2] - rb[0]) * (rb[3] - rb[1]))
                ratio = area_b / area_a
                edge_shift = max(abs(float(rb[i]) - float(ra[i])) for i in range(4))
                det.setdefault("rect_iou", []).append(round(iou, 3))
                det.setdefault("rect_edge_shift", []).append(round(edge_shift, 4))
                max_edge = float(getattr(cfg, "audit_rect_max_edge_shift", 0.01) or 0.01)
                # An edge can jump by ~2% of frame width (canvas border/UI strip
                # bleed) while IoU stays >0.85 because the canvas is large; check
                # the absolute edge displacement as well to catch border blobs.
                if iou < cfg.audit_rect_min_iou or not (0.78 <= ratio <= 1.28) or edge_shift > max_edge:
                    rect_any = True
            elif (ra is None) != (rb is None):
                rect_any = True
        if motion_any:
            reasons.append("global_motion_zoom_pan")
        if rect_any:
            reasons.append("canvas_view_change")
        if ui_any:
            reasons.append("ui_panel_or_toolbar_change")
        # Pixel polylines are in the exported observation's coordinate system.
        w, h = rec.get("screen_size") or (probe["width"], probe["height"])
        issue = _canvas_path_issue(rec, frames, (w, h), det)
        if issue:
            reasons.append(issue)
        # 2b) layer visibility toggle / whole-canvas content jump outside action
        if cfg.drop_layer_visibility_change:
            rf = [frames.get(k) for k in ("i_obs", "i_act", "i_next")]
            if all(f is not None for f in rf):
                lc = layer_change_metrics(
                    rf[0]["rgb"], rf[1]["rgb"], rf[2]["rgb"], rec,
                    native_width=int(probe["width"]),
                )
                if lc is not None:
                    det["layer_change"] = lc
                    if lc["max_outside_action_frac"] >= float(cfg.layer_change_min_frac):
                        reasons.append("layer_visibility_change_suspected")
        # 2c) vector/annotation profile: fitted shape must stay inside the
        # document canvas and persist >= vector_shape_min_persist_s (kills
        # transient mouse marquee/dashed selection rectangles and desktop chrome).
        if vector_mode:
            action_vec = ((rec.get("target") or {}).get("action") or {})
            aspect = float(probe["width"]) / max(1.0, float(probe["height"]))
            bbox = _action_bbox_norm(action_vec, aspect)
            rect_act = (frames.get("i_act") or {}).get("rect") or (frames.get("i_obs") or {}).get("rect")
            if bbox is None:
                reasons.append("vector_shape_geometry_missing")
                det["vector_bbox_norm"] = None
            else:
                det["vector_bbox_norm"] = [round(v, 4) for v in bbox]
                ok_canvas, inside_frac, center_inside = vector_bbox_in_canvas(bbox, rect_act)
                det["vector_canvas"] = {
                    "rect": [round(v, 4) for v in rect_act] if rect_act is not None else None,
                    "inside_frac": round(inside_frac, 3),
                    "center_inside": center_inside,
                }
                if rect_act is None:
                    reasons.append("vector_canvas_not_detected")
                elif not ok_canvas:
                    reasons.append("vector_shape_outside_canvas")
                fr_obs = frames.get("i_obs")
                fr_act = frames.get("i_act")
                fr_persist = feats.get(info["i_persist"])
                if fr_obs is None or fr_act is None or fr_persist is None:
                    reasons.append("vector_persist_frame_missing")
                else:
                    pm = vector_persistence_metrics(
                        fr_obs["rgb"], fr_act["rgb"], fr_persist["rgb"], bbox,
                    )
                    pm["delta_frames"] = persist_delta
                    pm["persist_s"] = round(persist_delta / fps, 3)
                    det["vector_persistence"] = pm
                    if not pm.get("ok"):
                        reasons.append("vector_shape_not_persistent")
        # 3) eraser heuristic is ambiguous for video-only sources
        if cfg.drop_ambiguous_eraser and meta.get("tool") == "eraser":
            reasons.append("ambiguous_eraser_tool_video_heuristic")
        # 4) unobserved direction matters for ordered strokes/lines; boxes and
        # circles are coordinate-normalized (min/max, center/radius) and cannot
        # be direction-reversed.
        direction = meta.get("direction_source")
        action_obj = ((rec.get("target") or {}).get("action") or {})
        shape_kind = str(meta.get("shape_kind") or action_obj.get("shape") or action_obj.get("type") or "")
        ordered_geometry = shape_kind in {"stroke", "line"}
        if cfg.drop_unobserved_direction and ordered_geometry and direction not in {"growth", "prev_end"}:
            reasons.append("unobserved_stroke_direction")
        # 5) low confidence
        conf = (rec.get("target") or {}).get("confidence")
        if conf is not None and float(conf) < cfg.audit_min_confidence:
            reasons.append(f"low_confidence:{float(conf):.1f}")
        if reasons:
            flags[sid] = reasons
            details[sid] = det
    report = {
        "singles": len(singles),
        "flagged_singles": len(flags),
        "reason_counts": dict(Counter(r.split(":", 1)[0] for rs in flags.values() for r in rs)),
        "audit_fps": fps,
        "audit_width": width,
    }
    if logger:
        logger(f"  [quality] audited {len(singles)} singles -> {len(flags)} flagged "
               f"({report['reason_counts']})")
    return {"flags": flags, "details": details, "report": report}


# ---------------------------------------------------------------------------
# Dependency-aware pruning of records
# ---------------------------------------------------------------------------


def _record_timestamp(rec: dict[str, Any]) -> float:
    meta = rec.get("meta") or {}
    for key in ("timestamp_s", "obs_timestamp_s"):
        if meta.get(key) is not None:
            return float(meta[key])
    ts = meta.get("timestamps_s")
    if isinstance(ts, list) and ts:
        return float(ts[0])
    return 0.0


def _chunk_member_ids(
    rec: dict[str, Any],
    by_task_compact: dict[tuple[str, str], list[dict[str, Any]]],
) -> list[str]:
    meta = rec.get("meta") or {}
    task_id = str(rec.get("task_id") or "")
    if meta.get("source_single_id"):
        return [str(meta["source_single_id"])]
    declared = meta.get("source_single_ids", meta.get("member_single_ids"))
    lines = meta.get("compacts")
    if not isinstance(lines, list):
        target = rec.get("target") or {}
        lines = target.get("compact_lines")
        if not isinstance(lines, list):
            compact = str(target.get("compact") or "")
            lines = [ln.rsplit(" conf=", 1)[0].strip() for ln in compact.splitlines() if ln.strip()]
    images = meta.get("obs_images")
    if not isinstance(images, list):
        images = [rec.get("image")]
    members: list[str] = []
    for i, line in enumerate(lines):
        cands = by_task_compact.get((task_id, str(line)), [])
        img = images[i] if i < len(images) else None
        matches = [c for c in cands if not img or c.get("image") == img]
        if declared is not None:
            if not isinstance(declared, list) or len(declared) != len(lines):
                return []
            matches = [c for c in matches if c["id"] == declared[i]]
        if len(matches) != 1:
            return []
        members.append(str(matches[0]["id"]))
    return members if len(set(members)) == len(members) else []


def prune_records(
    rows: list[dict[str, Any]],
    flags: dict[str, list[str]],
    cfg: PipelineConfig,
    *,
    details: dict[str, dict[str, Any]] | None = None,
    extra_rejections: dict[str, list[str]] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Remove flagged records, dependent history records, shared-observation
    dependants and every chunk referencing removed singles."""
    details = details or {}
    singles = sorted(
        (r for r in rows if r.get("target_kind", "single") == "single"),
        key=lambda r: (str(r.get("task_id")), int(r.get("step") or 0), _record_timestamp(r), str(r.get("id"))),
    )
    single_by_id = {str(r["id"]): r for r in singles}
    by_task_compact: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in singles:
        by_task_compact[(str(r.get("task_id")), _single_compact(r))].append(r)

    members_by_record: dict[str, list[str]] = {}
    for r in rows:
        rid = str(r["id"])
        if r.get("target_kind") == "chunk":
            members_by_record[rid] = _chunk_member_ids(r, by_task_compact)
        else:
            members_by_record[rid] = [rid]

    invalid_history: set[str] = set()

    def history_ids(rec: dict[str, Any]) -> list[str]:
        task_id = str(rec.get("task_id"))
        hist = rec.get("history") or []
        declared = (rec.get("meta") or {}).get("history_ids")
        if not isinstance(hist, list) or (
            declared is not None and (not isinstance(declared, list) or len(declared) != len(hist))
        ):
            invalid_history.add(str(rec["id"]))
            return []
        rec_ts = _record_timestamp(rec)
        start_step = int(rec.get("step") or 0)
        out: list[str] = []
        # Walk backwards so repeated commands bind to distinct, nearest
        # earlier occurrences in legacy exports without history ids.
        for i in reversed(range(len(hist))):
            cands = by_task_compact.get((task_id, str(hist[i])), [])
            for c in reversed(cands):
                if declared is not None and declared[i] != c["id"]:
                    continue
                step, ts = int(c.get("step") or 0), _record_timestamp(c)
                if (step < start_step and ts <= rec_ts + 1e-6) or (not start_step and ts < rec_ts):
                    out.append(str(c["id"]))
                    start_step, rec_ts = step, ts
                    break
            else:
                if declared is not None:
                    invalid_history.add(str(rec["id"]))
        return out[::-1]

    history_by_record = {str(r["id"]): history_ids(r) for r in rows}
    rejections: dict[str, list[str]] = {}
    layers: dict[str, str] = {}
    for rid in invalid_history:
        rejections[rid] = ["invalid_history_ids"]
        layers[rid] = "structural"
    for sid, rs in flags.items():
        if sid in single_by_id:
            rejections[sid] = list(rs)
            layers[sid] = "flagged_single"
    for sid, rs in (extra_rejections or {}).items():
        if sid in single_by_id:
            rejections.setdefault(sid, []).extend(rs)
            layers.setdefault(sid, "flagged_single")
    initial_flagged = set(rejections).intersection(single_by_id)
    suspect_obs_images: set[str] = set()
    for sid in initial_flagged:
        flagged = single_by_id[sid]
        for key in ("image", "prev_image"):
            if flagged.get(key):
                suspect_obs_images.add(str(flagged[key]))

    # chunks containing flagged singles
    for r in rows:
        rid = str(r["id"])
        if r.get("target_kind") != "chunk" or rid in rejections:
            continue
        bad_members = [m for m in members_by_record.get(rid, []) if m in initial_flagged]
        if bad_members:
            rejections[rid] = [f"chunk_contains_flagged_member:{','.join(bad_members)}"]
            layers[rid] = "chunk_member"

    # history dependants of initially flagged singles
    for r in rows:
        rid = str(r["id"])
        if rid in rejections:
            continue
        bad_hist = [h for h in history_by_record.get(rid, []) if h in initial_flagged]
        if bad_hist:
            rejections[rid] = [f"history_depends_on_flagged:{','.join(bad_hist)}"]
            layers[rid] = "history_dep"

    # shared suspect observation (image / prev_image / chunk obs_images)
    for r in rows:
        rid = str(r["id"])
        if rid in rejections:
            continue
        img = str(r.get("image") or "")
        prev = str(r.get("prev_image") or "")
        meta = r.get("meta") or {}
        chunk_imgs = meta.get("obs_images") if isinstance(meta.get("obs_images"), list) else []
        hit = None
        if img in suspect_obs_images:
            hit = img
        elif prev and prev in suspect_obs_images:
            hit = prev
        elif any(str(x) in suspect_obs_images for x in chunk_imgs):
            hit = next(str(x) for x in chunk_imgs if str(x) in suspect_obs_images)
        if hit:
            rejections[rid] = [f"shared_suspect_observation:{hit}"]
            layers[rid] = "shared_suspect_observation"

    # same-observation conflicts / prev_image == image among remaining singles
    seen_images: set[str] = set()
    for r in singles:
        rid = str(r["id"])
        if rid in rejections:
            continue
        img = str(r.get("image") or "")
        if r.get("prev_image") and r.get("prev_image") == img:
            rejections[rid] = ["prev_image_equals_image"]
            layers[rid] = "structural"
            continue
        if img in seen_images:
            rejections[rid] = [f"same_observation_conflict:{img}"]
            layers[rid] = "structural"
            continue
        seen_images.add(img)

    # History and structural filtering can invalidate another member after
    # the initial chunk pass. Never retain such a chunk as a training target.
    for rid, members in members_by_record.items():
        if rid in rejections:
            continue
        if not members or any(member not in single_by_id or member in rejections for member in members):
            rejections[rid] = ["unverified_chunk_member"]
            layers[rid] = "chunk_member"

    kept: list[dict[str, Any]] = []
    removals: list[dict[str, Any]] = []
    for r in rows:
        rid = str(r["id"])
        if rid in rejections:
            meta = r.get("meta") or {}
            removals.append({
                "record_id": rid,
                "task_id": r.get("task_id"),
                "split": r.get("split"),
                "target_kind": r.get("target_kind", "single"),
                "chunk_kind": r.get("chunk_kind"),
                "timestamp_s": _record_timestamp(r),
                "reasons": rejections[rid],
                "layer": layers.get(rid, "flagged"),
                "details": details.get(rid) or {},
            })
        else:
            kept.append(r)
    removed_singles = [item for item in removals if item["target_kind"] == "single"]
    report = {
        "input_singles": len(singles),
        "kept_singles": len(singles) - len(removed_singles),
        "removed_singles_by_layer": dict(Counter(item["layer"] for item in removed_singles)),
        "input_records": len(rows),
        "kept_records": len(kept),
        "removed_records": len(removals),
        "removed_singles": len(removed_singles),
        "removed_chunks": sum(1 for x in removals if x["target_kind"] == "chunk"),
        "by_layer": dict(Counter(x["layer"] for x in removals)),
        "by_reason": dict(Counter(r.split(":", 1)[0] for x in removals for r in x["reasons"])),
    }
    return kept, removals, report


def write_pruned_dataset(
    src_dir: Path,
    rows_kept: list[dict[str, Any]],
    removals: list[dict[str, Any]],
    audit_report: dict[str, Any],
    prune_report: dict[str, Any],
    out_dir: Path,
) -> None:
    """Write a pruned dataset copy (only referenced images) + quality evidence."""
    import shutil

    src_dir = Path(src_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "quality").mkdir(parents=True, exist_ok=True)
    for fn in ("source.json",):
        s = src_dir / fn
        d = out_dir / fn
        if s.is_file():
            try:
                same = s.resolve() == d.resolve()
            except Exception:
                same = str(s) == str(d)
            if not same:
                shutil.copy2(s, d)
    referenced: set[str] = set()
    for r in rows_kept:
        if r.get("image"):
            referenced.add(str(r["image"]))
        if r.get("prev_image"):
            referenced.add(str(r["prev_image"]))
        meta = r.get("meta") or {}
        for img in meta.get("obs_images") or []:
            referenced.add(str(img))
    for rel in sorted(referenced):
        s = src_dir / rel
        d = out_dir / rel
        if s.is_file():
            d.parent.mkdir(parents=True, exist_ok=True)
            try:
                same = s.resolve() == d.resolve()
            except Exception:
                same = str(s) == str(d)
            if not same:
                shutil.copy2(s, d)
    for split in ("train", "eval"):
        rows = [r for r in rows_kept if r.get("split") == split]
        (out_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
    meta_file = src_dir / "meta.json"
    if meta_file.is_file():
        from .dataset import update_dataset_counts

        meta = _load_json(meta_file)
        if meta.get("pipeline") == "openskydive.video_pipeline":
            update_dataset_counts(meta, rows_kept)
            (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "quality" / "removals.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in removals), encoding="utf-8"
    )
    (out_dir / "quality" / "report.json").write_text(
        json.dumps({"audit": audit_report, "prune": prune_report}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
