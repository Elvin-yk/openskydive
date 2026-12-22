"""CPU cleaning rules: frame quality metrics, global-motion gates and canvas ROI."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .config import PipelineConfig, PipelineError
from .model_stage import lookup_label
from .video_io import iter_rgb_frames


def frame_metrics(gray: np.ndarray) -> dict[str, float]:
    """Cheap per-frame quality metrics (8-bit grayscale input)."""
    equalized = gray
    lap = cv2.Laplacian(equalized, cv2.CV_64F)
    return {
        "blur": float(lap.var()),
        "std": float(gray.std()),
        "mean": float(gray.mean()),
    }


def phase_shift(prev_gray: np.ndarray, cur_gray: np.ndarray) -> tuple[float, float]:
    """Return (shift_px, response) from phase correlation of two grayscale frames."""
    try:
        a = prev_gray.astype(np.float32)
        b = cur_gray.astype(np.float32)
        (dx, dy), response = cv2.phaseCorrelate(a, b)
        if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(response)):
            return 0.0, 0.0
        return float(math.hypot(dx, dy)), float(response)
    except Exception:
        return 0.0, 0.0


def _log(logger: Callable[[str], None] | None, message: str) -> None:
    if logger is not None:
        logger(message)


def full_frame_roi() -> dict[str, Any]:
    return {"x0": 0.0, "y0": 0.0, "x1": 1.0, "y1": 1.0, "method": "full_frame"}


def _recover_edge(dist: np.ndarray, start: int, stop: int, edge: int, extent: int) -> int:
    """Extend a clipped document edge through muted paint up to a plain UI gutter."""
    # Keep the original component as the anchor. Do not grow into a full
    # panel or follow a thin cursor or isolated text outside the document.
    strip = dist[start:stop, edge:edge + extent // 3 + 2]
    if strip.shape[1] < 4:
        return 0
    support = (strip > 12).mean(axis=0)
    gaps = np.flatnonzero(support < 0.25)
    if not len(gaps):
        return 0
    end = int(gaps[0])
    if end < 2 or end + 2 > len(support) or support[end:end + 2].max() > 0.2:
        return 0
    # Require broad coverage and some high-contrast detail in the extension.
    if support[:end].mean() < 0.7 or (strip[:, :end] > 32).mean() < 0.2:
        return 0
    # A side panel often continues above and below the canvas. The new
    # strip must end at the same perpendicular boundaries as the original.
    collars = (dist[max(0, start - 3):max(0, start - 1)], dist[stop + 1:stop + 3])
    if not any(len(c) for c in collars):
        return 0
    for collar in collars:
        if len(collar) and (collar[:, edge:edge + end] > 12).mean() > 0.25:
            return 0
    return end


def detect_canvas_rect(
    rgb: np.ndarray,
    *,
    work_width: int = 320,
    margin: float = 0.015,
) -> tuple[float, float, float, float] | None:
    """Detect the current document-canvas rectangle (normalized x0,y0,x1,y1).

    Works for editor screencasts whose app chrome is a dark neutral gray: the
    modal dark-gray color is treated as UI background, and the largest compact
    non-background component that fills its bounding box is the canvas. This
    filters per-frame UI panel/caption changes when the canvas is zoomed/panned
    (a fixed ROI from motion heat is too coarse for those moments). Returns
    ``None`` when no confident rectangle is found (caller falls back to ROI).
    """
    h, w = rgb.shape[:2]
    if w <= 0 or h <= 0:
        return None
    scale = min(1.0, work_width / float(w))
    sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    mx = small.max(axis=2).astype(np.int16)
    mn = small.min(axis=2).astype(np.int16)
    val = small.mean(axis=2)
    neutral = (mx - mn < 18) & (val > 25) & (val < 75)
    if int(neutral.sum()) < 50:
        return None
    pix = small[neutral]
    q = (pix // 8).astype(np.int32)
    keys = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    vals, counts = np.unique(keys, return_counts=True)
    top = int(vals[int(counts.argmax())])
    bg = np.array([(top // 1024) * 8 + 4, ((top // 32) % 32) * 8 + 4, (top % 32) * 8 + 4], dtype=np.float32)
    dist = np.abs(small.astype(np.float32) - bg).mean(axis=2)
    mask = (dist > 32).astype(np.uint8)
    if float(mask.mean()) < 0.06:
        return None
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, _labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    bx, by, bw, bh, area = (int(stats[best, cv2.CC_STAT_LEFT]), int(stats[best, cv2.CC_STAT_TOP]),
                            int(stats[best, cv2.CC_STAT_WIDTH]), int(stats[best, cv2.CC_STAT_HEIGHT]),
                            int(stats[best, cv2.CC_STAT_AREA]))
    frac = area / float(sw * sh)
    if not (0.06 <= frac <= 0.95) or bw <= 0 or bh <= 0:
        return None
    if area / float(bw * bh) < 0.55:
        return None
    # A dark region within a document can split the high-contrast mask.
    # Test each side against the original rectangle before adding padding.
    x1, y1 = bx + bw, by + bh
    left = _recover_edge(dist[:, ::-1], by, y1, sw - bx, bw)
    right = _recover_edge(dist, by, y1, x1, bw)
    top = _recover_edge(dist.T[:, ::-1], bx, x1, sh - by, bh)
    bottom = _recover_edge(dist.T, bx, x1, y1, bh)
    bx, bw = bx - left, bw + left + right
    by, bh = by - top, bh + top + bottom
    # Refine the coarse 320px component bbox on the native frame. Downsampling
    # bleeds a bright canvas edge into neighbouring toolbar/UI pixels; without
    # this trim the detected canvas includes part of the left toolbar/UI border
    # (which can later be mistaken for an ink region or file edge noise).
    px0 = max(0, int(round(bx / float(sw) * w)))
    py0 = max(0, int(round(by / float(sh) * h)))
    px1 = min(w, int(round((bx + bw) / float(sw) * w)))
    py1 = min(h, int(round((by + bh) / float(sh) * h)))
    band_x = max(8, int(round(2.0 * w / float(sw))))
    band_y = max(8, int(round(2.0 * h / float(sh))))

    def _edge_fracs(y0: int, y1: int, x0: int, x1: int, along_x: bool) -> np.ndarray:
        strip = rgb[y0:y1, x0:x1]
        if strip.size == 0:
            return np.zeros(0, dtype=np.float32)
        fg = np.abs(strip.astype(np.float32) - bg).mean(axis=2) > 32.0
        return fg.mean(axis=0 if along_x else 1)

    def _trim_low_frac(vals: np.ndarray, start: int, want_first: bool) -> int | None:
        if vals.size == 0:
            return None
        high = vals >= 0.60
        # The canvas is the wide high-occupancy band; ignore sparse toolbar/icons.
        if want_first:
            for i in range(1, len(high)):
                if high[i] and not high[i - 1]:
                    # require the next few columns stay foreground (canvas interior)
                    if bool(high[i: min(len(high), i + 4)].all()):
                        return start + i
            return None
        for i in range(len(high) - 2, -1, -1):
            if high[i] and not high[i + 1]:
                return start + i + 1
        return None

    iy0 = max(py0, py0 + int(0.06 * max(1, py1 - py0)))
    iy1 = min(py1, py1 - int(0.06 * max(1, py1 - py0)))
    ix0 = max(px0, px0 + int(0.06 * max(1, px1 - px0)))
    ix1 = min(px1, px1 - int(0.06 * max(1, px1 - px0)))
    # left edge: scan band left of coarse edge for the low->high occupancy jump
    lx0 = max(0, px0 - band_x); lx1 = min(w, px0 + band_x)
    if ix1 > ix0 + 8 and lx1 > lx0:
        vals = _edge_fracs(iy0, iy1, lx0, lx1, True)
        hit = _trim_low_frac(vals, lx0, True)
        if hit is not None and hit < px1:
            px0 = hit
    # right edge: scan band right of coarse edge for the high->low jump
    rx1a = max(0, px1 - band_x); rx1b = min(w, px1 + band_x)
    if iy1 > iy0 + 8 and rx1b > rx1a:
        vals = _edge_fracs(iy0, iy1, rx1a, rx1b, True)
        hit = _trim_low_frac(vals, rx1a, False)
        if hit is not None and hit > px0:
            px1 = hit
    # top/bottom on the refined x-span
    tx0 = max(px0, px0 + int(0.05 * max(1, px1 - px0)))
    tx1 = min(px1, px1 - int(0.05 * max(1, px1 - px0)))
    ty0 = max(0, py0 - band_y); ty1 = min(h, py0 + band_y)
    if tx1 > tx0 + 8 and ty1 > ty0:
        vals = _edge_fracs(ty0, ty1, tx0, tx1, False)
        hit = _trim_low_frac(vals, ty0, True)
        if hit is not None and hit < py1:
            py0 = hit
    by1a = max(0, py1 - band_y); by1b = min(h, py1 + band_y)
    if tx1 > tx0 + 8 and by1b > by1a:
        vals = _edge_fracs(by1a, by1b, tx0, tx1, False)
        hit = _trim_low_frac(vals, by1a, False)
        if hit is not None and hit > py0:
            py1 = hit
    x0 = max(0.0, px0 / float(w) - margin)
    y0 = max(0.0, py0 / float(h) - margin)
    x1 = min(1.0, px1 / float(w) + margin)
    y1 = min(1.0, py1 / float(h) + margin)
    return (x0, y0, x1, y1)


def pad_canvas_rect(
    rect: tuple[float, float, float, float], margin: float = 0.015,
) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = rect
    return (max(0.0, x0 - margin), max(0.0, y0 - margin),
            min(1.0, x1 + margin), min(1.0, y1 + margin))


def canvas_contains(box: tuple[int, int, int, int] | list[int], x: float, y: float) -> bool:
    """Use the same half-open pixel bounds as the frame crop."""
    x0, y0, x1, y1 = box
    return x0 <= x < x1 and y0 <= y < y1


def detect_vector_canvas_rect(
    rgb: np.ndarray,
    *,
    work_width: int = 320,
    margin: float = 0.0,
) -> tuple[float, float, float, float] | None:
    """Detect the document page rectangle for light-theme vector editors.

    Inkscape-style editors use a light UI around a large near-white page
    (255,255,255) while toolbars/rulers/panels are slightly darker gray
    (213..243) and desktop/dialogs sit outside.  The largest connected bright
    low-chroma component that fills its bounding box is the page canvas; this
    excludes the left tool strip, title bars, rulers, right property panels and
    file dialogs.  Returns normalized (x0, y0, x1, y1) or None.
    """
    h, w = rgb.shape[:2]
    if w <= 0 or h <= 0:
        return None
    scale = min(1.0, float(work_width) / float(w))
    sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    mn = small.min(axis=2)
    mx = small.max(axis=2).astype(np.int16)
    mx_diff = mx - mn.astype(np.int16)
    white = ((mn >= 246) & (mx_diff <= 16)).astype(np.uint8)
    if float(white.mean()) < 0.06:
        return None
    mask = cv2.morphologyEx(white, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    if n <= 1:
        return None
    best: tuple[int, int, int, int, int] | None = None
    for k in range(1, n):
        bx = int(stats[k, cv2.CC_STAT_LEFT])
        by = int(stats[k, cv2.CC_STAT_TOP])
        bw = int(stats[k, cv2.CC_STAT_WIDTH])
        bh = int(stats[k, cv2.CC_STAT_HEIGHT])
        area = int(stats[k, cv2.CC_STAT_AREA])
        frac = area / float(sw * sh)
        if frac < 0.08:
            continue
        # A real editor page spans most of the workspace width; narrow white
        # rectangles are typical of PDF/image preview dialogs, thumbnail
        # sidebars or file dialogs and must not be treated as a canvas.
        if bw < 0.45 * sw or bh < 0.28 * sh:
            continue
        compact = area / float(max(1, bw * bh))
        if compact < 0.45:
            continue
        if best is None or area > best[4]:
            best = (bx, by, bw, bh, area)
    if best is None:
        return None
    bx, by, bw, bh, _area = best
    x0 = max(0.0, bx / float(sw) - margin)
    y0 = max(0.0, by / float(sh) - margin)
    x1 = min(1.0, (bx + bw) / float(sw) + margin)
    y1 = min(1.0, (by + bh) / float(sh) + margin)
    return (x0, y0, x1, y1)


def roi_pixel_box(roi: dict[str, Any], width: int, height: int) -> tuple[int, int, int, int]:
    """Convert normalized ROI to integer pixel bounds (x0, y0, x1, y1) exclusive."""
    x0 = max(0, min(width - 1, int(round(float(roi["x0"]) * width))))
    y0 = max(0, min(height - 1, int(round(float(roi["y0"]) * height))))
    x1 = max(x0 + 1, min(width, int(round(float(roi["x1"]) * width))))
    y1 = max(y0 + 1, min(height, int(round(float(roi["y1"]) * height))))
    return x0, y0, x1, y1


def estimate_canvas_roi(
    cfg: PipelineConfig,
    video: Path,
    classify_rows: list[dict[str, Any]],
    out_dir: Path,
    *,
    src_width: int,
    src_height: int,
    src_fps: float,
    logger: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Estimate the active drawing-canvas rectangle from localized change heat.

    Small change events inside the editor canvas accumulate over the whole video;
    thin UI strips are removed with a large morphological opening, leaving the
    canvas bbox. Falls back to the full frame when no stable ROI is found.
    """
    analysis = out_dir / "analysis"
    analysis.mkdir(parents=True, exist_ok=True)
    if not cfg.roi_enabled:
        roi = full_frame_roi()
        (analysis / "roi.json").write_text(json.dumps(roi, indent=2), encoding="utf-8")
        return roi

    w = 320
    h = max(1, int(round(w * src_height / src_width)))
    fps = min(2.0, max(1.0, cfg.classify_fps))
    keep_set = set(cfg.keep_labels)
    scale_to_analysis = cfg.width / float(w)

    heat_small = np.zeros((h, w), dtype=np.float32)
    used = 0
    prev: np.ndarray | None = None
    for _idx, ts, frame in iter_rgb_frames(video, fps, w, h, max_frames=cfg.max_frames):
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        if prev is not None:
            row = lookup_label(classify_rows, ts)
            if row is not None and row["label"] in keep_set and float(row.get("conf", 1.0)) >= cfg.min_clip_conf:
                diff = np.abs(gray.astype(np.int16) - prev.astype(np.int16)) > 15
                frac = float(diff.mean())
                if 0.0005 <= frac <= 0.2:
                    shift, resp = phase_shift(prev, gray)
                    if not (resp > cfg.phase_response_min and shift * scale_to_analysis > cfg.max_shift_px):
                        heat_small += diff.astype(np.float32)
                        used += 1
        prev = gray

    if used < 4 or float(heat_small.max()) <= 0:
        roi = full_frame_roi()
        roi["method"] = "fallback_no_heat"
        roi["used_frames"] = used
        (analysis / "roi.json").write_text(json.dumps(roi, indent=2), encoding="utf-8")
        _log(logger, f"  [roi] no stable heat ({used} frames) -> full frame")
        return roi

    blurred = cv2.GaussianBlur(heat_small, (0, 0), sigmaX=5.0)
    threshold = max(float(blurred.max()) * 0.22, used * 0.02)
    binary = (blurred >= threshold).astype(np.uint8)
    k = max(5, int(round(w * 0.06)) | 1)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, 8)
    if n <= 1:
        roi = full_frame_roi()
        roi["method"] = "fallback_no_component"
        roi["used_frames"] = used
        (analysis / "roi.json").write_text(json.dumps(roi, indent=2), encoding="utf-8")
        return roi
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    bx, by, bw, bh = (int(stats[best, cv2.CC_STAT_LEFT]), int(stats[best, cv2.CC_STAT_TOP]),
                      int(stats[best, cv2.CC_STAT_WIDTH]), int(stats[best, cv2.CC_STAT_HEIGHT]))
    x0 = max(0.0, bx / w - cfg.roi_margin)
    y0 = max(0.0, by / h - cfg.roi_margin)
    x1 = min(1.0, (bx + bw) / w + cfg.roi_margin)
    y1 = min(1.0, (by + bh) / h + cfg.roi_margin)
    area_frac = (x1 - x0) * (y1 - y0)
    if not (cfg.roi_min_area_frac <= area_frac <= 0.92):
        roi = full_frame_roi()
        roi["method"] = f"fallback_area_{area_frac:.2f}"
        roi["used_frames"] = used
        (analysis / "roi.json").write_text(json.dumps(roi, indent=2), encoding="utf-8")
        _log(logger, f"  [roi] candidate area {area_frac:.2f} out of range -> full frame")
        return roi

    roi = {
        "x0": round(x0, 4), "y0": round(y0, 4), "x1": round(x1, 4), "y1": round(y1, 4),
        "method": "motion_heat",
        "used_frames": used,
        "area_frac": round(area_frac, 4),
    }
    (analysis / "roi.json").write_text(json.dumps(roi, indent=2), encoding="utf-8")
    _log(logger, f"  [roi] canvas bbox=({x0:.3f},{y0:.3f})-({x1:.3f},{y1:.3f}) area={area_frac:.2f} from {used} frames")

    # Preview: draw ROI on one mid kept frame.
    kept_rows = [r for r in classify_rows if r["label"] in keep_set]
    if kept_rows:
        mid_t = float(kept_rows[len(kept_rows) // 2]["t"])
        preview = None
        pw, ph = 640, max(1, int(round(640 * src_height / src_width)))
        for _idx, ts, frame in iter_rgb_frames(video, 1.0, pw, ph):
            if ts >= mid_t:
                preview = frame.copy()
                break
        if preview is not None:
            cv2.rectangle(
                preview,
                (int(x0 * pw), int(y0 * ph)),
                (int(x1 * pw), int(y1 * ph)),
                (0, 255, 0),
                2,
            )
            cv2.putText(preview, f"ROI {x0:.2f},{y0:.2f},{x1:.2f},{y1:.2f}", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            _save_rgb(preview, analysis / "roi_preview.jpg")
    return roi


def _save_rgb(rgb: np.ndarray, path: Path, quality: int = 88) -> None:
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, format="JPEG", quality=quality)


def estimate_background_palette(
    rgb: np.ndarray,
    canvas_rect: tuple[float, float, float, float],
    *,
    k: int = 4,
    min_dominant_frac: float = 0.85,
    require_uniform: bool = True,
) -> list[tuple[int, int, int]]:
    """K-means palette of the early canvas region (eraser background model).

    With ``require_uniform=True`` the canvas must be largely a single flat
    colour (a blank page) for the palette to count as a background model;
    otherwise an already-painted frame returns ``[]`` so eraser detection stays
    disabled instead of mislabelling normal painting in canvas colours.
    """
    h, w = rgb.shape[:2]
    x0 = max(0, min(w - 1, int(round(canvas_rect[0] * w))))
    y0 = max(0, min(h - 1, int(round(canvas_rect[1] * h))))
    x1 = max(x0 + 1, min(w, int(round(canvas_rect[2] * w))))
    y1 = max(y0 + 1, min(h, int(round(canvas_rect[3] * h))))
    crop = rgb[y0:y1, x0:x1]
    if crop.size == 0:
        return []
    # Downsample large crops for k-means speed.
    small = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    pixels = small.reshape(-1, 3).astype(np.float32)
    kk = max(1, min(int(k), len(pixels)))
    if kk == 1:
        med = np.median(pixels, axis=0)
        return [(int(round(v)) for v in med)]
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    cv2.setRNGSeed(0)
    try:
        _, labels, centers = cv2.kmeans(pixels, kk, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    except Exception:
        med = np.median(pixels, axis=0)
        return [tuple(int(round(v)) for v in med)]
    counts = np.bincount(labels.ravel(), minlength=kk).astype(np.float64)
    total = float(counts.sum()) or 1.0
    order = np.argsort(-counts)
    if require_uniform and (counts[order[0]] / total) < min_dominant_frac:
        return []
    dominant = centers[order[0]]
    out: list[tuple[int, int, int]] = []
    for i in order:
        if counts[i] / total < 0.03:
            continue
        # Keep only background-like tones near the dominant canvas colour, never
        # dark UI chrome colours that may enter the crop bbox.
        if float(np.linalg.norm(centers[i] - dominant)) > 80.0:
            continue
        out.append(tuple(int(round(v)) for v in centers[i]))
    return out


def color_distance(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    return float(math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b))))


def is_erase_colors(
    old_rgb: tuple[float, ...],
    new_rgb: tuple[float, ...],
    palette: list[tuple[int, int, int]],
    *,
    tolerance: float = 34.0,
    min_margin: float = 26.0,
    ratio: float = 0.55,
) -> bool:
    """True when a changed region returns toward an early canvas background colour.

    Heuristic: the new colour is close to an early-background palette entry,
    clearly closer than the old colour was, and the old colour was far from it.
    Visual ambiguity with painting in the exact background colour is documented;
    callers keep this conservative via ``tolerance``/``min_margin``.
    """
    if not palette:
        return False
    d_old = min(color_distance(old_rgb, c) for c in palette)
    d_new = min(color_distance(new_rgb, c) for c in palette)
    return d_new <= tolerance and d_new <= ratio * d_old and (d_old - d_new) >= min_margin
