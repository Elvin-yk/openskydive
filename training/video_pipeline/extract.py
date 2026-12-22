"""CPU rule stage: temporal-persistence change masks -> protocol actions."""

from __future__ import annotations

import json
import time
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

from .clean import (
    canvas_contains,
    detect_canvas_rect,
    detect_vector_canvas_rect,
    estimate_background_palette,
    frame_metrics,
    is_erase_colors,
    phase_shift,
    roi_pixel_box,
)
from .config import PipelineConfig
from .labels import (
    compact_line,
    compute_confidence,
    primitive_to_action,
    rgb_to_hex,
    validate_compact_roundtrip,
)
from .model_stage import lookup_label
from .shapes import fit_primitive
from .video_io import iter_rgb_frames


@dataclass
class _Frame:
    idx: int
    t: float
    rgb: np.ndarray
    gray: np.ndarray


def _log(logger: Callable[[str], None] | None, message: str) -> None:
    if logger is not None:
        logger(message)


def _save_rgb(rgb: np.ndarray, path: Path, quality: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path, format="JPEG", quality=int(quality))


def _growth_points(mask: np.ndarray, rx0: int, ry0: int, limit: int = 4000) -> np.ndarray | None:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return None
    pts = np.column_stack([xs + rx0, ys + ry0]).astype(np.float64)
    if len(pts) > limit:
        pts = pts[np.linspace(0, len(pts) - 1, limit).astype(int)]
    return pts


def extract_actions(
    cfg: PipelineConfig,
    video: Path,
    classify_rows: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    roi: dict[str, Any],
    out_dir: Path,
    *,
    episode_id: str,
    width: int,
    height: int,
    logger: Callable[[str], None] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Extract temporal stroke actions from the sampled video stream.

    Window of ``persist_frames + 2`` frames: a pixel counts as newly painted
    only when it changed from the previous sampled frame AND stays changed for
    the next ``persist_frames`` frames. One primary action is emitted per
    observation interval by default (``max_actions_per_frame=1``), so single-step
    records always advance to a distinct observation frame.
    """
    action_dir = out_dir / "actions"
    action_dir.mkdir(parents=True, exist_ok=True)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    keep_set = set(cfg.keep_labels)
    rx0, ry0, rx1, ry1 = roi_pixel_box(roi, width, height)
    max_area = max(cfg.min_stroke_area + 1, int(cfg.max_stroke_area_frac * width * height))
    scale_sq = (float(width) / 1280.0) ** 2
    min_area_px = max(4, int(round(cfg.min_stroke_area * scale_sq)))
    thr = int(cfg.diff_threshold)
    open_kernel = np.ones((3, 3), np.uint8)
    window_len = int(cfg.persist_frames) + 2
    window: deque[_Frame] = deque(maxlen=window_len)

    stats: dict[str, Any] = {
        "frames_decoded": 0,
        "frames_processed": 0,
        "intervals_with_candidates": 0,
        "intervals_with_competing_candidates": 0,
        "skipped": Counter(),
        "components_total": 0,
        "components_rejected": Counter(),
        "actions": 0,
        "by_kind": Counter(),
        "by_tool": Counter(),
        "direction_source": Counter(),
        "compact_errors": 0,
        "eraser_palette": None,
        "confidence_sum": 0.0,
    }
    events: list[dict[str, Any]] = []
    saved_obs: dict[int, str] = {}
    bg_palette: list[tuple[int, int, int]] = []
    palette_frames_seen = 0
    last_end: tuple[float, float] | None = None
    last_end_t = -1e9
    t0 = time.time()

    def ensure_obs(frame: _Frame) -> str:
        cached = saved_obs.get(frame.idx)
        if cached:
            return cached
        name = f"{episode_id}_obs_{frame.idx:06d}.jpg"
        path = images_dir / name
        if not path.is_file():
            _save_rgb(frame.rgb, path, cfg.frame_quality)
        rel = f"images/{name}"
        saved_obs[frame.idx] = rel
        return rel

    def process(win: list[_Frame]) -> None:
        nonlocal palette_frames_seen, last_end, last_end_t, bg_palette
        prev, cur = win[0], win[1]
        futures = win[2: 2 + int(cfg.persist_frames)]
        stats["frames_processed"] += 1
        def _usable(r: dict[str, Any] | None) -> bool:
            return bool(
                r is not None
                and not r.get("hard_block")
                and r.get("vlm_usable") is not False
                and r.get("label") in keep_set
                and float(r.get("conf", 1.0)) >= cfg.min_clip_conf
            )

        row = lookup_label(classify_rows, cur.t)
        if not _usable(row):
            stats["skipped"]["label"] += 1
            return
        # The observation frame (prev) must itself be a usable kept frame; a
        # transition out of a dialog/slide must not become a fake stroke label.
        prev_row = lookup_label(classify_rows, prev.t)
        if not _usable(prev_row):
            stats["skipped"]["prev_label"] += 1
            return
        if rx1 - rx0 < 8 or ry1 - ry0 < 8:
            stats["skipped"]["roi"] += 1
            return
        # Per-frame canvas rectangle via modal UI-background detection.
        rect_norm: tuple[float, float, float, float] | None = None
        canvas_box: tuple[int, int, int, int] | None = None
        if cfg.per_frame_canvas_filter:
            if getattr(cfg, "vector_mode", False):
                rect_norm = detect_vector_canvas_rect(cur.rgb, work_width=320, margin=cfg.canvas_margin)
            else:
                rect_norm = detect_canvas_rect(cur.rgb, work_width=320, margin=cfg.canvas_margin)
            if rect_norm is not None:
                canvas_box = (
                    int(round(rect_norm[0] * width)), int(round(rect_norm[1] * height)),
                    int(round(rect_norm[2] * width)), int(round(rect_norm[3] * height)),
                )
            if getattr(cfg, "vector_mode", False) and canvas_box is None:
                # Vector/annotation precision profile: never fall back to a
                # full-frame/ROI crop when the document canvas is ambiguous
                # (desktop, dialogs, toolbars produce false selection boxes).
                stats["skipped"]["no_canvas"] = stats["skipped"].get("no_canvas", 0) + 1
                return
        # Early blank-canvas background palette for eraser detection: sample on
        # the first usable frames (even when nothing moves), not only on change.
        if cfg.eraser_detection and not bg_palette and palette_frames_seen < max(1, cfg.background_palette_frames):
            palette_frames_seen += 1
            if rect_norm is not None:
                bg_palette = estimate_background_palette(
                    cur.rgb, rect_norm, k=cfg.background_palette_k, require_uniform=True,
                )
                if bg_palette:
                    stats["eraser_palette"] = [list(c) for c in bg_palette]
                else:
                    stats["eraser_palette"] = "canvas_not_uniform_yet"
        metrics = frame_metrics(cur.gray)
        if metrics["blur"] < cfg.min_blur:
            stats["skipped"]["blur"] += 1
            return
        if metrics["std"] < cfg.min_std:
            stats["skipped"]["dark"] += 1
            return

        prev_g = prev.gray.astype(np.int16)
        cur_g = cur.gray.astype(np.int16)
        # Use RGB max-channel difference for motion/persistence: a chromatic
        # stroke on a similar-luminance background can be invisible in
        # grayscale, splitting one continuous stroke into fragments that fall
        # below the component area gate (and truncating the recorded path).
        prev_rgb16 = prev.rgb.astype(np.int16)
        cur_rgb16 = cur.rgb.astype(np.int16)
        d1 = np.max(np.abs(cur_rgb16 - prev_rgb16), axis=2) > thr
        frac = float(d1.mean())
        if frac < cfg.min_change_frac:
            stats["skipped"]["no_motion"] += 1
            return
        if frac > cfg.max_change_frac:
            stats["skipped"]["global_change"] += 1
            return
        shift, resp = phase_shift(prev.gray, cur.gray)
        if resp >= cfg.phase_response_min and shift > cfg.max_shift_px:
            stats["skipped"]["camera_shift"] += 1
            return

        # Prefer the refined per-frame canvas box for the persistence crop; the
        # motion-heat ROI can be much narrower than the real canvas (dropping
        # genuine strokes near canvas edges as "outside"). Fall back to ROI when
        # the canvas box is unavailable or changes shape across the window.
        bx0, by0, bx1, by1 = rx0, ry0, rx1, ry1
        if canvas_box is not None:
            cx0, cy0, cx1, cy1 = canvas_box
            if cx1 - cx0 >= 8 and cy1 - cy0 >= 8:
                cshape = cur_rgb16[cy0:cy1, cx0:cx1].shape
                try:
                    shapes_ok = (
                        prev_rgb16[cy0:cy1, cx0:cx1].shape == cshape
                        and all(f.rgb[cy0:cy1, cx0:cx1].shape == cshape for f in futures)
                    )
                except Exception:
                    shapes_ok = False
                if shapes_ok:
                    bx0, by0, bx1, by1 = cx0, cy0, cx1, cy1
                elif getattr(cfg, "vector_mode", False):
                    stats["skipped"]["canvas_unstable"] = stats["skipped"].get("canvas_unstable", 0) + 1
                    return
            elif getattr(cfg, "vector_mode", False):
                stats["skipped"]["canvas_invalid"] = stats["skipped"].get("canvas_invalid", 0) + 1
                return
        elif getattr(cfg, "vector_mode", False):
            stats["skipped"]["no_canvas"] = stats["skipped"].get("no_canvas", 0) + 1
            return
        # Persistence mask restricted to the crop box (RGB max-channel diff
        # keeps chromatic strokes connected across similar-luminance paint).
        prev_r = prev_rgb16[by0:by1, bx0:bx1]
        cur_r = cur_rgb16[by0:by1, bx0:bx1]
        persist = np.max(np.abs(cur_r - prev_r), axis=2) > thr
        future_rs = [f.rgb[by0:by1, bx0:bx1].astype(np.int16) for f in futures]
        for fut_r in future_rs:
            persist &= np.max(np.abs(fut_r - prev_r), axis=2) > thr
        # Keep the raw persistence mask: a 3x3 morphological opening would
        # erase thin 1-2 px annotation lines. Small specks are removed by the
        # component area gate instead.
        mask = persist.astype(np.uint8)
        if not mask.any():
            stats["skipped"]["no_persist"] += 1
            return

        n, labels_img, comp_stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if n > 1:
            areas_all = comp_stats[1:, cv2.CC_STAT_AREA]
            tiny = int(((areas_all >= 6) & (areas_all < min_area_px)).sum())
            if tiny >= cfg.overlay_max_tiny_components:
                stats["skipped"]["text_overlay"] += 1
                return

        # Future-growth mask relative to cur: guides stroke direction (head = end).
        growth = np.zeros_like(mask, dtype=bool)
        cur_r16 = cur_r
        for fut_r in future_rs:
            growth |= np.max(np.abs(fut_r - cur_r16), axis=2) > thr
        growth_pts = _growth_points(growth, bx0, by0) if growth.any() else None

        candidates: list[tuple[int, str, Any]] = []
        for k in range(1, n):
            cx, cy, cw, ch, area = (int(comp_stats[k, cv2.CC_STAT_LEFT]), int(comp_stats[k, cv2.CC_STAT_TOP]),
                                   int(comp_stats[k, cv2.CC_STAT_WIDTH]), int(comp_stats[k, cv2.CC_STAT_HEIGHT]),
                                   int(comp_stats[k, cv2.CC_STAT_AREA]))
            stats["components_total"] += 1
            if area < min_area_px:
                stats["components_rejected"]["small"] += 1
                continue
            if area > max_area:
                stats["components_rejected"]["too_large"] += 1
                continue
            if cw > cfg.max_stroke_bbox_frac * width or ch > cfg.max_stroke_bbox_frac * height:
                stats["components_rejected"]["bbox"] += 1
                continue
            crop = (labels_img[cy:cy + ch, cx:cx + cw] == k).astype(np.uint8)
            ox, oy = bx0 + cx, by0 + cy
            if canvas_box is not None:
                ys_c, xs_c = np.nonzero(crop)
                if getattr(cfg, "vector_mode", False):
                    # Vector profile: whole fitted shape bbox must sit inside the
                    # canvas (not merely its centroid) to drop toolbar/border chrome.
                    if (ox < canvas_box[0] or oy < canvas_box[1]
                            or ox + cw > canvas_box[2] or oy + ch > canvas_box[3]):
                        stats["components_rejected"]["outside_canvas"] += 1
                        continue
                gx = ox + float(xs_c.mean())
                gy = oy + float(ys_c.mean())
                if not canvas_contains(canvas_box, gx, gy):
                    stats["components_rejected"]["outside_canvas"] += 1
                    continue
            prev_rgb_crop = prev.rgb[oy:oy + ch, ox:ox + cw]
            cur_rgb_crop = cur.rgb[oy:oy + ch, ox:ox + cw]
            sel = crop > 0
            delta_px = np.abs(cur_rgb_crop.astype(np.int16) - prev_rgb_crop.astype(np.int16)).mean(axis=2)
            color_delta = float(np.median(delta_px[sel])) if sel.any() else 0.0
            if color_delta < cfg.min_color_delta:
                stats["components_rejected"]["low_contrast"] += 1
                continue
            old_med = np.median(prev_rgb_crop[sel], axis=0)
            new_med = np.median(cur_rgb_crop[sel], axis=0)
            erase = False
            if cfg.eraser_detection and bg_palette:
                erase = is_erase_colors(
                    old_med.tolist(), new_med.tolist(), bg_palette,
                    tolerance=cfg.eraser_bg_tolerance, min_margin=cfg.eraser_min_margin, ratio=cfg.eraser_ratio,
                )
            prev_hint = last_end if (last_end is not None and (cur.t - last_end_t) <= 3.0) else None
            shape = None
            if cfg.color_core_shapes and not erase:
                # Restrict a cluttered component to pixels matching its dominant
                # new colour (drops palette/selection chrome merged into a
                # vector-editor fill event) and accept only geometric shapes.
                target_rgb = np.round(new_med).astype(np.int16)
                core = (crop > 0) & (np.abs(cur_rgb_crop.astype(np.int16) - target_rgb).max(axis=2) <= cfg.color_core_tolerance)
                core = core.astype(np.uint8)
                if core.sum() >= max(min_area_px, int(0.5 * area)) and core.sum() < int(0.995 * area):
                    core_shape = fit_primitive(
                        core, ox, oy, cfg,
                        frame_width=width,
                        growth_points=growth_pts,
                        prev_end=prev_hint,
                        allow_shapes=True,
                    )
                    if core_shape is not None and core_shape.kind in {"line", "box", "circle"}:
                        shape = core_shape
            if shape is None:
                shape = fit_primitive(
                    crop, ox, oy, cfg,
                    frame_width=width,
                    growth_points=growth_pts,
                    prev_end=prev_hint,
                    allow_shapes=not erase,
                )
            if shape is None:
                stats["components_rejected"]["fit"] += 1
                continue
            color = rgb_to_hex(new_med.tolist()) if cfg.include_style else None
            tool = "eraser" if erase else "pen"
            try:
                action = primitive_to_action(shape, width, height, color=color, cfg=cfg, tool=tool)
                compact = compact_line(action)
                validate_compact_roundtrip(action, compact)
                confidence = compute_confidence(shape.score, color_delta, float(row.get("conf", 1.0)))
            except Exception as exc:  # noqa: BLE001
                stats["compact_errors"] += 1
                stats["components_rejected"]["invalid"] += 1
                if stats["compact_errors"] <= 3:
                    _log(logger, f"  [extract] invalid action rejected at t={cur.t:.2f}: {exc}")
                continue
            candidates.append((area, compact, (shape, action, color, confidence, erase, color_delta, old_med.tolist(), new_med.tolist())))

        if not candidates:
            return
        candidates.sort(key=lambda item: item[0], reverse=True)
        # Count before the output budget hides other fitted components.
        candidate_count = len(candidates)
        candidate_area = sum(item[0] for item in candidates)
        stats["intervals_with_candidates"] += 1
        stats["intervals_with_competing_candidates"] += int(candidate_count > 1)
        if cfg.max_actions_per_frame and len(candidates) > cfg.max_actions_per_frame:
            stats["components_rejected"]["over_budget"] += len(candidates) - cfg.max_actions_per_frame
            candidates = candidates[: cfg.max_actions_per_frame]
        # Review the unpadded canvas the model actually saw. The change frame
        # can already contain a pan or zoom and its filter includes a margin.
        observation_box = None
        if cfg.per_frame_canvas_filter:
            rect = detect_canvas_rect(prev.rgb, work_width=320, margin=0.0)
            if rect is not None:
                observation_box = [round(v * size) for v, size in zip(rect, (width, height, width, height))]
        obs_rel = None
        for j, (area, compact, (shape, action, color, confidence, erase, color_delta, old_rgb, new_rgb)) in enumerate(candidates):
            if obs_rel is None:
                obs_rel = ensure_obs(prev)
            event = {
                "event_id": f"ev-{prev.idx:06d}-{j}",
                "frame_index": int(cur.idx),
                "obs_frame_index": int(prev.idx),
                "t": round(float(cur.t), 3),
                "obs_t": round(float(prev.t), 3),
                "obs_image": obs_rel,
                "shape_kind": shape.kind,
                "tool": "eraser" if erase else "pen",
                "filled": bool(shape.filled),
                "direction_source": getattr(shape, "direction_source", "lexicographic"),
                "pixel": shape.pixel_dict(),
                "canvas_box_px": observation_box,
                "interval_candidates": candidate_count,
                "candidate_area_share": round(area / candidate_area, 4),
                "canvas_filter_box_px": list(canvas_box) if canvas_box is not None else None,
                "color": color,
                "old_color": rgb_to_hex(old_rgb),
                "color_delta": round(color_delta, 2),
                "width": int(round(shape.thickness)),
                "fit_score": shape.score,
                "confidence": confidence,
                "action": action,
                "compact": compact,
                "coord_space": "norm1000",
                "frame_size": [width, height],
                "clip_label": row["label"],
                "clip_conf": float(row["conf"]),
                "segment_id": row.get("segment_id"),
            }
            events.append(event)
            stats["actions"] += 1
            stats["by_kind"][shape.kind] += 1
            stats["by_tool"]["eraser" if erase else "pen"] += 1
            stats["direction_source"][event["direction_source"]] += 1
            stats["confidence_sum"] += confidence
            if shape.kind in {"stroke", "line"} and shape.points:
                last_end = (float(shape.points[-1][0]), float(shape.points[-1][1]))
                last_end_t = float(cur.t)

    for idx, ts, rgb in iter_rgb_frames(video, cfg.sample_fps, width, height, max_frames=cfg.max_frames):
        stats["frames_decoded"] += 1
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        window.append(_Frame(idx=idx, t=ts, rgb=rgb, gray=gray))
        if len(window) == window_len:
            process(list(window))
            window.popleft()
            if stats["frames_decoded"] % 300 == 0:
                _log(logger, f"  [extract] {stats['frames_decoded']} frames, {stats['actions']} actions, "
                             f"{time.time()-t0:.1f}s")
    stats["tail_frames_skipped"] = len(window)

    seg_by_id = {seg["id"]: seg for seg in segments if seg.get("keep")}
    for event in events:
        seg_id = event.get("segment_id")
        if seg_id not in seg_by_id:
            for seg in seg_by_id.values():
                if seg["t0"] <= event["t"] <= seg["t1"] + 1e-6:
                    seg_id = seg["id"]
                    break
        event["segment_id"] = seg_id if seg_id in seg_by_id else None

    stats["elapsed_s"] = round(time.time() - t0, 2)
    if stats["actions"]:
        stats["confidence_mean"] = round(stats["confidence_sum"] / stats["actions"], 2)
    del stats["confidence_sum"]
    stats["skipped"] = dict(stats["skipped"])
    stats["by_kind"] = dict(stats["by_kind"])
    stats["by_tool"] = dict(stats["by_tool"])
    stats["direction_source"] = dict(stats["direction_source"])
    stats["components_rejected"] = dict(stats["components_rejected"])
    (action_dir / "actions.jsonl").write_text(
        "".join(json.dumps(ev, ensure_ascii=False) + "\n" for ev in events), encoding="utf-8"
    )
    (action_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    _log(logger, f"  [extract] done: {stats['actions']} actions {stats['by_kind']} tools={stats['by_tool']} "
                 f"dir={stats['direction_source']} from {stats['frames_processed']} processed frames in {stats['elapsed_s']}s")
    if stats.get("eraser_palette"):
        _log(logger, f"  [extract] eraser palette={stats['eraser_palette']} erasers={stats['by_tool'].get('eraser', 0)}")
    return events, stats
