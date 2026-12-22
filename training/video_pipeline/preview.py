"""CPU preview rendering: annotated contact sheet + 1 fps overview video."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
from PIL import Image

from .config import PipelineConfig
from .model_stage import lookup_label
from .video_io import iter_rgb_frames


def _log(logger: Callable[[str], None] | None, message: str) -> None:
    if logger is not None:
        logger(message)


def _scale_point(pt: list[int] | tuple[int, int], s: float) -> tuple[int, int]:
    return (int(round(pt[0] * s)), int(round(pt[1] * s)))


def draw_event_overlay(image: np.ndarray, event: dict[str, Any], scale: float, color=(255, 220, 0)) -> None:
    """Draw an action's pixel geometry onto a BGR/RGB frame in place."""
    pix = event.get("pixel") or {}
    kind = pix.get("kind") or event.get("shape_kind")
    if kind == "line":
        pts = pix.get("points") or []
        if len(pts) >= 2:
            cv2.line(image, _scale_point(pts[0], scale), _scale_point(pts[-1], scale), color, 3)
    elif kind == "box":
        box = pix.get("box") or []
        if len(box) == 4:
            p0 = _scale_point((box[0], box[1]), scale)
            p1 = _scale_point((box[2], box[3]), scale)
            cv2.rectangle(image, p0, p1, color, 3)
    elif kind == "circle":
        circ = pix.get("circle") or []
        if len(circ) == 3:
            cv2.circle(image, _scale_point((circ[0], circ[1]), scale), max(1, int(round(circ[2] * scale))), color, 3)
    else:
        pts = pix.get("points") or []
        if len(pts) >= 2:
            arr = np.array([_scale_point(p, scale) for p in pts], dtype=np.int32)
            cv2.polylines(image, [arr], False, color, 2)
        elif len(pts) == 1:
            cv2.circle(image, _scale_point(pts[0], scale), 5, color, 2)


def render_contact_sheet(
    out_dir: Path,
    events: list[dict[str, Any]],
    *,
    max_items: int = 16,
    logger: Callable[[str], None] | None = None,
) -> Path | None:
    preview_dir = out_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    if not events:
        return None
    # Prefer a spread of events across time, keeping kind diversity.
    ordered = sorted(events, key=lambda e: float(e["t"]))
    if len(ordered) > max_items:
        idxs = np.linspace(0, len(ordered) - 1, max_items).round().astype(int)
        chosen = [ordered[i] for i in sorted(set(idxs.tolist()))]
    else:
        chosen = ordered
    tiles: list[np.ndarray] = []
    for ev in chosen:
        img_path = out_dir / str(ev["obs_image"])
        if not img_path.is_file():
            continue
        rgb = np.asarray(Image.open(img_path).convert("RGB")).copy()
        h, w = rgb.shape[:2]
        fw, fh = ev.get("frame_size") or [w, h]
        scale = w / float(fw)
        draw_event_overlay(rgb, ev, scale)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        bgr = cv2.resize(bgr, (480, 270))
        bar = np.zeros((44, 480, 3), dtype=np.uint8)
        text = str(ev.get("compact") or "")
        if len(text) > 66:
            text = text[:63] + "..."
        cv2.putText(bar, f"t={float(ev['t']):.1f}s  {text}", (6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(bar, f"{ev.get('shape_kind')}  score={ev.get('fit_score')}", (6, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 220, 255), 1, cv2.LINE_AA)
        tiles.append(np.vstack([bgr, bar]))
    if not tiles:
        return None
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    tile_h, tile_w = tiles[0].shape[:2]
    canvas = np.zeros((rows * tile_h, cols * tile_w, 3), dtype=np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        canvas[r * tile_h:(r + 1) * tile_h, c * tile_w:(c + 1) * tile_w] = tile
    path = preview_dir / "contact.jpg"
    Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)).save(path, format="JPEG", quality=86)
    _log(logger, f"  [preview] contact sheet {len(tiles)} tiles -> {path}")
    return path


def render_preview_video(
    cfg: PipelineConfig,
    video: Path,
    classify_rows: list[dict[str, Any]],
    events: list[dict[str, Any]],
    out_dir: Path,
    *,
    src_width: int,
    src_height: int,
    logger: Callable[[str], None] | None = None,
) -> Path | None:
    """Render a 1 fps annotated overview (frame label + actions drawn on top)."""
    preview_dir = out_dir / "preview"
    preview_dir.mkdir(parents=True, exist_ok=True)
    out_path = preview_dir / "preview.mp4"
    pw = 960
    ph = max(2, int(round(pw * src_height / src_width))) // 2 * 2
    keep_set = set(cfg.keep_labels)
    fps = 1.0
    t0 = time.time()
    events_sorted = sorted(events, key=lambda e: float(e["t"]))
    try:
        proc = subprocess.Popen(
            [
                "ffmpeg", "-v", "error", "-y",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{pw}x{ph}", "-r", f"{fps}", "-i", "-",
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "28", "-pix_fmt", "yuv420p",
                str(out_path),
            ],
            stdin=subprocess.PIPE, stderr=subprocess.PIPE,
        )
    except Exception as exc:  # noqa: BLE001
        _log(logger, f"  [preview] skipped video: {exc}")
        return None
    assert proc.stdin is not None
    n_frames = 0
    try:
        for idx, ts, rgb in iter_rgb_frames(video, fps, pw, ph, max_frames=cfg.max_frames):
            row = lookup_label(classify_rows, ts)
            label = row["label"] if row else "?"
            conf = float(row.get("conf", 0.0)) if row else 0.0
            keep = label in keep_set and conf >= cfg.min_clip_conf
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            # Actions that fall inside this 1s preview bucket.
            bucket = [e for e in events_sorted if ts - 0.05 <= float(e["t"]) < ts + 0.95]
            for ev in bucket:
                draw_event_overlay(bgr, ev, pw / float(ev.get("frame_size", [cfg.width, 0])[0]))
            banner_color = (60, 200, 60) if keep else (50, 50, 220)
            cv2.rectangle(bgr, (0, 0), (pw, 34), (20, 20, 20), -1)
            cv2.rectangle(bgr, (0, 0), (10, 34), banner_color, -1)
            cv2.putText(bgr, f"t={ts:6.1f}s  CLIP:{label} {conf:.2f}  {'KEEP' if keep else 'SKIP'}  actions:{len(bucket)}",
                        (18, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 240, 240), 1, cv2.LINE_AA)
            if bucket:
                text = " | ".join(str(e["compact"])[:40] for e in bucket[:2])
                cv2.rectangle(bgr, (0, ph - 28), (pw, ph), (20, 20, 20), -1)
                cv2.putText(bgr, text, (10, ph - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 255), 1, cv2.LINE_AA)
            proc.stdin.write(bgr.tobytes())
            n_frames += 1
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
        stderr = b""
        if proc.stderr:
            try:
                stderr = proc.stderr.read()
                proc.stderr.close()
            except Exception:
                pass
        rc = proc.wait()
    if rc != 0 or not out_path.is_file():
        _log(logger, f"  [preview] ffmpeg encode failed rc={rc}: {stderr.decode('utf-8', 'replace')[:300]}")
        return None
    _log(logger, f"  [preview] {n_frames} frames -> {out_path} in {time.time()-t0:.1f}s")
    return out_path
