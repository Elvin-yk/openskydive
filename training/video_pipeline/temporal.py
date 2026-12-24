"""Shared video adjacency checks without the extraction dependencies."""

from __future__ import annotations

import math
from typing import Any

from .config import PipelineConfig


def _centroid(row: dict[str, Any]) -> tuple[float, float] | None:
    pix = (row.get("meta") or {}).get("pixel") or {}
    kind = pix.get("kind")
    if kind == "box" and pix.get("box"):
        b = pix["box"]
        return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)
    if kind == "circle" and pix.get("circle"):
        c = pix["circle"]
        return (float(c[0]), float(c[1]))
    pts = pix.get("points") or []
    if not pts:
        action = (row.get("target") or {}).get("action") or {}
        pts = action.get("points")
        if not pts and "x" in action and "y" in action:
            pts = [[action["x"], action["y"]]]
        if not pts:
            return None
        w, h = row.get("screen_size") or [1280, 720]
        pts = [(x * (w - 1) / 1000, y * (h - 1) / 1000) for x, y in pts]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return (sum(xs) / len(xs), sum(ys) / len(ys))


def can_chain(
    cfg: PipelineConfig | type[PipelineConfig], prev: dict[str, Any], cur: dict[str, Any],
    *, logged_events: bool = False,
) -> bool:
    """Causal adjacency gate for cross-frame MTP chunks."""
    try:
        t_prev, t_cur = float(prev["meta"]["timestamp_s"]), float(cur["meta"]["timestamp_s"])
        f_prev = int(prev["meta"]["obs_frame_index"])
        f_cur = int(cur["meta"]["obs_frame_index"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return False
    dt = t_cur - t_prev
    if not 0 < dt <= cfg.chunk_max_dt_s:
        return False
    if f_cur <= f_prev:
        return False
    if logged_events:
        # Event-labelled desktop imports use native PTS, not the extraction sample rate.
        a_meta, b_meta = prev["meta"], cur["meta"]
        if not all(
            m.get("media_kind") == "video" and m.get("operator") == "input_label"
            and m.get("action_source") == "supplied_label" and type(m["obs_frame_index"]) is int
            and m["obs_frame_index"] >= 0 and m.get("source_sha256")
            for m in (a_meta, b_meta)
        ):
            return False
        if (any(a_meta.get(k) != b_meta.get(k) for k in ("source_sha256", "category", "application_id"))
                or any(prev.get(k) != cur.get(k) for k in ("task", "platform", "domain", "screen_size"))
                or cur.get("prev_image") != prev.get("image")):
            return False
        try:
            a, b = float(a_meta["obs_timestamp_s"]), float(b_meta["obs_timestamp_s"])
        except (KeyError, TypeError, ValueError, OverflowError):
            return False
        if not (0 <= a < t_prev < b < t_cur):
            return False
    elif (f_cur - f_prev) > cfg.chunk_max_frame_gap:
        return False
    try:
        c1 = _centroid(prev)
        c2 = _centroid(cur)
        if c1 is not None and c2 is not None:
            w, h = cur.get("screen_size") or [1280, 720]
            diag = math.hypot(float(w), float(h))
            return math.dist(c1, c2) <= cfg.chunk_max_shift_frac * diag
    except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
        return False
    return True
