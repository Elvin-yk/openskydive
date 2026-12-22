"""Frame-level clock calibration for log-driven game trajectories.

The game adapter must not assume that the first log event equals video t=0.
This module estimates the offset between the timestamped input-log activity
and the visual motion-energy signal decoded from the video, in native video
frames.  A window is accepted only when the best offset is within one frame
and the correlation is non-degenerate; otherwise callers record a reject
entry and drop the window.

For sources with explicit per-frame capture PTS (D2E MCAP ``screen`` media
refs) the clock check instead compares the event log clock with the screen
capture PTS and reports the residual in milliseconds / frames.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable

import numpy as np

from .video_io import iter_rgb_frames


def event_activity_array(
    events: Iterable[Any],
    fps: float,
    n_frames: int,
) -> np.ndarray:
    """Build a weighted per-frame input-activity signal from parsed events.

    ``events`` may be :class:`RawEvent` objects (with ``t``, ``end_t``,
    ``action_px``) or dicts with ``t``/``action_px``.  Clicks, buttons and keys
    get higher weight than continuous pointer moves; drag gestures additionally
    contribute a small constant weight across their held interval.
    """
    act = np.zeros(max(0, int(n_frames)), dtype=np.float64)
    if act.size == 0:
        return act
    durations: list[tuple[float, float]] = []
    for ev in events:
        if isinstance(ev, dict):
            t = ev.get("t", ev.get("timestamp_s"))
            end_t = ev.get("end_t", ev.get("timestamp_s"))
            action = ev.get("action_px") or ev.get("action") or {}
        else:
            t = getattr(ev, "t", None)
            end_t = getattr(ev, "end_t", t)
            action = getattr(ev, "action_px", None) or {}
        try:
            t_f = float(t)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(t_f) or t_f < 0:
            continue
        atype = str((action or {}).get("type") or "")
        if atype in {"click", "double_click", "right_click", "middle_click", "mouse_down", "mouse_up",
                     "key", "key_down", "key_up", "type", "scroll"}:
            wt = 3.0
        elif atype == "drag":
            wt = 1.5
        elif atype == "move":
            wt = 0.5 if not (action or {}).get("dx") else 1.0
        else:
            continue
        idx = int(math.floor(t_f * fps + 1e-9))
        if 0 <= idx < act.size:
            act[idx] += wt
        try:
            e_f = float(end_t)
        except (TypeError, ValueError):
            e_f = t_f
        if atype == "drag" and math.isfinite(e_f) and e_f > t_f:
            durations.append((t_f, e_f))
    # Drag samples are not explicit events in the normalized gesture stream;
    # spread a small weight over the held interval so motion matching has signal.
    for a, b in durations:
        ia = max(0, int(math.floor(a * fps + 1e-9)))
        ib = min(act.size, int(math.ceil(b * fps + 1e-9)) + 1)
        if ib > ia:
            act[ia:ib] += 0.25
    return act


def motion_energy_from_gray_frames(frames: Iterable[np.ndarray]) -> np.ndarray:
    """Return per-frame mean absolute grayscale difference vs previous frame."""
    out: list[float] = []
    prev: np.ndarray | None = None
    for frame in frames:
        arr = np.asarray(frame, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr.mean(axis=2)
        if prev is None:
            out.append(0.0)
        else:
            if arr.shape != prev.shape:
                out.append(0.0)
            else:
                out.append(float(np.abs(arr - prev).mean()))
        prev = arr
    return np.asarray(out, dtype=np.float64)


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 3 or b.size < 3:
        return 0.0
    a0 = a - float(a.mean())
    b0 = b - float(b.mean())
    den = float(np.sqrt(float((a0 * a0).sum()) * float((b0 * b0).sum())))
    if den <= 1e-12:
        return 0.0
    return float((a0 * b0).sum() / den)


def estimate_lag_frames(
    motion: np.ndarray,
    activity: np.ndarray,
    *,
    max_lag_frames: int = 15,
) -> dict[str, Any]:
    """Cross-correlate motion vs activity over integer lags.

    Positive ``lag`` means the visual motion signal at frame ``i`` matches
    event activity at frame ``i - lag`` (video motion follows the input event
    by ``lag`` frames).  Returns the best lag, correlation curve summary and
    whether the best offset is within one video frame of zero.
    """
    n = min(len(motion), len(activity))
    m = np.asarray(motion[:n], dtype=np.float64)
    a = np.asarray(activity[:n], dtype=np.float64)
    rows: list[tuple[int, float]] = []
    for lag in range(-int(max_lag_frames), int(max_lag_frames) + 1):
        if n <= abs(lag) + 2:
            continue
        if lag >= 0:
            aa = a[: n - lag] if lag else a
            mm = m[lag:] if lag else m
        else:
            aa = a[-lag:]
            mm = m[: n + lag]
        rows.append((lag, _pearson(aa, mm)))
    if not rows:
        return {"ok": False, "reason": "series_too_short", "best_lag_frames": None}
    best_lag, best_corr = max(rows, key=lambda r: (r[1], -abs(r[0])))
    lag0 = next((c for lag, c in rows if lag == 0), 0.0)
    ok = bool(abs(best_lag) <= 1 and best_corr >= 0.05)
    return {
        "ok": ok,
        "best_lag_frames": int(best_lag),
        "best_lag_s": None,
        "best_corr": round(best_corr, 4),
        "lag0_corr": round(lag0, 4),
        "within_one_frame": bool(abs(best_lag) <= 1),
        "curve": {str(lag): round(corr, 4) for lag, corr in rows if abs(lag) <= 3 or lag == best_lag},
    }


def calibrate_video_clock(
    video: Any,
    events: Iterable[Any],
    *,
    sample_fps: float = 30.0,
    max_lag_frames: int = 15,
    width: int = 160,
    height: int = 90,
    max_frames: int | None = None,
    logger: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Estimate the event/video clock offset in native-frame units.

    Decodes a small grayscale proxy stream at ``sample_fps`` (native video
    frame cadence), computes frame-to-frame motion energy and event activity,
    and cross-correlates them.  A non-degenerate correlation whose peak lies
    within +/-1 frame passes the gate; otherwise the caller must reject the
    window with a clock reject entry.
    """
    motion = motion_energy_from_gray_frames(
        (f for _, _, f in iter_rgb_frames(video, sample_fps, width, height, max_frames=max_frames))
    )
    act = event_activity_array(events, sample_fps, len(motion))
    res = estimate_lag_frames(motion, act, max_lag_frames=max_lag_frames)
    res["sample_fps"] = float(sample_fps)
    if res.get("best_lag_frames") is not None:
        res["best_lag_s"] = round(float(res["best_lag_frames"]) / float(sample_fps), 4)
    res["frames"] = int(len(motion))
    res["event_active_frames"] = int((act > 0).sum())
    res["motion_mean"] = round(float(motion.mean()) if len(motion) else 0.0, 4)
    res["mode"] = "motion_activity_cross_correlation"
    if logger is not None:
        logger(
            f"  [clock] frames={res['frames']} best_lag={res.get('best_lag_frames')} "
            f"({res.get('best_lag_s')}s) corr={res.get('best_corr')} ok={res.get('ok')}"
        )
    return res


def verify_media_ref_clock(
    screen_pts_log_pairs: list[tuple[int, int]],
    *,
    video_fps: float,
    video_duration_s: float,
    max_delta_ms: float | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify MCAP screen MediaRef PTS vs message log time.

    ``screen_pts_log_pairs`` is a list of ``(log_time_ns, media_ref_pts_ns)``.
    The check requires every media-ref PTS to match the message log clock
    within one video frame and the span to be consistent with the container
    duration.
    """
    pairs = [(int(a), int(b)) for a, b in screen_pts_log_pairs if a is not None and b is not None]
    out: dict[str, Any] = {
        "mode": "mcap_media_ref_pts",
        "pairs": len(pairs),
        "video_fps": round(float(video_fps), 3),
        "video_duration_s": round(float(video_duration_s), 3),
    }
    if not pairs:
        out.update({"ok": False, "reason": "no_screen_media_refs"})
        return out
    deltas_ms = [(b - a) / 1e6 for a, b in pairs]
    abs_max = max(abs(d) for d in deltas_ms)
    frame_ms = 1000.0 / max(1e-6, float(video_fps))
    tol = float(max_delta_ms) if max_delta_ms is not None else frame_ms * 0.5 + 2.0
    pts_vals = [b for _, b in pairs]
    log_vals = [a for a, _ in pairs]
    first_pts_s = min(pts_vals) / 1e9
    last_pts_s = max(pts_vals) / 1e9
    span_s = (max(log_vals) - min(log_vals)) / 1e9
    # Check that the endpoints are inside the container timeline (allow 1 frame).
    within_container = bool(first_pts_s >= -frame_ms / 1000.0 and last_pts_s <= float(video_duration_s) + frame_ms / 1000.0)
    ok = bool(abs_max <= tol and within_container)
    out.update({
        "ok": ok,
        "max_abs_pts_log_delta_ms": round(abs_max, 4),
        "median_abs_pts_log_delta_ms": round(float(np.median(np.abs(deltas_ms))), 4),
        "tolerance_ms": round(tol, 4),
        "screen_pts_first_s": round(first_pts_s, 3),
        "screen_pts_last_s": round(last_pts_s, 3),
        "log_span_s": round(span_s, 3),
        "within_container": within_container,
        "reason": "ok" if ok else ("pts_log_mismatch" if abs_max > tol else "pts_outside_video_timeline"),
    })
    if extra:
        out.update(extra)
    return out

def verify_media_ref_clock_summary(
    summary: dict[str, Any] | None,
    *,
    video_fps: float,
    video_duration_s: float,
    max_delta_ms: float | None = None,
) -> dict[str, Any]:
    """Evaluate a precomputed MCAP MediaRef-vs-log-time summary."""
    summary = summary or {}
    fps = max(1e-6, float(video_fps))
    frame_ms = 1000.0 / fps
    tol = float(max_delta_ms) if max_delta_ms is not None else frame_ms * 0.5 + 2.0
    pairs = int(summary.get("pairs") or 0)
    out: dict[str, Any] = {
        "mode": "mcap_media_ref_pts",
        "pairs": pairs,
        "video_fps": round(fps, 3),
        "video_duration_s": round(float(video_duration_s), 3),
        "tolerance_ms": round(tol, 4),
    }
    if pairs <= 0:
        out.update({"ok": False, "reason": "no_screen_media_refs"})
        return out
    max_delta = float(summary.get("max_abs_pts_log_delta_ms") or 0.0)
    first_s = float(summary.get("screen_pts_first_s") or 0.0)
    last_s = float(summary.get("screen_pts_last_s") or 0.0)
    within_container = bool(first_s >= -frame_ms / 1000.0 and last_s <= float(video_duration_s) + frame_ms / 1000.0)
    ok = bool(max_delta <= tol and within_container)
    out.update({
        "ok": ok,
        "max_abs_pts_log_delta_ms": round(max_delta, 4),
        "median_abs_pts_log_delta_ms": float(summary.get("median_abs_pts_log_delta_ms") or 0.0),
        "screen_pts_first_s": round(first_s, 3),
        "screen_pts_last_s": round(last_s, 3),
        "log_span_s": float(summary.get("log_span_s") or 0.0),
        "within_container": within_container,
        "within_one_video_frame": bool(max_delta <= tol),
        "reason": "ok" if ok else ("pts_log_mismatch" if max_delta > tol else "pts_outside_video_timeline"),
    })
    return out
