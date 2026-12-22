"""Log-driven interaction trajectory adapter (``--domain game`` / ``input_log``).

Actions are NEVER inferred from pixels: every label comes from a real input log
with timestamps (VideoCUA ``action_log.json``, OpenSkydive ``cap_events.json``,
or a generic JSONL event log).  The observation frame for each action is the
latest decoded frame strictly before the action timestamp (``obs_before_action``
is recorded), optionally leading by ``obs_lead_s``.  Coordinates from the log
are converted strictly to canonical ``norm1000`` (0..1000 inclusive); invalid or
out-of-bounds events are rejected with reasons.

Outputs the same protocol-v2 record schema as the video adapter:
single-step records + causal 3-action MTP chunks, sliding history, response-level
confidence (one scalar, ``conf=NN.N`` only on the final compact line).
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from openskydive.protocol.actions_v2 import canonicalize_key_chord
from openskydive.protocol.actions_v3 import pixel_delta_to_norm1000, validate_v3_action

from .config import PipelineConfig, PipelineError
from .dataset import slugify, validate_dataset
from .labels import (
    compact_line,
    compact_with_confidence,
    pixel_to_norm1000,
    validate_chunk_roundtrip,
    validate_compact_roundtrip,
)
from .video_io import iter_rgb_frames, probe_video, sha256_file


@dataclass
class RawEvent:
    idx: int
    t: float  # action start timestamp (seconds in video clock)
    end_t: float
    raw_type: str
    action_px: dict[str, Any] | None
    raw: dict[str, Any] = field(default_factory=dict)
    ok: bool = True
    skip_reason: str | None = None
    obs_t: float | None = None  # explicit source observation PTS (seconds, video clock)


def _log(logger: Callable[[str], None] | None, message: str) -> None:
    if logger is not None:
        logger(message)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        v = float(value)
        return v if np.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _as_int(value: Any) -> int | None:
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def _button_from(value: Any) -> str:
    s = str(value or "").strip().lower()
    if "right" in s:
        return "right"
    if "middle" in s:
        return "middle"
    return "left"


def _keys_from_params(params: dict[str, Any]) -> str | None:
    for key in ("keys", "key", "hotkey", "text"):
        val = params.get(key)
        if isinstance(val, str) and val.strip():
            return val
        if isinstance(val, (list, tuple)):
            parts = [str(x).strip() for x in val if str(x).strip()]
            if parts:
                return "+".join(parts)
    return None


def _canon_keys(raw: Any) -> str | None:
    if isinstance(raw, (list, tuple)):
        parts = [str(x).strip() for x in raw if str(x).strip()]
        raw = "+".join(parts)
    if not raw or not isinstance(raw, str):
        return None
    try:
        return canonicalize_key_chord(raw)
    except Exception:
        return None


def markov_clock_activity_events(log_path: Path, *, offset_s: float = 0.0) -> list[dict[str, Any]]:
    """Load raw Markov input events for clock calibration.

    Gesture-normalized actions are sparse (one event per drag gesture), so the
    motion/activity cross-correlation must use the raw per-sample input stream
    (mouse_move/drag/click/key/scroll) to resolve the offset within one frame.
    """
    text = Path(log_path).read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    try:
        items = json.loads(text)
        if not isinstance(items, list):
            items = []
    except json.JSONDecodeError:
        items = []
        for line in text.splitlines():
            if line.strip():
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    timed: list[tuple[float, dict[str, Any]]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        ts = item.get("timestamp")
        if not isinstance(ts, (int, float)):
            continue
        timed.append((float(ts), item))
    if not timed:
        return []
    timed.sort(key=lambda r: r[0])
    t0 = timed[0][0]
    mapping = {"mouse_move": "move", "drag": "drag", "click": "click", "key": "key", "scroll": "scroll"}
    out: list[dict[str, Any]] = []
    for ts, item in timed:
        typ = str(item.get("type") or "")
        if typ not in mapping:
            continue
        rel = (ts - t0) / 1000.0 + offset_s
        action: dict[str, Any] = {"type": mapping[typ]}
        if typ == "click":
            action.update({"x": item.get("x"), "y": item.get("y")})
        out.append({"t": rel, "end_t": rel, "action_px": action})
    return out


VK_NAMES: dict[int, str] = {
    0x08: "backspace", 0x09: "tab", 0x0D: "enter", 0x10: "shift", 0x11: "ctrl",
    0x12: "alt", 0x13: "pause", 0x14: "capslock", 0x1B: "esc", 0x20: "space",
    0x21: "pageup", 0x22: "pagedown", 0x23: "end", 0x24: "home", 0x25: "left",
    0x26: "up", 0x27: "right", 0x28: "down", 0x2C: "printscreen", 0x2D: "insert",
    0x2E: "delete", 0x5B: "meta", 0x5C: "meta", 0x5D: "menu", 0x90: "numlock",
    0x91: "scrolllock", 0xBA: ";", 0xBB: "=", 0xBC: ",", 0xBD: "-", 0xBE: ".",
    0xBF: "/", 0xC0: "`", 0xDB: "[", 0xDC: "\\", 0xDD: "]", 0xDE: "'",
    0xA0: "shift", 0xA1: "shift", 0xA2: "ctrl", 0xA3: "ctrl", 0xA4: "alt", 0xA5: "alt",
}
for _i in range(10):
    VK_NAMES[0x30 + _i] = str(_i)
    VK_NAMES[0x60 + _i] = f"numpad{_i}"
for _i in range(26):
    VK_NAMES[0x41 + _i] = chr(ord("a") + _i)
for _i in range(1, 25):
    VK_NAMES[0x70 + _i - 1] = f"f{_i}"


def _vk_to_key_name(vk: int, characters: str | None = None) -> str | None:
    """Map a Windows virtual-key code to a lowercase canonical key name."""
    if vk in VK_NAMES:
        return VK_NAMES[vk]
    if isinstance(characters, str) and len(characters) == 1 and characters.isprintable() and not characters.isspace():
        return characters.lower()
    return None


def _game_keywords(metadata: dict[str, Any] | None) -> list[str]:
    meta = metadata or {}
    text = " ".join(str(meta.get(k) or "") for k in ("game", "title")).lower()
    stop = {"playing", "microsoft", "windows", "game", "games", "the", "with", "and", "for"}
    toks = [t for t in re.findall(r"[a-z0-9]+", text) if len(t) >= 4 and t not in stop]
    # Keep the most specific token(s) if present.
    if "solitaire" in toks:
        return ["solitaire"]
    return toks[:3]


def _markov_app_matches(state: dict[str, Any] | None, keywords: list[str]) -> bool:
    if not state or not keywords:
        return False
    blob = " ".join(str(state.get(k) or "") for k in ("name", "windowTitle", "bundleId")).lower()
    return any(k in blob for k in keywords)


def _simplify_path(points: list[tuple[int, int]], max_points: int = 48) -> list[list[int]]:
    pts: list[list[int]] = []
    for x, y in points:
        pt = [int(x), int(y)]
        if not pts or pts[-1] != pt:
            pts.append(pt)
    if len(pts) <= max_points:
        return pts
    step = (len(pts) - 1) / float(max_points - 1)
    out = [pts[int(round(i * step))] for i in range(max_points)]
    out[0], out[-1] = pts[0], pts[-1]
    dedup: list[list[int]] = []
    for pt in out:
        if not dedup or dedup[-1] != pt:
            dedup.append(pt)
    return dedup


def _parse_markov(
    items: list[dict[str, Any]],
    *,
    offset_s: float,
    metadata: dict[str, Any] | None = None,
) -> tuple[list[RawEvent], dict[str, Any], list[dict[str, Any]]]:
    """Strict real-player Markov event stream converter.

    * filters events to the game's foreground intervals (active_app) and
      excludes every privacy_mask_start..privacy_mask_end interval;
    * treats click-down -> drag stream -> click-up as ONE drag gesture with
      true start/end and recorded path (never click+drag split, never
      converting a drag into a click);
    * preserves click/clickCount/button and key down/up semantics;
    * records explicit reject reasons for unsupported/ambiguous events.
    """
    events: list[RawEvent] = []
    skipped: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"format": "markov"}
    if metadata:
        meta["metadata"] = metadata
    keywords = _game_keywords(metadata)
    if not keywords:
        # fall back to filename/workflow metadata tags if title missing
        keywords = ["solitaire"] if "solitaire" in json.dumps(metadata or {}).lower() else []
    meta["game_keywords"] = keywords
    timed: list[tuple[float, int, dict[str, Any]]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            skipped.append({"index": idx, "raw_type": "?", "reason": "non_object_event"})
            continue
        ts = item.get("timestamp")
        if not isinstance(ts, (int, float)) or not np.isfinite(float(ts)):
            skipped.append({"index": idx, "raw_type": str(item.get("type")), "reason": "invalid_timestamp"})
            continue
        timed.append((float(ts), idx, item))
    if not timed:
        return events, meta, skipped
    timed.sort(key=lambda r: (r[0], r[1]))
    t0_ms = timed[0][0]
    meta["t0_ms"] = t0_ms
    meta["events_total"] = len(timed)

    active_state: dict[str, Any] | None = None
    game_foreground = False
    privacy_depth = 0
    fg_intervals: list[list[float]] = []
    fg_open: float | None = None
    privacy_intervals: list[list[float]] = []
    priv_open: float | None = None
    ignored: dict[str, int] = {}
    skipped_counts: dict[str, int] = {}
    held_keys: set[str] = set()
    pending: dict[str, dict[str, Any]] = {}

    def _rel(ts_ms: float) -> float:
        return (ts_ms - t0_ms) / 1000.0 + offset_s

    def _skip(idx: int, raw_type: str, reason: str, **extra: Any) -> None:
        skipped_counts[reason] = skipped_counts.get(reason, 0) + 1
        if len(skipped) < 4000:
            skipped.append({"index": idx, "raw_type": raw_type, "reason": reason, **extra})

    for ts_ms, idx, item in timed:
        typ = str(item.get("type") or "").strip()
        rel = _rel(ts_ms)
        if typ == "active_app":
            active_state = {
                "name": item.get("name") or item.get("appName"),
                "windowTitle": item.get("windowTitle") or item.get("window_title"),
                "bundleId": item.get("bundleId") or item.get("appName"),
            }
            new_fg = _markov_app_matches(active_state, keywords)
            if new_fg and not game_foreground:
                fg_open = rel
            elif not new_fg and game_foreground and fg_open is not None:
                fg_intervals.append([round(fg_open, 3), round(rel, 3)])
                fg_open = None
            game_foreground = new_fg
            continue
        if typ == "privacy_mask_start":
            if privacy_depth == 0:
                priv_open = rel
            privacy_depth += 1
            continue
        if typ == "privacy_mask_end":
            privacy_depth = max(0, privacy_depth - 1)
            if privacy_depth == 0 and priv_open is not None:
                privacy_intervals.append([round(priv_open, 3), round(rel, 3)])
                priv_open = None
            continue
        if typ in {"window_moved", "window_resized", "app_hidden", "app_unhidden", "screen_config",
                   "battery_status", "appearance_change", "modifier_change"}:
            ignored[typ] = ignored.get(typ, 0) + 1
            continue
        if typ not in {"mouse_move", "drag", "click", "scroll", "key"}:
            ignored[typ] = ignored.get(typ, 0) + 1
            continue
        if privacy_depth > 0:
            _skip(idx, typ, "privacy_masked", t=round(rel, 3))
            continue
        if not game_foreground:
            app = (active_state or {}).get("name") or "unknown"
            _skip(idx, typ, f"non_game_foreground:{app}", t=round(rel, 3))
            continue
        if typ == "mouse_move":
            ignored["game_mouse_move_pointer"] = ignored.get("game_mouse_move_pointer", 0) + 1
            continue
        if typ == "drag":
            button = _button_from(item.get("button"))
            pend = pending.get(button)
            x, y = _as_int(item.get("x")), _as_int(item.get("y"))
            if pend is None:
                _skip(idx, typ, "drag_without_press", t=round(rel, 3))
                continue
            if x is None or y is None:
                _skip(idx, typ, "missing_coordinates", t=round(rel, 3))
                continue
            pend["pts"].append((rel, x, y))
            continue
        if typ == "click":
            button = _button_from(item.get("button"))
            x, y = _as_int(item.get("x")), _as_int(item.get("y"))
            is_down = bool(item.get("isDown"))
            if is_down:
                if button in pending:
                    _skip(pending[button]["idx"], "click", "unmatched_click_press",
                          t=round(pending[button]["t"], 3))
                if x is None or y is None:
                    _skip(idx, typ, "missing_coordinates", t=round(rel, 3))
                    continue
                pending[button] = {
                    "idx": idx, "t": rel, "x": x, "y": y,
                    "click_count": _as_int(item.get("clickCount")) or 1,
                    "pts": [],
                }
            else:
                pend = pending.pop(button, None)
                if pend is None:
                    _skip(idx, typ, "click_release_without_press", t=round(rel, 3))
                    continue
                up_x = x if x is not None else pend["x"]
                up_y = y if y is not None else pend["y"]
                raw_meta = {
                    "button": button, "press_t": round(pend["t"], 4), "release_t": round(rel, 4),
                    "press_xy": [pend["x"], pend["y"]], "release_xy": [up_x, up_y],
                    "click_count": pend["click_count"], "drag_samples": len(pend["pts"]),
                }
                if pend["pts"]:
                    raw_pts = [(p[1], p[2]) for p in pend["pts"]]
                    path = _simplify_path([(pend["x"], pend["y"])] + raw_pts + [(up_x, up_y)])
                    # Keep the observed drag trajectory in log metadata; the
                    # compact v2 wire syntax carries start/end/button only, so
                    # putting path in the canonical action would break compact
                    # round-trip validation.
                    action: dict[str, Any] = {
                        "type": "drag", "x": pend["x"], "y": pend["y"],
                        "to_x": up_x, "to_y": up_y,
                    }
                    if button != "left":
                        action["button"] = button
                    raw_meta.update({
                        "gesture": "press_drag_release",
                        "path_px": path,
                        "path_point_count": len(path),
                        "drag_span_s": round([p[0] for p in pend["pts"]][-1] - [p[0] for p in pend["pts"]][0], 4),
                        "release_matches_press_button": True,
                    })
                    events.append(RawEvent(idx, pend["t"], rel, "CLICK_DRAG_GESTURE", action, raw_meta))
                else:
                    cc = pend["click_count"]
                    if button == "left" and cc == 2:
                        action = {"type": "double_click", "x": pend["x"], "y": pend["y"]}
                    elif button == "right":
                        action = {"type": "right_click", "x": pend["x"], "y": pend["y"]}
                    elif button == "middle":
                        action = {"type": "middle_click", "x": pend["x"], "y": pend["y"]}
                    else:
                        action = {"type": "click", "x": pend["x"], "y": pend["y"]}
                        if cc > 1:
                            action["click_count"] = min(3, cc)
                    raw_meta.update({"gesture": "click"})
                    events.append(RawEvent(idx, pend["t"], rel, "CLICK", action, raw_meta))
            continue
        if typ == "scroll":
            dx = item.get("deltaX", item.get("dx"))
            dy = item.get("deltaY", item.get("dy"))
            dxf, dyf = _as_float(dx), _as_float(dy)
            if abs(dxf) < 1.0 and abs(dyf) < 1.0:
                _skip(idx, typ, "precision_scroll_fractional_below_pixel", t=round(rel, 3))
                continue
            if abs(dxf - round(dxf)) > 1e-6 or abs(dyf - round(dyf)) > 1e-6:
                _skip(idx, typ, "precision_scroll_non_integral", t=round(rel, 3))
                continue
            x, y = _as_int(item.get("x")), _as_int(item.get("y"))
            if x is None or y is None:
                _skip(idx, typ, "missing_coordinates", t=round(rel, 3))
                continue
            action = {"type": "scroll", "dx": int(round(dxf)), "dy": int(round(dyf)), "x": x, "y": y}
            events.append(RawEvent(idx, rel, rel, "SCROLL", action,
                                   {"raw_scroll": {"dx": dx, "dy": dy, "isPrecise": item.get("isPrecise")}}))
            continue
        if typ == "key":
            vk = _as_int(item.get("keyCode"))
            key_name = _vk_to_key_name(vk or -1, item.get("characters"))
            if key_name is None:
                _skip(idx, typ, f"unsupported_vk:{item.get('keyCode')}", t=round(rel, 3))
                continue
            is_down = bool(item.get("isDown"))
            if item.get("isRepeat"):
                _skip(idx, typ, "key_repeat", t=round(rel, 3), key=key_name)
                continue
            if is_down:
                if key_name in held_keys:
                    _skip(idx, typ, "key_down_duplicate_while_held", t=round(rel, 3), key=key_name)
                    continue
                held_keys.add(key_name)
                events.append(RawEvent(idx, rel, rel, "KEY_DOWN", {"type": "key_down", "keys": key_name},
                                       {"vk": vk, "key": key_name, "raw_type": "key", "is_down": True}))
            else:
                held_keys.discard(key_name)
                events.append(RawEvent(idx, rel, rel, "KEY_UP", {"type": "key_up", "keys": key_name},
                                       {"vk": vk, "key": key_name, "raw_type": "key", "is_down": False}))

    if fg_open is not None:
        fg_intervals.append([round(fg_open, 3), round(_rel(timed[-1][0]), 3)])
    if priv_open is not None:
        privacy_intervals.append([round(priv_open, 3), round(_rel(timed[-1][0]), 3)])
    for button, pend in pending.items():
        _skip(pend["idx"], "click", "unmatched_click_press_at_end", t=round(pend["t"], 3), button=button)
    meta.update({
        "foreground_intervals_s": fg_intervals,
        "privacy_intervals_s": privacy_intervals,
        "ignored_event_counts": ignored,
        "skipped_counts": skipped_counts,
        "events_emitted": len(events),
        "game_keywords": keywords,
    })
    events.sort(key=lambda e: (e.t, e.idx))
    return events, meta, skipped


def _d2e_import_reader() -> Any:
    try:
        from mcap_owa.highlevel import OWAMcapReader  # type: ignore
        return OWAMcapReader
    except Exception as exc:  # noqa: BLE001
        raise PipelineError(
            "d2e_mcap format requires the optional 'mcap-owa-support' package "
            "(install into a local scratch path and set PYTHONPATH); "
            f"import failed: {exc}"
        ) from exc


def _parse_d2e_mcap(
    log_path: Path,
    *,
    offset_s: float,
    metadata: dict[str, Any] | None = None,
) -> tuple[list[RawEvent], dict[str, Any], list[dict[str, Any]]]:
    """Parse open-world-agents D2E MCAP (desktop/ raw input topics).

    Native 60fps ns timestamps: mouse/raw relative HID dx/dy and raw button
    flags; keyboard press/release vk; mouse click press/release + scroll; and
    screen MediaRef pts_ns used as frame-level observation timestamps.
    """
    OWAMcapReader = _d2e_import_reader()
    import bisect
    from collections import Counter

    events: list[RawEvent] = []
    skipped: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"format": "d2e_mcap"}
    if metadata:
        meta["metadata"] = metadata
    screens: list[tuple[int, float, int, int]] = []  # (log_ns, pts_ns, w, h)
    screen_pairs: list[tuple[int, int]] = []
    windows: list[tuple[int, str, list[int] | None]] = []
    window_counts: Counter[str] = Counter()
    mouse_rows: list[tuple[int, dict[str, Any]]] = []
    mouse_move_rows = 0
    raw_move_rows: list[tuple[int, int, int, int]] = []  # (log_ns, dx, dy, button_flags)
    raw_us_abs = 0
    raw_flags_counts: Counter[int] = Counter()
    key_rows: list[tuple[int, str, int]] = []
    state_snapshots = {"keyboard": 0, "mouse": 0}
    decode_failures = 0

    with OWAMcapReader(str(log_path), decode_args={"return_dict": True, "return_dict_on_failure": True}) as reader:
        for msg in reader.iter_messages():
            topic = msg.topic
            try:
                d = msg.decoded
                if not isinstance(d, dict):
                    d = dict(d)
            except Exception:
                decode_failures += 1
                continue
            t_ns = int(msg.timestamp)
            if topic == "screen":
                shape = d.get("shape") or d.get("source_shape") or []
                w = int(shape[0]) if len(shape) >= 2 else 0
                h = int(shape[1]) if len(shape) >= 2 else 0
                ref = d.get("media_ref") or {}
                pts_ns = ref.get("pts_ns")
                if pts_ns is None:
                    pts_ns = t_ns
                pts_ns = int(pts_ns)
                screens.append((t_ns, pts_ns / 1e9, w, h))
                screen_pairs.append((t_ns, pts_ns))
            elif topic == "window":
                title = str(d.get("title") or "")
                rect = d.get("rect")
                windows.append((t_ns, title, rect))
                if title:
                    window_counts[title] += 1
            elif topic == "mouse":
                et = str(d.get("event_type") or "")
                if et == "click":
                    mouse_rows.append((t_ns, d))
                elif et == "scroll":
                    mouse_rows.append((t_ns, d))
                elif et == "move":
                    mouse_move_rows += 1
            elif topic == "mouse/raw":
                us_flags = int(d.get("us_flags") or 0)
                dx = int(d.get("last_x") or 0)
                dy = int(d.get("last_y") or 0)
                flags = int(d.get("button_flags") or 0)
                raw_flags_counts[flags] += 1
                # decompose button/wheel bit flags for validation
                if us_flags & 0x1:
                    raw_us_abs += 1
                else:
                    raw_move_rows.append((t_ns, dx, dy, flags))
            elif topic == "keyboard":
                key_rows.append((t_ns, str(d.get("event_type") or ""), int(d.get("vk") or 0)))
            elif topic == "keyboard/state":
                state_snapshots["keyboard"] += 1
            elif topic == "mouse/state":
                state_snapshots["mouse"] += 1

    screens.sort(key=lambda r: r[1])
    screen_pts_ns = [int(round(r[1] * 1e9)) for r in screens]
    screen_pts_s = [float(r[1]) for r in screens]
    meta["screen_count"] = len(screens)
    meta["screen_shape"] = (
        [int(Counter((r[2], r[3]) for r in screens).most_common(1)[0][0][0]),
         int(Counter((r[2], r[3]) for r in screens).most_common(1)[0][0][1])]
        if screens else None
    )
    if screens:
        deltas_ms = [(b - a) / 1e6 for a, b in screen_pairs]
        meta["media_ref_clock_summary"] = {
            "pairs": len(screen_pairs),
            "max_abs_pts_log_delta_ms": round(max(abs(x) for x in deltas_ms), 4),
            "median_abs_pts_log_delta_ms": round(float(np.median(np.abs(deltas_ms))), 4),
            "screen_pts_first_s": round(min(screen_pts_s), 3),
            "screen_pts_last_s": round(max(screen_pts_s), 3),
            "log_span_s": round((max(b for _, b in screen_pairs) - min(b for _, b in screen_pairs)) / 1e9, 3),
        }
    primary_title = ""
    if window_counts:
        # Choose the most frequent non-empty title; prefer metadata game/title match.
        titles = [t for t, _ in window_counts.most_common() if t.strip()]
        kw = _game_keywords(metadata)
        primary_title = next((t for t in titles if any(k in t.lower() for k in kw)), titles[0] if titles else "")
    else:
        primary_title = str((metadata or {}).get("game") or (metadata or {}).get("title") or "")
    meta["window_titles"] = dict(window_counts)
    meta["primary_window_title"] = primary_title
    meta["platform"] = primary_title

    windows.sort(key=lambda r: r[0])
    win_times = [w[0] for w in windows]
    win_titles = [w[1] for w in windows]

    def _window_at(t_ns: int) -> str:
        if not windows:
            return primary_title
        i = bisect.bisect_right(win_times, t_ns) - 1
        return win_titles[i] if i >= 0 else ""

    def _obs_for(t_ns: int) -> tuple[float | None, int | None]:
        """Latest screen capture PTS strictly before an event timestamp."""
        i = bisect.bisect_left(screen_pts_ns, t_ns) - 1
        if i >= 0:
            return screen_pts_s[i], i
        return None, None

    def _event_time(t_ns: int) -> float:
        return t_ns / 1e9 + offset_s

    def _skip(idx: int, raw_type: str, reason: str, t_s: float | None = None, **extra: Any) -> None:
        row = {"index": idx, "raw_type": raw_type, "reason": reason}
        if t_s is not None:
            row["t"] = round(float(t_s), 3)
        row.update(extra)
        if len(skipped) < 6000:
            skipped.append(row)

    for idx, (t_ns, raw_act, vk) in enumerate(key_rows):
        wt = _window_at(t_ns)
        if primary_title and wt and wt != primary_title:
            _skip(idx, "keyboard", f"non_game_window:{wt}", _event_time(t_ns))
            continue
        if raw_act not in {"press", "release"}:
            _skip(idx, "keyboard", f"unsupported_key_event:{raw_act}", _event_time(t_ns))
            continue
        name = _vk_to_key_name(vk)
        if name is None:
            _skip(idx, "keyboard", f"unsupported_vk:{vk}", _event_time(t_ns))
            continue
        obs_t, obs_i = _obs_for(t_ns)
        action = {"type": "key_down" if raw_act == "press" else "key_up", "keys": name}
        events.append(RawEvent(idx, _event_time(t_ns), _event_time(t_ns), f"KEY_{raw_act.upper()}", action,
                               {"topic": "keyboard", "vk": vk, "key": name, "raw_event_type": raw_act,
                                "obs_screen_pts_s": obs_t, "obs_screen_index": obs_i}, obs_t=obs_t))

    # Process keyboard events to remove auto-repeat presses while a key is held.
    key_events = [e for e in events if e.action_px and e.action_px.get("type") in {"key_down", "key_up"}]
    key_events.sort(key=lambda e: (e.t, e.idx))
    held: set[str] = set()
    repeat_count = 0
    orphan_up = 0
    for e in key_events:
        k = e.action_px["keys"]
        if e.action_px["type"] == "key_down":
            if k in held:
                e.ok = False
                e.skip_reason = "key_repeat_while_down"
                repeat_count += 1
                _skip(e.idx, "keyboard", "key_repeat_while_down", e.t, key=k)
            else:
                held.add(k)
        else:
            if k not in held:
                # Release without a recorded press: keep true release semantics
                # only if a prior press exists in the raw stream; otherwise flag.
                orphan_up += 1
                e.ok = False
                e.skip_reason = "key_up_without_press"
                _skip(e.idx, "keyboard", "key_up_without_press", e.t, key=k)
            else:
                held.discard(k)
    events = [e for e in events if e.ok]

    # Mouse click press/release pairs and scrolls.
    presses: dict[str, dict[str, Any]] = {}
    mouse_click_pairs = 0
    scroll_events = 0
    unmatched_down = 0
    unmatched_up = 0
    for r_idx, (t_ns, d) in enumerate(sorted(mouse_rows, key=lambda r: r[0])):
        et = str(d.get("event_type") or "")
        idx = 1_000_000 + r_idx
        wt = _window_at(t_ns)
        if primary_title and wt and wt != primary_title:
            _skip(idx, f"mouse:{et}", f"non_game_window:{wt}", _event_time(t_ns))
            continue
        if et == "click":
            button = str(d.get("button") or "left").lower()
            if button not in {"left", "right", "middle"}:
                _skip(idx, "mouse:click", f"unsupported_mouse_button:{button}", _event_time(t_ns))
                continue
            x, y = _as_int(d.get("x")), _as_int(d.get("y"))
            pressed = bool(d.get("pressed"))
            if pressed:
                if button in presses:
                    _skip(presses[button]["idx"], "mouse:click", "unmatched_mouse_press", presses[button]["t"], button=button)
                    unmatched_down += 1
                presses[button] = {"idx": idx, "t_ns": t_ns, "t": _event_time(t_ns), "x": x, "y": y}
            else:
                pr = presses.pop(button, None)
                if pr is None:
                    _skip(idx, "mouse:click", "mouse_up_without_press", _event_time(t_ns), button=button)
                    unmatched_up += 1
                    continue
                if x is None or y is None:
                    x, y = pr["x"], pr["y"]
                if pr["x"] is None or pr["y"] is None or x is None or y is None:
                    _skip(pr["idx"], "mouse:click", "missing_coordinates", pr["t"], button=button)
                    continue
                hold_s = max(0.0, (_event_time(t_ns) - pr["t"]))
                mouse_click_pairs += 1
                obs_press, obs_pi = _obs_for(pr["t_ns"])
                obs_rel, obs_ri = _obs_for(t_ns)
                raw_meta = {
                    "topic": "mouse", "button": button,
                    "press_t": round(pr["t"], 4), "release_t": round(_event_time(t_ns), 4),
                    "press_xy": [pr["x"], pr["y"]], "release_xy": [x, y],
                    "hold_s": round(hold_s, 4),
                    "obs_screen_pts_s": obs_press,
                    "release_obs_screen_pts_s": obs_rel,
                }
                if hold_s <= 0.5:
                    if button == "left":
                        action = {"type": "click", "x": pr["x"], "y": pr["y"]}
                    elif button == "right":
                        action = {"type": "right_click", "x": pr["x"], "y": pr["y"]}
                    else:
                        action = {"type": "middle_click", "x": pr["x"], "y": pr["y"]}
                    raw_meta.update({"gesture": "click", "conversion": "press+release_pair"})
                    events.append(RawEvent(pr["idx"], pr["t"], _event_time(t_ns), "MOUSE_CLICK", action, raw_meta, obs_t=obs_press))
                else:
                    down_action: dict[str, Any] = {"type": "mouse_down", "x": pr["x"], "y": pr["y"]}
                    up_action: dict[str, Any] = {"type": "mouse_up"}
                    if button != "left":
                        down_action["button"] = button
                        up_action["button"] = button
                    down_meta = dict(raw_meta, gesture="long_press_down")
                    up_meta = dict(raw_meta, gesture="long_press_up")
                    events.append(RawEvent(pr["idx"], pr["t"], pr["t"], "MOUSE_DOWN", down_action, down_meta, obs_t=obs_press))
                    events.append(RawEvent(idx, _event_time(t_ns), _event_time(t_ns), "MOUSE_UP", up_action, up_meta, obs_t=obs_rel))
        elif et == "scroll":
            dx = _as_int(d.get("dx")) or 0
            dy = _as_int(d.get("dy")) or 0
            x, y = _as_int(d.get("x")), _as_int(d.get("y"))
            if dx == 0 and dy == 0:
                _skip(idx, "mouse:scroll", "zero_scroll", _event_time(t_ns))
                continue
            if abs(dx) > 1000 or abs(dy) > 1000:
                _skip(idx, "mouse:scroll", "scroll_delta_out_of_range", _event_time(t_ns))
                continue
            action = {"type": "scroll", "dx": dx, "dy": dy}
            if x is not None and y is not None:
                action["x"], action["y"] = x, y
            obs_t, obs_i = _obs_for(t_ns)
            events.append(RawEvent(idx, _event_time(t_ns), _event_time(t_ns), "SCROLL", action,
                                   {"topic": "mouse", "raw_scroll": {"dx": dx, "dy": dy},
                                    "obs_screen_pts_s": obs_t, "obs_screen_index": obs_i}, obs_t=obs_t))
            scroll_events += 1
    for button, pr in presses.items():
        unmatched_down += 1
        _skip(pr["idx"], "mouse:click", "unmatched_mouse_press_at_end", pr["t"], button=button)

    # Relative raw HID movement: coalesce real raw deltas per time bin.
    raw_move_rows.sort(key=lambda r: r[0])
    bin_ns = int(0.5 * 1e9)
    bins: dict[int, dict[str, Any]] = {}
    raw_dx_total = 0
    raw_dy_total = 0
    zero_raw = 0
    for t_ns, dx, dy, flags in raw_move_rows:
        if dx == 0 and dy == 0:
            zero_raw += 1
            continue
        wt = _window_at(t_ns)
        if primary_title and wt and wt != primary_title:
            continue
        raw_dx_total += dx
        raw_dy_total += dy
        key = t_ns // bin_ns
        b = bins.setdefault(key, {"first_ns": t_ns, "last_ns": t_ns, "dx": 0, "dy": 0, "n": 0})
        b["first_ns"] = min(b["first_ns"], t_ns)
        b["last_ns"] = max(b["last_ns"], t_ns)
        b["dx"] += dx
        b["dy"] += dy
        b["n"] += 1
    move_bins = 0
    for bi, key in enumerate(sorted(bins)):
        b = bins[key]
        if b["dx"] == 0 and b["dy"] == 0:
            continue
        obs_t, obs_i = _obs_for(b["first_ns"])
        action = {"type": "move", "dx": int(b["dx"]), "dy": int(b["dy"])}
        raw_meta = {
            "topic": "mouse/raw", "raw_hid_relative": True,
            "bin_start_t": round(_event_time(b["first_ns"]), 4),
            "bin_end_t": round(_event_time(b["last_ns"]), 4),
            "raw_dx_sum": int(b["dx"]), "raw_dy_sum": int(b["dy"]),
            "raw_event_count": int(b["n"]),
            "obs_screen_pts_s": obs_t, "obs_screen_index": obs_i,
        }
        events.append(RawEvent(2_000_000 + bi, _event_time(b["first_ns"]), _event_time(b["last_ns"]),
                               "RAW_MOUSE_MOVE", action, raw_meta, obs_t=obs_t))
        move_bins += 1
    # Decompose raw button flags for validation against mouse click pairs.
    flag_counts = {"left_down": 0, "left_up": 0, "right_down": 0, "right_up": 0,
                   "middle_down": 0, "middle_up": 0, "wheel": 0, "hwheel": 0}
    for flags, count in raw_flags_counts.items():
        if flags & 0x0001: flag_counts["left_down"] += count
        if flags & 0x0002: flag_counts["left_up"] += count
        if flags & 0x0004: flag_counts["right_down"] += count
        if flags & 0x0008: flag_counts["right_up"] += count
        if flags & 0x0010: flag_counts["middle_down"] += count
        if flags & 0x0020: flag_counts["middle_up"] += count
        if flags & 0x0400: flag_counts["wheel"] += count
        if flags & 0x0800: flag_counts["hwheel"] += count
    if flag_counts["wheel"] != scroll_events:
        _skip(-1, "mouse/raw", f"raw_wheel_mouse_scroll_count_mismatch:{flag_counts['wheel']}!={scroll_events}")
    events.sort(key=lambda e: (e.t, e.idx))
    meta.update({
        "events_emitted": len(events),
        "raw_move_events": len(raw_move_rows),
        "raw_move_zero": zero_raw,
        "raw_move_total_dx": raw_dx_total,
        "raw_move_total_dy": raw_dy_total,
        "raw_move_bins": move_bins,
        "mouse_move_abs_events_ignored": mouse_move_rows,
        "raw_button_flag_counts": flag_counts,
        "raw_us_absolute_events": raw_us_abs,
        "mouse_click_pairs": mouse_click_pairs,
        "scroll_events": scroll_events,
        "keyboard_raw_events": len(key_rows),
        "keyboard_repeat_presses_suppressed": repeat_count,
        "keyboard_orphan_releases": orphan_up,
        "unmatched_mouse_press": unmatched_down,
        "unmatched_mouse_up": unmatched_up,
        "state_snapshots": state_snapshots,
        "decode_failures": decode_failures,
        "skipped_counts": dict(Counter(s["reason"] for s in skipped)),
    })
    return events, meta, skipped


def _parse_videocua(obj: dict[str, Any], *, offset_s: float) -> tuple[list[RawEvent], dict[str, Any], list[dict[str, Any]]]:
    events: list[RawEvent] = []
    skipped: list[dict[str, Any]] = []
    log = obj.get("action_log") or []
    last_pos: tuple[int, int] | None = None
    pending_down: tuple[float, int, int, str] | None = None
    for idx, item in enumerate(log):
        atype = str(item.get("action_type") or "").strip().upper()
        p = item.get("action_params") or {}
        ts = _as_float(item.get("timestamp")) + offset_s
        if ts <= 0:
            skipped.append({"index": idx, "raw_type": atype, "reason": "invalid_timestamp"})
            continue
        if atype == "MOVE_TO":
            x, y = _as_int(p.get("x")), _as_int(p.get("y"))
            if x is None or y is None:
                skipped.append({"index": idx, "raw_type": atype, "reason": "missing_coordinates"})
                continue
            last_pos = (x, y)
            if pending_down is not None:
                # Cursor movement while the mouse button is held belongs to the drag.
                skipped.append({"index": idx, "raw_type": atype, "reason": "move_inside_drag"})
                continue
            events.append(RawEvent(idx, ts, ts, atype, {"type": "move", "x": x, "y": y}, item))
        elif atype in {"CLICK", "MOUSE_CLICK"}:
            x = _as_int(p.get("x"))
            y = _as_int(p.get("y"))
            if x is None or y is None:
                if last_pos is None:
                    skipped.append({"index": idx, "raw_type": atype, "reason": "missing_coordinates"})
                    continue
                x, y = last_pos
            last_pos = (x, y)
            button = _button_from(p.get("text") or p.get("button"))
            n = _as_int(p.get("numClicks")) or 1
            if n > 3 or n < 1:
                skipped.append({"index": idx, "raw_type": atype, "reason": f"unsupported_click_count:{n}"})
                continue
            if n == 2 and button == "left":
                action = {"type": "double_click", "x": x, "y": y}
            elif n == 1 and button == "right":
                action = {"type": "right_click", "x": x, "y": y}
            elif n == 1 and button == "middle":
                action = {"type": "middle_click", "x": x, "y": y}
            elif n == 1:
                action = {"type": "click", "x": x, "y": y}
            else:
                action = {"type": "click", "x": x, "y": y, "button": button, "click_count": n}
            events.append(RawEvent(idx, ts, ts, atype, action, item))
        elif atype in {"TYPING", "TYPE", "TEXT_INPUT", "TYPE_TEXT"}:
            text = p.get("text")
            if text is None and isinstance(p.get("keys"), list):
                text = "".join(str(k) for k in p["keys"])
            if not isinstance(text, str) or text == "":
                skipped.append({"index": idx, "raw_type": atype, "reason": "empty_text"})
                continue
            events.append(RawEvent(idx, ts, ts, atype, {"type": "type", "text": text}, item))
        elif atype in {"PRESS", "HOTKEY", "KEY", "KEYPRESS"}:
            keys = _canon_keys(_keys_from_params(p))
            if keys is None:
                skipped.append({"index": idx, "raw_type": atype, "reason": "unparsable_keys"})
                continue
            events.append(RawEvent(idx, ts, ts, atype, {"type": "key", "keys": keys}, item))
        elif atype == "KEY_DOWN":
            keys = _canon_keys(_keys_from_params(p))
            if keys is None:
                skipped.append({"index": idx, "raw_type": atype, "reason": "unparsable_keys"})
                continue
            events.append(RawEvent(idx, ts, ts, atype, {"type": "key_down", "keys": keys}, item))
        elif atype == "KEY_UP":
            keys = _canon_keys(_keys_from_params(p)) if _keys_from_params(p) else None
            action = {"type": "key_up"}
            if keys:
                action["keys"] = keys
            events.append(RawEvent(idx, ts, ts, atype, action, item))
        elif atype in {"MOUSE_DOWN", "BUTTON_DOWN"}:
            x = _as_int(p.get("x"))
            y = _as_int(p.get("y"))
            if x is None or y is None:
                if last_pos is None:
                    skipped.append({"index": idx, "raw_type": atype, "reason": "missing_drag_start"})
                    continue
                x, y = last_pos
            pending_down = (ts, x, y, _button_from(p.get("text") or p.get("button")))
            last_pos = (x, y)
        elif atype in {"DRAG_TO", "DRAG"}:
            to_x, to_y = _as_int(p.get("to_x", p.get("x"))), _as_int(p.get("to_y", p.get("y")))
            if to_x is None or to_y is None:
                skipped.append({"index": idx, "raw_type": atype, "reason": "missing_drag_target"})
                continue
            if pending_down is not None:
                t0, x, y, button = pending_down
                obs_ref = min(t0, ts)
            elif last_pos is not None:
                x, y = last_pos
                button = _button_from(p.get("text") or p.get("button"))
                obs_ref = ts
            else:
                skipped.append({"index": idx, "raw_type": atype, "reason": "missing_drag_start"})
                continue
            action = {"type": "drag", "x": x, "y": y, "to_x": to_x, "to_y": to_y}
            if button != "left":
                action["button"] = button
            events.append(RawEvent(idx, obs_ref, ts, atype, action, item))
            pending_down = None
            last_pos = (to_x, to_y)
        elif atype in {"MOUSE_UP", "BUTTON_UP"}:
            # Mouse-down/up pairs without DRAG_TO are represented by CLICK entries.
            pending_down = None
        elif atype.startswith("SCROLL"):
            x, y = _as_int(p.get("x")), _as_int(p.get("y"))
            if x is None or y is None:
                if last_pos is not None:
                    x, y = last_pos
            # VideoCUA/pyautogui scrollY: positive means scroll up; protocol
            # positive amount means scroll down (same convention as
            # training/import_videocua.py). 120 px ≈ one notch.
            raw_y = p.get("scrollY", p.get("scroll"))
            dx, dy = p.get("dx"), p.get("dy")
            amount = p.get("amount")
            if raw_y is not None:
                val = _as_float(raw_y)
                if val == 0:
                    skipped.append({"index": idx, "raw_type": atype, "reason": "zero_scroll"})
                    continue
                notches = max(1, int(round(abs(val) / 120.0)))
                action: dict[str, Any] = {"type": "scroll", "amount": -notches if val > 0 else notches}
                if x is not None and y is not None:
                    action["x"], action["y"] = x, y
            elif dx is not None or dy is not None:
                action = {"type": "scroll", "dx": _as_int(dx) or 0, "dy": _as_int(dy) or 0}
                if x is not None and y is not None:
                    action["x"], action["y"] = x, y
            elif amount is not None:
                action = {"type": "scroll", "amount": max(-50, min(50, _as_int(amount) or 0))}
                if x is not None and y is not None:
                    action["x"], action["y"] = x, y
            else:
                skipped.append({"index": idx, "raw_type": atype, "reason": "missing_scroll_delta"})
                continue
            if action.get("dx") == 0 and action.get("dy") == 0 and not action.get("amount"):
                skipped.append({"index": idx, "raw_type": atype, "reason": "zero_scroll"})
                continue
            events.append(RawEvent(idx, ts, ts, atype, action, item))
        elif atype in {"AFTER_LAST_ACTION", "WAIT", "SLEEP", "OBSERVATION"}:
            continue
        else:
            skipped.append({"index": idx, "raw_type": atype, "reason": f"unsupported_log_action:{atype}"})
    meta = {
        "format": "videocua",
        "task_id": obj.get("task_id"),
        "instruction": obj.get("task_instruction"),
        "platform": obj.get("platform"),
    }
    return events, meta, skipped


def _postprocess_events(
    events: list[RawEvent], skipped: list[dict[str, Any]],
) -> list[RawEvent]:
    """Merge same-gesture move/click/drag micro-events that share an observation.

    * ``MOVE_TO`` immediately followed (≤80 ms) by a click at the same point is
      cursor positioning before the click: keep the click, drop the move.
    * a click immediately after ``DRAG_TO`` (≤80 ms) at the drag end is the
      mouse-release artifact: keep the drag, drop the click.
    """
    click_types = {"click", "double_click", "right_click", "middle_click"}

    def pos(a: dict[str, Any] | None) -> tuple[float, float] | None:
        if not isinstance(a, dict):
            return None
        if a.get("type") == "drag":
            return float(a.get("to_x", 0)), float(a.get("to_y", 0))
        if a.get("x") is not None and a.get("y") is not None:
            return float(a["x"]), float(a["y"])
        return None

    def close(a: dict[str, Any] | None, b: dict[str, Any] | None, tol: float = 30.0) -> bool:
        pa, pb = pos(a), pos(b)
        if pa is None or pb is None:
            return True
        return abs(pa[0] - pb[0]) <= tol and abs(pa[1] - pb[1]) <= tol

    out: list[RawEvent] = []
    for i, ev in enumerate(events):
        a = ev.action_px or {}
        t = a.get("type")
        if t == "move":
            nxt = events[i + 1] if i + 1 < len(events) else None
            if nxt is not None and nxt.action_px and nxt.action_px.get("type") in click_types:
                if 0.0 <= nxt.t - ev.t <= 0.08 and close(a, nxt.action_px):
                    skipped.append({"index": ev.idx, "raw_type": ev.raw_type, "reason": "move_merged_into_click"})
                    continue
        if t in click_types and out:
            prev = out[-1]
            pa = prev.action_px or {}
            if pa.get("type") == "drag" and 0.0 <= ev.t - prev.end_t <= 0.08 and close(pa, a):
                skipped.append({"index": ev.idx, "raw_type": ev.raw_type, "reason": "click_merged_into_drag"})
                continue
        out.append(ev)
    return out


def _parse_generic(items: list[dict[str, Any]], *, offset_s: float) -> tuple[list[RawEvent], dict[str, Any], list[dict[str, Any]]]:
    events: list[RawEvent] = []
    skipped: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"format": "generic"}
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            skipped.append({"index": idx, "raw_type": "?", "reason": "non_object_event"})
            continue
        ts = _as_float(item.get("t", item.get("ts", item.get("timestamp", item.get("time"))))) + offset_s
        if ts <= 0:
            skipped.append({"index": idx, "raw_type": "?", "reason": "invalid_timestamp"})
            continue
        for k in ("instruction", "task", "task_instruction", "platform"):
            if item.get(k) and not meta.get(k):
                meta[k] = item[k]
        if item.get("ok") is False:
            skipped.append({"index": idx, "raw_type": str(item.get("type")), "reason": "log_action_not_ok"})
            continue
        etype = str(item.get("type", item.get("event", item.get("action_type", "")))).strip().lower()
        if isinstance(item.get("action"), dict):
            act = dict(item["action"])
            etype = str(act.get("type", etype)).strip().lower()
            item_merged = {**item, **act, **(act.get("params") or {})}
        else:
            item_merged = item
        if etype in {"move", "mousemove", "mouse_move"}:
            x, y = _as_int(item_merged.get("x")), _as_int(item_merged.get("y"))
            if x is not None and y is not None:
                events.append(RawEvent(idx, ts, ts, "MOVE", {"type": "move", "x": x, "y": y}, item))
            else:
                skipped.append({"index": idx, "raw_type": etype, "reason": "missing_coordinates"})
        elif etype in {"click", "double_click", "right_click", "middle_click", "mouse_down", "mouse_up"}:
            action: dict[str, Any] = {"type": etype}
            x, y = _as_int(item_merged.get("x")), _as_int(item_merged.get("y"))
            if etype == "mouse_up":
                if item_merged.get("button"):
                    action["button"] = _button_from(item_merged.get("button"))
            elif etype == "mouse_down":
                if (x is None) != (y is None):
                    skipped.append({"index": idx, "raw_type": etype, "reason": "partial_coordinates"})
                    continue
                if x is not None and y is not None:
                    action["x"], action["y"] = x, y
                if item_merged.get("button"):
                    action["button"] = _button_from(item_merged.get("button"))
            else:
                if x is None or y is None:
                    skipped.append({"index": idx, "raw_type": etype, "reason": "missing_coordinates"})
                    continue
                action["x"], action["y"] = x, y
                if etype == "click" and item_merged.get("button"):
                    action["button"] = _button_from(item_merged.get("button"))
                if etype == "click" and item_merged.get("click_count"):
                    cc = _as_int(item_merged.get("click_count"))
                    if cc and 1 <= cc <= 3:
                        action["click_count"] = cc
            events.append(RawEvent(idx, ts, ts, etype.upper(), action, item))
        elif etype == "drag":
            keys = ("x", "y", "to_x", "to_y")
            vals = [_as_int(item_merged.get(k)) for k in keys]
            if any(v is None for v in vals):
                skipped.append({"index": idx, "raw_type": etype, "reason": "missing_coordinates"})
                continue
            action = {"type": "drag", "x": vals[0], "y": vals[1], "to_x": vals[2], "to_y": vals[3]}
            if item_merged.get("button"):
                action["button"] = _button_from(item_merged.get("button"))
            events.append(RawEvent(idx, ts, ts, "DRAG", action, item))
        elif etype in {"key", "key_down", "key_up", "press", "hotkey"}:
            raw_keys = item_merged.get("keys", item_merged.get("key"))
            if etype == "key_up" and not raw_keys:
                events.append(RawEvent(idx, ts, ts, "KEY_UP", {"type": "key_up"}, item))
                continue
            keys = _canon_keys(raw_keys)
            if keys is None:
                skipped.append({"index": idx, "raw_type": etype, "reason": "unparsable_keys"})
                continue
            kind = {"press": "key", "hotkey": "key"}.get(etype, etype)
            events.append(RawEvent(idx, ts, ts, etype.upper(), {"type": kind, "keys": keys}, item))
        elif etype == "type":
            text = item_merged.get("text")
            if not isinstance(text, str) or text == "":
                skipped.append({"index": idx, "raw_type": etype, "reason": "empty_text"})
                continue
            events.append(RawEvent(idx, ts, ts, "TYPE", {"type": "type", "text": text}, item))
        elif etype == "scroll":
            action = {"type": "scroll"}
            if item_merged.get("dx") is not None or item_merged.get("dy") is not None:
                action["dx"] = _as_int(item_merged.get("dx")) or 0
                action["dy"] = _as_int(item_merged.get("dy")) or 0
            elif item_merged.get("amount") is not None:
                action["amount"] = max(-50, min(50, _as_int(item_merged.get("amount")) or 0))
            else:
                skipped.append({"index": idx, "raw_type": etype, "reason": "missing_scroll_delta"})
                continue
            if item_merged.get("x") is not None and item_merged.get("y") is not None:
                action["x"], action["y"] = _as_int(item_merged.get("x")), _as_int(item_merged.get("y"))
            events.append(RawEvent(idx, ts, ts, "SCROLL", action, item))
        elif etype in {"wait", "sleep"}:
            if item_merged.get("duration_ms") is not None:
                action = {"type": "wait", "duration_ms": max(0, min(30000, _as_int(item_merged.get("duration_ms")) or 0))}
                events.append(RawEvent(idx, ts, ts, etype.upper(), action, item))
        else:
            skipped.append({"index": idx, "raw_type": etype, "reason": f"unsupported_log_action:{etype}"})
    return events, meta, skipped


def _parse_openskydive_cap(items: list[dict[str, Any]], *, t0: float, offset_s: float) -> tuple[list[RawEvent], dict[str, Any], list[dict[str, Any]]]:
    events: list[RawEvent] = []
    skipped: list[dict[str, Any]] = []
    meta: dict[str, Any] = {"format": "openskydive_cap"}
    base = t0
    actions = [it for it in items if it.get("type") == "action"]
    if not actions:
        return events, meta, skipped
    if base is None:
        base = _as_float(actions[0].get("ts"))
    for idx, item in enumerate(items):
        if item.get("type") == "task" and isinstance(item.get("data"), dict):
            if item["data"].get("text"):
                meta["instruction"] = item["data"]["text"]
            continue
        if item.get("type") != "action":
            continue
        data = item.get("data") or {}
        ts = _as_float(item.get("ts")) - base + offset_s
        if ts <= 0:
            skipped.append({"index": idx, "raw_type": "action", "reason": "invalid_timestamp"})
            continue
        if data.get("ok") is False:
            skipped.append({"index": idx, "raw_type": "action", "reason": "log_action_not_ok"})
            continue
        act = data.get("action") or data.get("norm_action")
        if not isinstance(act, dict):
            skipped.append({"index": idx, "raw_type": "action", "reason": "missing_action"})
            continue
        action = dict(act)
        etype = str(action.get("type") or "").strip().lower()
        if etype in {"key", "key_down"}:
            keys = _canon_keys(action.get("keys"))
            if keys is None:
                skipped.append({"index": idx, "raw_type": etype, "reason": "unparsable_keys"})
                continue
            action["keys"] = keys
        elif etype == "key_up":
            if action.get("keys"):
                keys = _canon_keys(action.get("keys"))
                if keys is None:
                    skipped.append({"index": idx, "raw_type": etype, "reason": "unparsable_keys"})
                    continue
                action["keys"] = keys
        events.append(RawEvent(idx, ts, ts, etype.upper(), action, item))
    return events, meta, skipped


def load_game_events(
    log_path: Path,
    *,
    fmt: str = "auto",
    t0: float | None = None,
    offset_s: float = 0.0,
) -> tuple[list[RawEvent], dict[str, Any], list[dict[str, Any]]]:
    """Parse a real timestamped input log into normalized raw events."""
    log_path = Path(log_path)
    if not log_path.is_file():
        raise PipelineError(f"game log not found: {log_path}")
    if log_path.suffix.lower() == ".mcap" or fmt == "d2e_mcap":
        meta_side = None
        md_path = log_path.with_name("metadata.json")
        if md_path.is_file():
            try:
                meta_side = json.loads(md_path.read_text(encoding="utf-8"))
            except Exception:
                meta_side = None
        ev, meta, sk = _parse_d2e_mcap(log_path, offset_s=offset_s, metadata=meta_side)
        return ev, meta, sk
    text = log_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        raise PipelineError(f"empty game log: {log_path}")
    obj: Any = None
    is_jsonl = False
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        is_jsonl = True
    if fmt == "auto":
        if is_jsonl:
            fmt = "jsonl"
        elif isinstance(obj, dict) and "action_log" in obj:
            fmt = "videocua"
        elif isinstance(obj, list) and any(isinstance(x, dict) and x.get("type") == "action" for x in obj):
            fmt = "openskydive_cap"
        elif isinstance(obj, list) and any(
            isinstance(x, dict) and str(x.get("type") or "") in {"active_app", "mouse_move", "privacy_mask_start", "screen_config"}
            for x in obj
        ):
            fmt = "markov"
        else:
            fmt = "jsonl" if not isinstance(obj, list) else "generic"
    if fmt == "markov":
        if not isinstance(obj, list):
            raise PipelineError("markov format expects a JSON list/NDJSON events file")
        meta_side = None
        md_path = log_path.with_name("metadata.json")
        if md_path.is_file():
            try:
                meta_side = json.loads(md_path.read_text(encoding="utf-8"))
            except Exception:
                meta_side = None
        ev, meta, sk = _parse_markov(obj, offset_s=offset_s, metadata=meta_side)
        return ev, meta, sk

    if fmt == "videocua":
        if not isinstance(obj, dict) or "action_log" not in obj:
            raise PipelineError("videocua format expects a JSON object with action_log")
        ev, meta, skipped = _parse_videocua(obj, offset_s=offset_s)
        return _postprocess_events(ev, skipped), meta, skipped
    if fmt == "openskydive_cap":
        if not isinstance(obj, list):
            raise PipelineError("openskydive_cap format expects a JSON list")
        ev, meta, skipped = _parse_openskydive_cap(obj, t0=t0, offset_s=offset_s)
        return _postprocess_events(ev, skipped), meta, skipped
    if fmt == "jsonl":
        items = [json.loads(line) for line in text.splitlines() if line.strip()]
        if items and any(
            isinstance(x, dict) and str(x.get("type") or "") in {"active_app", "mouse_move", "privacy_mask_start", "screen_config"}
            for x in items[:50]
        ):
            meta_side = None
            md_path = log_path.with_name("metadata.json")
            if md_path.is_file():
                try:
                    meta_side = json.loads(md_path.read_text(encoding="utf-8"))
                except Exception:
                    meta_side = None
            ev, meta, sk = _parse_markov(items, offset_s=offset_s, metadata=meta_side)
            return ev, meta, sk
    else:
        if isinstance(obj, dict) and isinstance(obj.get("events"), list):
            items = obj["events"]
        elif isinstance(obj, list):
            items = obj
        else:
            raise PipelineError(f"unsupported game log structure in {log_path}")
    ev, meta, skipped = _parse_generic(items, offset_s=offset_s)
    return _postprocess_events(ev, skipped), meta, skipped


def _convert_action_pixels(action: dict[str, Any], width: int, height: int) -> dict[str, Any]:
    """Convert pixel-space log action to canonical norm1000 and validate."""
    out = dict(action)
    # The compact v2 parser materializes the default click label "ui element";
    # keep canonical target actions identical to their compact round-trip.
    if out.get("type") in {"click", "double_click", "right_click", "middle_click"} and not out.get("label"):
        out["label"] = "ui element"
    for field in ("x", "to_x"):
        if out.get(field) is not None:
            px = int(out[field])
            if px < 0 or px >= width:
                raise ValueError(f"coordinate_out_of_bounds:{field}={px} (0..{width-1})")
            out[field] = pixel_to_norm1000(px, width)
    for field in ("y", "to_y"):
        if out.get(field) is not None:
            px = int(out[field])
            if px < 0 or px >= height:
                raise ValueError(f"coordinate_out_of_bounds:{field}={px} (0..{height-1})")
            out[field] = pixel_to_norm1000(px, height)
    if out.get("type") == "move" and (out.get("dx") is not None or out.get("dy") is not None):
        if out.get("dx") is None or out.get("dy") is None:
            raise ValueError("relative_move_requires_both_dx_dy")
        if out.get("x") is not None or out.get("y") is not None:
            raise ValueError("move_cannot_mix_absolute_and_relative")
        dx = int(out["dx"])
        dy = int(out["dy"])
        ndx = pixel_delta_to_norm1000(dx, width)
        ndy = pixel_delta_to_norm1000(dy, height)
        if ndx == 0 and ndy == 0:
            raise ValueError(f"relative_move_too_small_for_norm1000:dx={dx},dy={dy}")
        if abs(ndx) > 1000 or abs(ndy) > 1000:
            raise ValueError(f"relative_move_out_of_range:dx={ndx},dy={ndy}")
        out["dx"], out["dy"] = ndx, ndy
    if isinstance(out.get("path"), list):
        path = []
        for pt in out["path"]:
            px, py = int(pt[0]), int(pt[1])
            if not (0 <= px < width and 0 <= py < height):
                raise ValueError(f"path_out_of_bounds:{pt}")
            path.append([pixel_to_norm1000(px, width), pixel_to_norm1000(py, height)])
        out["path"] = path
    return validate_v3_action(out)


def _frame_confidence(obs_gap_s: float, obs_lead_s: float, max_obs_gap_s: float, action_kind: str) -> float:
    slack = max(0.0, max_obs_gap_s - max(0.0, obs_gap_s))
    ratio = slack / max(max_obs_gap_s, 1e-6)
    base = 70.0 + 29.0 * min(1.0, ratio)
    if action_kind in {"key", "key_down", "key_up", "type"}:
        base = min(99.0, base + 0.5)
    return round(max(0.0, min(100.0, base)), 1)


def _chunk_compact(lines: list[str], confidence: float) -> str:
    return compact_with_confidence("\n".join(lines), confidence)


def _build_chunks(
    cfg: PipelineConfig,
    singles: list[dict[str, Any]],
    *,
    episode_id: str,
    source: dict[str, Any],
) -> list[dict[str, Any]]:
    """Causal 3-action chunks over consecutive log-derived single records."""
    if len(singles) < 3:
        return []
    chunks: list[dict[str, Any]] = []
    k = max(2, int(cfg.chunk_size))
    i = 0
    chunk_idx = 0
    while i + k <= len(singles):
        group = singles[i:i + k]
        ok = True
        for a, b in zip(group, group[1:]):
            t_a = float(a["meta"]["action_start_s"])
            t_b = float(b["meta"]["action_start_s"])
            if not (0 < t_b - t_a <= cfg.chunk_max_dt_s):
                ok = False
                break
            if int(b["meta"]["obs_frame_index"]) <= int(a["meta"]["obs_frame_index"]):
                ok = False
                break
        if not ok:
            i += 1
            continue
        actions = [r["target"]["action"] for r in group]
        lines = [r["meta"]["compact"] for r in group]
        conf = min(float(r["target"]["confidence"]) for r in group)
        plain = "\n".join(lines)
        compact = _chunk_compact(lines, conf)
        validate_chunk_roundtrip(actions, compact, confidence=conf)
        first = group[0]
        chunk_idx += 1
        chunk = {
            "id": f"{first['task_id']}-c{chunk_idx:04d}",
            "task_id": first["task_id"],
            "episode_id": episode_id,
            "split": first.get("split", "train"),
            "domain": cfg.domain,
            "category": cfg.domain,
            "platform": first.get("platform"),
            "lang": "en",
            "modality": "text",
            "task": first["task"],
            "instruction": first["instruction"],
            "image": first["image"],
            "audio": None,
            "history": list(first.get("history") or []),
            "target_kind": "chunk",
            "chunk_len": k,
            "chunk_kind": "next_actions",
            "coord_space": "norm1000",
            "target": {
                "thought": "", "message": "",
                "actions": actions,
                "compact": compact,
                "compact_lines": lines,
                "confidence": conf,
                "coord_space": "norm1000",
            },
            "target_structured": {
                "instruction": first["instruction"],
                "actions": actions, "compact": compact,
                "confidence": conf, "thought": "",
            },
            "step": first["step"],
            "screen_size": first["screen_size"],
            "prev_image": first.get("prev_image"),
            "segment_id": first.get("segment_id"),
            "segment_tags": [],
            "meta": {
                "source_video": source.get("id"),
                "source_url": (source.get("provenance") or {}).get("source_url"),
                "license": (source.get("provenance") or {}).get("license"),
                "segment_id": first.get("segment_id"),
                "chunk_kind": "next_actions",
                "member_single_ids": [r["id"] for r in group],
                "history_ids": first["meta"].get("history_ids", []),
                "timestamps_s": [r["meta"]["timestamp_s"] for r in group],
                "action_start_s": [r["meta"]["action_start_s"] for r in group],
                "obs_images": [r["image"] for r in group],
                "compacts": lines,
                "confidence": conf,
                "obs_before_action": True,
                "action_source": "input_log",
                "chunk_span_s": round(float(group[-1]["meta"]["action_start_s"]) - float(group[0]["meta"]["action_start_s"]), 3),
                **({"data_scope": first["meta"]["data_scope"]} if first["meta"].get("data_scope") else {}),
            },
        }
        chunks.append(chunk)
        i += k
    return chunks


def _action_priority(action: dict[str, Any]) -> int:
    t = str(action.get("type") or "")
    if t in {"click", "double_click", "right_click", "middle_click", "mouse_down", "mouse_up",
             "key", "key_down", "key_up", "type"}:
        return 5
    if t == "drag":
        return 4
    if t == "scroll":
        return 3
    if t == "move":
        return 2
    return 1


def run_game_domain(
    cfg: PipelineConfig,
    *,
    logger: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the log-driven adapter for ``--domain game`` (real input logs)."""
    if cfg.domain not in {"game", "vector_annotation", "annotation"}:
        raise PipelineError(f"run_game_domain does not support domain '{cfg.domain}'")
    if not cfg.game_log:
        raise PipelineError("--game-log is required for --domain game")
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "images").mkdir(parents=True, exist_ok=True)
    (out_dir / "analysis").mkdir(parents=True, exist_ok=True)
    (out_dir / "quality").mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    video = Path(cfg.video)
    probe = probe_video(video)
    src_w, src_h = int(probe["width"]), int(probe["height"])
    # Keep native resolution by default, but honor explicit --width/--max-width
    # caps so large 1440p sources can be exported at a manageable size.
    width = cfg.export_width(src_w)
    height = cfg.resolved_height(src_w, src_h)
    native_fps = float(probe["fps"]) or 30.0
    decode_fps = float(cfg.game_decode_fps) if float(getattr(cfg, "game_decode_fps", 0.0) or 0.0) > 0 else native_fps
    provenance: dict[str, Any] = {}
    if cfg.provenance:
        provenance = json.loads(Path(cfg.provenance).read_text(encoding="utf-8"))
    log_sha = sha256_file(Path(cfg.game_log))
    video_sha = sha256_file(video)
    source_id = str(provenance.get("id") or slugify(video.stem))
    events, log_meta, skipped = load_game_events(
        Path(cfg.game_log), fmt=cfg.game_log_format, t0=cfg.game_log_t0, offset_s=cfg.game_log_offset_s,
    )
    source = {
        "id": source_id,
        "video": str(video.resolve()),
        "game_log": str(Path(cfg.game_log).resolve()),
        "sha256": video_sha,
        "log_sha256": log_sha,
        "probe": probe,
        "provenance": provenance,
        "log_meta": log_meta,
        "domain": cfg.domain,
    }
    (out_dir / "source.json").write_text(json.dumps(source, indent=2, ensure_ascii=False), encoding="utf-8")

    episode_id = f"{slugify(source_id)}-{video_sha[:8]}"
    task_id = f"{episode_id}-t000"
    task_text = str(cfg.instruction or log_meta.get("instruction") or provenance.get("title") or "Perform the logged interaction.").strip()
    if not task_text or "[object Object]" in task_text:
        raise PipelineError(f"invalid/placeholder task instruction in game log/provenance: {task_text!r}")
    platform = cfg.platform if cfg.platform and cfg.platform != "the graphics editor" else (log_meta.get("platform") or provenance.get("platform") or "interactive app")
    events = [e for e in events if e.skip_reason is None]
    events.sort(key=lambda e: (e.t, e.idx))
    removals: list[dict[str, Any]] = []
    for s in skipped:
        removals.append({"layer": "log_parse", "reasons": [s.get("reason", "parse_skip")], **s})

    # ---- clock calibration gate (never assume first log event == video t0) ----
    clock_report: dict[str, Any] | None = None
    fmt = str(log_meta.get("format") or "")
    if bool(getattr(cfg, "game_clock_check", True)):
        if fmt == "markov":
            from .game_clock import calibrate_video_clock

            sample_fps = float(min(30.0, max(1.0, round(native_fps))))
            clock_events = markov_clock_activity_events(Path(cfg.game_log), offset_s=float(cfg.game_log_offset_s))
            if not clock_events:
                clock_events = events
            clock_report = calibrate_video_clock(
                video, clock_events, sample_fps=sample_fps, max_lag_frames=15,
                width=160, height=90, logger=logger,
            )
            clock_report["activity_source"] = "raw_markov_events" if clock_events is not events else "normalized_events"
            clock_report["native_fps"] = native_fps
            clock_report["tolerance_frames"] = 1
            clock_report["gate"] = "abs(best_lag_frames)<=1 and best_corr>=0.05"
        elif fmt == "d2e_mcap":
            from .game_clock import verify_media_ref_clock_summary

            clock_report = verify_media_ref_clock_summary(
                log_meta.get("media_ref_clock_summary"),
                video_fps=native_fps,
                video_duration_s=float(probe["duration_s"]),
            )
            screen_shape = log_meta.get("screen_shape")
            if screen_shape and [int(screen_shape[0]), int(screen_shape[1])] != [src_w, src_h]:
                clock_report["screen_shape_match"] = False
                clock_report["ok"] = False
                clock_report["reason"] = "screen_shape_mismatch"
            else:
                clock_report["screen_shape_match"] = True
            clock_report["gate"] = "media_ref_pts vs log_time <= half frame + 2ms; inside container timeline"
        if clock_report is not None and not bool(clock_report.get("ok")):
            removals.append({
                "layer": "clock",
                "reasons": [str(clock_report.get("reason") or "clock_offset_exceeds_one_frame")],
                "report": clock_report,
            })
            (out_dir / "quality" / "removals.jsonl").write_text(
                "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in removals), encoding="utf-8"
            )
            (out_dir / "quality" / "clock_report.json").write_text(
                json.dumps(clock_report, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            raise PipelineError(f"game clock calibration failed: {clock_report.get('reason')} ({clock_report})")
        if clock_report is not None:
            (out_dir / "quality" / "clock_report.json").write_text(
                json.dumps(clock_report, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            _log(logger, f"  [clock] format={fmt} ok={clock_report.get('ok')} report={clock_report.get('reason', clock_report.get('best_lag_frames'))}")

    # ---- choose one action per observation frame (priority over collisions) ----
    selected_by_frame: dict[int, dict[str, Any]] = {}
    stats_selection = {"events_considered": 0, "selected": 0, "shared_obs_rejected": 0}
    for ev in events:
        stats_selection["events_considered"] += 1
        if ev.action_px is None:
            removals.append({"layer": "log_parse", "event_index": ev.idx, "reasons": ["missing_action"]})
            continue
        if ev.t <= 1e-6:
            removals.append({"layer": "alignment", "event_index": ev.idx, "raw_type": ev.raw_type,
                             "reasons": ["no_observation_before_action"]})
            continue
        if ev.obs_t is not None:
            obs_target = float(ev.obs_t)
        else:
            obs_target = max(0.0, float(ev.t) - float(cfg.obs_lead_s))
        if obs_target <= 0.0:
            removals.append({"layer": "alignment", "event_index": ev.idx, "raw_type": ev.raw_type,
                             "reasons": ["no_observation_before_action"]})
            continue
        obs_idx = int(np.floor(obs_target * decode_fps + 1e-9))
        frame_ts = obs_idx / float(decode_fps)
        if frame_ts >= float(ev.t) - 1e-6:
            removals.append({"layer": "alignment", "event_index": ev.idx, "raw_type": ev.raw_type,
                             "reasons": ["observation_not_before_action"]})
            continue
        gap = float(ev.t) - float(frame_ts)
        if gap > float(cfg.max_obs_gap_s):
            removals.append({"layer": "alignment", "event_index": ev.idx, "raw_type": ev.raw_type,
                             "reasons": [f"observation_too_stale:{gap:.2f}s"]})
            continue
        try:
            action = _convert_action_pixels(ev.action_px, src_w, src_h)
            plain_compact = compact_line(action)
            conf = _frame_confidence(gap, float(cfg.obs_lead_s), float(cfg.max_obs_gap_s), str(action.get("type")))
            compact = compact_with_confidence(plain_compact, conf)
            validate_compact_roundtrip(action, compact, confidence=conf)
        except Exception as exc:  # noqa: BLE001
            removals.append({"layer": "protocol", "event_index": ev.idx, "raw_type": ev.raw_type,
                             "reasons": [f"invalid_log_action:{exc}"]})
            continue
        cand = {
            "ev": ev, "obs_idx": obs_idx, "frame_ts": frame_ts, "gap": gap,
            "action": action, "plain": plain_compact, "compact": compact, "conf": conf,
            "priority": _action_priority(action),
        }
        old = selected_by_frame.get(obs_idx)
        if old is None:
            selected_by_frame[obs_idx] = cand
            continue
        stats_selection["shared_obs_rejected"] += 1
        old_key = (old["priority"], -old["ev"].t, -old["ev"].idx)
        new_key = (cand["priority"], -cand["ev"].t, -cand["ev"].idx)
        if new_key > old_key:
            selected_by_frame[obs_idx] = cand
            loser = old
        else:
            loser = cand
        removals.append({
            "layer": "alignment", "event_index": loser["ev"].idx, "raw_type": loser["ev"].raw_type,
            "reasons": ["shared_observation_frame"], "t": round(float(loser["ev"].t), 4),
            "obs_frame_index": int(obs_idx),
        })
    stats_selection["selected"] = len(selected_by_frame)

    # Stream the video once; save only the chosen observation frames.
    needed = set(selected_by_frame)
    max_needed = max(needed) if needed else -1
    streamed: list[dict[str, Any]] = []
    seen_frames: set[int] = set()
    decode_t0 = time.time()
    for idx, ts, rgb in iter_rgb_frames(video, decode_fps, width, height, max_frames=cfg.max_frames):
        cand = selected_by_frame.get(idx)
        if cand is not None:
            name = f"{episode_id}_obs_{idx:06d}.jpg"
            img_path = out_dir / "images" / name
            if not img_path.is_file():
                Image.fromarray(rgb).save(img_path, format="JPEG", quality=int(cfg.frame_quality))
            cand["image_rel"] = f"images/{name}"
            streamed.append(cand)
            seen_frames.add(idx)
        if idx >= max_needed:
            break
    for idx in sorted(needed - seen_frames):
        cand = selected_by_frame[idx]
        removals.append({
            "layer": "alignment", "event_index": cand["ev"].idx, "raw_type": cand["ev"].raw_type,
            "reasons": ["missing_observation_frame"], "obs_frame_index": int(idx),
        })
    streamed.sort(key=lambda c: (c["ev"].t, c["ev"].idx))
    _log(logger, f"  [game] decoded {decode_fps:g}fps {width}x{height} frames for {len(streamed)} observations in {time.time()-decode_t0:.1f}s")

    data_scope = provenance.get("data_scope")
    singles: list[dict[str, Any]] = []
    history_window: list[str] = []
    prev_image: str | None = None
    for cand in streamed:
        ev = cand["ev"]
        action = cand["action"]
        plain_compact = cand["plain"]
        compact = cand["compact"]
        conf = cand["conf"]
        gap = cand["gap"]
        obs_idx = int(cand["obs_idx"])
        obs_ts = float(cand["frame_ts"])
        image_rel = cand["image_rel"]
        step = len(singles) + 1
        history = history_window[-int(cfg.history_len):] if cfg.history_len else []
        rec_meta: dict[str, Any] = {
            "source_video": source_id,
            "source_url": provenance.get("source_url"),
            "license": provenance.get("license") or provenance.get("license_url"),
            "task_id": log_meta.get("task_id"),
            "log_event_index": ev.idx,
            "chunk_policy_applied": True,
            "history_ids": [r["id"] for r in singles[-len(history):]] if history else [],
            "log_raw_type": ev.raw_type,
            "log_timestamp_s": round(float(ev.end_t), 4),
            "action_start_s": round(float(ev.t), 4),
            "timestamp_s": round(float(ev.t), 4),
            "obs_timestamp_s": round(float(obs_ts), 4),
            "obs_frame_index": int(obs_idx),
            "obs_lead_ms": round(gap * 1000.0, 2),
            "obs_before_action": True,
            "action_source": "input_log",
            "key_verified_from_log": bool(str(action.get("type")) in {"key", "key_down", "key_up", "type"}),
            "confidence": conf,
            "compact": plain_compact,
            "pixel": {"kind": "log_event", "raw_type": ev.raw_type, "action_px": ev.action_px},
            "segment_id": "seg000",
            "source_screen_size": [src_w, src_h],
            "log_raw": ev.raw,
        }
        if data_scope:
            rec_meta["data_scope"] = data_scope
        if ev.obs_t is not None:
            rec_meta["source_obs_pts_s"] = round(float(ev.obs_t), 6)
        rec = {
            "id": f"{task_id}-s{step:04d}",
            "task_id": task_id,
            "episode_id": episode_id,
            "split": "train",
            "domain": cfg.domain,
            "category": cfg.domain,
            "platform": platform,
            "lang": "en",
            "modality": "text",
            "task": task_text,
            "instruction": task_text,
            "image": image_rel,
            "audio": None,
            "history": list(history),
            "target_kind": "single",
            "coord_space": "norm1000",
            "target": {
                "thought": "", "message": "",
                "action": action,
                "compact": compact,
                "confidence": conf,
                "coord_space": "norm1000",
            },
            "target_structured": {
                "instruction": task_text, "action": action,
                "compact": compact, "confidence": conf, "thought": "",
            },
            "step": step,
            "screen_size": [width, height],
            "prev_image": prev_image if prev_image != image_rel else None,
            "segment_id": "seg000",
            "segment_tags": [],
            "meta": rec_meta,
        }
        singles.append(rec)
        history_window.append(plain_compact)
        prev_image = image_rel

    chunks = _build_chunks(cfg, singles, episode_id=episode_id, source=source)
    rows = singles + chunks
    # Optional chronological split with isolation gap (corpus builder may re-split).
    eval_rows: list[dict[str, Any]] = []
    if cfg.eval_fraction > 0 and singles:
        from .corpus import split_by_contiguous_gap

        train_s, eval_s = split_by_contiguous_gap(singles, cfg.eval_fraction, cfg.isolation_gap_s)
        if eval_s:
            ids_eval = {r["id"] for r in eval_s}
            for r in rows:
                if r["target_kind"] == "single":
                    r["split"] = "eval" if r["id"] in ids_eval else "train"
                else:
                    mids = r.get("meta", {}).get("member_single_ids") or []
                    r["split"] = "eval" if (mids and all(m in ids_eval for m in mids)) else "train"
    train_rows = [r for r in rows if r.get("split") == "train"]
    eval_rows = [r for r in rows if r.get("split") == "eval"]
    for fn, split_rows in (("train.jsonl", train_rows), ("eval.jsonl", eval_rows)):
        (out_dir / fn).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in split_rows), encoding="utf-8"
        )
    (out_dir / "analysis" / "log_events.jsonl").write_text(
        "".join(json.dumps({
            "index": e.idx, "t": round(e.t, 4), "end_t": round(e.end_t, 4),
            "raw_type": e.raw_type, "action_px": e.action_px, "skip_reason": e.skip_reason,
            "obs_t": round(float(e.obs_t), 4) if e.obs_t is not None else None,
        }, ensure_ascii=False) + "\n" for e in events), encoding="utf-8"
    )
    (out_dir / "quality" / "removals.jsonl").write_text(
        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in removals), encoding="utf-8"
    )
    counts = {
        "records": len(rows),
        "train": len(train_rows),
        "eval": len(eval_rows),
        "singles": len(singles),
        "chunks": len(chunks),
        "skipped_log_events": len(removals),
        "action_source": "input_log",
        "log_verified": True,
        "selection": stats_selection,
        "clock_verified": bool(clock_report.get("ok")) if clock_report is not None else None,
    }
    meta = {
        "pipeline": "openskydive.video_pipeline",
        "pipeline_version": "0.3.0",
        "adapter": "game_input_log",
        "protocol": "openskydive.model_output.v2",
        "action_schema": "openskydive.actions.v3",
        "coord_space": "norm1000",
        "domain": cfg.domain,
        "data_scope": data_scope,
        "episode_id": episode_id,
        "source": {
            "id": source_id,
            "sha256": video_sha,
            "log_sha256": log_sha,
            "video": str(video.resolve()),
            "game_log": str(Path(cfg.game_log).resolve()),
            "provenance": provenance,
            "probe": probe,
            "log_meta": log_meta,
        },
        "clock": clock_report,
        "counts": counts,
        "chunks": {"next_actions": len(chunks), "low_level_ink": 0},
        "tasks": [{
            "task_id": task_id, "segment_id": "seg000", "split": "train",
            "t0": singles[0]["meta"]["timestamp_s"] if singles else None,
            "t1": singles[-1]["meta"]["timestamp_s"] if singles else None,
            "singles": len(singles), "chunks": len(chunks), "instruction": task_text,
        }],
        "config": cfg.to_dict(),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    val_report, errors = validate_dataset(out_dir)
    report = {
        "pipeline": "openskydive.video_pipeline",
        "pipeline_version": "0.3.0",
        "adapter": "game_input_log",
        "stage_times_s": {"total": round(time.time() - t_start, 2)},
        "source": {
            "id": source_id, "video": str(video.resolve()), "game_log": str(Path(cfg.game_log).resolve()),
            "sha256": video_sha, "log_sha256": log_sha, "probe": probe, "provenance": provenance,
            "log_meta": log_meta,
        },
        "analysis_resolution": [width, height],
        "source_resolution": [src_w, src_h],
        "decode_fps": decode_fps,
        "clock": clock_report,
        "counts": counts,
        "log": {
            "events_parsed": len(events), "events_used": len(singles), "skipped": len(removals),
            "obs_before_action_all": all(bool(r["meta"].get("obs_before_action")) for r in singles),
            "key_verified_from_log": sum(1 for r in singles if r["meta"].get("key_verified_from_log")),
            "action_types": dict(__import__("collections").Counter(
                r["target"]["action"]["type"] for r in singles)),
            "action_source": "input_log",
        },
        "validation": val_report,
        "errors": errors,
        "outputs": {"train": "train.jsonl", "eval": "eval.jsonl", "meta": "meta.json", "source": "source.json"},
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    _log(logger, f"  [game] parsed {len(events)} log events -> {len(singles)} singles + {len(chunks)} chunks; "
                 f"skipped={len(removals)}; obs_before_action={report['log']['obs_before_action_all']}; "
                 f"errors={len(errors)}")
    if errors:
        raise PipelineError(f"game dataset validation failed: {errors[:3]}")
    return report
