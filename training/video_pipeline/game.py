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
from openskydive.protocol.actions_v3 import validate_v3_action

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
        else:
            fmt = "jsonl" if not isinstance(obj, list) else "generic"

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
            },
        }
        chunks.append(chunk)
        i += k
    return chunks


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
    width, height = int(probe["width"]), int(probe["height"])
    fps = float(probe["fps"]) or 30.0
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

    # Stream the video once and align the latest frame strictly before each action.
    iterator = iter_rgb_frames(video, fps, width, height, max_frames=cfg.max_frames)
    prev_frame: tuple[int, float, np.ndarray] | None = None
    cur_frame: tuple[int, float, np.ndarray] | None = next(iterator, None)

    def _advance_to(obs_t: float) -> None:
        nonlocal prev_frame, cur_frame
        while cur_frame is not None and cur_frame[1] <= obs_t + 1e-9:
            prev_frame = cur_frame
            cur_frame = next(iterator, None)

    singles: list[dict[str, Any]] = []
    history_window: list[str] = []
    prev_image: str | None = None
    last_obs_idx: int | None = None
    for ev in events:
        if ev.action_px is None:
            removals.append({"layer": "log_parse", "event_index": ev.idx, "reasons": ["missing_action"]})
            continue
        obs_t = max(0.0, float(ev.t) - float(cfg.obs_lead_s))
        if ev.t <= 1e-6:
            removals.append({"layer": "alignment", "event_index": ev.idx, "raw_type": ev.raw_type,
                             "reasons": ["no_observation_before_action"]})
            continue
        _advance_to(obs_t)
        if prev_frame is None:
            removals.append({"layer": "alignment", "event_index": ev.idx, "raw_type": ev.raw_type,
                             "reasons": ["no_observation_before_action"]})
            continue
        obs_idx, obs_ts, obs_rgb = prev_frame
        if obs_ts >= float(ev.t) - 1e-6:
            removals.append({"layer": "alignment", "event_index": ev.idx, "raw_type": ev.raw_type,
                             "reasons": ["observation_not_before_action"]})
            continue
        gap = float(ev.t) - float(obs_ts)
        if gap > float(cfg.max_obs_gap_s):
            removals.append({"layer": "alignment", "event_index": ev.idx, "raw_type": ev.raw_type,
                             "reasons": [f"observation_too_stale:{gap:.2f}s"]})
            continue
        if last_obs_idx is not None and obs_idx == last_obs_idx:
            removals.append({"layer": "alignment", "event_index": ev.idx, "raw_type": ev.raw_type,
                             "reasons": ["shared_observation_frame"]})
            continue
        try:
            action = _convert_action_pixels(ev.action_px, width, height)
            plain_compact = compact_line(action)
            conf = _frame_confidence(gap, float(cfg.obs_lead_s), float(cfg.max_obs_gap_s), str(action.get("type")))
            compact = compact_with_confidence(plain_compact, conf)
            validate_compact_roundtrip(action, compact, confidence=conf)
        except Exception as exc:  # noqa: BLE001
            removals.append({"layer": "protocol", "event_index": ev.idx, "raw_type": ev.raw_type,
                             "reasons": [f"invalid_log_action:{exc}"]})
            continue
        name = f"{episode_id}_obs_{obs_idx:06d}.jpg"
        img_path = out_dir / "images" / name
        if not img_path.is_file():
            Image.fromarray(obs_rgb).save(img_path, format="JPEG", quality=int(cfg.frame_quality))
        image_rel = f"images/{name}"
        step = len(singles) + 1
        history = history_window[-int(cfg.history_len):] if cfg.history_len else []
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
            "meta": {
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
            },
        }
        singles.append(rec)
        history_window.append(plain_compact)
        prev_image = image_rel
        last_obs_idx = obs_idx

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
    }
    meta = {
        "pipeline": "openskydive.video_pipeline",
        "pipeline_version": "0.3.0",
        "adapter": "game_input_log",
        "protocol": "openskydive.model_output.v2",
        "action_schema": "openskydive.actions.v3",
        "coord_space": "norm1000",
        "domain": cfg.domain,
        "episode_id": episode_id,
        "source": {
            "id": source_id,
            "sha256": video_sha,
            "log_sha256": log_sha,
            "video": str(video.resolve()),
            "game_log": str(Path(cfg.game_log).resolve()),
            "provenance": provenance,
            "probe": probe,
        },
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
