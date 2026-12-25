"""Action schema + robust parsing of model output.

Every model turn must yield a single JSON object describing one action. Models
are imperfect JSON emitters, so the parser tolerates markdown fences, prose
around the object, stringified numbers and a few common aliases.
"""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass, field, replace
from typing import Any

from .json_stream import JsonObjectStream

ACTION_TYPES = {
    "open_app",
    "click",
    "double_click",
    "right_click",
    "middle_click",
    "move",
    "drag",
    "mouse_down",
    "mouse_up",
    "release",
    "scroll",
    "type",
    "key",
    "key_down",
    "key_up",
    "wait",
    "annotate",
    "ink",
    "ink_move",
    "ink_down",
    "ink_up",
    "stroke",
    "hold",
    "append",
    "fill",
    "canvas",
    "canvas_list",
    "clear",
    "inspect",
    "review",
    "confirm",
    "confirm_cancel",
    "stop",
    "hangup",
    "task_activate",
    "task_dismiss",
    "task_finish",
    "ask",
    "done",
    "noop",
}

POINTER_ACTIONS = {"click", "double_click", "right_click", "middle_click", "move", "drag"}
ANNOTATION_SHAPES = {
    "circle",
    "arrow",
    "rect",
    "highlight",
    "text",
    "line",
    "arc",
    "polyline",
    "label",
    "platter",
}
INK_TOOLS = {"pen", "pen2", "pen3", "pen4", "pen5", "pen6", "pen7", "eraser", "selection", "bg", "text1"}
LOW_LEVEL_INK_TOOLS = {"pen", "pen2", "pen3", "pen4", "pen5", "pen6", "pen7", "eraser", "selection", "bg"}
INK_SELECTION_OPS = {"select", "copy", "cut", "paste"}
INK_BG_OPS = {"on", "off", "move", "down", "up", "lift"}
CANVAS_OPS = {"create", "select", "clear", "close"}
MOUSE_BUTTONS = {"left", "right", "middle"}

TYPE_ALIASES = {
    "open": "open_app",
    "launch": "open_app",
    "launch_app": "open_app",
    "open_url": "open_app",
    "left_click": "click",
    "single_click": "click",
    "doubleclick": "double_click",
    "double-click": "double_click",
    "rightclick": "right_click",
    "right-click": "right_click",
    "mouse_move": "move",
    "moveto": "move",
    "move_to": "move",
    "keypress": "key",
    "press": "key",
    "hotkey": "key",
    "input": "type",
    "text": "type",
    "write": "type",
    "sleep": "wait",
    "finish": "done",
    "complete": "done",
    "completed": "done",
    "annotate_screen": "annotate",
    "draw": "annotate",
    "clarify": "ask",
    "none": "noop",
    "idle": "noop",
}


class ActionError(ValueError):
    """Raised when a model response cannot be turned into a valid action."""


@dataclass
class Action:
    type: str
    x: int | None = None
    y: int | None = None
    to_x: int | None = None
    to_y: int | None = None
    text: str | None = None
    keys: str | None = None
    amount: int | None = None
    axis: str | None = None
    fingers: int | None = None
    duration_ms: int | None = None
    shape: str | None = None
    label: str | None = None
    ttl_ms: int | None = None
    path: list[list[int]] | None = None
    # v2 protocol fields (openskydive.actions.v3 / model_output.v2)
    button: str | None = None
    click_count: int | None = None
    speed: float | None = None
    dx: int | None = None
    dy: int | None = None
    until_monotonic: float | None = None
    mode: str | None = None
    interval_ms: int | None = None
    hold_ms: int | None = None
    tool: str | None = None
    op: str | None = None
    points: list[list[int]] | None = None
    color: str | None = None
    fill: str | None = None
    stroke: str | None = None
    width: float | None = None
    style: str | None = None
    font: str | None = None
    size: float | None = None
    emphasized: bool | None = None
    drawing_id: str | None = None
    canvas_id: str | None = None
    title: str | None = None
    radius: int | None = None
    start_degrees: float | None = None
    end_degrees: float | None = None
    tint: str | None = None
    task_id: int | None = None

    @property
    def single_left_click(self) -> bool:
        return self.type == "click" and self.button in (None, "left") and self.click_count in (None, 1)

    def to_dict(self) -> dict[str, Any]:
        out = {k: v for k, v in self.__dict__.items() if v is not None}
        if "drawing_id" in out:
            out["id"] = out.pop("drawing_id")
        return out

    def describe(self) -> str:
        t = self.type
        if t == "open_app":
            return f'open "{self.text or ""}"'
        if t in {"click", "double_click", "right_click"}:
            suffix = f" ({self.x}, {self.y})"
            description = t.replace("_", " ")
            if t == "click" and not self.single_left_click:
                description = f"{self.button or 'left'} click ×{self.click_count or 1}"
            return f"{description}{suffix}" + (f" — {self.label}" if self.label else "")
        if t == "move":
            return f"move cursor to ({self.x}, {self.y})"
        if t == "drag":
            return f"drag ({self.x}, {self.y}) → ({self.to_x}, {self.to_y})"
        if t == "type":
            snippet = (self.text or "").replace("\n", "\\n")
            if len(snippet) > 60:
                snippet = snippet[:57] + "…"
            return f'type "{snippet}"'
        if t == "key":
            return f"press {self.keys}"
        if t == "scroll":
            text = f"scroll {self.amount or 0:+d}"
            if self.axis and self.axis != "vertical":
                text += f" {self.axis}"
            if self.fingers is not None:
                text += f" ({self.fingers} finger{'s' if self.fingers != 1 else ''})"
            return text
        if t == "wait":
            return f"wait {self.duration_ms or 0} ms"
        if t == "annotate":
            return f"annotate ({self.shape})" + (f' "{self.text}"' if self.text else "")
        if t == "done":
            return "done" + (f": {self.text}" if self.text else "")
        if t == "ask":
            return f"ask: {self.text or ''}".strip()
        if t == "middle_click":
            return f"middle click ({self.x}, {self.y})" + (f" — {self.label}" if self.label else "")
        if t == "mouse_down":
            where = f" at ({self.x}, {self.y})" if self.x is not None and self.y is not None else ""
            return f"mouse down {self.button or 'left'}{where}"
        if t == "mouse_up":
            return f"mouse up {self.button or 'left'}"
        if t == "release":
            return "release held inputs"
        if t == "key_down":
            return f"key down {self.keys}"
        if t == "key_up":
            return f"key up {self.keys}" if self.keys else "key up all"
        if t in {"confirm", "confirm_cancel", "review", "inspect", "clear", "stop", "hangup", "canvas_list"}:
            return t.replace("_", " ")
        if t == "canvas":
            return f"canvas {self.op or ''} {self.drawing_id or ''}".strip()
        if t == "ink":
            return f"ink {self.tool or ''} {self.op or ''}".strip()
        if t == "task_activate":
            return f"task activate {self.task_id}"
        if t == "task_dismiss":
            return f"task dismiss {self.task_id}"
        if t == "task_finish":
            return f"task finish {self.task_id}"
        if t == "ink_move":
            return f"ink move ({self.x}, {self.y})"
        if t == "ink_down":
            return f"ink down {self.tool or ''} at ({self.x}, {self.y})".strip()
        if t == "ink_up":
            return "ink up" + (f" at ({self.x}, {self.y})" if self.x is not None else "")
        if t == "stroke":
            return f"stroke {self.tool or ''} {self.color or ''}".strip()
        if t == "hold":
            return f"hold {self.duration_ms or 0} ms"
        if t == "append":
            return f"append {len(self.points or [])} ink points"
        if t == "fill":
            return f"fill {self.color or ''}".strip()
        return t


MODEL_SCREEN_MAX_WIDTH = 1280


def model_screen_size(image_size: tuple[int, int], *, max_width: int = MODEL_SCREEN_MAX_WIDTH) -> tuple[int, int]:
    """Return the pixel dimensions actually shown to the model after provider downscaling.

    Providers downscale screenshots to at most ``max_width`` wide while keeping the
    aspect ratio (``providers.base.prepare_screen_jpeg``). Prompts and action
    parsers must use this model-frame size rather than the native desktop
    resolution (e.g. 3840x2160 -> 1280x720); otherwise a model trained on
    1280-wide images produces coordinates in the wrong pixel scale on real 4K /
    1080p desktops.
    """
    w = int(image_size[0])
    h = int(image_size[1])
    if w <= 0 or h <= 0:
        raise ValueError(f"image size must be positive, got {image_size!r}")
    if max_width > 0 and w > max_width:
        ratio = float(max_width) / float(w)
        return (int(max_width), max(1, int(h * ratio)))
    return (w, h)


def rescale_action_to_screen(action: Action, from_size: tuple[int, int], to_size: tuple[int, int]) -> Action:
    """Scale a model-frame pixel action back to the native screen frame."""
    fw, fh = int(from_size[0]), int(from_size[1])
    tw, th = int(to_size[0]), int(to_size[1])
    if fw <= 0 or fh <= 0 or tw <= 0 or th <= 0:
        raise ValueError(f"invalid screen sizes: from={from_size!r} to={to_size!r}")
    if (fw, fh) == (tw, th):
        return action
    sx = float(tw) / float(fw)
    sy = float(th) / float(fh)

    def _scale(value: int | None, extent: int, factor: float) -> int | None:
        if value is None:
            return None
        return max(0, min(extent - 1, round(value * factor)))

    scaled = replace(
        action,
        x=_scale(action.x, tw, sx),
        y=_scale(action.y, th, sy),
        to_x=_scale(action.to_x, tw, sx),
        to_y=_scale(action.to_y, th, sy),
        dx=int(round(action.dx * sx)) if action.dx is not None else None,
        dy=int(round(action.dy * sy)) if action.dy is not None else None,
        radius=round(action.radius * ((sx + sy) / 2.0), 2) if action.radius is not None else None,
    )
    if action.path:
        scaled.path = [
            [
                max(0, min(tw - 1, int(round(float(pt[0]) * sx)))),
                max(0, min(th - 1, int(round(float(pt[1]) * sy)))),
            ]
            for pt in action.path
            if isinstance(pt, (list, tuple)) and len(pt) >= 2
        ]
    if action.points:
        scaled.points = [
            [
                max(0, min(tw - 1, int(round(float(pt[0]) * sx)))),
                max(0, min(th - 1, int(round(float(pt[1]) * sy)))),
            ]
            for pt in action.points
            if isinstance(pt, (list, tuple)) and len(pt) >= 2
        ]
    return scaled


@dataclass
class ParsedPlan:
    action: Action
    thought: str = ""
    message: str = ""
    confidence: float | None = None
    response_action_count: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out = {"thought": self.thought, "message": self.message, "action": self.action.to_dict()}
        if self.confidence is not None:
            out["confidence"] = self.confidence
        return out


def _coerce_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ActionError(f"field '{name}' must be a number")
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise ActionError(f"field '{name}' must be a finite number, got {value!r}")
        try:
            return int(round(value))
        except (OverflowError, ValueError) as exc:
            raise ActionError(f"field '{name}' must be a number, got {value!r}") from exc
    if isinstance(value, str):
        m = re.search(r"-?\d+(?:\.\d+)?", value)
        if m:
            try:
                parsed = float(m.group(0))
            except ValueError as exc:
                raise ActionError(f"field '{name}' must be a number, got {value!r}") from exc
            if not math.isfinite(parsed):
                raise ActionError(f"field '{name}' must be a finite number, got {value!r}")
            return int(round(parsed))
    raise ActionError(f"field '{name}' must be a number, got {value!r}")


def _strip_trailing_commas(text: str) -> str:
    """Remove commas that directly precede a closing brace/bracket, outside strings."""
    out: list[str] = []
    in_str = False
    esc = False
    n = len(text)
    for i, ch in enumerate(text):
        if in_str:
            out.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            continue
        if ch == ",":
            j = i + 1
            while j < n and text[j].isspace():
                j += 1
            if j < n and text[j] in "}]":
                continue
        out.append(ch)
    return "".join(out)


def _extract_json_object(text: str) -> dict[str, Any]:
    """Find and decode the JSON object contained in a model reply."""
    if not isinstance(text, str) or not text.strip():
        raise ActionError("model returned an empty response")
    stripped = text.strip()
    # Framed actions are usually complete JSON. Decode those once, without
    # interpreting Markdown embedded in a text argument as a second reply.
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            data = json.loads(stripped)
        except (ValueError, RecursionError):
            pass
        else:
            return data
    sources: list[str] = []
    for fence in re.finditer(r"```(?:json)?\s*(.*?)```", stripped, flags=re.S | re.I):
        block = fence.group(1).strip()
        if block:
            sources.append(block)
    sources.append(stripped)
    candidates: list[str] = []
    seen: set[str] = set()
    for source in sources:
        items = [source, *JsonObjectStream().feed(source)[:1]]
        for item in items:
            if item and item not in seen:
                seen.add(item)
                candidates.append(item)
    last_err: Exception | None = None
    for candidate in candidates:
        try:
            data = json.loads(candidate)
            if isinstance(data, dict):
                return data
        except Exception as exc:  # noqa: BLE001 - try next candidate
            last_err = exc
            # Common model slip: trailing commas.
            fixed = _strip_trailing_commas(candidate)
            try:
                data = json.loads(fixed)
                if isinstance(data, dict):
                    return data
            except Exception:  # noqa: BLE001
                pass
            # Single-quoted / Python-literal dict slip (common in small VLMs).
            try:
                lit = ast.literal_eval(
                    re.sub(r"\btrue\b", "True", re.sub(r"\bfalse\b", "False", re.sub(r"\bnull\b", "None", fixed)))
                )
                if isinstance(lit, dict):
                    return lit
            except Exception:  # noqa: BLE001
                pass
    raise ActionError(f"model response is not valid JSON ({last_err})")


def normalize_action(
    raw: dict[str, Any], width: int | None = None, height: int | None = None, *, strict_coordinates: bool = False,
) -> Action:
    """Validate and normalize a raw action dictionary."""
    if not isinstance(raw, dict):
        raise ActionError("action must be a JSON object")
    data = {str(k).strip().lower(): v for k, v in raw.items()}
    raw_type = str(data.get("type") or data.get("action_type") or "").strip().lower().replace(" ", "_")
    raw_type = TYPE_ALIASES.get(raw_type, raw_type)
    if raw_type not in ACTION_TYPES:
        raise ActionError(f"unknown action type '{raw_type or '?'}' (expected one of {sorted(ACTION_TYPES)})")

    def opt_str(*names: str) -> str | None:
        for name in names:
            v = data.get(name)
            if v is not None and str(v) != "":
                return str(v)
        return None

    def coordinate(value: Any, name: str) -> int:
        if strict_coordinates and type(value) is not int:
            raise ActionError(f"coordinate '{name}' must be an integer")
        return _coerce_int(value, name)

    def opt_int(*names: str) -> int | None:
        for name in names:
            v = data.get(name)
            if v is not None and v != "":
                if names[0] in {"x", "y", "to_x", "to_y"}:
                    return coordinate(v, name)
                return _coerce_int(v, name)
        return None

    def opt_num(*names: str) -> float | None:
        for name in names:
            v = data.get(name)
            if v is None or v == "":
                continue
            if isinstance(v, bool):
                raise ActionError(f"field '{name}' must be a number")
            try:
                parsed = float(v)
            except (TypeError, ValueError) as exc:
                raise ActionError(f"field '{name}' must be a number") from exc
            if not math.isfinite(parsed):
                raise ActionError(f"field '{name}' must be a finite number")
            return parsed
        return None

    def opt_speed_int() -> int | None:
        value = data.get("speed")
        if value is None or value == "":
            return None
        val = _coerce_int(value, "speed")
        if val < 1 or val > 10000:
            raise ActionError("ink speed must be an integer in 1..10000")
        return val

    def parse_points(value: Any, field: str, min_len: int, max_len: int) -> list[list[int]]:
        if not isinstance(value, list) or not min_len <= len(value) <= max_len:
            raise ActionError(f"{field} must contain {min_len}..{max_len} points")
        out: list[list[int]] = []
        for i, pt in enumerate(value):
            if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                raise ActionError(f"{field}[{i}] must be [x, y]")
            out.append([coordinate(pt[0], f"{field}[{i}].x"), coordinate(pt[1], f"{field}[{i}].y")])
        return out

    def parse_button() -> str | None:
        raw_button = opt_str("button", "mouse_button")
        if raw_button is None:
            return None
        button = raw_button.strip().lower()
        button = {"l": "left", "r": "right", "m": "middle", "0": "left", "1": "right", "2": "middle"}.get(button, button)
        if button not in MOUSE_BUTTONS:
            raise ActionError("button must be 'left', 'right', or 'middle'")
        return button

    def parse_keys() -> str | None:
        keys = data.get("keys", data.get("key", data.get("combo")))
        if isinstance(keys, (list, tuple)):
            keys = "+".join(str(k).strip() for k in keys if str(k).strip())
        if keys is None or str(keys).strip() == "":
            return None
        return str(keys).strip()

    action = Action(type=raw_type)
    action.label = opt_str("label", "target", "element", "description")

    if raw_type in POINTER_ACTIONS or raw_type in {
        "scroll", "annotate", "confirm", "review", "mouse_down", "ink",
        "ink_move", "ink_down", "ink_up", "hold",
    }:
        if raw_type != "scroll" or ("x" in data and "y" in data):
            x = opt_int("x")
            y = opt_int("y")
            if x is not None:
                action.x = x
            if y is not None:
                action.y = y

    if raw_type in {"click", "double_click", "right_click", "middle_click"}:
        if action.x is None or action.y is None:
            raise ActionError(f"{raw_type} requires x and y coordinates")
        if raw_type == "click":
            action.button = parse_button()
            count = opt_int("click_count", "count")
            if count is not None:
                if not 1 <= count <= 3:
                    raise ActionError("click_count must be in 1..3")
                action.click_count = count

    if raw_type == "move":
        has_delta = action.x is None or action.y is None
        dx = opt_int("dx")
        dy = opt_int("dy")
        if dx is not None or dy is not None:
            if action.x is not None or action.y is not None:
                raise ActionError("move accepts either x/y or dx/dy, not both")
            if dx is None or dy is None:
                raise ActionError("move requires both dx and dy for relative movement")
            if dx == 0 and dy == 0:
                raise ActionError("move relative offset must not be zero")
            action.dx, action.dy = dx, dy
        elif has_delta:
            raise ActionError("move requires x and y coordinates (or dx and dy)")
        action.speed = opt_num("speed")

    if raw_type == "drag":
        action.to_x = opt_int("to_x", "end_x", "x2", "target_x")
        action.to_y = opt_int("to_y", "end_y", "y2", "target_y")
        if action.x is None or action.y is None or action.to_x is None or action.to_y is None:
            raise ActionError("drag requires x, y, to_x and to_y")
        path = data.get("path")
        if path is not None:
            if not isinstance(path, list) or not 2 <= len(path) <= 64:
                raise ActionError("drag.path must contain 2..64 points")
            action.path = []
            for i, pt in enumerate(path):
                if not isinstance(pt, (list, tuple)) or len(pt) != 2:
                    raise ActionError(f"drag.path[{i}] must be [x, y]")
                action.path.append([coordinate(pt[0], f"path[{i}].x"), coordinate(pt[1], f"path[{i}].y")])
        action.button = parse_button()
        action.speed = opt_num("speed")

    if raw_type == "mouse_down":
        if (action.x is None) != (action.y is None):
            raise ActionError("mouse_down requires x and y together or neither")
        action.button = parse_button()

    if raw_type == "mouse_up":
        action.button = parse_button()

    if raw_type == "open_app":
        target = opt_str("text", "app", "name", "target", "url", "path")
        if not target:
            raise ActionError("open_app requires 'text' (app name, folder, or URL)")
        action.text = target.strip()

    if raw_type == "type":
        text = data.get("text")
        if text is None:
            text = data.get("content")
        if text is None:
            raise ActionError("type requires 'text'")
        action.text = str(text)
        mode = opt_str("mode")
        if mode is not None:
            mode_norm = mode.strip().lower()
            mode_norm = {"text": "literal", "typing": "keystrokes", "keys": "keystrokes"}.get(mode_norm, mode_norm)
            if mode_norm not in {"literal", "keystrokes"}:
                raise ActionError("type.mode must be 'literal' or 'keystrokes'")
            action.mode = mode_norm
        interval = opt_int("interval_ms")
        if interval is not None:
            action.interval_ms = interval

    if raw_type in {"key", "key_down"}:
        keys = parse_keys()
        if keys is None:
            raise ActionError(f"{raw_type} requires 'keys' (e.g. \"ctrl+c\")")
        action.keys = keys
        if raw_type == "key":
            action.hold_ms = opt_int("hold_ms", "duration_ms")

    if raw_type == "key_up":
        action.keys = parse_keys()

    if raw_type == "scroll":
        has_pixel = ("dx" in data and data.get("dx") is not None) or ("dy" in data and data.get("dy") is not None)
        if has_pixel:
            action.dx = opt_int("dx")
            action.dy = opt_int("dy")
        else:
            amount = opt_int("amount", "clicks", "delta")
            action.amount = 3 if amount is None else amount
            if amount == 0:
                action.amount = 3
        axis_raw = opt_str("axis")
        if axis_raw is not None:
            axis = axis_raw.strip().lower()
            axis = {"vertical": "vertical", "v": "vertical", "y": "vertical",
                    "horizontal": "horizontal", "h": "horizontal", "x": "horizontal"}.get(axis, axis)
            if axis not in {"vertical", "horizontal"}:
                raise ActionError("scroll.axis must be 'vertical' or 'horizontal'")
            action.axis = axis
        fingers = opt_int("fingers", "finger_count", "touch_count")
        if fingers is not None:
            if not 1 <= fingers <= 5:
                raise ActionError("scroll.fingers must be an integer in 1..5")
            action.fingers = fingers

    if raw_type == "wait":
        until = opt_num("until_monotonic", "timestamp")
        if until is not None:
            action.until_monotonic = until
        else:
            ms = opt_int("duration_ms", "ms", "duration")
            action.duration_ms = max(0, min(30000, 500 if ms is None else ms))

    if raw_type == "annotate":
        shape = opt_str("shape", "kind") or "circle"
        shape = shape.lower()
        if shape in {"box", "rectangle"}:
            shape = "rect"
        action.shape = shape if shape in ANNOTATION_SHAPES else "circle"
        action.text = opt_str("text", "label")
        action.to_x = opt_int("to_x", "end_x", "x2")
        action.to_y = opt_int("to_y", "end_y", "y2")
        action.ttl_ms = opt_int("ttl_ms", "ttl")
        action.radius = opt_int("radius")
        action.start_degrees = opt_num("start_degrees")
        action.end_degrees = opt_num("end_degrees")
        action.style = opt_str("style", "text_style")
        action.font = opt_str("font", "font_name")
        action.size = opt_num("size", "font_size")
        action.color = opt_str("color")
        action.fill = opt_str("fill")
        action.stroke = opt_str("stroke")
        action.width = opt_num("width")
        action.tint = opt_str("tint")
        action.drawing_id = opt_str("id", "drawing_id")
        action.canvas_id = opt_str("canvas_id")
        if "emphasized" in data and data["emphasized"] is not None:
            action.emphasized = bool(data["emphasized"])
        if data.get("points") is not None:
            action.points = parse_points(data["points"], "annotate.points", 2, 64)
        if action.shape == "text" and not action.text:
            raise ActionError("text annotation requires 'text'")
        if action.shape == "label" and not action.text:
            raise ActionError("label annotation requires 'text'")
        if action.shape in {"circle", "rect", "highlight", "arrow", "line", "label", "platter"} and (
            action.x is None or action.y is None
        ):
            raise ActionError(f"{action.shape} annotation requires x and y")
        if action.shape in {"arrow", "line", "platter"} and (
            action.to_x is None or action.to_y is None
        ):
            raise ActionError(f"{action.shape} annotation requires to_x and to_y")
        if action.shape == "arc" and (
            action.radius is None or action.start_degrees is None or action.end_degrees is None
        ):
            raise ActionError("arc annotation requires radius, start_degrees and end_degrees")
        if action.shape == "polyline" and not action.points:
            raise ActionError("polyline annotation requires points")

    if raw_type == "ink":
        tool = opt_str("tool")
        if tool is None:
            raise ActionError("ink requires 'tool'")
        tool = tool.strip().lower()
        if tool == "pen1":
            tool = "pen"
        if tool not in INK_TOOLS:
            raise ActionError(f"unknown ink tool '{tool}'")
        action.tool = tool
        action.op = opt_str("op", "operation")
        action.text = opt_str("text")
        action.color = opt_str("color")
        action.fill = opt_str("fill")
        action.stroke = opt_str("stroke")
        action.width = opt_num("width")
        action.size = opt_num("size")
        action.speed = opt_speed_int()
        action.drawing_id = opt_str("id", "drawing_id")
        action.canvas_id = opt_str("canvas_id")
        if data.get("points") is not None:
            action.points = parse_points(data["points"], "ink.points", 1, 512)
        if tool in {"pen", "pen2", "pen3", "pen4", "pen5", "pen6", "pen7", "eraser"} and not action.points:
            raise ActionError(f"ink tool '{tool}' requires points")
        if tool == "selection" and action.op not in INK_SELECTION_OPS:
            raise ActionError("ink selection requires op copy, cut, or paste")
        if tool == "bg" and action.op not in INK_BG_OPS:
            raise ActionError("ink bg requires op on, off, move, down, or up")
        if tool == "text1":
            if action.x is None or action.y is None or not action.text:
                raise ActionError("ink text1 requires x, y and text")

    if raw_type == "ink_move":
        if action.x is None or action.y is None:
            raise ActionError("ink_move requires x and y coordinates")
        action.speed = opt_speed_int()

    if raw_type == "ink_down":
        if action.x is None or action.y is None:
            raise ActionError("ink_down requires x and y coordinates")
        tool = opt_str("tool")
        if tool is not None:
            tool = tool.strip().lower()
            if tool == "pen1":
                tool = "pen"
            if tool not in LOW_LEVEL_INK_TOOLS:
                raise ActionError(f"ink_down tool must be one of {sorted(LOW_LEVEL_INK_TOOLS)}")
            action.tool = tool
        action.color = opt_str("color")
        action.width = opt_num("width")
        action.speed = opt_speed_int()
        action.drawing_id = opt_str("id", "drawing_id")
        action.canvas_id = opt_str("canvas_id")

    if raw_type == "ink_up":
        if (action.x is None) != (action.y is None):
            raise ActionError("ink_up requires x and y together or neither")
        action.speed = opt_speed_int()
        if action.speed is not None and action.x is None:
            raise ActionError("ink_up speed requires x and y")

    if raw_type == "stroke":
        tool = opt_str("tool")
        if tool is not None:
            tool = tool.strip().lower()
            if tool == "pen1":
                tool = "pen"
            if tool not in INK_TOOLS:
                raise ActionError(f"stroke tool must be one of {sorted(INK_TOOLS)}")
            action.tool = tool
        action.color = opt_str("color")
        action.width = opt_num("width")
        action.size = opt_num("size")
        action.speed = opt_speed_int()
        action.drawing_id = opt_str("id", "drawing_id")
        action.canvas_id = opt_str("canvas_id")
        if not any(
            v is not None
            for v in (
                action.tool, action.color, action.width, action.size, action.speed,
                action.drawing_id, action.canvas_id,
            )
        ):
            raise ActionError("stroke requires at least one tool/style field")

    if raw_type == "hold":
        duration = opt_int("duration_ms", "ms")
        if duration is None:
            raise ActionError("hold requires duration_ms")
        action.duration_ms = duration
        if (action.x is None) != (action.y is None):
            raise ActionError("hold requires x and y together or neither")
        action.speed = opt_speed_int()
        if action.speed is not None and action.x is None:
            raise ActionError("hold speed requires x and y")

    if raw_type == "append":
        if data.get("points") is None:
            raise ActionError("append requires points")
        action.points = parse_points(data["points"], "append.points", 1, 512)
        action.speed = opt_speed_int()

    if raw_type == "fill":
        action.color = opt_str("color")
        action.drawing_id = opt_str("id", "drawing_id")
        action.canvas_id = opt_str("canvas_id")

    if raw_type == "canvas":
        op = opt_str("op", "operation")
        if op is None:
            raise ActionError("canvas requires op (create, select, clear, close)")
        op = op.strip().lower()
        if op not in CANVAS_OPS:
            raise ActionError("canvas.op must be create, select, clear, or close")
        action.op = op
        action.drawing_id = opt_str("id", "canvas_id")
        action.title = opt_str("title")

    if raw_type == "review":
        if (action.x is None) != (action.y is None):
            raise ActionError("review requires x and y together or neither")
        action.duration_ms = opt_int("duration_ms", "ms")

    if raw_type == "confirm":
        if action.x is None or action.y is None:
            raise ActionError("confirm requires x and y")
        action.duration_ms = opt_int("duration_ms", "ms")
        if action.duration_ms is None:
            raise ActionError("confirm requires duration_ms")

    if raw_type in {"task_activate", "task_dismiss", "task_finish"}:
        task_id = opt_int("task_id", "id")
        if task_id is None:
            raise ActionError(f"{raw_type} requires task_id")
        action.task_id = task_id
        if raw_type == "task_finish":
            action.text = opt_str("text", "summary")

    if raw_type in {"done", "ask"}:
        action.text = opt_str("text", "message", "summary", "question")

    if raw_type == "noop":
        action.text = opt_str("text", "reason")

    # Only legacy pixel responses can be clamped. Preserve normalized values for wire validation.
    if width and height and not strict_coordinates:
        def clamp_x(v: int | None) -> int | None:
            return None if v is None else max(0, min(width - 1, v))

        def clamp_y(v: int | None) -> int | None:
            return None if v is None else max(0, min(height - 1, v))

        action.x = clamp_x(action.x)
        action.y = clamp_y(action.y)
        action.to_x = clamp_x(action.to_x)
        action.to_y = clamp_y(action.to_y)
        if action.path:
            action.path = [[clamp_x(x), clamp_y(y)] for x, y in action.path]
        if action.points:
            action.points = [[clamp_x(x), clamp_y(y)] for x, y in action.points]

    return action


def parse_plan(text: str, width: int | None = None, height: int | None = None) -> ParsedPlan:
    """Parse a full model reply into a :class:`ParsedPlan`."""
    return _plan_from_data(_extract_json_object(text), width, height)


def _confidence_value(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ActionError("confidence must be a finite number in [0, 100]")
    val = float(value)
    if not math.isfinite(val) or not 0.0 <= val <= 100.0:
        raise ActionError("confidence must be in [0, 100]")
    return val


def _plan_from_data(
    data: dict[str, Any],
    width: int | None,
    height: int | None,
    *,
    confidence: float | None = None,
    strict_coordinates: bool = False,
) -> ParsedPlan:
    thought = str(data.get("thought") or data.get("reasoning") or "").strip()
    message = str(data.get("message") or data.get("say") or "").strip()
    if isinstance(data.get("action"), dict):
        raw_action = data["action"]
    elif "type" in data or "action_type" in data:
        raw_action = {k: v for k, v in data.items() if k not in {"thought", "reasoning", "message", "say", "confidence", "confidences"}}
    else:
        raise ActionError("JSON object must contain an 'action' object (or a 'type' field)")
    if confidence is None and "confidence" in data and data["confidence"] is not None:
        confidence = _confidence_value(data["confidence"])
    action = normalize_action(raw_action, width, height, strict_coordinates=strict_coordinates)
    return ParsedPlan(
        action=action, thought=thought, message=message, confidence=confidence,
        response_action_count=1,
    )


def parse_plans(
    text: str, width: int | None = None, height: int | None = None, *, strict_coordinates: bool = False,
) -> list[ParsedPlan]:
    """Parse a reply into one or more plans.

    Supports the single-action form ``{"action": {...}}`` as well as the
    MTP / M action P sequence form ``{"actions": [{...}, {...}]}``, where all
    actions share the object's ``thought``/``message`` and are executed in order
    by the agent engine. An optional advisory response-level ``confidence`` (one
    scalar in 0..100 for the whole inference/response) is validated and attached to
    the first returned plan; per-action ``confidences`` arrays are rejected.
    """
    data = _extract_json_object(text)
    if "confidences" in data and data["confidences"] is not None:
        raise ActionError("per-action 'confidences' is not supported; use one response-level 'confidence'")
    if data.get("actions") is not None:
        raw_actions = data.get("actions")
        if not isinstance(raw_actions, list) or not raw_actions:
            raise ActionError("'actions' must be a non-empty list")
        response_confidence = _confidence_value(data["confidence"]) if data.get("confidence") is not None else None
        thought = str(data.get("thought") or data.get("reasoning") or "").strip()
        message = str(data.get("message") or data.get("say") or "").strip()
        plans: list[ParsedPlan] = []
        for item in raw_actions:
            if not isinstance(item, dict):
                raise ActionError("every entry in 'actions' must be an action object")
            plans.append(ParsedPlan(
                action=normalize_action(item, width, height, strict_coordinates=strict_coordinates),
                thought=thought,
                message=message,
            ))
        # One scalar confidence describes the whole response/inference; store it on the
        # first plan for backward-compatible ParsedPlan consumers.
        if response_confidence is not None:
            plans[0].confidence = response_confidence
        for plan in plans:
            plan.response_action_count = len(plans)
        return plans
    return [_plan_from_data(data, width, height, strict_coordinates=strict_coordinates)]
