"""openskydive.actions.v3.1 — capability-complete norm1000 action schema.

This is the canonical wire schema for ``openskydive.model_output.v2.1`` and a strict
superset of ``openskydive.actions.v2``. Coordinates remain integers in the closed
interval ``0..1000`` (norm1000, 1001 bins per axis):

* pixel -> norm1000: ``round(px * 1000 / (extent - 1))``
* norm1000 -> pixel: ``round(xn * (extent - 1) / 1000)``
* relative deltas stay signed and use the delta-only form of the same formula.

New action types cover timing, held-input release, confirm/review/inspect
handshakes, overlay ink/canvas drawing, session control and task-queue control.
All model output remains untrusted; the client owns validation, safety and
execution.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING, Any

from .errors import INVALID_ACTION, UNSUPPORTED_ACTION, ProtocolError

if TYPE_CHECKING:
    from ..actions import Action

ACTIONS_SCHEMA_VERSION = "openskydive.actions.v3.1"
COORDINATE_SPACE = "norm1000"
NORM_MIN = 0
NORM_MAX = 1000

CANONICAL_ACTION_TYPES = (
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
)
CANONICAL_ACTION_SET = set(CANONICAL_ACTION_TYPES)
TERMINAL_ACTION_TYPES = {"done", "ask", "stop", "hangup"}


def canonical_action_subset(actions: Any) -> tuple[str, ...]:
    """Return the canonical action types present in ``actions`` in canonical order.

    Unknown names are omitted. ``None`` selects the full canonical v3 set.
    """
    if actions is None:
        return CANONICAL_ACTION_TYPES
    if isinstance(actions, str):
        actions = (actions,)
    try:
        wanted = {str(item) for item in actions}
    except TypeError:
        return ()
    return tuple(name for name in CANONICAL_ACTION_TYPES if name in wanted)


SAFE_NON_MUTATING_ACTIONS = {
    "move",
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
    "noop",
}

MODIFIER_ORDER = ("ctrl", "alt", "shift", "meta")
MODIFIER_SET = set(MODIFIER_ORDER)

MODIFIER_ALIASES: dict[str, str] = {
    "ctrl": "ctrl",
    "control": "ctrl",
    "ctl": "ctrl",
    "alt": "alt",
    "option": "alt",
    "opt": "alt",
    "shift": "shift",
    "meta": "meta",
    "cmd": "meta",
    "command": "meta",
    "win": "meta",
    "windows": "meta",
    "super": "meta",
    "gui": "meta",
}

KEY_ALIASES: dict[str, str] = {
    "return": "enter",
    "ret": "enter",
    "cr": "enter",
    "escape": "esc",
    "bksp": "backspace",
    "bs": "backspace",
    "del": "delete",
    "ins": "insert",
    "pgup": "pageup",
    "page_up": "pageup",
    "pgdn": "pagedown",
    "page_down": "pagedown",
    "spacebar": "space",
    " ": "space",
    "arrowup": "up",
    "arrowdown": "down",
    "arrowleft": "left",
    "arrowright": "right",
    "arrow_up": "up",
    "arrow_down": "down",
    "arrow_left": "left",
    "arrow_right": "right",
    "prtsc": "printscreen",
    "print_screen": "printscreen",
    "caps_lock": "capslock",
    "caps": "capslock",
}

MAX_LABEL_LEN = 200
MAX_TYPE_TEXT_LEN = 16384
MIN_ANNOTATE_TTL_MS = 500
MAX_ANNOTATE_TTL_MS = 60000


def pixel_to_norm1000(px: int | float, extent: int) -> int:
    """Encode a finite point in the source frame, preserving both endpoints."""
    if type(px) not in (int, float) or not 0 <= px <= extent - 1:
        raise ProtocolError(INVALID_ACTION, f"Pixel coordinate {px!r} outside [0, {extent - 1}]")
    return round(px * NORM_MAX / (extent - 1)) if extent > 1 else 0


def norm1000_to_pixel(coord: int, extent: int) -> int:
    """Convert a validated ``0..1000`` norm1000 integer into target screen pixels."""
    _require_norm(coord, "coord")
    if extent < 1:
        raise ProtocolError(INVALID_ACTION, "Target extent must be positive")
    return round(coord * (extent - 1) / NORM_MAX)


def canonicalize_key_chord(raw: str) -> str:
    """Normalize arbitrary key chords into canonical openskydive.actions.v3.1 syntax.

    Used by gateway adapters when normalizing model output. Modifiers are
    deduplicated and ordered ``ctrl+alt+shift+meta`` followed by one main key.
    """
    if not isinstance(raw, str) or not raw:
        raise ProtocolError(INVALID_ACTION, "key action requires a non-empty 'keys' string")
    if raw == " ":
        return "space"
    stripped = raw.strip()
    if not stripped:
        raise ProtocolError(INVALID_ACTION, "key action requires a non-empty 'keys' string")
    if stripped == "+":
        return "+"
    trailing_plus = stripped.endswith("++")
    if trailing_plus:
        body = stripped[:-2]
        parts = [p.strip().lower() for p in body.split("+") if p.strip()] + ["+"]
    else:
        parts = [p.strip().lower() for p in stripped.split("+") if p.strip()]
    if not parts:
        raise ProtocolError(INVALID_ACTION, "key action requires a non-empty 'keys' string")
    mods: set[str] = set()
    main_keys: list[str] = []
    for part in parts:
        if part in MODIFIER_ALIASES:
            mods.add(MODIFIER_ALIASES[part])
        else:
            main_keys.append(KEY_ALIASES.get(part, part))
    if len(main_keys) > 1:
        raise ProtocolError(INVALID_ACTION, f"key chord must contain at most one main key, got {raw!r}")
    ordered_mods = [m for m in MODIFIER_ORDER if m in mods]
    if not main_keys:
        # Allow single modifier key press such as "meta" only if explicitly alone.
        if len(ordered_mods) == 1:
            return ordered_mods[0]
        raise ProtocolError(INVALID_ACTION, f"key chord must include a main key, got {raw!r}")
    return "+".join(ordered_mods + main_keys)


def validate_canonical_key_chord(keys: Any) -> str:
    """Strictly verify canonical key syntax on the wire (no aliases, whitespace, or unsorted mods)."""
    if (
        not isinstance(keys, str)
        or not keys
        or keys != keys.strip()
        or keys != keys.lower()
        or any(ch.isspace() or ord(ch) < 32 for ch in keys)
    ):
        raise ProtocolError(INVALID_ACTION, f"key.keys must be a lowercase canonical chord without whitespace, got {keys!r}")
    parts = keys.split("+")
    if any(not p for p in parts):
        raise ProtocolError(INVALID_ACTION, f"Invalid empty key segment in {keys!r}")
    if len(parts) == 1:
        part = parts[0]
        if part in MODIFIER_ALIASES and part not in MODIFIER_SET:
            raise ProtocolError(INVALID_ACTION, f"Non-canonical modifier alias '{part}' in wire action")
        if part in KEY_ALIASES:
            raise ProtocolError(INVALID_ACTION, f"Non-canonical key alias '{part}' in wire action")
        return keys
    mods = parts[:-1]
    main = parts[-1]
    seen_order: list[int] = []
    for m in mods:
        if m not in MODIFIER_SET:
            raise ProtocolError(INVALID_ACTION, f"Invalid or non-canonical modifier '{m}' in {keys!r}")
        idx = MODIFIER_ORDER.index(m)
        if seen_order and idx <= seen_order[-1]:
            raise ProtocolError(
                INVALID_ACTION,
                f"Modifiers must be unique and ordered {MODIFIER_ORDER}, got {keys!r}",
            )
        seen_order.append(idx)
    if main in MODIFIER_SET or main in MODIFIER_ALIASES:
        raise ProtocolError(INVALID_ACTION, f"Chord main key cannot be a modifier: {keys!r}")
    if main in KEY_ALIASES:
        raise ProtocolError(INVALID_ACTION, f"Non-canonical key alias '{main}' in wire action")
    return keys


MAX_CLICK_COUNT = 3
MIN_SPEED = 1.0
MAX_SPEED = 100000.0
MIN_MOVE_DELTA = -1000
MAX_MOVE_DELTA = 1000
MIN_SCROLL_PIXEL = -100000
MAX_SCROLL_PIXEL = 100000
MAX_HOLD_MS = 30000
MAX_INTERVAL_MS = 1000
MAX_UNTIL_MONOTONIC_S = 1_000_000_000.0
MAX_REVIEW_DURATION_MS = 60000
MIN_REVIEW_DURATION_MS = 1
MAX_ANNOTATE_TEXT_LEN = 500
MAX_FONT_LEN = 120
MAX_FONT_SIZE = 400.0
MAX_DRAW_WIDTH = 1000.0
MAX_CANVAS_TITLE_LEN = 200
MAX_POINTS = 512
MAX_TASK_ID = 2**63 - 1
MAX_INK_SPEED = 10000
MIN_INK_SPEED = 1

MOUSE_BUTTONS = ("left", "right", "middle")
SCROLL_AXES = ("vertical", "horizontal")
TYPE_MODES = ("literal", "keystrokes")
TEXT_STYLES = (
    "largetitle",
    "title1",
    "title2",
    "title3",
    "headline",
    "body",
    "callout",
    "subheadline",
    "footnote",
    "caption1",
    "caption2",
)
ANNOTATION_SHAPES = (
    "circle",
    "ellipse",
    "arrow",
    "rect",
    "highlight",
    "text",
    "line",
    "arc",
    "polyline",
    "label",
    "platter",
)
PEN_TOOLS = ("pen", "pen2", "pen3", "pen4", "pen5", "pen6", "pen7")
LOW_LEVEL_INK_TOOLS = (*PEN_TOOLS, "eraser", "selection", "bg")
INK_TOOLS = (*LOW_LEVEL_INK_TOOLS, "text1")
INK_SELECTION_OPS = ("select", "copy", "cut", "paste")
INK_BG_OPS = ("on", "off", "move", "down", "up", "lift")
CANVAS_OPS = ("create", "select", "clear", "close")

_COLOR_RE = re.compile(r"^(?:#[0-9a-fA-F]{6}(?:[0-9a-fA-F]{2})?|[A-Za-z][A-Za-z0-9_-]{0,31})$")
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

ACTION_FIELDS: dict[str, set[str]] = {
    "open_app": {"type", "text"},
    "click": {"type", "x", "y", "label", "button", "click_count"},
    "double_click": {"type", "x", "y", "label"},
    "right_click": {"type", "x", "y", "label"},
    "middle_click": {"type", "x", "y", "label"},
    "move": {"type", "x", "y", "dx", "dy", "speed"},
    "drag": {"type", "x", "y", "to_x", "to_y", "path", "label", "button", "speed"},
    "mouse_down": {"type", "x", "y", "button"},
    "mouse_up": {"type", "button"},
    "release": {"type"},
    "scroll": {"type", "amount", "axis", "fingers", "dx", "dy", "x", "y"},
    "type": {"type", "text", "mode", "interval_ms"},
    "key": {"type", "keys", "hold_ms"},
    "key_down": {"type", "keys"},
    "key_up": {"type", "keys"},
    "wait": {"type", "duration_ms", "until_monotonic"},
    "annotate": {
        "type",
        "shape",
        "x",
        "y",
        "to_x",
        "to_y",
        "radius",
        "rotation_degrees",
        "start_degrees",
        "end_degrees",
        "points",
        "text",
        "style",
        "font",
        "size",
        "color",
        "fill",
        "stroke",
        "width",
        "emphasized",
        "tint",
        "id",
        "canvas_id",
        "ttl_ms",
    },
    "ink": {"type", "tool", "op", "points", "x", "y", "text", "color", "width", "size", "speed", "id", "canvas_id"},
    "ink_move": {"type", "x", "y", "speed"},
    "ink_down": {"type", "x", "y", "tool", "color", "width", "speed", "id", "canvas_id"},
    "ink_up": {"type", "x", "y", "speed"},
    "stroke": {"type", "tool", "color", "width", "size", "speed", "id", "canvas_id"},
    "hold": {"type", "x", "y", "duration_ms", "speed"},
    "append": {"type", "points", "speed"},
    "fill": {"type", "color", "id", "canvas_id"},
    "canvas": {"type", "op", "id", "title"},
    "canvas_list": {"type"},
    "clear": {"type"},
    "inspect": {"type", "x", "y", "to_x", "to_y"},
    "review": {"type", "x", "y", "duration_ms"},
    "confirm": {"type", "x", "y", "duration_ms", "label"},
    "confirm_cancel": {"type"},
    "stop": {"type"},
    "hangup": {"type"},
    "task_activate": {"type", "task_id"},
    "task_dismiss": {"type", "task_id"},
    "task_finish": {"type", "task_id", "text"},
    "ask": {"type", "text"},
    "done": {"type", "text"},
    "noop": {"type", "text"},
}


def _fail(message: str, code: str = INVALID_ACTION) -> None:
    raise ProtocolError(code, message)


def _require_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(f"Field '{field}' must be an integer, got {type(value).__name__}")
    return value


def _require_num(value: Any, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        _fail(f"Field '{field}' must be a finite number")
    try:
        val = float(value)
    except OverflowError:
        _fail(f"Field '{field}' must be a finite number")
    if not math.isfinite(val):
        _fail(f"Field '{field}' must be a finite number")
    return val


def _optional_num(raw: dict[str, Any], field: str) -> float | None:
    if field not in raw or raw[field] is None:
        return None
    return _require_num(raw[field], field)


def _require_norm(value: Any, field: str) -> int:
    val = _require_int(value, field)
    if val < NORM_MIN or val > NORM_MAX:
        _fail(f"Coordinate '{field}'={val} is out of norm1000 range [{NORM_MIN}, {NORM_MAX}]")
    return val


def _optional_norm(raw: dict[str, Any], field: str) -> int | None:
    if field not in raw or raw[field] is None:
        return None
    return _require_norm(raw[field], field)


def _optional_str(raw: dict[str, Any], field: str, *, max_len: int | None = None, allow_empty: bool = True) -> str | None:
    if field not in raw or raw[field] is None:
        return None
    value = raw[field]
    if not isinstance(value, str):
        _fail(f"Field '{field}' must be a string")
    if not allow_empty and not value:
        _fail(f"Field '{field}' must not be empty")
    if max_len is not None and len(value) > max_len:
        _fail(f"Field '{field}' exceeds {max_len} characters")
    return value


def _optional_path(raw: dict[str, Any], field: str, *, min_len: int, max_len: int) -> list[list[int]] | None:
    if field not in raw or raw[field] is None:
        return None
    points = raw[field]
    if not isinstance(points, list) or not min_len <= len(points) <= max_len:
        _fail(f"Field '{field}' must contain {min_len}..{max_len} [x, y] points")
    out: list[list[int]] = []
    for idx, pt in enumerate(points):
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            _fail(f"Field '{field}[{idx}]' must be [x, y]")
        out.append([_require_norm(pt[0], f"{field}[{idx}].x"), _require_norm(pt[1], f"{field}[{idx}].y")])
    return out


def _check_allowed(raw: dict[str, Any], atype: str, allowed: set[str] | None = None) -> None:
    allowed_fields = allowed if allowed is not None else ACTION_FIELDS[atype]
    unknown = set(raw) - allowed_fields
    if unknown:
        _fail(f"Unknown field(s) for action '{atype}': {', '.join(sorted(unknown))}")


def _validate_label(raw: dict[str, Any]) -> str | None:
    return _optional_str(raw, "label", max_len=MAX_LABEL_LEN)


def _validate_button(raw: dict[str, Any]) -> str | None:
    if "button" not in raw or raw["button"] is None:
        return None
    button = raw["button"]
    if not isinstance(button, str) or button not in MOUSE_BUTTONS:
        _fail(f"Field 'button' must be one of {list(MOUSE_BUTTONS)}")
    return button


def _validate_speed(raw: dict[str, Any]) -> float | None:
    speed = _optional_num(raw, "speed")
    if speed is None:
        return None
    if speed < MIN_SPEED or speed > MAX_SPEED:
        _fail(f"Field 'speed' must be in [{MIN_SPEED}, {MAX_SPEED}] logical points/second")
    return speed


def _validate_color(raw: dict[str, Any], field: str) -> str | None:
    if field not in raw or raw[field] is None:
        return None
    value = raw[field]
    if not isinstance(value, str) or not _COLOR_RE.match(value):
        _fail(f"Field '{field}' must be a color name or #RRGGBB/#RRGGBBAA")
    return value


def _validate_id(raw: dict[str, Any], field: str = "id") -> str | None:
    if field not in raw or raw[field] is None:
        return None
    value = raw[field]
    if not isinstance(value, str) or not _ID_RE.match(value):
        _fail(f"Field '{field}' must match {_ID_RE.pattern}")
    return value


def _validate_text_field(raw: dict[str, Any], field: str = "text", *, max_len: int, allow_empty: bool = True) -> str | None:
    return _optional_str(raw, field, max_len=max_len, allow_empty=allow_empty)


def _validate_annotate(raw: dict[str, Any]) -> dict[str, Any]:
    shape = raw.get("shape")
    if not isinstance(shape, str) or shape not in ANNOTATION_SHAPES:
        _fail(f"annotate.shape must be one of {sorted(ANNOTATION_SHAPES)}")
    out: dict[str, Any] = {"type": "annotate", "shape": shape}

    has_x = "x" in raw and raw["x"] is not None
    has_y = "y" in raw and raw["y"] is not None
    has_tx = "to_x" in raw and raw["to_x"] is not None
    has_ty = "to_y" in raw and raw["to_y"] is not None
    if has_x != has_y:
        _fail("annotate x and y must both be provided or both omitted")
    if has_tx != has_ty:
        _fail("annotate to_x and to_y must both be provided or both omitted")

    if shape in {"circle", "rect", "highlight"}:
        if not (has_x and has_y):
            _fail(f"{shape} annotation requires x and y")
        out["x"] = _require_norm(raw["x"], "x")
        out["y"] = _require_norm(raw["y"], "y")
        if has_tx:
            if shape == "circle" and raw.get("radius") is not None:
                _fail("circle annotation accepts either radius or to_x/to_y, not both")
            out["to_x"] = _require_norm(raw["to_x"], "to_x")
            out["to_y"] = _require_norm(raw["to_y"], "to_y")
    elif shape in {"arrow", "line", "ellipse"}:
        if not (has_x and has_y and has_tx and has_ty):
            _fail(f"{shape} annotation requires x, y, to_x and to_y")
        out["x"] = _require_norm(raw["x"], "x")
        out["y"] = _require_norm(raw["y"], "y")
        out["to_x"] = _require_norm(raw["to_x"], "to_x")
        out["to_y"] = _require_norm(raw["to_y"], "to_y")
        if shape == "ellipse" and (out["x"] == out["to_x"] or out["y"] == out["to_y"]):
            _fail("ellipse requires a nonzero width and height")
    elif shape == "arc":
        if not (has_x and has_y):
            _fail("arc annotation requires x and y center coordinates")
        if raw.get("radius") is None or raw.get("start_degrees") is None or raw.get("end_degrees") is None:
            _fail("arc annotation requires radius, start_degrees and end_degrees")
        if has_tx:
            _fail("arc annotation does not accept to_x/to_y")
        out["x"] = _require_norm(raw["x"], "x")
        out["y"] = _require_norm(raw["y"], "y")
    elif shape == "polyline":
        if has_x or has_tx:
            _fail("polyline annotation uses points, not x/y or to_x/to_y")
        if raw.get("points") is None:
            _fail("polyline annotation requires points")
    elif shape == "label":
        if not (has_x and has_y):
            _fail("label annotation requires x and y")
        out["x"] = _require_norm(raw["x"], "x")
        out["y"] = _require_norm(raw["y"], "y")
        if not isinstance(raw.get("text"), str) or not raw["text"]:
            _fail("label annotation requires non-empty text")
    elif shape == "platter":
        if not (has_x and has_y and has_tx and has_ty):
            _fail("platter annotation requires x, y, to_x and to_y")
        out["x"] = _require_norm(raw["x"], "x")
        out["y"] = _require_norm(raw["y"], "y")
        out["to_x"] = _require_norm(raw["to_x"], "to_x")
        out["to_y"] = _require_norm(raw["to_y"], "to_y")
    elif shape == "text":
        if not isinstance(raw.get("text"), str) or not raw["text"]:
            _fail("text annotation requires non-empty text")
        if has_x:
            out["x"] = _require_norm(raw["x"], "x")
            out["y"] = _require_norm(raw["y"], "y")

    if raw.get("radius") is not None:
        radius = _require_int(raw["radius"], "radius")
        if radius < 0 or radius > NORM_MAX:
            _fail(f"annotate.radius must be an integer in [0, {NORM_MAX}]")
        if shape in {"circle", "arc", "platter"}:
            if shape == "arc" and radius == 0:
                _fail("arc annotation radius must be positive")
            out["radius"] = radius
        else:
            _fail(f"annotate.radius is not valid for shape '{shape}'")

    if raw.get("rotation_degrees") is not None:
        if shape != "ellipse":
            _fail("annotate.rotation_degrees is only valid for ellipse")
        rotation = _require_num(raw["rotation_degrees"], "rotation_degrees")
        if not -360 <= rotation <= 360:
            _fail("annotate.rotation_degrees must be in [-360, 360]")
        out["rotation_degrees"] = rotation

    if raw.get("start_degrees") is not None or raw.get("end_degrees") is not None:
        if shape != "arc":
            _fail("annotate start_degrees/end_degrees are only valid for arc")
        for field in ("start_degrees", "end_degrees"):
            val = _require_num(raw.get(field), field)
            if val < -360.0 or val > 360.0:
                _fail(f"annotate.{field} must be in [-360, 360]")
            out[field] = val

    if raw.get("points") is not None:
        if shape != "polyline":
            _fail("annotate.points is only valid for polyline")
        points = _optional_path(raw, "points", min_len=2, max_len=64)
        assert points is not None
        out["points"] = points

    text = _validate_text_field(raw, "text", max_len=MAX_ANNOTATE_TEXT_LEN)
    if text is not None:
        out["text"] = text
    style = _optional_str(raw, "style")
    if style is not None:
        if style not in TEXT_STYLES:
            _fail(f"annotate.style must be one of {list(TEXT_STYLES)}")
        out["style"] = style
    font = _optional_str(raw, "font", max_len=MAX_FONT_LEN, allow_empty=False)
    if font is not None:
        out["font"] = font
    size = _optional_num(raw, "size")
    if size is not None:
        if size <= 0 or size > MAX_FONT_SIZE:
            _fail(f"annotate.size must be in (0, {MAX_FONT_SIZE}] logical points")
        out["size"] = size
    for field in ("color", "fill", "stroke", "tint"):
        color = _validate_color(raw, field)
        if color is not None:
            out[field] = color
    width = _optional_num(raw, "width")
    if width is not None:
        if width <= 0 or width > MAX_DRAW_WIDTH:
            _fail(f"annotate.width must be in (0, {MAX_DRAW_WIDTH}] logical points")
        out["width"] = width
    if raw.get("emphasized") is not None:
        if not isinstance(raw["emphasized"], bool):
            _fail("annotate.emphasized must be a boolean")
        out["emphasized"] = raw["emphasized"]
    for field in ("id", "canvas_id"):
        val = _validate_id(raw, field)
        if val is not None:
            out[field] = val
    if raw.get("ttl_ms") is not None:
        ttl = _require_int(raw["ttl_ms"], "ttl_ms")
        if ttl < MIN_ANNOTATE_TTL_MS or ttl > MAX_ANNOTATE_TTL_MS:
            _fail(f"annotate.ttl_ms must be in [{MIN_ANNOTATE_TTL_MS}, {MAX_ANNOTATE_TTL_MS}]")
        out["ttl_ms"] = ttl
    return out


def _validate_ink(raw: dict[str, Any]) -> dict[str, Any]:
    tool = raw.get("tool")
    if not isinstance(tool, str) or tool not in INK_TOOLS:
        _fail(f"ink.tool must be one of {list(INK_TOOLS)}")
    out: dict[str, Any] = {"type": "ink", "tool": tool}

    def _parse_points() -> list[list[int]] | None:
        return _optional_path(raw, "points", min_len=1, max_len=MAX_POINTS)

    def _common_checks(allowed: set[str], *, points_required: bool = False) -> None:
        _check_allowed(raw, "ink", allowed | {"type", "tool"})
        if points_required:
            points = _parse_points()
            if not points:
                _fail(f"ink tool '{tool}' requires points")
            out["points"] = points
        elif raw.get("points") is not None:
            points = _parse_points()
            assert points is not None
            out["points"] = points
        if raw.get("color") is not None:
            color = _validate_color(raw, "color")
            assert color is not None
            out["color"] = color
        if raw.get("width") is not None:
            width = _optional_num(raw, "width")
            assert width is not None
            if width <= 0 or width > MAX_DRAW_WIDTH:
                _fail(f"ink.width must be in (0, {MAX_DRAW_WIDTH}] logical points")
            out["width"] = width
        if raw.get("size") is not None:
            size = _optional_num(raw, "size")
            assert size is not None
            if size <= 0 or size > MAX_FONT_SIZE:
                _fail(f"ink.size must be in (0, {MAX_FONT_SIZE}] logical points")
            out["size"] = size
        if raw.get("speed") is not None:
            speed = _require_int(raw["speed"], "speed")
            if speed < MIN_INK_SPEED or speed > MAX_INK_SPEED:
                _fail(f"ink.speed must be an integer in [{MIN_INK_SPEED}, {MAX_INK_SPEED}]")
            out["speed"] = speed
        for field in ("id", "canvas_id"):
            val = _validate_id(raw, field)
            if val is not None:
                out[field] = val

    if tool in PEN_TOOLS or tool == "eraser":
        allowed = {"points", "width", "speed", "id", "canvas_id"}
        if tool != "eraser":
            allowed.add("color")
        _common_checks(allowed, points_required=True)
        return out

    if tool == "selection":
        op = raw.get("op")
        if not isinstance(op, str) or op not in INK_SELECTION_OPS:
            _fail("ink selection requires op select, copy, cut, or paste")
        _check_allowed(raw, "ink", {"type", "tool", "op", "points", "x", "y", "id", "canvas_id"})
        if raw.get("id") is not None:
            out["id"] = _validate_id(raw, "id")
        if raw.get("canvas_id") is not None:
            out["canvas_id"] = _validate_id(raw, "canvas_id")
        out["op"] = op
        has_x = "x" in raw and raw["x"] is not None
        has_y = "y" in raw and raw["y"] is not None
        if has_x != has_y:
            _fail("ink selection x and y must both be provided or both omitted")
        has_points = raw.get("points") is not None
        if op == "select":
            if has_x:
                _fail("ink selection select uses points, not x/y")
            points = _optional_path(raw, "points", min_len=3, max_len=MAX_POINTS)
            if not points:
                _fail("ink selection select requires 3..512 points (closed polygon)")
            out["points"] = points
        elif op == "paste":
            if has_points:
                _fail("ink selection paste does not accept points")
            if has_x:
                out["x"] = _require_norm(raw["x"], "x")
                out["y"] = _require_norm(raw["y"], "y")
        else:
            if has_x or has_points:
                _fail("ink selection copy/cut does not accept x/y or points")
        return out

    if tool == "bg":
        op = raw.get("op")
        if not isinstance(op, str) or op not in INK_BG_OPS:
            _fail("ink bg requires op on, off, move, down, or up")
        out["op"] = op
        allowed = {"type", "tool", "op", "id", "canvas_id"}
        if op == "on":
            allowed |= {"color"}
        elif op == "move":
            allowed |= {"x", "y", "speed"}
        elif op == "down":
            allowed |= {"color", "width"}
        _check_allowed(raw, "ink", allowed)
        if raw.get("id") is not None:
            out["id"] = _validate_id(raw, "id")
        if raw.get("canvas_id") is not None:
            out["canvas_id"] = _validate_id(raw, "canvas_id")
        if op == "on":
            color = _validate_color(raw, "color")
            if color is not None:
                out["color"] = color
        elif op == "move":
            if raw.get("x") is None or raw.get("y") is None:
                _fail("ink bg move requires x and y")
            out["x"] = _require_norm(raw["x"], "x")
            out["y"] = _require_norm(raw["y"], "y")
            if raw.get("speed") is not None:
                speed = _require_int(raw["speed"], "speed")
                if speed < MIN_INK_SPEED or speed > MAX_INK_SPEED:
                    _fail(f"ink.speed must be an integer in [{MIN_INK_SPEED}, {MAX_INK_SPEED}]")
                out["speed"] = speed
        elif op == "down":
            color = _validate_color(raw, "color")
            if color is not None:
                out["color"] = color
            if raw.get("width") is not None:
                width = _optional_num(raw, "width")
                assert width is not None
                if width <= 0 or width > MAX_DRAW_WIDTH:
                    _fail(f"ink.width must be in (0, {MAX_DRAW_WIDTH}] logical points")
                out["width"] = width
        return out

    # text1
    _check_allowed(raw, "ink", {"type", "tool", "x", "y", "text", "color", "size", "id", "canvas_id"})
    if raw.get("x") is None or raw.get("y") is None:
        _fail("ink text1 requires x and y")
    if not isinstance(raw.get("text"), str) or not raw["text"]:
        _fail("ink text1 requires non-empty text")
    if len(raw["text"]) > MAX_ANNOTATE_TEXT_LEN:
        _fail(f"ink text1 text exceeds {MAX_ANNOTATE_TEXT_LEN} characters")
    out["x"] = _require_norm(raw["x"], "x")
    out["y"] = _require_norm(raw["y"], "y")
    out["text"] = raw["text"]
    color = _validate_color(raw, "color")
    if color is not None:
        out["color"] = color
    if raw.get("size") is not None:
        size = _optional_num(raw, "size")
        assert size is not None
        if size <= 0 or size > MAX_FONT_SIZE:
            _fail(f"ink.size must be in (0, {MAX_FONT_SIZE}] logical points")
        out["size"] = size
    for field in ("id", "canvas_id"):
        val = _validate_id(raw, field)
        if val is not None:
            out[field] = val
    return out


def _validate_ink_speed(raw: dict[str, Any]) -> int | None:
    if raw.get("speed") is None:
        return None
    speed = _require_int(raw["speed"], "speed")
    if speed < MIN_INK_SPEED or speed > MAX_INK_SPEED:
        _fail(f"Field 'speed' must be an integer in [{MIN_INK_SPEED}, {MAX_INK_SPEED}]")
    return speed


def validate_v3_action(raw: Any) -> dict[str, Any]:
    """Strictly validate an ``openskydive.actions.v3.1`` action dictionary.

    Returns a clean copy containing only validated canonical fields. Unknown
    fields, non-finite/wrong-typed values and out-of-range coordinates are
    rejected with ``invalid_action``; unknown action types with
    ``unsupported_action``.
    """
    if not isinstance(raw, dict):
        _fail("action must be a JSON object")
    atype = raw.get("type")
    if not isinstance(atype, str) or not atype:
        _fail("action missing required string field 'type'")
    if atype not in CANONICAL_ACTION_SET:
        _fail(f"Unsupported action type '{atype}'", UNSUPPORTED_ACTION)
    _check_allowed(raw, atype)
    out: dict[str, Any] = {"type": atype}

    if atype in {"double_click", "right_click", "middle_click"}:
        out["x"] = _require_norm(raw.get("x"), "x")
        out["y"] = _require_norm(raw.get("y"), "y")
        label = _validate_label(raw)
        if label is not None:
            out["label"] = label
        return out

    if atype == "click":
        out["x"] = _require_norm(raw.get("x"), "x")
        out["y"] = _require_norm(raw.get("y"), "y")
        label = _validate_label(raw)
        if label is not None:
            out["label"] = label
        button = _validate_button(raw)
        if button is not None:
            out["button"] = button
        if raw.get("click_count") is not None:
            count = _require_int(raw["click_count"], "click_count")
            if count < 1 or count > MAX_CLICK_COUNT:
                _fail(f"click.click_count must be an integer in 1..{MAX_CLICK_COUNT}")
            out["click_count"] = count
        return out

    if atype == "open_app":
        text = raw.get("text")
        if not isinstance(text, str) or not text.strip():
            _fail("open_app.text must be a non-empty string")
        text = text.strip()
        if len(text) > 500:
            _fail("open_app.text exceeds 500 characters")
        out["text"] = text
        return out

    if atype == "move":
        has_abs = any(k in raw and raw[k] is not None for k in ("x", "y"))
        has_rel = any(k in raw and raw[k] is not None for k in ("dx", "dy"))
        if has_abs == has_rel:
            _fail("move requires either x/y or dx/dy (not both or neither)")
        if has_abs:
            out["x"] = _require_norm(raw.get("x"), "x")
            out["y"] = _require_norm(raw.get("y"), "y")
        else:
            if raw.get("dx") is None or raw.get("dy") is None:
                _fail("move relative movement requires both dx and dy")
            dx = _require_int(raw["dx"], "dx")
            dy = _require_int(raw["dy"], "dy")
            if dx < MIN_MOVE_DELTA or dx > MAX_MOVE_DELTA or dy < MIN_MOVE_DELTA or dy > MAX_MOVE_DELTA:
                _fail(f"move dx/dy must be integers in [{MIN_MOVE_DELTA}, {MAX_MOVE_DELTA}]")
            if dx == 0 and dy == 0:
                _fail("move relative offset must not be zero")
            out["dx"] = dx
            out["dy"] = dy
        speed = _validate_speed(raw)
        if speed is not None:
            out["speed"] = speed
        return out

    if atype == "drag":
        out["x"] = _require_norm(raw.get("x"), "x")
        out["y"] = _require_norm(raw.get("y"), "y")
        out["to_x"] = _require_norm(raw.get("to_x"), "to_x")
        out["to_y"] = _require_norm(raw.get("to_y"), "to_y")
        label = _validate_label(raw)
        if label is not None:
            out["label"] = label
        if raw.get("path") is not None:
            path = _optional_path(raw, "path", min_len=2, max_len=64)
            assert path is not None
            out["path"] = path
        button = _validate_button(raw)
        if button is not None:
            out["button"] = button
        speed = _validate_speed(raw)
        if speed is not None:
            out["speed"] = speed
        return out

    if atype == "mouse_down":
        has_x = "x" in raw and raw["x"] is not None
        has_y = "y" in raw and raw["y"] is not None
        if has_x != has_y:
            _fail("mouse_down x and y must both be provided or both omitted")
        if has_x:
            out["x"] = _require_norm(raw["x"], "x")
            out["y"] = _require_norm(raw["y"], "y")
        button = _validate_button(raw)
        if button is not None:
            out["button"] = button
        return out

    if atype == "mouse_up":
        button = _validate_button(raw)
        if button is not None:
            out["button"] = button
        return out

    if atype == "scroll":
        has_amount = "amount" in raw and raw["amount"] is not None
        has_pixel = any(k in raw and raw[k] is not None for k in ("dx", "dy"))
        if has_amount == has_pixel:
            _fail("scroll requires either amount (steps) or dx/dy (pixels), exclusively")
        if has_amount:
            amount = _require_int(raw["amount"], "amount")
            if amount == 0 or abs(amount) > 50:
                _fail("scroll.amount must be a non-zero integer within [-50, 50]")
            out["amount"] = amount
            if raw.get("axis") is not None:
                axis = raw["axis"]
                if not isinstance(axis, str) or axis not in SCROLL_AXES:
                    _fail("scroll.axis must be 'vertical' or 'horizontal'")
                out["axis"] = axis
            if raw.get("fingers") is not None:
                fingers = _require_int(raw["fingers"], "fingers")
                if not 1 <= fingers <= 5:
                    _fail("scroll.fingers must be an integer in 1..5")
                out["fingers"] = fingers
        else:
            if raw.get("axis") is not None or raw.get("fingers") is not None:
                _fail("scroll pixel mode does not accept axis or fingers")
            any_nonzero = False
            for field in ("dx", "dy"):
                if raw.get(field) is not None:
                    val = _require_int(raw[field], field)
                    if val < MIN_SCROLL_PIXEL or val > MAX_SCROLL_PIXEL:
                        _fail(f"scroll.{field} must be in [{MIN_SCROLL_PIXEL}, {MAX_SCROLL_PIXEL}] screen pixels")
                    out[field] = val
                    any_nonzero = any_nonzero or val != 0
            if not out.get("dx") and not out.get("dy"):
                _fail("scroll pixel mode requires a non-zero dx or dy")
            if not any_nonzero:
                _fail("scroll pixel mode requires a non-zero dx or dy")
        has_x = "x" in raw and raw["x"] is not None
        has_y = "y" in raw and raw["y"] is not None
        if has_x != has_y:
            _fail("scroll x and y must both be provided or both omitted")
        if has_x:
            out["x"] = _require_norm(raw["x"], "x")
            out["y"] = _require_norm(raw["y"], "y")
        return out

    if atype == "type":
        text = raw.get("text")
        if not isinstance(text, str):
            _fail("type.text must be a string")
        if len(text) > MAX_TYPE_TEXT_LEN:
            _fail(f"type.text exceeds {MAX_TYPE_TEXT_LEN} characters")
        out["text"] = text
        if raw.get("mode") is not None:
            mode = raw["mode"]
            if not isinstance(mode, str) or mode not in TYPE_MODES:
                _fail(f"type.mode must be one of {list(TYPE_MODES)}")
            out["mode"] = mode
        if raw.get("interval_ms") is not None:
            interval = _require_int(raw["interval_ms"], "interval_ms")
            if interval < 0 or interval > MAX_INTERVAL_MS:
                _fail(f"type.interval_ms must be in [0, {MAX_INTERVAL_MS}]")
            if out.get("mode") != "keystrokes":
                _fail("type.interval_ms requires mode='keystrokes'")
            out["interval_ms"] = interval
        return out

    if atype == "key":
        out["keys"] = validate_canonical_key_chord(raw.get("keys"))
        if raw.get("hold_ms") is not None:
            hold = _require_int(raw["hold_ms"], "hold_ms")
            if hold < 0 or hold > MAX_HOLD_MS:
                _fail(f"key.hold_ms must be in [0, {MAX_HOLD_MS}]")
            out["hold_ms"] = hold
        return out

    if atype == "key_down":
        out["keys"] = validate_canonical_key_chord(raw.get("keys"))
        return out

    if atype == "key_up":
        if raw.get("keys") is not None:
            out["keys"] = validate_canonical_key_chord(raw["keys"])
        return out

    if atype == "wait":
        has_duration = "duration_ms" in raw and raw["duration_ms"] is not None
        has_until = "until_monotonic" in raw and raw["until_monotonic"] is not None
        if has_duration == has_until:
            _fail("wait requires exactly one of duration_ms or until_monotonic")
        if has_duration:
            dur = _require_int(raw["duration_ms"], "duration_ms")
            if dur < 0 or dur > 30000:
                _fail("wait.duration_ms must be in [0, 30000]")
            out["duration_ms"] = dur
        else:
            until = _require_num(raw["until_monotonic"], "until_monotonic")
            if until < 0 or until > MAX_UNTIL_MONOTONIC_S:
                _fail(f"wait.until_monotonic must be in [0, {MAX_UNTIL_MONOTONIC_S}] seconds")
            out["until_monotonic"] = until
        return out

    if atype == "annotate":
        return _validate_annotate(raw)

    if atype == "ink":
        return _validate_ink(raw)

    if atype == "ink_move":
        out["x"] = _require_norm(raw.get("x"), "x")
        out["y"] = _require_norm(raw.get("y"), "y")
        speed = _validate_ink_speed(raw)
        if speed is not None:
            out["speed"] = speed
        return out

    if atype == "ink_down":
        out["x"] = _require_norm(raw.get("x"), "x")
        out["y"] = _require_norm(raw.get("y"), "y")
        tool = raw.get("tool")
        if tool is not None:
            if not isinstance(tool, str) or tool not in LOW_LEVEL_INK_TOOLS:
                _fail(f"ink_down.tool must be one of {list(LOW_LEVEL_INK_TOOLS)}")
            out["tool"] = tool
        color = _validate_color(raw, "color")
        width = _optional_num(raw, "width")
        if width is not None:
            if width <= 0 or width > MAX_DRAW_WIDTH:
                _fail(f"ink_down.width must be in (0, {MAX_DRAW_WIDTH}] logical points")
        speed = _validate_ink_speed(raw)
        if tool == "eraser" and color is not None:
            _fail("ink_down color is not valid for eraser")
        if tool == "selection" and (color is not None or width is not None or speed is not None):
            _fail("ink_down selection does not accept color, width or speed")
        if tool == "bg" and speed is not None:
            _fail("ink_down bg does not accept speed (use ink_move/append speed)")
        if color is not None:
            out["color"] = color
        if width is not None:
            out["width"] = width
        if speed is not None:
            out["speed"] = speed
        for field in ("id", "canvas_id"):
            val = _validate_id(raw, field)
            if val is not None:
                out[field] = val
        return out

    if atype == "ink_up":
        has_x = "x" in raw and raw["x"] is not None
        has_y = "y" in raw and raw["y"] is not None
        if has_x != has_y:
            _fail("ink_up x and y must both be provided or both omitted")
        if has_x:
            out["x"] = _require_norm(raw["x"], "x")
            out["y"] = _require_norm(raw["y"], "y")
        speed = _validate_ink_speed(raw)
        if speed is not None:
            if not has_x:
                _fail("ink_up.speed requires x and y")
            out["speed"] = speed
        return out

    if atype == "stroke":
        style_fields = {"tool", "color", "width", "size", "speed", "id", "canvas_id"}
        if not any(raw.get(k) is not None for k in style_fields):
            _fail("stroke requires at least one tool/style field")
        if raw.get("tool") is not None:
            tool = raw["tool"]
            if not isinstance(tool, str) or tool not in INK_TOOLS:
                _fail(f"stroke.tool must be one of {list(INK_TOOLS)}")
            out["tool"] = tool
        color = _validate_color(raw, "color")
        if color is not None:
            out["color"] = color
        width = _optional_num(raw, "width")
        if width is not None:
            if width <= 0 or width > MAX_DRAW_WIDTH:
                _fail(f"stroke.width must be in (0, {MAX_DRAW_WIDTH}] logical points")
            out["width"] = width
        size = _optional_num(raw, "size")
        if size is not None:
            if size <= 0 or size > MAX_FONT_SIZE:
                _fail(f"stroke.size must be in (0, {MAX_FONT_SIZE}] logical points")
            out["size"] = size
        speed = _validate_ink_speed(raw)
        if speed is not None:
            out["speed"] = speed
        for field in ("id", "canvas_id"):
            val = _validate_id(raw, field)
            if val is not None:
                out[field] = val
        return out

    if atype == "hold":
        dur = _require_int(raw.get("duration_ms"), "duration_ms")
        if dur < 1 or dur > MAX_HOLD_MS:
            _fail(f"hold.duration_ms must be an integer in [1, {MAX_HOLD_MS}]")
        out["duration_ms"] = dur
        has_x = "x" in raw and raw["x"] is not None
        has_y = "y" in raw and raw["y"] is not None
        if has_x != has_y:
            _fail("hold x and y must both be provided or both omitted")
        if has_x:
            out["x"] = _require_norm(raw["x"], "x")
            out["y"] = _require_norm(raw["y"], "y")
        speed = _validate_ink_speed(raw)
        if speed is not None:
            if not has_x:
                _fail("hold.speed requires x and y")
            out["speed"] = speed
        return out

    if atype == "append":
        points = _optional_path(raw, "points", min_len=1, max_len=MAX_POINTS)
        if not points:
            _fail("append requires 1..512 points")
        out["points"] = points
        speed = _validate_ink_speed(raw)
        if speed is not None:
            out["speed"] = speed
        return out

    if atype == "fill":
        color = _validate_color(raw, "color")
        if color is not None:
            out["color"] = color
        for field in ("id", "canvas_id"):
            val = _validate_id(raw, field)
            if val is not None:
                out[field] = val
        return out

    if atype == "canvas":
        op = raw.get("op")
        if not isinstance(op, str) or op not in CANVAS_OPS:
            _fail(f"canvas.op must be one of {list(CANVAS_OPS)}")
        out["op"] = op
        canvas_id = _validate_id(raw, "id")
        if op == "create":
            if canvas_id is not None:
                out["id"] = canvas_id
            if raw.get("title") is not None:
                title = _optional_str(raw, "title", max_len=MAX_CANVAS_TITLE_LEN, allow_empty=False)
                assert title is not None
                out["title"] = title
        else:
            if canvas_id is None:
                _fail(f"canvas.op '{op}' requires id")
            out["id"] = canvas_id
            if raw.get("title") is not None:
                _fail("canvas.title is only valid with op='create'")
        return out

    if atype in {"canvas_list", "clear", "release", "confirm_cancel", "stop", "hangup"}:
        return out

    if atype == "inspect":
        box_keys = ("x", "y", "to_x", "to_y")
        present = [k for k in box_keys if raw.get(k) is not None]
        if not present:
            return out
        if len(present) != 4:
            _fail("inspect crop requires all four of x, y, to_x, to_y or none")
        x = _require_norm(raw["x"], "x")
        y = _require_norm(raw["y"], "y")
        to_x = _require_norm(raw["to_x"], "to_x")
        to_y = _require_norm(raw["to_y"], "to_y")
        if x >= to_x or y >= to_y:
            _fail("inspect crop requires x < to_x and y < to_y")
        out.update(x=x, y=y, to_x=to_x, to_y=to_y)
        return out

    if atype == "review":
        has_x = "x" in raw and raw["x"] is not None
        has_y = "y" in raw and raw["y"] is not None
        if has_x != has_y:
            _fail("review x and y must both be provided or both omitted")
        if has_x:
            out["x"] = _require_norm(raw["x"], "x")
            out["y"] = _require_norm(raw["y"], "y")
        if raw.get("duration_ms") is not None:
            dur = _require_int(raw["duration_ms"], "duration_ms")
            if dur < MIN_REVIEW_DURATION_MS or dur > MAX_REVIEW_DURATION_MS:
                _fail(f"review.duration_ms must be in [{MIN_REVIEW_DURATION_MS}, {MAX_REVIEW_DURATION_MS}]")
            out["duration_ms"] = dur
        return out

    if atype == "confirm":
        out["x"] = _require_norm(raw.get("x"), "x")
        out["y"] = _require_norm(raw.get("y"), "y")
        dur = _require_int(raw.get("duration_ms"), "duration_ms")
        if dur < MIN_REVIEW_DURATION_MS or dur > MAX_REVIEW_DURATION_MS:
            _fail(f"confirm.duration_ms must be in [{MIN_REVIEW_DURATION_MS}, {MAX_REVIEW_DURATION_MS}]")
        out["duration_ms"] = dur
        label = _validate_label(raw)
        if label is not None:
            out["label"] = label
        return out

    if atype in {"task_activate", "task_dismiss", "task_finish"}:
        task_id = _require_int(raw.get("task_id"), "task_id")
        if task_id < 1 or task_id > MAX_TASK_ID:
            _fail(f"{atype}.task_id must be a positive integer")
        out["task_id"] = task_id
        if atype == "task_finish":
            text = _validate_text_field(raw, "text", max_len=MAX_ANNOTATE_TEXT_LEN)
            if text is not None:
                out["text"] = text
        return out

    if atype == "ask":
        text = raw.get("text")
        if not isinstance(text, str) or not text.strip():
            _fail("ask.text must be a non-empty string")
        out["text"] = text
        return out

    # done / noop
    text = _validate_text_field(raw, "text", max_len=None)
    if text is not None:
        out["text"] = text
    return out


def pixel_delta_to_norm1000(delta: int | float, extent: int) -> int:
    """Convert a signed pixel-space delta into norm1000 delta units (no clamping)."""
    if extent <= 1:
        return 0
    return int(round(float(delta) * NORM_MAX / float(extent - 1)))


def norm1000_delta_to_pixel(delta: int | float, extent: int) -> int:
    """Convert a signed norm1000 delta into pixel-space delta units."""
    if extent <= 1:
        return 0
    return int(round(float(delta) * (extent - 1) / float(NORM_MAX)))


def action_pixel_to_v3(action: Action, width: int, height: int) -> dict[str, Any]:
    """Convert a pixel-space :class:`Action` into a validated v3 norm1000 dict."""
    data = action.to_dict()
    raw: dict[str, Any] = {"type": data["type"]}
    for key, value in data.items():
        if key == "type" or value is None:
            continue
        if key == "keys" and data["type"] in {"key", "key_down", "key_up"}:
            raw[key] = canonicalize_key_chord(value)
        elif key in {"x", "to_x"}:
            raw[key] = pixel_to_norm1000(value, width)
        elif key in {"y", "to_y"}:
            raw[key] = pixel_to_norm1000(value, height)
        elif key == "path" or key == "points":
            raw[key] = [[pixel_to_norm1000(pt[0], width), pixel_to_norm1000(pt[1], height)] for pt in value]
        elif key == "radius":
            raw[key] = pixel_delta_to_norm1000(value, width)
        elif key in {"dx", "dy"} and data["type"] == "move":
            raw[key] = pixel_delta_to_norm1000(value, width if key == "dx" else height)
        else:
            raw[key] = value
    # A pixel-space Action can carry to_x/to_y=None for shapes that allow them; keep clean.
    return validate_v3_action(raw)


def action_v3_to_pixel(raw: dict[str, Any], screen_width: int, screen_height: int) -> Action:
    """Validate a v3 norm1000 action and denormalize it into a pixel-space :class:`Action`."""
    from ..actions import Action

    valid = validate_v3_action(raw)
    kwargs: dict[str, Any] = {}
    for key, value in valid.items():
        if key == "type":
            continue
        if key in {"x", "to_x"}:
            kwargs[key] = norm1000_to_pixel(value, screen_width)
        elif key in {"y", "to_y"}:
            kwargs[key] = norm1000_to_pixel(value, screen_height)
        elif key in {"path", "points"}:
            kwargs[key] = [
                [norm1000_to_pixel(pt[0], screen_width), norm1000_to_pixel(pt[1], screen_height)]
                for pt in value
            ]
        elif key == "radius":
            kwargs[key] = norm1000_delta_to_pixel(value, screen_width)
        elif key in {"dx", "dy"} and valid["type"] == "move":
            kwargs[key] = norm1000_delta_to_pixel(value, screen_width if key == "dx" else screen_height)
        elif key == "id":
            kwargs["drawing_id"] = value
        else:
            kwargs[key] = value
    return Action(type=valid["type"], **kwargs)
