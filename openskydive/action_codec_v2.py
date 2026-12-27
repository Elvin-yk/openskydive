"""Action-token codec for ``openskydive.model_output.v2.1`` (``actions.v3.1``).

The vocabulary has 2,002 coordinate tokens, 40 action tokens and 10 structural
tokens, for a total of 2,052.

Each action uses a fixed canonical field order (``FIELD_ORDER``). Absent
optional fields use ``<|none|>`` (or ``<|empty|>`` for text-like fields).
Point lists encode each point as an x/y coordinate-token pair separated by
``<|item_sep|>``.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

from .actions import Action, ActionError, normalize_action
from .protocol.actions_v3 import CANONICAL_ACTION_TYPES, NORM_MAX, norm1000_to_pixel, pixel_to_norm1000

COORD_BINS = NORM_MAX + 1

ACTION_TOKENS_V2: dict[str, str] = {atype: f"<|act_{atype}|>" for atype in CANONICAL_ACTION_TYPES}
REVERSE_ACTION_TOKENS_V2 = {token: atype for atype, token in ACTION_TOKENS_V2.items()}

STRUCTURAL_TOKENS_V2 = [
    "<|field_sep|>",
    "<|text_end|>",
    "<|empty|>",
    "<|null|>",
    "<|none|>",
    "<|chunk_bos|>",
    "<|act_sep|>",
    "<|chunk_eos|>",
    "<|conf|>",
    "<|item_sep|>",
]

# Fixed canonical field order per action type (matches openskydive.actions.v3.1).
FIELD_ORDER: dict[str, list[str]] = {
    "open_app": ["text"],
    "click": ["x", "y", "label", "button", "click_count"],
    "double_click": ["x", "y", "label"],
    "right_click": ["x", "y", "label"],
    "middle_click": ["x", "y", "label"],
    "move": ["x", "y", "dx", "dy", "speed"],
    "drag": ["x", "y", "to_x", "to_y", "path", "label", "button", "speed"],
    "mouse_down": ["x", "y", "button"],
    "mouse_up": ["button"],
    "release": [],
    "scroll": ["amount", "axis", "fingers", "dx", "dy", "x", "y"],
    "type": ["text", "mode", "interval_ms"],
    "key": ["keys", "hold_ms"],
    "key_down": ["keys"],
    "key_up": ["keys"],
    "wait": ["duration_ms", "until_monotonic"],
    "annotate": [
        "shape", "x", "y", "to_x", "to_y", "radius", "start_degrees", "end_degrees",
        "points", "text", "style", "font", "size", "color", "fill", "stroke", "width",
        "emphasized", "tint", "id", "canvas_id", "ttl_ms",
    ],
    "ink": ["tool", "op", "points", "x", "y", "text", "color", "width", "size", "speed", "id", "canvas_id"],
    "ink_move": ["x", "y", "speed"],
    "ink_down": ["x", "y", "tool", "color", "width", "speed", "id", "canvas_id"],
    "ink_up": ["x", "y", "speed"],
    "stroke": ["tool", "color", "width", "size", "speed", "id", "canvas_id"],
    "hold": ["x", "y", "duration_ms", "speed"],
    "append": ["points", "speed"],
    "fill": ["color", "id", "canvas_id"],
    "canvas": ["op", "id", "title"],
    "canvas_list": [],
    "clear": [],
    "inspect": [],
    "review": ["x", "y", "duration_ms"],
    "confirm": ["x", "y", "duration_ms", "label"],
    "confirm_cancel": [],
    "stop": [],
    "hangup": [],
    "task_activate": ["task_id"],
    "task_dismiss": ["task_id"],
    "task_finish": ["task_id", "text"],
    "ask": ["text"],
    "done": ["text"],
    "noop": ["text"],
}

_COORD_X = {"x", "to_x"}
_COORD_Y = {"y", "to_y"}
_POINT_LIST_FIELDS = {"path", "points"}
_TEXT_FIELDS = {"text", "label", "keys"}
_BOOL_FIELDS = {"emphasized"}
_INT_FIELDS = {"click_count", "amount", "fingers", "duration_ms", "interval_ms", "hold_ms", "radius", "task_id"}
_FLOAT_FIELDS = {"width", "size", "until_monotonic", "start_degrees", "end_degrees", "rotation_degrees"}
_INK_SPEED_TYPES = {"ink", "ink_move", "ink_down", "ink_up", "stroke", "hold", "append"}
_REQUIRED_TEXT_FIELDS: dict[str, set[str]] = {
    "open_app": {"text"},
    "type": {"text"},
    "key": {"keys"},
    "key_down": {"keys"},
    "ask": {"text"},
}


def bin_x(x: int, width: int, bins: int = COORD_BINS) -> int:
    if bins == COORD_BINS:
        return pixel_to_norm1000(x, width)
    if width <= 1:
        return 0
    x = max(0, min(width - 1, int(x)))
    return int(round(x * (bins - 1) / float(width - 1)))


def bin_y(y: int, height: int, bins: int = COORD_BINS) -> int:
    return bin_x(y, height, bins)


def unbinary(coord: int, extent: int, bins: int = COORD_BINS) -> int:
    if bins == COORD_BINS:
        return norm1000_to_pixel(coord, extent)
    if extent <= 1 or bins <= 1:
        return 0
    coord = max(0, min(bins - 1, int(coord)))
    return int(round(coord * (extent - 1) / float(bins - 1)))


def coord_token(prefix: str, coord: int, bins: int = COORD_BINS) -> str:
    if prefix not in {"x", "y"} or type(coord) is not int or not 0 <= coord < bins:
        raise ActionError(f"invalid coordinate token {prefix}={coord!r}")
    return f"<|{prefix}_{coord:03d}|>"


def parse_coord_token(tok: str) -> tuple[str, int] | None:
    if not (tok.startswith("<|") and tok.endswith("|>")):
        return None
    body = tok[2:-2]
    if "_" not in body:
        return None
    prefix, _, num = body.rpartition("_")
    if prefix not in {"x", "y"} or len(num) not in (3, 4) or not num.isascii() or not num.isdigit():
        return None
    value = int(num)
    if value >= COORD_BINS or num != f"{value:03d}":
        return None
    return prefix, value


def coordinate_tokens() -> list[str]:
    """Return the fixed 2,002 coordinate tokens for the 0..1000 norm1000 grid."""
    return [coord_token(prefix, value) for prefix in ("x", "y") for value in range(COORD_BINS)]


def confidence_tokens(value: float) -> list[str]:
    """Serialize the single optional per-response 0..100 confidence scalar with <|conf|>."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ActionError("confidence must be a number in [0, 100]")
    val = float(value)
    if not math.isfinite(val) or not 0.0 <= val <= 100.0:
        raise ActionError("confidence must be in [0, 100]")
    text = f"{val:.1f}".rstrip("0").rstrip(".") or "0"
    return ["<|conf|>", text]


def parse_confidence_tokens(tokens: Iterable[str]) -> float | None:
    """Parse ``<|conf|>`` + numeric token(s) + optional ``<|text_end|>``; None if absent."""
    toks = [str(t) for t in tokens]
    if not toks or toks[0] != "<|conf|>":
        return None
    body = toks[1:]
    if body and body[-1] == "<|text_end|>":
        body = body[:-1]
    try:
        val = float("".join(body))
    except ValueError as exc:
        raise ActionError(f"invalid confidence payload {body!r}") from exc
    if not math.isfinite(val) or not 0.0 <= val <= 100.0:
        raise ActionError("confidence must be in [0, 100]")
    return val


def special_tokens_v2() -> list[str]:
    """Return the fixed 2,052 v2 special tokens (2,002 coords + 40 actions + 10 structural)."""
    return coordinate_tokens() + list(ACTION_TOKENS_V2.values()) + STRUCTURAL_TOKENS_V2


def _format_scalar(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ActionError("non-finite scalar value cannot be tokenized")
        if value.is_integer():
            return str(int(value))
        return repr(value)
    return str(value)


def _coord(value: int, axis: str, width: int, height: int) -> str:
    if axis == "x":
        return coord_token("x", bin_x(value, width))
    return coord_token("y", bin_y(value, height))


def _encode_points(points: list[list[int]], width: int, height: int) -> list[str]:
    out: list[str] = []
    for idx, pt in enumerate(points):
        if idx:
            out.append("<|item_sep|>")
        out.append(_coord(pt[0], "x", width, height))
        out.append(_coord(pt[1], "y", width, height))
    return out


def _fields_for(kind: str, shape: str | None) -> list[str]:
    # The first angle slot is shape-specific. Existing token sequences keep their length.
    if kind == "annotate" and shape == "ellipse":
        return ["rotation_degrees" if name == "start_degrees" else name for name in FIELD_ORDER[kind]]
    return FIELD_ORDER[kind]


def encode_action_v2(action: Action, width: int = 1280, height: int = 800) -> list[str]:
    """Encode one :class:`Action` into flat v2 tokens/payload strings."""
    t = action.type
    if t not in ACTION_TOKENS_V2:
        raise ActionError(f"cannot tokenize v2 action type '{t}'")
    data = action.to_dict()
    out: list[str] = [ACTION_TOKENS_V2[t]]
    for field in _fields_for(t, action.shape):
        value = data.get(field)
        if field in _COORD_X:
            out.append("<|none|>" if value is None else _coord(int(value), "x", width, height))
        elif field in _COORD_Y:
            out.append("<|none|>" if value is None else _coord(int(value), "y", width, height))
        elif field in _POINT_LIST_FIELDS:
            if value is None:
                out.append("<|none|>")
            else:
                out.extend(_encode_points(value, width, height))
        elif field in _TEXT_FIELDS:
            if value is None or value == "":
                out.append("<|empty|>")
            else:
                out.append(str(value))
        elif field in _BOOL_FIELDS:
            out.append("<|none|>" if value is None else ("true" if value else "false"))
        elif field == "speed" and t in _INK_SPEED_TYPES:
            out.append("<|none|>" if value is None else str(int(round(float(value)))))
        elif field == "speed":
            if value is None:
                out.append("<|none|>")
            else:
                out.append(_format_scalar(float(value)))
        elif field in _INT_FIELDS:
            out.append("<|none|>" if value is None else str(int(value)))
        elif field in _FLOAT_FIELDS:
            out.append("<|none|>" if value is None else _format_scalar(float(value)))
        else:
            out.append("<|none|>" if value is None else str(value))
    return out


def decode_action_v2(tokens: Iterable[str], width: int = 1280, height: int = 800) -> Action:
    """Decode tokens produced by :func:`encode_action_v2` back into an :class:`Action`."""
    toks = [str(t) for t in tokens]
    if not toks:
        raise ActionError("empty token sequence")
    head = toks[0]
    if head not in REVERSE_ACTION_TOKENS_V2:
        raise ActionError(f"unknown v2 action token '{head}'")
    t = REVERSE_ACTION_TOKENS_V2[head]
    fields = _fields_for(t, toks[1] if len(toks) > 1 else None)
    raw: dict[str, Any] = {"type": t}
    pos = 1

    def take(field: str) -> str:
        nonlocal pos
        if pos >= len(toks):
            raise ActionError(f"{t}: expected payload for field '{field}'")
        tok = toks[pos]
        pos += 1
        return tok

    def parse_coord(field: str, axis: str) -> int | None:
        tok = take(field)
        if tok in {"<|none|>", "<|empty|>"}:
            return None
        parsed = parse_coord_token(tok)
        if parsed is None or parsed[0] != axis:
            raise ActionError(f"{t}.{field}: expected <|{axis}_NNN|> token, got {tok!r}")
        return unbinary(parsed[1], width if axis == "x" else height)

    def parse_points(field: str) -> list[list[int]] | None:
        nonlocal pos
        if pos >= len(toks):
            raise ActionError(f"{t}: expected payload for field '{field}'")
        if toks[pos] == "<|none|>":
            pos += 1
            return None
        points: list[list[int]] = []
        while True:
            if pos >= len(toks):
                raise ActionError(f"{t}.{field}: incomplete point pair")
            first = toks[pos]
            px = parse_coord_token(first)
            if px is None or px[0] != "x":
                raise ActionError(f"{t}.{field}: expected x coordinate token, got {first!r}")
            pos += 1
            x = unbinary(px[1], width)
            if pos >= len(toks):
                raise ActionError(f"{t}.{field}: missing y coordinate token")
            second = toks[pos]
            py = parse_coord_token(second)
            if py is None or py[0] != "y":
                raise ActionError(f"{t}.{field}: expected y coordinate token, got {second!r}")
            pos += 1
            points.append([x, unbinary(py[1], height)])
            if pos < len(toks) and toks[pos] == "<|item_sep|>":
                pos += 1
                continue
            break
        return points

    for field in fields:
        if field in _COORD_X:
            value = parse_coord(field, "x")
            if value is not None:
                raw[field] = value
        elif field in _COORD_Y:
            value = parse_coord(field, "y")
            if value is not None:
                raw[field] = value
        elif field in _POINT_LIST_FIELDS:
            value = parse_points(field)
            if value is not None:
                raw[field] = value
        else:
            tok = take(field)
            if tok in {"<|none|>", "<|null|>"}:
                continue
            if tok == "<|empty|>":
                if field in _TEXT_FIELDS:
                    if field in _REQUIRED_TEXT_FIELDS.get(t, set()):
                        raw[field] = ""
                    continue
                raise ActionError(f"{t}.{field}: unexpected empty token")
            if field in _BOOL_FIELDS:
                if tok not in {"true", "false"}:
                    raise ActionError(f"{t}.{field}: expected true/false, got {tok!r}")
                raw[field] = tok == "true"
            elif field == "speed" and t in _INK_SPEED_TYPES:
                try:
                    raw[field] = int(tok)
                except ValueError as exc:
                    raise ActionError(f"{t}.speed: invalid integer {tok!r}") from exc
            elif field in _INT_FIELDS:
                try:
                    raw[field] = int(tok)
                except ValueError as exc:
                    raise ActionError(f"{t}.{field}: invalid integer {tok!r}") from exc
            elif field in _FLOAT_FIELDS or field == "speed":
                try:
                    val = float(tok)
                except ValueError as exc:
                    raise ActionError(f"{t}.{field}: invalid number {tok!r}") from exc
                if not math.isfinite(val):
                    raise ActionError(f"{t}.{field}: non-finite number")
                raw[field] = val
            else:
                raw[field] = tok
    if pos != len(toks):
        raise ActionError(f"{t}: unexpected trailing tokens {toks[pos:]!r}")
    return normalize_action(raw, width, height)


def encode_chunk_v2(actions: Iterable[Action], width: int = 1280, height: int = 800) -> list[str]:
    """Encode a v2 action chunk with ``<|chunk_bos|> ... <|chunk_eos|>`` framing."""
    out = ["<|chunk_bos|>"]
    first = True
    for action in actions:
        if not first:
            out.append("<|act_sep|>")
        out += encode_action_v2(action, width, height)
        first = False
    out.append("<|chunk_eos|>")
    return out


def decode_chunk_v2(tokens: Iterable[str], width: int = 1280, height: int = 800) -> list[Action]:
    """Decode a v2 action chunk produced by :func:`encode_chunk_v2`."""
    toks = list(tokens)
    if not toks or toks[0] != "<|chunk_bos|>" or toks[-1] != "<|chunk_eos|>":
        raise ActionError("chunk must start with <|chunk_bos|> and end with <|chunk_eos|>")
    body = toks[1:-1]
    if not body:
        return []
    groups: list[list[str]] = [[]]
    for tok in body:
        if tok == "<|act_sep|>":
            if not groups[-1]:
                raise ActionError("chunk contains an empty action group")
            groups.append([])
        else:
            groups[-1].append(tok)
    if not groups[-1]:
        raise ActionError("chunk contains an empty action group")
    return [decode_action_v2(group, width, height) for group in groups]


__all__ = [
    "ACTION_TOKENS_V2",
    "COORD_BINS",
    "FIELD_ORDER",
    "REVERSE_ACTION_TOKENS_V2",
    "STRUCTURAL_TOKENS_V2",
    "confidence_tokens",
    "decode_action_v2",
    "decode_chunk_v2",
    "encode_action_v2",
    "encode_chunk_v2",
    "parse_confidence_tokens",
    "special_tokens_v2",
]
