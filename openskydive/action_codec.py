"""VLA-style action tokenization bridge (experimental).

Skydive's model speaks a compact line-oriented command DSL; OpenSkydive's
default policy emits JSON action objects and optional batched action chunks.
For open omni-VLA training it is often useful to discretize actions into a
small vocabulary (as RT-2/OpenVLA do with action tokens):

* special action tokens  ``<|act_click|>``, ``<|act_type|>``, ...
* normalized coordinate bins ``<|x_076|>``, ``<|y_124|>`` (0..1000 inclusive over the
  screen extent, independent of resolution)
* optional chunk framing ``<|chunk_bos|> ... <|act_sep|> ... <|chunk_eos|>``

This module is a pure, dependency-light codec that round-trips every
OpenSkydive action type. It is not yet used by the default JSON prompt, but it
provides the canonical representation for future action-token fine-tuning and
coordinate-grounding experiments.
"""

from __future__ import annotations

import math
from typing import Iterable

from .actions import Action, ActionError, normalize_action
from .protocol.actions_v2 import NORM_MAX, norm1000_to_pixel, pixel_to_norm1000

COORD_BINS = NORM_MAX + 1

SPECIAL_TOKENS: dict[str, str] = {
    "open_app": "<|act_open_app|>",
    "click": "<|act_click|>",
    "double_click": "<|act_double_click|>",
    "right_click": "<|act_right_click|>",
    "move": "<|act_move|>",
    "drag": "<|act_drag|>",
    "scroll": "<|act_scroll|>",
    "type": "<|act_type|>",
    "key": "<|act_key|>",
    "wait": "<|act_wait|>",
    "annotate": "<|act_annotate|>",
    "ask": "<|act_ask|>",
    "done": "<|act_done|>",
    "noop": "<|act_noop|>",
}
REVERSE_SPECIAL = {v: k for k, v in SPECIAL_TOKENS.items()}
STRUCTURAL_TOKENS = [
    "<|field_sep|>",
    "<|text_end|>",
    "<|empty|>",
    "<|null|>",
    "<|none|>",
    "<|chunk_bos|>",
    "<|act_sep|>",
    "<|chunk_eos|>",
    "<|conf|>",
]
FRAME_TOKENS = STRUCTURAL_TOKENS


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


def special_tokens() -> list[str]:
    """Return all fixed protocol special tokens (2,002 coords + 14 actions + 9 structural = 2,025)."""
    return coordinate_tokens() + list(SPECIAL_TOKENS.values()) + STRUCTURAL_TOKENS


def _text_field(text: str | None) -> str:
    return text if text not in (None, "") else "<|empty|>"


def _read_text_field(tok: str) -> str | None:
    if tok == "<|empty|>":
        return None
    if tok == "<|null|>":
        return None
    return tok


def _xy(x: int | None, y: int | None, width: int, height: int) -> list[str]:
    if x is None or y is None:
        raise ActionError("coordinate action is missing x/y")
    return [coord_token("x", bin_x(x, width)), coord_token("y", bin_y(y, height))]


def encode_action(action: Action, width: int = 1280, height: int = 800) -> list[str]:
    """Encode one :class:`Action` into a flat list of tokens/payload strings."""
    t = action.type
    if t not in SPECIAL_TOKENS:
        raise ActionError(f"cannot tokenize action type '{t}'")
    out: list[str] = [SPECIAL_TOKENS[t]]
    if t == "open_app":
        out.append(_text_field(action.text))
    elif t in {"click", "double_click", "right_click"}:
        out += _xy(action.x, action.y, width, height)
        out.append(_text_field(action.label))
    elif t == "move":
        out += _xy(action.x, action.y, width, height)
    elif t == "drag":
        out += _xy(action.x, action.y, width, height)
        out += _xy(action.to_x, action.to_y, width, height)
    elif t == "scroll":
        out.append(str(int(action.amount or 0)))
        out.append(action.axis or "vertical")
        out.append(str(int(action.fingers or 2)))
    elif t == "type":
        out.append(_text_field(action.text))
    elif t == "key":
        out.append(_text_field(action.keys))
    elif t == "wait":
        out.append(str(int(action.duration_ms or 0)))
    elif t == "annotate":
        out.append(action.shape or "circle")
        out += _xy(action.x, action.y, width, height)
        if action.to_x is not None and action.to_y is not None:
            out += _xy(action.to_x, action.to_y, width, height)
        else:
            out += ["<|none|>", "<|none|>"]
        out.append(_text_field(action.text))
    elif t in {"ask", "done"}:
        out.append(_text_field(action.text))
    elif t == "noop":
        out.append(_text_field(action.text))
    return out


def decode_action(tokens: Iterable[str], width: int = 1280, height: int = 800) -> Action:
    """Decode tokens produced by :func:`encode_action` back into an Action."""
    toks = [str(t) for t in tokens]
    if not toks:
        raise ActionError("empty token sequence")
    head = toks[0]
    if head not in REVERSE_SPECIAL:
        raise ActionError(f"unknown action token '{head}'")
    t = REVERSE_SPECIAL[head]
    rest = toks[1:]

    def need(n: int) -> None:
        if len(rest) < n:
            raise ActionError(f"{t}: expected {n} payload token(s), got {len(rest)}")

    def coord_at(i: int, extent: int) -> int | None:
        tok = rest[i]
        if tok in {"<|none|>", "<|empty|>"}:
            return None
        parsed = parse_coord_token(tok)
        if parsed is None or parsed[0] not in {"x", "y"}:
            raise ActionError(f"invalid coordinate token '{tok}'")
        return unbinary(parsed[1], extent)

    raw: dict = {"type": t}
    if t == "open_app":
        need(1)
        raw["text"] = _read_text_field(rest[0])
    elif t in {"click", "double_click", "right_click"}:
        need(3)
        raw["x"], raw["y"] = coord_at(0, width), coord_at(1, height)
        raw["label"] = _read_text_field(rest[2])
    elif t == "move":
        need(2)
        raw["x"], raw["y"] = coord_at(0, width), coord_at(1, height)
    elif t == "drag":
        need(4)
        raw["x"], raw["y"] = coord_at(0, width), coord_at(1, height)
        raw["to_x"], raw["to_y"] = coord_at(2, width), coord_at(3, height)
    elif t == "scroll":
        need(3)
        raw["amount"] = int(rest[0])
        raw["axis"] = rest[1]
        if rest[1] not in {"vertical", "horizontal"}:
            raise ActionError(f"invalid scroll axis '{rest[1]}'")
        raw["fingers"] = int(rest[2])
    elif t == "type":
        need(1)
        raw["text"] = _read_text_field(rest[0]) or ""
    elif t == "key":
        need(1)
        raw["keys"] = _read_text_field(rest[0]) or ""
    elif t == "wait":
        need(1)
        raw["duration_ms"] = int(rest[0])
    elif t == "annotate":
        need(6)
        raw["shape"] = rest[0]
        raw["x"], raw["y"] = coord_at(1, width), coord_at(2, height)
        raw["to_x"], raw["to_y"] = coord_at(3, width), coord_at(4, height)
        raw["text"] = _read_text_field(rest[5])
    else:  # ask/done/noop
        need(1)
        raw["text"] = _read_text_field(rest[0])
    return normalize_action(raw, width, height)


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


def encode_chunk(actions: Iterable[Action], width: int = 1280, height: int = 800) -> list[str]:
    """Encode a VLA-style action chunk with framing tokens."""
    out = ["<|chunk_bos|>"]
    first = True
    for action in actions:
        if not first:
            out.append("<|act_sep|>")
        out += encode_action(action, width, height)
        first = False
    out.append("<|chunk_eos|>")
    return out


def decode_chunk(tokens: Iterable[str], width: int = 1280, height: int = 800) -> list[Action]:
    toks = list(tokens)
    if not toks or toks[0] != "<|chunk_bos|>" or toks[-1] != "<|chunk_eos|>":
        raise ActionError("chunk must start with <|chunk_bos|> and end with <|chunk_eos|>")
    body = toks[1:-1]
    if not body:
        return []
    # Split on action separators; text payloads equal to a separator are escaped
    # by the caller, so a simple split is sufficient for canonical tokens.
    groups: list[list[str]] = [[]]
    for tok in body:
        if tok == "<|act_sep|>":
            groups.append([])
        else:
            groups[-1].append(tok)
    return [decode_action(g, width, height) for g in groups if g]
