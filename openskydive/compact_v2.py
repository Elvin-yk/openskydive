"""Compact line-oriented DSL for ``openskydive.model_output.v2``.

This is the v2 compact format: a strict superset of the v1 compact grammar with
explicit commands for pointer buttons/speed, held input, monotonic waits,
confirm/review/inspect handshakes, extended overlay annotations, ink tools,
canvases and task-queue operations. Coordinates use the negotiated profile's
``coord_space``; the parser only parses structure and delegates value checks to
:func:`openskydive.actions.normalize_action`.
"""

from __future__ import annotations

import math
import re
from typing import Any

from .actions import Action, ActionError, ParsedPlan, normalize_action
from .protocol.actions_v2 import canonicalize_key_chord
from .protocol.errors import ProtocolError

_COMMAND_ALIASES = {
    "open_app": "open_app",
    "click": "click",
    "left_click": "click",
    "double_click": "double_click",
    "doubleclick": "double_click",
    "right_click": "right_click",
    "rightclick": "right_click",
    "middle_click": "middle_click",
    "middleclick": "middle_click",
    "move": "move",
    "drag": "drag",
    "mouse_down": "mouse_down",
    "mouse_up": "mouse_up",
    "release": "release",
    "scroll": "scroll",
    "type": "type",
    "text": "type",
    "key": "key",
    "press": "key",
    "hotkey": "key",
    "key_down": "key_down",
    "key_up": "key_up",
    "wait": "wait",
    "sleep": "sleep",
    "wait_until": "wait_until",
    "annotate": "annotate",
    "box": "box",
    "line": "line",
    "arc": "arc",
    "circle": "circle",
    "polyline": "polyline",
    "label": "label",
    "platter": "platter",
    "ink": "ink",
    "ink_move": "ink_move",
    "ink.move": "ink_move",
    "ink_down": "ink_down",
    "ink.down": "ink_down",
    "ink_up": "ink_up",
    "ink.up": "ink_up",
    "lift": "ink_up",
    "stroke": "stroke",
    "hold": "hold",
    "append": "append",
    "fill": "fill",
    "pen": "pen",
    "pen2": "pen2",
    "pen3": "pen3",
    "pen4": "pen4",
    "pen5": "pen5",
    "pen6": "pen6",
    "pen7": "pen7",
    "eraser": "eraser",
    "selection": "selection",
    "bg": "bg",
    "text1": "text1",
    "canvas": "canvas",
    "canvas_list": "canvas_list",
    "canvas.list": "canvas_list",
    "clear": "clear",
    "inspect": "inspect",
    "review": "review",
    "confirm": "confirm",
    "confirm_cancel": "confirm_cancel",
    "confirm.cancel": "confirm_cancel",
    "stop": "stop",
    "hangup": "hangup",
    "task_activate": "task_activate",
    "task.activate": "task_activate",
    "task_dismiss": "task_dismiss",
    "task.dismiss": "task_dismiss",
    "task_finish": "task_finish",
    "task.finish": "task_finish",
    "ask": "ask",
    "done": "done",
    "finish": "done",
    "noop": "noop",
}

_CLICK_COMMANDS = {"click", "double_click", "right_click", "middle_click"}
_ANNOTATE_LEGACY = {"circle", "arrow", "rect", "highlight", "text", "rectangle"}


def _one_line(text: Any) -> str:
    return " ".join(str(text if text is not None else "").replace("\r", " ").replace("\n", " ").split())


def _escape_text(text: Any) -> str:
    s = str(text if text is not None else "")
    return s.replace("\\", "\\\\").replace("\r\n", "\n").replace("\r", "\n").replace("\n", "\\n")


def _unescape_text(text: str) -> str:
    return re.sub(r"\\([\\n])", lambda m: "\n" if m[1] == "n" else "\\", text)


def _parse_int(tok: str) -> int:
    try:
        return int(round(float(tok)))
    except (TypeError, ValueError) as exc:
        raise ActionError(f"expected a number, got {tok!r}") from exc


def _parse_float(tok: str) -> float:
    try:
        val = float(tok)
    except (TypeError, ValueError) as exc:
        raise ActionError(f"expected a number, got {tok!r}") from exc
    if not math.isfinite(val):
        raise ActionError(f"expected a finite number, got {tok!r}")
    return val


def _valid_confidence(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ActionError(f"confidence must be a number in [0, 100], got {value!r}")
    val = float(value)
    if not math.isfinite(val) or not 0.0 <= val <= 100.0:
        raise ActionError(f"confidence must be in [0, 100], got {value!r}")
    return val


def _format_confidence(value: float) -> str:
    val = _valid_confidence(value)
    text = f"{val:.1f}".rstrip("0").rstrip(".")
    return text or "0"


def _fmt_num(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if value.is_integer():
            return str(int(value))
        return repr(value)
    return str(value)


def _key_chord_and_options(tokens: list[str]) -> tuple[str, dict[str, str]]:
    """Join chord tokens (including spaces around '+') and separate options."""
    opts: dict[str, str] = {}
    parts: list[str] = []
    for tok in tokens:
        if "=" in tok and not tok.startswith("="):
            key, _, val = tok.partition("=")
            key = key.strip()
            if key and key.replace("_", "").isalnum():
                opts[key] = val
                continue
        parts.append(tok)
    raw = " ".join(parts).strip()
    raw = re.sub(r"\s*\+\s*", "+", raw)
    if raw and "+" not in raw and len(parts) > 1:
        raw = "+".join(parts)
    return raw, opts


def _split_options(tokens: list[str]) -> tuple[dict[str, str], list[str]]:
    opts: dict[str, str] = {}
    rest: list[str] = []
    for tok in tokens:
        if "=" in tok and not tok.startswith("="):
            key, _, val = tok.partition("=")
            key = key.strip()
            if key and key.replace("_", "").isalnum():
                opts[key] = val
                continue
        rest.append(tok)
    return opts, rest


def _leading_options(tokens: list[str]) -> tuple[dict[str, str], list[str]]:
    opts: dict[str, str] = {}
    idx = 0
    while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("="):
        key, _, val = tokens[idx].partition("=")
        opts[key] = val
        idx += 1
    return opts, tokens[idx:]


def _parse_point_token(tok: str) -> list[int] | None:
    if "," not in tok:
        return None
    left, _, right = tok.partition(",")
    return [_parse_int(left), _parse_int(right)]


def _parse_point_pairs(tokens: list[str], field: str) -> list[list[int]]:
    points: list[list[int]] = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        pt = _parse_point_token(tok)
        if pt is not None:
            points.append(pt)
            idx += 1
            continue
        if idx + 1 >= len(tokens):
            raise ActionError(f"{field} requires x,y pairs")
        points.append([_parse_int(tok), _parse_int(tokens[idx + 1])])
        idx += 2
    if not points:
        raise ActionError(f"{field} requires at least one point")
    return points


def _apply_common_options(data: dict[str, Any], opts: dict[str, str]) -> None:
    int_keys = {"radius", "ttl_ms", "interval_ms", "hold_ms", "count", "click_count", "duration_ms"}
    num_keys = {"speed", "width", "size", "start_degrees", "end_degrees"}
    for key, val in opts.items():
        if key == "count":
            data["click_count"] = _parse_int(val)
        elif key in int_keys:
            data[key] = _parse_int(val)
        elif key in num_keys:
            data[key] = _parse_float(val)
        elif key == "emphasized":
            low = val.strip().lower()
            if low not in {"true", "false"}:
                raise ActionError("emphasized must be true or false")
            data[key] = low == "true"
        else:
            data[key] = val


def _parse_command_line(raw: str, width: int | None, height: int | None) -> Action | None:
    if not raw:
        return None
    low = raw.lower()
    if low.startswith(("#", "think:", "thought:", "//")):
        return None
    if low.startswith("```"):
        return None
    if raw.startswith("{"):
        from .actions import parse_plans

        plans = parse_plans(raw, width, height)
        if not plans:
            raise ActionError("empty JSON action")
        return plans[0].action
    parts = raw.split(None, 1)
    head_raw = parts[0]
    head = head_raw.lower().rstrip(":")
    cmd = _COMMAND_ALIASES.get(head)
    if cmd is None:
        raise ActionError(f"unknown compact command {head_raw!r}")
    rest = parts[1].strip() if len(parts) > 1 else ""
    tokens = rest.split()

    if cmd == "open_app":
        if not rest:
            raise ActionError("open_app requires TEXT")
        return normalize_action({"type": "open_app", "text": _unescape_text(rest)}, width, height)

    if cmd in _CLICK_COMMANDS:
        if len(tokens) < 2:
            raise ActionError(f"{cmd} requires X Y")
        known_click_opts = {"button", "count", "click_count", "speed", "hold_ms", "label"}
        opts: dict[str, str] = {}
        remainder: list[str] = []
        parsing_opts = True
        for tok in tokens[2:]:
            if parsing_opts and "=" in tok and not tok.startswith("="):
                k, _, v = tok.partition("=")
                k_clean = k.strip()
                if k_clean in known_click_opts:
                    opts[k_clean] = v
                    continue
            parsing_opts = False
            remainder.append(tok)
        label = opts.pop("label", None)
        label_text = _unescape_text(label) if label is not None else (" ".join(remainder).strip() or "ui element")
        data: dict[str, Any] = {"type": cmd, "x": _parse_int(tokens[0]), "y": _parse_int(tokens[1]), "label": label_text}
        if cmd == "click":
            if "button" in opts:
                data["button"] = opts["button"]
            _apply_common_options(data, opts)
        return normalize_action(data, width, height)

    if cmd == "move":
        if not tokens:
            raise ActionError("move requires coordinates")
        opts, remainder = _leading_options(tokens)
        # Options may also follow coordinates.
        coord_tokens: list[str] = []
        tail_opts: dict[str, str] = {}
        for tok in remainder:
            if "=" in tok and not tok.startswith("="):
                key, _, val = tok.partition("=")
                tail_opts[key] = val
            else:
                coord_tokens.append(tok)
        opts.update(tail_opts)
        data = {"type": "move"}
        if len(coord_tokens) != 2:
            raise ActionError("move requires X Y")
        if coord_tokens[0].startswith(("+", "-")):
            data["dx"] = _parse_int(coord_tokens[0])
            data["dy"] = _parse_int(coord_tokens[1])
        else:
            data["x"] = _parse_int(coord_tokens[0])
            data["y"] = _parse_int(coord_tokens[1])
        if "speed" in opts:
            data["speed"] = _parse_float(opts["speed"])
        return normalize_action(data, width, height)

    if cmd == "drag":
        if len(tokens) < 4:
            raise ActionError("drag requires X Y TO_X TO_Y")
        data = {
            "type": "drag",
            "x": _parse_int(tokens[0]),
            "y": _parse_int(tokens[1]),
            "to_x": _parse_int(tokens[2]),
            "to_y": _parse_int(tokens[3]),
        }
        opts, _ = _leading_options(tokens[4:])
        if "button" in opts:
            data["button"] = opts["button"]
        if "speed" in opts:
            data["speed"] = _parse_float(opts["speed"])
        return normalize_action(data, width, height)

    if cmd == "mouse_down":
        opts, remainder = _split_options(tokens)
        data = {"type": "mouse_down"}
        if len(remainder) == 2:
            data["x"], data["y"] = _parse_int(remainder[0]), _parse_int(remainder[1])
        elif remainder:
            raise ActionError("mouse_down accepts optional X Y")
        if "button" in opts:
            data["button"] = opts["button"]
        return normalize_action(data, width, height)

    if cmd == "mouse_up":
        opts, remainder = _split_options(tokens)
        if remainder:
            raise ActionError("mouse_up accepts only button=...")
        data = {"type": "mouse_up"}
        if "button" in opts:
            data["button"] = opts["button"]
        return normalize_action(data, width, height)

    if cmd == "release":
        if tokens:
            raise ActionError("release takes no arguments")
        return normalize_action({"type": "release"}, width, height)

    if cmd == "scroll":
        if not tokens:
            raise ActionError("scroll requires arguments")
        if tokens[0].lower() == "px":
            opts, remainder = _split_options(tokens[1:])
            if not 1 <= len(remainder) <= 2:
                raise ActionError("scroll px requires DY [DX]")
            data = {"type": "scroll", "dy": _parse_int(remainder[0])}
            if len(remainder) == 2:
                data["dx"] = _parse_int(remainder[1])
            for coord in ("x", "y"):
                if coord in opts:
                    data[coord] = _parse_int(opts[coord])
            return normalize_action(data, width, height)
        data = {"type": "scroll", "amount": _parse_int(tokens[0])}
        coords: list[int] = []
        for tok in tokens[1:]:
            low = tok.lower()
            if low.startswith("axis="):
                data["axis"] = low.split("=", 1)[1]
            elif low.startswith("fingers="):
                data["fingers"] = _parse_int(low.split("=", 1)[1])
            elif "=" in low:
                raise ActionError(f"unknown scroll option {tok!r}")
            else:
                coords.append(_parse_int(tok))
        if len(coords) not in (0, 2):
            raise ActionError("scroll accepts X Y together or neither")
        if coords:
            data["x"], data["y"] = coords
        return normalize_action(data, width, height)

    if cmd == "type":
        known_type_opts = {"mode", "interval_ms", "text"}
        opts: dict[str, str] = {}
        idx = 0
        while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("="):
            k, _, v = tokens[idx].partition("=")
            if k.strip() not in known_type_opts:
                break
            opts[k.strip()] = v
            idx += 1
        remainder = tokens[idx:]
        if "text" in opts:
            text = _unescape_text(opts["text"])
        elif not opts:
            # Preserve literal text including leading whitespace and arbitrary KEY=VALUE pairs.
            text = _unescape_text(rest)
        else:
            text = _unescape_text(" ".join(remainder))
        data = {"type": "type", "text": text}
        if "mode" in opts:
            data["mode"] = opts["mode"]
        if "interval_ms" in opts:
            data["interval_ms"] = _parse_int(opts["interval_ms"])
        return normalize_action(data, width, height)

    if cmd == "key":
        if not tokens:
            raise ActionError("key requires KEYS")
        keys, opts = _key_chord_and_options(tokens)
        if not keys:
            raise ActionError("key requires KEYS")
        try:
            keys = canonicalize_key_chord(keys)
        except ProtocolError:
            pass
        data = {"type": "key", "keys": keys}
        if "hold_ms" in opts:
            data["hold_ms"] = _parse_int(opts["hold_ms"])
        return normalize_action(data, width, height)

    if cmd == "key_down":
        if not tokens:
            raise ActionError("key_down requires KEYS")
        keys, _ = _key_chord_and_options(tokens)
        if not keys:
            raise ActionError("key_down requires KEYS")
        try:
            keys = canonicalize_key_chord(keys)
        except ProtocolError:
            pass
        return normalize_action({"type": "key_down", "keys": keys}, width, height)

    if cmd == "key_up":
        keys, _ = _key_chord_and_options(tokens) if tokens else ("", {})
        if keys:
            try:
                keys = canonicalize_key_chord(keys)
            except ProtocolError:
                pass
        return normalize_action({"type": "key_up", "keys": keys or None}, width, height)

    if cmd in {"wait", "sleep"}:
        if not tokens:
            raise ActionError(f"{cmd} requires MS")
        return normalize_action({"type": "wait", "duration_ms": _parse_int(tokens[0])}, width, height)

    if cmd == "wait_until":
        if not tokens:
            raise ActionError("wait_until requires TIMESTAMP")
        return normalize_action({"type": "wait", "until_monotonic": _parse_float(tokens[0])}, width, height)

    if cmd == "annotate":
        if len(tokens) < 5:
            raise ActionError("annotate requires SHAPE X Y TO_X TO_Y [TEXT]")
        shape = tokens[0].lower()
        if shape == "rectangle":
            shape = "rect"
        if shape not in _ANNOTATE_LEGACY:
            raise ActionError(f"use the dedicated {shape} compact command for extended shapes")
        x = None if tokens[1] in {"-1", "none", "null"} else _parse_int(tokens[1])
        y = None if tokens[2] in {"-1", "none", "null"} else _parse_int(tokens[2])
        tx = None if tokens[3] in {"-1", "none", "null"} else _parse_int(tokens[3])
        ty = None if tokens[4] in {"-1", "none", "null"} else _parse_int(tokens[4])
        opts, remainder = _split_options(tokens[5:])
        text = _unescape_text(" ".join(remainder)) if remainder else ""
        data: dict[str, Any] = {
            "type": "annotate",
            "shape": shape,
            "x": x,
            "y": y,
            "to_x": tx,
            "to_y": ty,
            "text": text or None,
        }
        _apply_common_options(data, opts)
        return normalize_action(data, width, height)

    if cmd in {"box", "line", "platter"}:
        opts, remainder = _split_options(tokens)
        if len(remainder) < 4:
            raise ActionError(f"{cmd} requires X1 Y1 X2 Y2")
        shape = "rect" if cmd == "box" else cmd
        data = {
            "type": "annotate",
            "shape": shape,
            "x": _parse_int(remainder[0]),
            "y": _parse_int(remainder[1]),
            "to_x": _parse_int(remainder[2]),
            "to_y": _parse_int(remainder[3]),
        }
        _apply_common_options(data, opts)
        if len(remainder) > 4:
            data["text"] = _unescape_text(" ".join(remainder[4:]))
        return normalize_action(data, width, height)

    if cmd == "circle":
        opts, remainder = _split_options(tokens)
        if len(remainder) < 3:
            raise ActionError("circle requires CX CY R")
        data = {
            "type": "annotate",
            "shape": "circle",
            "x": _parse_int(remainder[0]),
            "y": _parse_int(remainder[1]),
            "radius": _parse_int(remainder[2]),
        }
        _apply_common_options(data, opts)
        if len(remainder) > 3:
            data["text"] = _unescape_text(" ".join(remainder[3:]))
        return normalize_action(data, width, height)

    if cmd == "arc":
        opts, remainder = _split_options(tokens)
        if len(remainder) < 5:
            raise ActionError("arc requires CX CY R START END")
        data = {
            "type": "annotate",
            "shape": "arc",
            "x": _parse_int(remainder[0]),
            "y": _parse_int(remainder[1]),
            "radius": _parse_int(remainder[2]),
            "start_degrees": _parse_float(remainder[3]),
            "end_degrees": _parse_float(remainder[4]),
        }
        _apply_common_options(data, opts)
        if len(remainder) > 5:
            data["text"] = _unescape_text(" ".join(remainder[5:]))
        return normalize_action(data, width, height)

    if cmd == "polyline":
        opts, remainder = _split_options(tokens)
        points = _parse_point_pairs(remainder, "polyline")
        data = {"type": "annotate", "shape": "polyline", "points": points}
        _apply_common_options(data, opts)
        return normalize_action(data, width, height)

    if cmd == "label":
        opts, remainder = _split_options(tokens)
        if len(remainder) < 3:
            raise ActionError("label requires X Y [options] TEXT")
        text = _unescape_text(" ".join(remainder[2:])).strip()
        if text.startswith(":"):
            text = text[1:].strip()
        if not text:
            raise ActionError("label requires TEXT")
        data = {"type": "annotate", "shape": "label", "x": _parse_int(remainder[0]), "y": _parse_int(remainder[1]), "text": text}
        _apply_common_options(data, opts)
        return normalize_action(data, width, height)

    if cmd in {"pen", "pen2", "pen3", "pen4", "pen5", "pen6", "pen7", "eraser"}:
        opts, remainder = _split_options(tokens)
        points = _parse_point_pairs(remainder, cmd)
        data = {"type": "ink", "tool": cmd, "points": points}
        _apply_common_options(data, opts)
        return normalize_action(data, width, height)

    if cmd == "selection":
        if not tokens:
            raise ActionError("selection requires select, copy, cut, or paste")
        op = tokens[0].lower()
        if op == "select":
            opts, remainder = _split_options(tokens[1:])
            points = _parse_point_pairs(remainder, "selection select")
            if len(points) < 3:
                raise ActionError("selection select requires at least 3 points (closed polygon)")
            data = {"type": "ink", "tool": "selection", "op": "select", "points": points}
            _apply_common_options(data, opts)
            return normalize_action(data, width, height)
        opts, remainder = _leading_options(tokens[1:])
        data = {"type": "ink", "tool": "selection", "op": op}
        coords: list[int] = []
        for tok in remainder:
            if "=" in tok:
                key, _, val = tok.partition("=")
                opts[key] = val
            else:
                coords.append(_parse_int(tok))
        if len(coords) == 2:
            data["x"], data["y"] = coords
        elif coords:
            raise ActionError("selection accepts optional X Y")
        _apply_common_options(data, opts)
        return normalize_action(data, width, height)

    if cmd == "bg":
        if not tokens:
            raise ActionError("bg requires on, off, move, down, or up")
        op = tokens[0].lower()
        opts, remainder = _leading_options(tokens[1:])
        data = {"type": "ink", "tool": "bg", "op": op}
        if op == "on":
            if remainder and "color" not in opts:
                data["color"] = remainder[0]
        elif op == "move":
            coords: list[int] = []
            for tok in remainder:
                if "=" in tok:
                    key, _, val = tok.partition("=")
                    opts[key] = val
                else:
                    coords.append(_parse_int(tok))
            if len(coords) == 2:
                data["x"], data["y"] = coords
            elif coords:
                raise ActionError("bg move requires X Y")
        elif op == "down":
            if remainder and "color" not in opts:
                data["color"] = remainder[0]
        elif op in {"off", "up", "lift"} and remainder:
            raise ActionError(f"bg {op} takes no arguments")
        _apply_common_options(data, opts)
        return normalize_action(data, width, height)

    if cmd == "text1":
        opts, remainder = _leading_options(tokens)
        if not remainder:
            raise ActionError("text1 requires X,Y:TEXT")
        first = remainder[0]
        if "," in first and ":" in " ".join(remainder):
            combined = " ".join(remainder)
            xy, _, text = combined.partition(":")
            x_str, _, y_str = xy.partition(",")
            x, y = _parse_int(x_str), _parse_int(y_str)
        else:
            if len(remainder) < 3:
                raise ActionError("text1 requires X,Y:TEXT or X Y TEXT")
            x, y = _parse_int(remainder[0]), _parse_int(remainder[1])
            text = " ".join(remainder[2:])
        data = {"type": "ink", "tool": "text1", "x": x, "y": y, "text": _unescape_text(text)}
        _apply_common_options(data, opts)
        return normalize_action(data, width, height)

    if cmd in {"ink_move", "ink_down", "ink_up"}:
        opts, remainder = _split_options(tokens)
        data: dict[str, Any] = {"type": cmd}
        if cmd == "ink_up":
            if len(remainder) == 2:
                data["x"], data["y"] = _parse_int(remainder[0]), _parse_int(remainder[1])
            elif remainder:
                raise ActionError("ink_up accepts optional X Y")
        else:
            if len(remainder) != 2:
                raise ActionError(f"{cmd} requires X Y")
            data["x"], data["y"] = _parse_int(remainder[0]), _parse_int(remainder[1])
        if "speed" in opts:
            data["speed"] = _parse_int(opts["speed"])
            if cmd == "ink_up" and "x" not in data:
                raise ActionError("ink_up speed requires X Y")
        if cmd == "ink_down":
            for key in ("tool", "color", "width", "id", "canvas_id"):
                if key in opts:
                    data[key] = opts[key]
            if "width" in opts:
                data["width"] = _parse_float(opts["width"])
        return normalize_action(data, width, height)

    if cmd == "stroke":
        opts, remainder = _split_options(tokens)
        if remainder:
            raise ActionError("stroke accepts only key=value options")
        if not opts:
            raise ActionError("stroke requires at least one tool/style option")
        data = {"type": "stroke"}
        _apply_common_options(data, opts)
        return normalize_action(data, width, height)

    if cmd == "hold":
        if not tokens:
            raise ActionError("hold requires DURATION_MS [X Y]")
        duration = _parse_int(tokens[0])
        opts, remainder = _split_options(tokens[1:])
        data = {"type": "hold", "duration_ms": duration}
        if len(remainder) == 2:
            data["x"], data["y"] = _parse_int(remainder[0]), _parse_int(remainder[1])
        elif remainder:
            raise ActionError("hold accepts optional X Y")
        if "speed" in opts:
            data["speed"] = _parse_int(opts["speed"])
            if "x" not in data:
                raise ActionError("hold speed requires X Y")
        return normalize_action(data, width, height)

    if cmd == "append":
        opts, remainder = _split_options(tokens)
        points = _parse_point_pairs(remainder, "append")
        data = {"type": "append", "points": points}
        if "speed" in opts:
            data["speed"] = _parse_int(opts["speed"])
        return normalize_action(data, width, height)

    if cmd == "fill":
        opts, remainder = _split_options(tokens)
        if remainder:
            raise ActionError("fill accepts only key=value options")
        data = {"type": "fill"}
        for key in ("color", "id", "canvas_id"):
            if key in opts:
                data[key] = opts[key]
        return normalize_action(data, width, height)

    if cmd == "ink":
        if not tokens:
            raise ActionError("ink requires TOOL")
        tool = tokens[0].lower()
        if tool == "pen1":
            tool = "pen"
        if tool in {"pen", "pen2", "pen3", "pen4", "pen5", "pen6", "pen7", "eraser"}:
            opts, remainder = _split_options(tokens[1:])
            data = {"type": "ink", "tool": tool, "points": _parse_point_pairs(remainder, "ink")}
            _apply_common_options(data, opts)
            return normalize_action(data, width, height)
        raise ActionError("ink generic form supports pen/penN/eraser; use dedicated selection/bg/text1 commands")

    if cmd == "canvas":
        if not tokens:
            raise ActionError("canvas requires create|select|clear|close")
        op = tokens[0].lower()
        opts, remainder = _split_options(tokens[1:])
        data = {"type": "canvas", "op": op}
        if remainder:
            data["id"] = remainder[0]
        if len(remainder) > 1:
            data["title"] = " ".join(remainder[1:])
        if "title" in opts:
            data["title"] = opts["title"]
        return normalize_action(data, width, height)

    if cmd == "canvas_list":
        return normalize_action({"type": "canvas_list"}, width, height)

    if cmd in {"clear", "inspect", "confirm_cancel", "stop", "hangup"}:
        if tokens:
            raise ActionError(f"{cmd} takes no arguments")
        return normalize_action({"type": cmd}, width, height)

    if cmd == "review":
        opts, remainder = _split_options(tokens)
        data: dict[str, Any] = {"type": "review"}
        if len(remainder) == 2:
            data["x"], data["y"] = _parse_int(remainder[0]), _parse_int(remainder[1])
        elif remainder:
            raise ActionError("review accepts optional X Y")
        _apply_common_options(data, opts)
        return normalize_action(data, width, height)

    if cmd == "confirm":
        if len(tokens) < 3:
            raise ActionError("confirm requires X Y DURATION_MS [LABEL]")
        data = {
            "type": "confirm",
            "x": _parse_int(tokens[0]),
            "y": _parse_int(tokens[1]),
            "duration_ms": _parse_int(tokens[2]),
        }
        label = " ".join(tokens[3:]).strip()
        if label:
            data["label"] = label
        return normalize_action(data, width, height)

    if cmd in {"task_activate", "task_dismiss", "task_finish"}:
        if not tokens:
            raise ActionError(f"{cmd} requires TASK_ID")
        data = {"type": cmd, "task_id": _parse_int(tokens[0])}
        if cmd == "task_finish" and len(tokens) > 1:
            data["text"] = _unescape_text(" ".join(tokens[1:]))
        return normalize_action(data, width, height)

    if cmd in {"ask", "done", "noop"}:
        return normalize_action({"type": cmd, "text": _unescape_text(rest) if cmd != "noop" else _one_line(rest)}, width, height)

    raise ActionError(f"unsupported compact command {cmd!r}")


_CONF_TOKEN_RE = re.compile(r"(?:^|\s)conf=([^\s]+)\s*$")


def _split_confidence(raw: str) -> tuple[str, float | None]:
    text = raw.strip()
    match = _CONF_TOKEN_RE.search(text)
    if not match:
        return text, None
    token = match.group(1)
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", token):
        raise ActionError(f"invalid confidence suffix conf={token!r}")
    value = _valid_confidence(float(token))
    return text[: match.start()].rstrip(), value


def parse_compact_plans_v2(text: str, width: int | None = 1280, height: int | None = 800) -> list[ParsedPlan]:
    """Parse compact v2 output; one response-level ``conf=`` may trail the final line.

    Unlike the tolerant v1 parser, any malformed non-comment line rejects the whole
    response (fail closed).
    """
    if not isinstance(text, str) or not text.strip():
        raise ActionError("empty compact output")
    stripped = text.strip()
    fence_match = re.search(r"```[A-Za-z0-9_-]*\s*\n(.*?)\n?```", stripped, re.DOTALL)
    in_fence = fence_match is not None
    if in_fence:
        stripped = fence_match.group(1).strip()
    lines = [line for line in stripped.splitlines() if line.strip() and not line.strip().startswith("```")]
    plans: list[ParsedPlan] = []
    response_confidence: float | None = None
    for idx, line in enumerate(lines):
        raw, confidence = _split_confidence(line)
        head_token = raw.split(None, 1)[0].lower().rstrip(":") if raw else ""
        if not in_fence and head_token not in _COMMAND_ALIASES and not raw.startswith(("#", "think:", "thought:", "//", "{")):
            # Outside fences, tolerate multi-word prose commentary lines, never bare tokens like "invalid".
            words = raw.split()
            if len(words) >= 2 and not any(ch.isdigit() for ch in raw) and (
                len(words) >= 3 or raw.endswith((":", ".", "!", "?"))
            ):
                continue
        if confidence is not None:
            if response_confidence is not None:
                raise ActionError("only one response-level confidence is allowed per inference")
            if idx != len(lines) - 1:
                raise ActionError("confidence suffix is only allowed on the final command line")
            response_confidence = confidence
        action = _parse_command_line(raw, width, height)
        if action is not None:
            plans.append(ParsedPlan(action=action))
    if not plans:
        raise ActionError("could not parse compact action: no command found")
    if response_confidence is not None:
        plans[0].confidence = response_confidence
    for plan in plans:
        plan.response_action_count = len(plans)
    return plans


def parse_compact_commands_v2(text: str, width: int | None = 1280, height: int | None = 800) -> list[Action]:
    return [plan.action for plan in parse_compact_plans_v2(text, width, height)]


def _encode_common_options(data: dict[str, Any]) -> str:
    keys = [
        "color", "fill", "stroke", "tint", "width", "style", "font", "size",
        "emphasized", "radius", "ttl_ms", "id", "canvas_id", "speed",
    ]
    out = []
    for key in keys:
        if key in data and data[key] is not None:
            out.append(f"{key}={_fmt_num(data[key])}")
    return (" " + " ".join(out)) if out else ""


def _encode_ink_points(points: Any) -> str:
    return " ".join(f"{int(pt[0])},{int(pt[1])}" for pt in (points or []))


def encode_action_compact_v2(action: dict[str, Any]) -> str:
    """Encode one canonical action dict (in the profile coordinate space) as a v2 line."""
    if not isinstance(action, dict):
        raise ActionError("action must be an object")
    t = str(action.get("type") or "").strip().lower()
    if t not in _COMMAND_ALIASES.values() and t not in {"canvas_list"}:
        raise ActionError(f"cannot encode action type '{t}' in compact v2 form")

    if t in _CLICK_COMMANDS:
        x, y = action.get("x"), action.get("y")
        if x is None or y is None:
            raise ActionError(f"{t} requires x and y")
        line = f"{t} {int(x)} {int(y)}"
        if t == "click":
            if action.get("button") is not None:
                line += f" button={action['button']}"
            if action.get("click_count") is not None:
                line += f" count={int(action['click_count'])}"
        label = _one_line(action.get("label"))
        if label and label.lower() != "ui element":
            line += f" {label}"
        return line

    if t == "move":
        if action.get("dx") is not None and action.get("dy") is not None:
            line = f"move {int(action['dx']):+d} {int(action['dy']):+d}"
        else:
            line = f"move {int(action.get('x') or 0)} {int(action.get('y') or 0)}"
        if action.get("speed") is not None:
            line += f" speed={_fmt_num(float(action['speed']))}"
        return line

    if t == "drag":
        line = f"drag {int(action.get('x') or 0)} {int(action.get('y') or 0)} {int(action.get('to_x') or 0)} {int(action.get('to_y') or 0)}"
        if action.get("button") is not None:
            line += f" button={action['button']}"
        if action.get("speed") is not None:
            line += f" speed={_fmt_num(float(action['speed']))}"
        return line

    if t == "mouse_down":
        line = "mouse_down"
        if action.get("x") is not None and action.get("y") is not None:
            line += f" {int(action['x'])} {int(action['y'])}"
        if action.get("button") is not None:
            line += f" button={action['button']}"
        return line

    if t == "mouse_up":
        return "mouse_up" + (f" button={action['button']}" if action.get("button") is not None else "")

    if t in {"release", "canvas_list", "clear", "inspect", "confirm_cancel", "stop", "hangup"}:
        return t

    if t == "scroll":
        if action.get("dx") is not None or action.get("dy") is not None:
            line = f"scroll px {int(action.get('dy') or 0)}"
            if action.get("dx") is not None:
                line += f" {int(action['dx'])}"
            if action.get("x") is not None and action.get("y") is not None:
                line += f" x={int(action['x'])} y={int(action['y'])}"
            return line
        line = f"scroll {int(action.get('amount') or 0)}"
        if action.get("x") is not None and action.get("y") is not None:
            line += f" {int(action['x'])} {int(action['y'])}"
        if action.get("axis") and action["axis"] != "vertical":
            line += f" axis={action['axis']}"
        if action.get("fingers") is not None and int(action["fingers"]) != 2:
            line += f" fingers={int(action['fingers'])}"
        return line

    if t == "type":
        mode = action.get("mode")
        if mode == "keystrokes":
            line = "type mode=keystrokes"
            if action.get("interval_ms") is not None:
                line += f" interval_ms={int(action['interval_ms'])}"
            return line + f" {_escape_text(action.get('text') or '')}"
        return f"type {_escape_text(action.get('text') or '')}"

    if t == "key":
        line = f"key {_one_line(action.get('keys') or '')}".rstrip()
        if action.get("hold_ms") is not None:
            line += f" hold_ms={int(action['hold_ms'])}"
        return line
    if t == "key_down":
        return f"key_down {_one_line(action.get('keys') or '')}".rstrip()
    if t == "key_up":
        return f"key_up {_one_line(action.get('keys') or '')}".rstrip()

    if t == "wait":
        if action.get("until_monotonic") is not None:
            return f"wait_until {_fmt_num(float(action['until_monotonic']))}"
        return f"wait {int(action.get('duration_ms') or 0)}"

    if t == "annotate":
        shape = str(action.get("shape") or "circle").lower()
        extra = _encode_common_options(action)
        tail = f" {_escape_text(action.get('text') or '')}" if action.get("text") else ""
        if shape == "text":
            if action.get("x") is not None and action.get("y") is not None:
                return f"annotate text {int(action['x'])} {int(action['y'])} -1 -1{extra}{tail}"
            return f"annotate text -1 -1 -1 -1{extra}{tail}"
        if shape == "circle" and action.get("radius") is not None:
            return f"circle {int(action.get('x') or 0)} {int(action.get('y') or 0)} {int(action['radius'])}{extra}{tail}"
        if shape in {"circle", "rect", "highlight", "arrow"}:
            tx = action.get("to_x")
            ty = action.get("to_y")
            tx_s = "-1" if tx is None else str(int(tx))
            ty_s = "-1" if ty is None else str(int(ty))
            return f"annotate {shape} {int(action.get('x') or 0)} {int(action.get('y') or 0)} {tx_s} {ty_s}{extra}{tail}"
        if shape == "line":
            return f"line {int(action.get('x') or 0)} {int(action.get('y') or 0)} {int(action.get('to_x') or 0)} {int(action.get('to_y') or 0)}{extra}{tail}"
        if shape == "arc":
            return (
                f"arc {int(action.get('x') or 0)} {int(action.get('y') or 0)} {int(action.get('radius') or 0)} "
                f"{_fmt_num(float(action.get('start_degrees') or 0))} {_fmt_num(float(action.get('end_degrees') or 0))}{extra}{tail}"
            )
        if shape == "polyline":
            pts = " ".join(f"{int(pt[0])},{int(pt[1])}" for pt in action.get("points", []))
            return f"polyline {pts}{extra}"
        if shape == "label":
            return f"label {int(action.get('x') or 0)} {int(action.get('y') or 0)}{extra} {_escape_text(action.get('text') or '')}"
        if shape == "platter":
            return (
                f"platter {int(action.get('x') or 0)} {int(action.get('y') or 0)} "
                f"{int(action.get('to_x') or 0)} {int(action.get('to_y') or 0)}{extra}"
            )
        raise ActionError(f"cannot encode annotate shape '{shape}' in compact v2 form")

    if t in {"ink_move", "ink_down", "ink_up"}:
        if t == "ink_up":
            line = "ink_up"
            if action.get("x") is not None and action.get("y") is not None:
                line += f" {int(action['x'])} {int(action['y'])}"
                if action.get("speed") is not None:
                    line += f" speed={int(action['speed'])}"
            return line
        line = f"{t} {int(action.get('x') or 0)} {int(action.get('y') or 0)}"
        if t == "ink_down":
            if action.get("tool"):
                line += f" tool={action['tool']}"
            for key in ("color", "width", "speed", "id", "canvas_id"):
                if action.get(key) is not None:
                    line += f" {key}={_fmt_num(action[key])}"
        else:
            if action.get("speed") is not None:
                line += f" speed={int(action['speed'])}"
        return line

    if t == "stroke":
        parts = []
        if action.get("tool"):
            parts.append(f"tool={action['tool']}")
        for key in ("color", "width", "size", "speed", "id", "canvas_id"):
            if action.get(key) is not None:
                parts.append(f"{key}={_fmt_num(action[key])}")
        if not parts:
            raise ActionError("stroke requires at least one tool/style field")
        return "stroke " + " ".join(parts)

    if t == "hold":
        line = f"hold {int(action.get('duration_ms') or 0)}"
        if action.get("x") is not None and action.get("y") is not None:
            line += f" {int(action['x'])} {int(action['y'])}"
            if action.get("speed") is not None:
                line += f" speed={int(action['speed'])}"
        return line

    if t == "append":
        line = "append " + _encode_ink_points(action.get("points"))
        if action.get("speed") is not None:
            line += f" speed={int(action['speed'])}"
        return line.strip()

    if t == "fill":
        parts = []
        for key in ("color", "id", "canvas_id"):
            if action.get(key) is not None:
                parts.append(f"{key}={action[key]}")
        return ("fill " + " ".join(parts)).rstrip()

    if t == "ink":
        tool = str(action.get("tool") or "").lower()
        if tool in {"pen", "pen2", "pen3", "pen4", "pen5", "pen6", "pen7", "eraser"}:
            extra = _encode_common_options(action)
            return f"{tool}{extra} {_encode_ink_points(action.get('points'))}".strip()
        if tool == "selection":
            op = action.get("op")
            line = f"selection {op or ''}".strip()
            if op == "select":
                line += " " + _encode_ink_points(action.get("points"))
            elif action.get("x") is not None and action.get("y") is not None:
                line += f" {int(action['x'])} {int(action['y'])}"
            return line + _encode_common_options({k: v for k, v in action.items() if k in {"id", "canvas_id"}})
        if tool == "bg":
            op = action.get("op")
            id_opts = _encode_common_options({k: v for k, v in action.items() if k in {"id", "canvas_id"}})
            if op == "on":
                return "bg on" + (f" {action['color']}" if action.get("color") else "") + id_opts
            if op == "move":
                line = "bg move"
                if action.get("speed") is not None:
                    line += f" speed={int(action['speed'])}"
                line += f" {int(action.get('x') or 0)} {int(action.get('y') or 0)}"
                return line + id_opts
            if op == "down":
                line = "bg down" + (f" color={action['color']}" if action.get("color") else "") + (
                    f" width={_fmt_num(float(action['width']))}" if action.get("width") is not None else ""
                )
                return line + id_opts
            return f"bg {op}{id_opts}"
        if tool == "text1":
            line = "text1"
            for key in ("color", "size", "id", "canvas_id"):
                if action.get(key) is not None:
                    line += f" {key}={_fmt_num(action[key])}"
            return f"{line} {int(action.get('x') or 0)},{int(action.get('y') or 0)}:{_escape_text(action.get('text') or '')}"

    if t == "canvas":
        op = action.get("op")
        line = f"canvas {op}"
        if action.get("id"):
            line += f" {action['id']}"
        if op == "create" and action.get("title"):
            line += f" title={action['title']}"
        return line

    if t == "review":
        line = "review"
        if action.get("x") is not None and action.get("y") is not None:
            line += f" {int(action['x'])} {int(action['y'])}"
        if action.get("duration_ms") is not None:
            line += f" duration_ms={int(action['duration_ms'])}"
        return line

    if t == "confirm":
        line = f"confirm {int(action.get('x') or 0)} {int(action.get('y') or 0)} {int(action.get('duration_ms') or 0)}"
        if action.get("label"):
            line += f" {_one_line(action['label'])}"
        return line

    if t in {"task_activate", "task_dismiss", "task_finish"}:
        cmd = t.replace("_", ".")
        line = f"{cmd} {int(action.get('task_id') or 0)}"
        if t == "task_finish" and action.get("text"):
            line += f" {_escape_text(action['text'])}"
        return line

    if t == "open_app":
        return f"open_app {_escape_text(action.get('text') or '')}"
    if t == "ask":
        return f"ask {_escape_text(action.get('text') or '')}"
    if t == "done":
        return f"done {_escape_text(action.get('text') or '')}".rstrip()
    if t == "noop":
        return f"noop {_one_line(action.get('text'))}".rstrip()
    raise ActionError(f"cannot encode action type '{t}' in compact v2 form")


def encode_plan_compact_v2(target: dict[str, Any], *, include_thought: bool = False) -> str:
    """Encode a v2 response target (single action or MTP actions) as compact lines."""
    lines: list[str] = []
    if include_thought:
        thought = _one_line(target.get("thought"))
        if thought:
            lines.append(f"think: {thought}")
    if "confidences" in target and target["confidences"] is not None:
        raise ActionError("per-action confidences are not supported; use one response-level confidence")
    confidence = target.get("confidence")
    if isinstance(target.get("actions"), list):
        if not target["actions"]:
            raise ActionError("target actions list is empty")
        lines.extend(encode_action_compact_v2(action) for action in target["actions"])
        if confidence is not None:
            lines[-1] += f" conf={_format_confidence(confidence)}"
    elif isinstance(target.get("action"), dict):
        line = encode_action_compact_v2(target["action"])
        if confidence is not None:
            line += f" conf={_format_confidence(confidence)}"
        lines.append(line)
    else:
        raise ActionError("target has neither action nor actions")
    return "\n".join(lines)
