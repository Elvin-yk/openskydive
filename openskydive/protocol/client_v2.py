"""Client compatibility protocol v2 (``openskydive.client_compat.v2``).

This module validates ``openskydive.model_output.v2`` profiles and client
capabilities, negotiates a session profile, and normalizes untrusted model
output in ``json``, ``compact`` and ``action_tokens`` formats into canonical
``openskydive.actions.v3`` actions (norm1000 integers ``0..1000``).

The implementation is strict by default: malformed envelopes/actions fail
closed with structured :class:`openskydive.protocol.errors.ProtocolError`
codes.  The only repair path is the explicit ``clamp_policy: "clamp"``
capability, which clamps out-of-range numeric coordinates before conversion.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any

from ..action_codec_v2 import (
    COORD_BINS,
    decode_action_v2,
    decode_chunk_v2,
    parse_confidence_tokens,
)
from ..actions import TYPE_ALIASES, ActionError
from ..compact_v2 import parse_compact_plans_v2
from .actions_v2 import canonicalize_key_chord
from .actions_v3 import CANONICAL_ACTION_SET, CANONICAL_ACTION_TYPES, validate_v3_action
from .errors import (
    AMBIGUOUS_COORD_SPACE,
    COORDINATE_OUT_OF_RANGE,
    FRAME_MISMATCH,
    INVALID_ACTION,
    INVALID_CONFIDENCE,
    MALFORMED_OUTPUT,
    TOO_MANY_ACTIONS,
    UNSUPPORTED_ACTION,
    UNSUPPORTED_PROFILE,
    ProtocolError,
)

MODEL_OUTPUT_PROTOCOL = "openskydive.model_output.v2"
CLIENT_PROTOCOL = "openskydive.client_compat.v2"
SUPPORTED_FORMATS = ("json", "compact", "action_tokens")
SUPPORTED_COORD_SPACES = ("norm1000", "unit_float", "pixel", "grid100")
MAX_ACTIONS_LIMIT = 8
DEFAULT_MAX_ACTIONS = 3
DEFAULT_MAX_FRAME_WIDTH = 4096
DEFAULT_MAX_FRAME_HEIGHT = 4096

_PROFILE_FIELDS = {
    "protocol",
    "format",
    "coord_space",
    "frame",
    "supported_action_types",
    "confidence",
    "max_actions",
    "strict",
}
_CLIENT_CAPABILITY_FIELDS = {
    "protocol",
    "accepted_formats",
    "accepted_coord_spaces",
    "supported_action_types",
    "allow_grid100",
    "allow_legacy_aliases",
    "clamp_policy",
    "max_actions",
    "accept_confidence",
    "closed_loop_reobserve",
    "max_frame_width",
    "max_frame_height",
}
_CLAMP_POLICIES = ("reject", "clamp")

_LEGACY_ACTION_TYPE_ALIASES = {
    **TYPE_ALIASES,
    # Explicit legacy spellings documented by the v2 protocol.
    "left_click": "click",
    "hotkey": "key",
    "text": "type",
}
_LEGACY_ANNOTATE_SHAPE_ALIASES = {
    "box": "rect",
    "rectangle": "rect",
}
_LEGACY_TOOL_ALIASES = {
    "pen1": "pen",
}

_XY_ACTIONS = {
    "click",
    "double_click",
    "right_click",
    "middle_click",
    "move",
    "drag",
    "mouse_down",
    "scroll",
    "annotate",
    "ink",
    "ink_move",
    "ink_down",
    "ink_up",
    "hold",
    "review",
    "confirm",
}

_COMPACT_COMMAND_ALIASES = {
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

_COMPACT_CONF_SUFFIX_RE = re.compile(r"(?:^|\s)conf=([^\s]+)\s*$")
_COMPACT_INT_TOKEN_RE = re.compile(r"^[+-]?\d+$")


@dataclass
class CanonicalResponse:
    """A fully validated model response canonicalized to ``actions.v3``."""

    actions: list[dict[str, Any]] = field(default_factory=list)
    confidence: float | None = None
    thought: str = ""
    message: str = ""
    format: str = "json"
    model_protocol: str = MODEL_OUTPUT_PROTOCOL

    @property
    def single(self) -> dict[str, Any] | None:
        """Return the single action when exactly one action was emitted."""
        return self.actions[0] if len(self.actions) == 1 else None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_action_types_list(value: Any, field_name: str) -> list[str]:
    if not isinstance(value, list):
        raise ProtocolError(MALFORMED_OUTPUT, f"'{field_name}' must be a JSON array")
    if not value:
        raise ProtocolError(UNSUPPORTED_PROFILE, f"'{field_name}' must be non-empty")
    out: list[str] = []
    seen: set[str] = set()
    for idx, item in enumerate(value):
        if not isinstance(item, str):
            raise ProtocolError(MALFORMED_OUTPUT, f"'{field_name}[{idx}]' must be a string")
        if item in seen:
            raise ProtocolError(MALFORMED_OUTPUT, f"'{field_name}' contains duplicate action type {item!r}")
        if item not in CANONICAL_ACTION_SET:
            raise ProtocolError(UNSUPPORTED_PROFILE, f"Unsupported action type {item!r} in '{field_name}'")
        seen.add(item)
        out.append(item)
    return out


def _validate_format_list(value: Any, field_name: str) -> list[str]:
    if not isinstance(value, list):
        raise ProtocolError(MALFORMED_OUTPUT, f"'{field_name}' must be a JSON array")
    if not value:
        raise ProtocolError(UNSUPPORTED_PROFILE, f"'{field_name}' must be non-empty")
    out: list[str] = []
    seen: set[str] = set()
    for idx, item in enumerate(value):
        if not isinstance(item, str):
            raise ProtocolError(MALFORMED_OUTPUT, f"'{field_name}[{idx}]' must be a string")
        if item in seen:
            raise ProtocolError(MALFORMED_OUTPUT, f"'{field_name}' contains duplicate format {item!r}")
        if item not in SUPPORTED_FORMATS:
            raise ProtocolError(UNSUPPORTED_PROFILE, f"Unsupported format {item!r} in '{field_name}'")
        seen.add(item)
        out.append(item)
    return out


def _validate_coord_space_list(value: Any, field_name: str) -> list[str]:
    if not isinstance(value, list):
        raise ProtocolError(MALFORMED_OUTPUT, f"'{field_name}' must be a JSON array")
    if not value:
        raise ProtocolError(UNSUPPORTED_PROFILE, f"'{field_name}' must be non-empty")
    out: list[str] = []
    seen: set[str] = set()
    for idx, item in enumerate(value):
        if not isinstance(item, str):
            raise ProtocolError(MALFORMED_OUTPUT, f"'{field_name}[{idx}]' must be a string")
        if item in seen:
            raise ProtocolError(MALFORMED_OUTPUT, f"'{field_name}' contains duplicate coord_space {item!r}")
        if item not in SUPPORTED_COORD_SPACES:
            raise ProtocolError(UNSUPPORTED_PROFILE, f"Unsupported coord_space {item!r} in '{field_name}'")
        seen.add(item)
        out.append(item)
    if "norm1000" not in seen:
        raise ProtocolError(UNSUPPORTED_PROFILE, f"'{field_name}' must include 'norm1000'")
    return out


def _validate_frame_object(value: Any, code: str) -> dict[str, int]:
    if not isinstance(value, dict):
        raise ProtocolError(code, "frame must be a JSON object")
    if set(value) != {"width", "height"}:
        raise ProtocolError(code, "frame must contain exactly 'width' and 'height'")
    width = value["width"]
    height = value["height"]
    if not _is_int(width) or width <= 0:
        raise ProtocolError(code, "frame.width must be a positive integer")
    if not _is_int(height) or height <= 0:
        raise ProtocolError(code, "frame.height must be a positive integer")
    return {"width": width, "height": height}


def validate_model_profile(profile: Any) -> dict[str, Any]:
    """Validate and normalize an ``openskydive.model_output.v2`` model profile.

    Returns a clean copy with defaults filled in.  Wrong protocol / format /
    coordinate space / action types fail with ``unsupported_profile``;
    structural problems fail with ``malformed_output``.
    """
    if not isinstance(profile, dict):
        raise ProtocolError(MALFORMED_OUTPUT, "model profile must be a JSON object")
    if "protocol" not in profile:
        raise ProtocolError(MALFORMED_OUTPUT, "model profile missing required field 'protocol'")
    proto = profile["protocol"]
    if not isinstance(proto, str):
        raise ProtocolError(MALFORMED_OUTPUT, "model profile 'protocol' must be a string")
    if proto != MODEL_OUTPUT_PROTOCOL:
        raise ProtocolError(UNSUPPORTED_PROFILE, f"Unsupported model protocol {proto!r}")

    unknown = set(profile) - _PROFILE_FIELDS
    if unknown:
        raise ProtocolError(MALFORMED_OUTPUT, f"Unknown model profile field(s): {', '.join(sorted(map(str, unknown)))}")
    for required in ("format", "coord_space", "supported_action_types"):
        if required not in profile:
            raise ProtocolError(MALFORMED_OUTPUT, f"model profile missing required field '{required}'")

    fmt = profile["format"]
    if not isinstance(fmt, str):
        raise ProtocolError(MALFORMED_OUTPUT, "model profile 'format' must be a string")
    if fmt not in SUPPORTED_FORMATS:
        raise ProtocolError(UNSUPPORTED_PROFILE, f"Unsupported model output format {fmt!r}")

    coord_space = profile["coord_space"]
    if not isinstance(coord_space, str):
        raise ProtocolError(MALFORMED_OUTPUT, "model profile 'coord_space' must be a string")
    if coord_space not in SUPPORTED_COORD_SPACES:
        raise ProtocolError(UNSUPPORTED_PROFILE, f"Unsupported coord_space {coord_space!r}")

    action_types = _validate_action_types_list(profile["supported_action_types"], "supported_action_types")

    frame: dict[str, int] | None = None
    if "frame" in profile:
        frame = _validate_frame_object(profile["frame"], MALFORMED_OUTPUT)
    if coord_space == "pixel" and frame is None:
        raise ProtocolError(MALFORMED_OUTPUT, "model profile with coord_space 'pixel' requires 'frame'")

    confidence = profile.get("confidence", False)
    if not isinstance(confidence, bool):
        raise ProtocolError(MALFORMED_OUTPUT, "model profile 'confidence' must be a boolean")

    max_actions = profile.get("max_actions", DEFAULT_MAX_ACTIONS)
    if not _is_int(max_actions) or not 1 <= max_actions <= MAX_ACTIONS_LIMIT:
        raise ProtocolError(MALFORMED_OUTPUT, f"model profile 'max_actions' must be an integer in 1..{MAX_ACTIONS_LIMIT}")

    strict = profile.get("strict", True)
    if not isinstance(strict, bool):
        raise ProtocolError(MALFORMED_OUTPUT, "model profile 'strict' must be a boolean")

    out: dict[str, Any] = {
        "protocol": MODEL_OUTPUT_PROTOCOL,
        "format": fmt,
        "coord_space": coord_space,
        "supported_action_types": action_types,
        "confidence": confidence,
        "max_actions": max_actions,
        "strict": strict,
    }
    if frame is not None:
        out["frame"] = frame
    return out


def validate_client_capabilities(caps: Any) -> dict[str, Any]:
    """Validate and normalize an ``openskydive.client_compat.v2`` capability dict."""
    if not isinstance(caps, dict):
        raise ProtocolError(MALFORMED_OUTPUT, "client capabilities must be a JSON object")
    if "protocol" not in caps:
        raise ProtocolError(MALFORMED_OUTPUT, "client capabilities missing required field 'protocol'")
    proto = caps["protocol"]
    if not isinstance(proto, str):
        raise ProtocolError(MALFORMED_OUTPUT, "client capabilities 'protocol' must be a string")
    if proto != CLIENT_PROTOCOL:
        raise ProtocolError(UNSUPPORTED_PROFILE, f"Unsupported client protocol {proto!r}")

    unknown = set(caps) - _CLIENT_CAPABILITY_FIELDS
    if unknown:
        raise ProtocolError(
            MALFORMED_OUTPUT,
            f"Unknown client capability field(s): {', '.join(sorted(map(str, unknown)))}",
        )
    for required in ("accepted_formats", "accepted_coord_spaces", "supported_action_types"):
        if required not in caps:
            raise ProtocolError(MALFORMED_OUTPUT, f"client capabilities missing required field '{required}'")

    accepted_formats = _validate_format_list(caps["accepted_formats"], "accepted_formats")
    accepted_coord_spaces = _validate_coord_space_list(caps["accepted_coord_spaces"], "accepted_coord_spaces")
    action_types = _validate_action_types_list(caps["supported_action_types"], "supported_action_types")

    def opt_bool(field_name: str, default: bool) -> bool:
        value = caps.get(field_name, default)
        if not isinstance(value, bool):
            raise ProtocolError(MALFORMED_OUTPUT, f"client capability '{field_name}' must be a boolean")
        return value

    allow_grid100 = opt_bool("allow_grid100", False)
    allow_legacy_aliases = opt_bool("allow_legacy_aliases", False)

    clamp_policy = caps.get("clamp_policy", "reject")
    if not isinstance(clamp_policy, str) or clamp_policy not in _CLAMP_POLICIES:
        raise ProtocolError(MALFORMED_OUTPUT, "client capability 'clamp_policy' must be 'reject' or 'clamp'")

    max_actions = caps.get("max_actions", DEFAULT_MAX_ACTIONS)
    if not _is_int(max_actions) or not 1 <= max_actions <= MAX_ACTIONS_LIMIT:
        raise ProtocolError(
            MALFORMED_OUTPUT,
            f"client capability 'max_actions' must be an integer in 1..{MAX_ACTIONS_LIMIT}",
        )

    accept_confidence = opt_bool("accept_confidence", True)
    closed_loop_reobserve = opt_bool("closed_loop_reobserve", True)

    max_frame_width = caps.get("max_frame_width", DEFAULT_MAX_FRAME_WIDTH)
    if not _is_int(max_frame_width) or max_frame_width <= 0:
        raise ProtocolError(MALFORMED_OUTPUT, "client capability 'max_frame_width' must be a positive integer")
    max_frame_height = caps.get("max_frame_height", DEFAULT_MAX_FRAME_HEIGHT)
    if not _is_int(max_frame_height) or max_frame_height <= 0:
        raise ProtocolError(MALFORMED_OUTPUT, "client capability 'max_frame_height' must be a positive integer")

    return {
        "protocol": CLIENT_PROTOCOL,
        "accepted_formats": accepted_formats,
        "accepted_coord_spaces": accepted_coord_spaces,
        "supported_action_types": action_types,
        "allow_grid100": allow_grid100,
        "allow_legacy_aliases": allow_legacy_aliases,
        "clamp_policy": clamp_policy,
        "max_actions": max_actions,
        "accept_confidence": accept_confidence,
        "closed_loop_reobserve": closed_loop_reobserve,
        "max_frame_width": max_frame_width,
        "max_frame_height": max_frame_height,
    }


def default_client_capabilities(
    *,
    supported_action_types: Any = None,
    max_actions: int = DEFAULT_MAX_ACTIONS,
    accept_confidence: bool = True,
    formats: Any = None,
) -> dict[str, Any]:
    """Build a valid default v2 capability dict (optionally with a subset of actions/formats)."""
    if formats is None:
        accepted_formats = list(SUPPORTED_FORMATS)
    elif isinstance(formats, str):
        accepted_formats = [formats]
    else:
        accepted_formats = list(formats)
    if supported_action_types is None:
        action_types = list(CANONICAL_ACTION_TYPES)
    elif isinstance(supported_action_types, str):
        action_types = [supported_action_types]
    else:
        action_types = list(supported_action_types)
    raw: dict[str, Any] = {
        "protocol": CLIENT_PROTOCOL,
        "accepted_formats": accepted_formats,
        "accepted_coord_spaces": ["norm1000", "unit_float", "pixel"],
        "supported_action_types": action_types,
        "allow_grid100": False,
        "allow_legacy_aliases": False,
        "clamp_policy": "reject",
        "max_actions": max_actions,
        "accept_confidence": accept_confidence,
        "closed_loop_reobserve": True,
        "max_frame_width": DEFAULT_MAX_FRAME_WIDTH,
        "max_frame_height": DEFAULT_MAX_FRAME_HEIGHT,
    }
    return validate_client_capabilities(raw)


def negotiate_profile(model_profile: Any, client_capabilities: Any) -> dict[str, Any]:
    """Negotiate a v2 session profile from a model profile and client capabilities."""
    # A pixel profile without a usable frame is specifically a frame mismatch.
    if isinstance(model_profile, dict):
        proto = model_profile.get("protocol")
        if isinstance(proto, str) and proto != MODEL_OUTPUT_PROTOCOL:
            raise ProtocolError(UNSUPPORTED_PROFILE, f"Unsupported model protocol {proto!r}")
        if model_profile.get("coord_space") == "pixel":
            raw_frame = model_profile.get("frame")
            try:
                _validate_frame_object(raw_frame, FRAME_MISMATCH)
            except ProtocolError:
                raise
    model = validate_model_profile(model_profile)
    client = validate_client_capabilities(client_capabilities)

    fmt = model["format"]
    if fmt not in client["accepted_formats"]:
        raise ProtocolError(UNSUPPORTED_PROFILE, f"Model format {fmt!r} is not accepted by the client")

    coord_space = model["coord_space"]
    if coord_space not in client["accepted_coord_spaces"]:
        raise ProtocolError(UNSUPPORTED_PROFILE, f"Model coord_space {coord_space!r} is not accepted by the client")
    if coord_space == "grid100" and not client["allow_grid100"]:
        raise ProtocolError(UNSUPPORTED_PROFILE, "Client requires allow_grid100=true to accept grid100 profiles")

    frame = model.get("frame")
    if coord_space == "pixel":
        if frame is None:
            raise ProtocolError(FRAME_MISMATCH, "pixel coord_space requires a frame")
        if frame["width"] > client["max_frame_width"] or frame["height"] > client["max_frame_height"]:
            raise ProtocolError(
                FRAME_MISMATCH,
                "Model frame exceeds client max_frame_width/max_frame_height",
            )

    model_types = set(model["supported_action_types"])
    client_types = set(client["supported_action_types"])
    common_types = [t for t in CANONICAL_ACTION_TYPES if t in model_types and t in client_types]
    if not common_types:
        raise ProtocolError(UNSUPPORTED_PROFILE, "No common supported action types between model and client")

    max_actions = min(model["max_actions"], client["max_actions"])
    out: dict[str, Any] = {
        "protocol": MODEL_OUTPUT_PROTOCOL,
        "client_protocol": CLIENT_PROTOCOL,
        "format": fmt,
        "coord_space": coord_space,
        "supported_action_types": common_types,
        "max_actions": max_actions,
        "confidence": model["confidence"],
        "accept_confidence": bool(model["confidence"] and client["accept_confidence"]),
        "strict": model["strict"],
        "clamp_policy": client["clamp_policy"],
        "closed_loop_reobserve": client["closed_loop_reobserve"],
        "allow_legacy_aliases": client["allow_legacy_aliases"],
    }
    if frame is not None:
        out["frame"] = dict(frame)
    return out


def build_profile(
    *,
    format: str = "json",
    coord_space: str = "norm1000",
    supported_action_types: Any = None,
    frame: Any = None,
    confidence: bool = False,
    max_actions: int = DEFAULT_MAX_ACTIONS,
    strict: bool = True,
) -> dict[str, Any]:
    """Convenience helper to build and validate a v2 model output profile."""
    if supported_action_types is None:
        action_types = list(CANONICAL_ACTION_TYPES)
    elif isinstance(supported_action_types, str):
        action_types = [supported_action_types]
    else:
        action_types = list(supported_action_types)
    raw: dict[str, Any] = {
        "protocol": MODEL_OUTPUT_PROTOCOL,
        "format": format,
        "coord_space": coord_space,
        "supported_action_types": action_types,
        "confidence": confidence,
        "max_actions": max_actions,
        "strict": strict,
    }
    if frame is not None:
        raw["frame"] = frame
    return validate_model_profile(raw)


parse_model_profile = validate_model_profile


def _check_profile_protocol(profile: dict[str, Any]) -> None:
    if "protocol" in profile:
        proto = profile["protocol"]
        if not isinstance(proto, str):
            raise ProtocolError(MALFORMED_OUTPUT, "profile 'protocol' must be a string")
        if proto != MODEL_OUTPUT_PROTOCOL:
            raise ProtocolError(UNSUPPORTED_PROFILE, f"Unsupported model protocol {proto!r}")


def _resolve_clamp_policy(profile: dict[str, Any], clamp_policy: Any = None) -> str:
    policy = clamp_policy if clamp_policy is not None else profile.get("clamp_policy", "reject")
    if policy not in _CLAMP_POLICIES:
        raise ProtocolError(MALFORMED_OUTPUT, f"Invalid clamp_policy {policy!r}")
    return policy


def _resolve_pixel_frame(profile: dict[str, Any], frame: Any) -> dict[str, int]:
    profile_frame = None
    if profile.get("frame") is not None:
        profile_frame = _validate_frame_object(profile["frame"], FRAME_MISMATCH)
    arg_frame = None
    if frame is not None:
        arg_frame = _validate_frame_object(frame, FRAME_MISMATCH)
    if profile_frame is not None and arg_frame is not None and profile_frame != arg_frame:
        raise ProtocolError(FRAME_MISMATCH, "Response frame does not match the negotiated profile frame")
    resolved = arg_frame if arg_frame is not None else profile_frame
    if resolved is None:
        raise ProtocolError(FRAME_MISMATCH, "pixel coord_space requires a frame with width and height")
    return resolved


def _coord_error(field_name: str, message: str) -> None:
    raise ProtocolError(COORDINATE_OUT_OF_RANGE, f"Coordinate '{field_name}' {message}")


def _convert_abs_coord(
    value: Any,
    field_name: str,
    coord_space: str,
    extent: int | None,
    do_clamp: bool,
) -> int:
    if coord_space in ("norm1000", "grid100"):
        if not _is_int(value):
            _coord_error(field_name, "must be a strict integer")
        if coord_space == "norm1000":
            if value < 0 or value > 1000:
                if do_clamp:
                    return max(0, min(1000, value))
                _coord_error(field_name, f"={value} is out of norm1000 range [0, 1000]")
            return value
        if value < 0 or value > 99:
            if do_clamp:
                value = max(0, min(99, value))
            else:
                _coord_error(field_name, f"={value} is out of grid100 range [0, 99]")
        return int(round((value + 0.5) * 1000.0 / 100.0))

    if coord_space == "unit_float":
        if not _is_number(value):
            _coord_error(field_name, "must be a finite number")
        val = float(value)
        if not math.isfinite(val):
            _coord_error(field_name, "must be a finite number")
        if val < 0.0 or val > 1.0:
            if do_clamp:
                val = max(0.0, min(1.0, val))
            else:
                _coord_error(field_name, f"={value!r} is out of unit_float range [0.0, 1.0]")
        return int(round(val * 1000.0))

    if coord_space == "pixel":
        if extent is None:
            raise ProtocolError(FRAME_MISMATCH, "pixel coord_space requires a frame")
        if not _is_number(value):
            _coord_error(field_name, "must be a finite number")
        val = float(value)
        if not math.isfinite(val):
            _coord_error(field_name, "must be a finite number")
        max_value = int(extent) - 1
        if max_value <= 0:
            if val < 0.0 or val > 0.0:
                if do_clamp:
                    return 0
                _coord_error(field_name, "is out of the 1-pixel frame extent")
            return 0
        if val < 0.0 or val > float(max_value):
            if do_clamp:
                val = max(0.0, min(float(max_value), val))
            else:
                _coord_error(field_name, f"={value!r} is out of pixel range [0, {max_value}]")
        return int(round(val * 1000.0 / float(max_value)))

    raise ProtocolError(UNSUPPORTED_PROFILE, f"Unsupported coord_space {coord_space!r}")


def _convert_delta_coord(
    value: Any,
    field_name: str,
    coord_space: str,
    extent: int | None,
    do_clamp: bool,
) -> int:
    if coord_space in ("norm1000", "grid100"):
        if not _is_int(value):
            _coord_error(field_name, "must be a strict integer delta")
        if value < -1000 or value > 1000:
            if do_clamp:
                return max(-1000, min(1000, value))
            _coord_error(field_name, f"={value} is out of delta range [-1000, 1000]")
        return value

    if coord_space == "unit_float":
        if not _is_number(value):
            _coord_error(field_name, "must be a finite delta number")
        val = float(value)
        if not math.isfinite(val):
            _coord_error(field_name, "must be a finite delta number")
        if val < -1.0 or val > 1.0:
            if do_clamp:
                val = max(-1.0, min(1.0, val))
            else:
                _coord_error(field_name, f"={value!r} is out of unit_float delta range [-1.0, 1.0]")
        return int(round(val * 1000.0))

    if coord_space == "pixel":
        if extent is None:
            raise ProtocolError(FRAME_MISMATCH, "pixel coord_space requires a frame")
        if not _is_number(value):
            _coord_error(field_name, "must be a finite delta number")
        val = float(value)
        if not math.isfinite(val):
            _coord_error(field_name, "must be a finite delta number")
        max_value = int(extent) - 1
        if max_value <= 0:
            if val != 0.0:
                if do_clamp:
                    return 0
                _coord_error(field_name, "is out of the 1-pixel frame extent")
            return 0
        if val < -float(max_value) or val > float(max_value):
            if do_clamp:
                val = max(-float(max_value), min(float(max_value), val))
            else:
                _coord_error(field_name, f"={value!r} is out of pixel delta range [{-max_value}, {max_value}]")
        delta = int(round(val * 1000.0 / float(max_value)))
        if delta < -1000 or delta > 1000:
            if do_clamp:
                delta = max(-1000, min(1000, delta))
            else:
                _coord_error(field_name, f"={value!r} converts to out-of-range delta {delta}")
        return delta

    raise ProtocolError(UNSUPPORTED_PROFILE, f"Unsupported coord_space {coord_space!r}")


def _convert_points_field(
    value: Any,
    field_name: str,
    coord_space: str,
    frame: dict[str, int] | None,
    do_clamp: bool,
) -> Any:
    if not isinstance(value, (list, tuple)):
        return value
    width = frame["width"] if (coord_space == "pixel" and frame is not None) else None
    height = frame["height"] if (coord_space == "pixel" and frame is not None) else None
    out: list[Any] = []
    for idx, point in enumerate(value):
        if isinstance(point, (list, tuple)) and len(point) == 2:
            x = _convert_abs_coord(point[0], f"{field_name}[{idx}].x", coord_space, width, do_clamp)
            y = _convert_abs_coord(point[1], f"{field_name}[{idx}].y", coord_space, height, do_clamp)
            out.append([x, y])
        else:
            out.append(point)
    return out


def canonicalize_model_action_keys(action: Any) -> Any:
    """Normalize key-chord aliases in model output before strict v3 validation.

    Wire actions stay strict (``validate_canonical_key_chord``). Model outputs
    are normalized here because models often spell familiar chords as
    ``win+r``/``return``; this is syntax normalization, not a task rule.
    """
    if (
        isinstance(action, dict)
        and action.get("type") in {"key", "key_down", "key_up"}
        and action.get("keys") is not None
    ):
        out = dict(action)
        out["keys"] = canonicalize_key_chord(out["keys"])
        return out
    return action


def canonicalize_action_v2(
    raw_action: Any,
    profile: Any,
    *,
    frame: Any = None,
    clamp_policy: Any = None,
) -> dict[str, Any]:
    """Strictly canonicalize one model action into ``openskydive.actions.v3`` norm1000.

    The action is interpreted in the profile's declared ``coord_space``.
    Coordinate type/range problems raise ``coordinate_out_of_range``; other
    field problems raise ``invalid_action`` / ``unsupported_action``.
    """
    if not isinstance(raw_action, dict):
        raise ProtocolError(INVALID_ACTION, "action must be a JSON object")
    if not isinstance(profile, dict):
        raise ProtocolError(MALFORMED_OUTPUT, "profile must be a JSON object")
    _check_profile_protocol(profile)

    coord_space = profile.get("coord_space")
    if coord_space not in SUPPORTED_COORD_SPACES:
        raise ProtocolError(UNSUPPORTED_PROFILE, f"Unsupported coord_space {coord_space!r}")

    if "supported_action_types" in profile:
        raw_supported = profile["supported_action_types"]
        if not isinstance(raw_supported, (list, tuple, set)) or not raw_supported:
            raise ProtocolError(UNSUPPORTED_PROFILE, "profile 'supported_action_types' must be a non-empty collection")
        supported_types = set(raw_supported)
    else:
        supported_types = set(CANONICAL_ACTION_TYPES)

    policy = _resolve_clamp_policy(profile, clamp_policy)
    do_clamp = policy == "clamp"
    allow_aliases = bool(profile.get("allow_legacy_aliases", False))

    action = dict(raw_action)
    raw_type = action.get("type")
    if not isinstance(raw_type, str) or not raw_type:
        raise ProtocolError(INVALID_ACTION, "action missing required string field 'type'")

    resolved_type = raw_type
    if allow_aliases:
        resolved_type = _LEGACY_ACTION_TYPE_ALIASES.get(resolved_type, resolved_type)
    if resolved_type not in CANONICAL_ACTION_SET:
        raise ProtocolError(UNSUPPORTED_ACTION, f"Unsupported action type '{raw_type}'")
    if resolved_type not in supported_types:
        raise ProtocolError(
            UNSUPPORTED_ACTION,
            f"Action type '{resolved_type}' is not declared in the negotiated profile",
        )
    action["type"] = resolved_type

    if allow_aliases:
        if resolved_type == "annotate":
            shape = action.get("shape")
            if isinstance(shape, str) and shape in _LEGACY_ANNOTATE_SHAPE_ALIASES:
                action["shape"] = _LEGACY_ANNOTATE_SHAPE_ALIASES[shape]
        tool = action.get("tool")
        if isinstance(tool, str) and tool in _LEGACY_TOOL_ALIASES:
            action["tool"] = _LEGACY_TOOL_ALIASES[tool]
        if resolved_type in {"key", "key_down", "key_up"} and action.get("keys") is not None:
            action["keys"] = canonicalize_key_chord(action["keys"])

    pixel_frame = _resolve_pixel_frame(profile, frame) if coord_space == "pixel" else None
    width = pixel_frame["width"] if pixel_frame is not None else None
    height = pixel_frame["height"] if pixel_frame is not None else None

    def conv_abs(value: Any, field_name: str, axis: str) -> int:
        extent = None
        if coord_space == "pixel":
            extent = width if axis == "x" else height
        return _convert_abs_coord(value, field_name, coord_space, extent, do_clamp)

    def conv_radius(value: Any, field_name: str) -> int:
        extent = width if coord_space == "pixel" else None
        return _convert_abs_coord(value, field_name, coord_space, extent, do_clamp)

    def conv_delta(value: Any, field_name: str, axis: str) -> int:
        extent = None
        if coord_space == "pixel":
            extent = width if axis == "x" else height
        return _convert_delta_coord(value, field_name, coord_space, extent, do_clamp)

    if resolved_type in _XY_ACTIONS:
        for field_name, axis in (("x", "x"), ("y", "y")):
            if field_name in action and action[field_name] is not None:
                action[field_name] = conv_abs(action[field_name], field_name, axis)

    if resolved_type in {"drag", "annotate"}:
        for field_name, axis in (("to_x", "x"), ("to_y", "y")):
            if field_name in action and action[field_name] is not None:
                action[field_name] = conv_abs(action[field_name], field_name, axis)

    if resolved_type == "move":
        if "dx" in action and action["dx"] is not None:
            action["dx"] = conv_delta(action["dx"], "dx", "x")
        if "dy" in action and action["dy"] is not None:
            action["dy"] = conv_delta(action["dy"], "dy", "y")

    if resolved_type == "drag" and "path" in action and action["path"] is not None:
        action["path"] = _convert_points_field(action["path"], "path", coord_space, pixel_frame, do_clamp)

    if resolved_type == "annotate":
        if "radius" in action and action["radius"] is not None:
            action["radius"] = conv_radius(action["radius"], "radius")
        if "points" in action and action["points"] is not None:
            action["points"] = _convert_points_field(action["points"], "points", coord_space, pixel_frame, do_clamp)

    if resolved_type in {"ink", "append"} and "points" in action and action["points"] is not None:
        action["points"] = _convert_points_field(action["points"], "points", coord_space, pixel_frame, do_clamp)

    return validate_v3_action(action)


def _validate_confidence_value(value: Any) -> float:
    if not _is_number(value):
        raise ProtocolError(INVALID_CONFIDENCE, "confidence must be a finite number in [0, 100]")
    val = float(value)
    if not math.isfinite(val) or val < 0.0 or val > 100.0:
        raise ProtocolError(INVALID_CONFIDENCE, "confidence must be a finite number in [0, 100]")
    return val


def _check_confidence_acceptance(profile: dict[str, Any], confidence: float | None) -> None:
    if confidence is not None and profile.get("accept_confidence") is False:
        raise ProtocolError(MALFORMED_OUTPUT, "confidence was not accepted by the negotiated profile")


def _resolve_parse_profile(profile: Any) -> tuple[str, str, int]:
    if not isinstance(profile, dict):
        raise ProtocolError(MALFORMED_OUTPUT, "profile must be a JSON object")
    _check_profile_protocol(profile)
    fmt = profile.get("format")
    if fmt not in SUPPORTED_FORMATS:
        raise ProtocolError(UNSUPPORTED_PROFILE, f"Unsupported output format {fmt!r}")
    coord_space = profile.get("coord_space")
    if coord_space not in SUPPORTED_COORD_SPACES:
        raise ProtocolError(UNSUPPORTED_PROFILE, f"Unsupported coord_space {coord_space!r}")
    max_actions = profile.get("max_actions", DEFAULT_MAX_ACTIONS)
    if not _is_int(max_actions) or not 1 <= max_actions <= MAX_ACTIONS_LIMIT:
        raise ProtocolError(
            MALFORMED_OUTPUT,
            f"profile 'max_actions' must be an integer in 1..{MAX_ACTIONS_LIMIT}",
        )
    return fmt, coord_space, max_actions


def _json_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            if key == "confidence":
                raise ProtocolError(INVALID_CONFIDENCE, "response must contain at most one confidence scalar")
            raise ProtocolError(MALFORMED_OUTPUT, f"Duplicate JSON key {key!r}")
        out[key] = value
    return out


def _parse_json_response(
    response: Any,
    profile: dict[str, Any],
    coord_space: str,
    max_actions: int,
    frame: dict[str, int] | None,
    clamp_policy: str,
) -> CanonicalResponse:
    if isinstance(response, dict):
        data = response
    elif isinstance(response, str):
        try:
            data = json.loads(response, object_pairs_hook=_json_object_pairs_hook)
        except ProtocolError:
            raise
        except (ValueError, TypeError, RecursionError) as exc:
            raise ProtocolError(MALFORMED_OUTPUT, f"Invalid JSON model response: {exc}") from exc
    else:
        raise ProtocolError(MALFORMED_OUTPUT, "JSON model response must be a string or an object")
    if not isinstance(data, dict):
        raise ProtocolError(MALFORMED_OUTPUT, "JSON model response must be a JSON object")

    if "confidences" in data:
        raise ProtocolError(
            INVALID_CONFIDENCE,
            "per-action 'confidences' is not supported; use one response-level 'confidence'",
        )

    allowed_keys = {"schema", "thought", "message", "action", "actions", "confidence", "coord_space"}
    unknown = [
        key
        for key in data
        if not (isinstance(key, str) and (key in allowed_keys or key.startswith("x_")))
    ]
    if unknown:
        raise ProtocolError(
            MALFORMED_OUTPUT,
            f"Unknown JSON response field(s): {', '.join(sorted(map(str, unknown)))}",
        )

    if "schema" in data and data["schema"] != MODEL_OUTPUT_PROTOCOL:
        raise ProtocolError(
            MALFORMED_OUTPUT,
            f"Response schema {data.get('schema')!r} does not match {MODEL_OUTPUT_PROTOCOL}",
        )
    if "coord_space" in data and data["coord_space"] != coord_space:
        raise ProtocolError(
            AMBIGUOUS_COORD_SPACE,
            f"Response coord_space {data.get('coord_space')!r} contradicts negotiated profile {coord_space!r}",
        )

    def optional_text(field_name: str) -> str:
        if field_name not in data:
            return ""
        value = data[field_name]
        if not isinstance(value, str):
            raise ProtocolError(MALFORMED_OUTPUT, f"Response '{field_name}' must be a string")
        return value

    thought = optional_text("thought")
    message = optional_text("message")

    confidence: float | None = None
    if "confidence" in data:
        confidence = _validate_confidence_value(data["confidence"])
        _check_confidence_acceptance(profile, confidence)

    has_action = "action" in data
    has_actions = "actions" in data
    if has_action == has_actions:
        raise ProtocolError(MALFORMED_OUTPUT, "JSON response must contain exactly one of 'action' or 'actions'")

    if has_action:
        raw_action = data["action"]
        if not isinstance(raw_action, dict):
            raise ProtocolError(MALFORMED_OUTPUT, "Response 'action' must be an object")
        raw_actions = [raw_action]
    else:
        raw_actions = data["actions"]
        if not isinstance(raw_actions, list):
            raise ProtocolError(MALFORMED_OUTPUT, "Response 'actions' must be a list")
        if not raw_actions:
            raise ProtocolError(MALFORMED_OUTPUT, "Response 'actions' must be non-empty")
        if len(raw_actions) > max_actions or len(raw_actions) > MAX_ACTIONS_LIMIT:
            raise ProtocolError(
                TOO_MANY_ACTIONS,
                f"Response contains {len(raw_actions)} actions; negotiated max_actions is {max_actions}",
            )
        for idx, item in enumerate(raw_actions):
            if not isinstance(item, dict):
                raise ProtocolError(MALFORMED_OUTPUT, f"Response 'actions[{idx}]' must be an object")

    actions = [
        canonicalize_action_v2(
            canonicalize_model_action_keys(action), profile, frame=frame, clamp_policy=clamp_policy
        )
        for action in raw_actions
    ]
    return CanonicalResponse(
        actions=actions,
        confidence=confidence,
        thought=thought,
        message=message,
        format="json",
        model_protocol=MODEL_OUTPUT_PROTOCOL,
    )


def _is_compact_option(token: str) -> bool:
    return "=" in token and not token.startswith("=")


def _parse_compact_number(token: str, field_name: str, coord_space: str, *, strict_integer: bool) -> int | float:
    if strict_integer:
        if _COMPACT_INT_TOKEN_RE.fullmatch(token):
            return int(token)
        try:
            float(token)
        except (TypeError, ValueError) as exc:
            raise ProtocolError(
                MALFORMED_OUTPUT,
                f"Expected a numeric token for coordinate '{field_name}', got {token!r}",
            ) from exc
        _coord_error(field_name, f"must be a strict integer token, got {token!r}")
    try:
        value = float(token)
    except (TypeError, ValueError) as exc:
        raise ProtocolError(
            MALFORMED_OUTPUT,
            f"Expected a numeric token for coordinate '{field_name}', got {token!r}",
        ) from exc
    if not math.isfinite(value):
        _coord_error(field_name, f"must be a finite number, got {token!r}")
    return value


def _transform_compact_command(
    cmd_text: str,
    coord_space: str,
    frame: dict[str, int] | None,
    do_clamp: bool,
) -> str | None:
    tokens = [m.group(0) for m in re.finditer(r"\S+", cmd_text)]
    if not tokens:
        return None
    head = tokens[0].lower().rstrip(":")
    cmd = _COMPACT_COMMAND_ALIASES.get(head)
    if cmd is None:
        return None

    new_tokens = list(tokens)
    changed = False

    def set_token(index: int, value: str) -> None:
        nonlocal changed
        if new_tokens[index] != value:
            new_tokens[index] = value
            changed = True

    def extent_for(axis: str) -> int | None:
        if coord_space != "pixel":
            return None
        if frame is None:
            raise ProtocolError(FRAME_MISMATCH, "pixel coord_space requires a frame")
        return frame["width"] if axis == "x" else frame["height"]

    strict_integer = coord_space in ("norm1000", "grid100")

    def abs_token(token: str, field_name: str, axis: str) -> str:
        value = _parse_compact_number(token, field_name, coord_space, strict_integer=strict_integer)
        return str(_convert_abs_coord(value, field_name, coord_space, extent_for(axis), do_clamp))

    def radius_token(token: str, field_name: str) -> str:
        value = _parse_compact_number(token, field_name, coord_space, strict_integer=strict_integer)
        return str(_convert_abs_coord(value, field_name, coord_space, extent_for("x"), do_clamp))

    def delta_token(token: str, field_name: str, axis: str) -> str:
        value = _parse_compact_number(token, field_name, coord_space, strict_integer=strict_integer)
        delta = _convert_delta_coord(value, field_name, coord_space, extent_for(axis), do_clamp)
        return f"+{delta}" if delta >= 0 else str(delta)

    def convert_point_tokens(indices: list[int], field_name: str) -> None:
        pos = 0
        point_no = 0
        while pos < len(indices):
            idx = indices[pos]
            token = tokens[idx]
            if "," in token:
                left, _, right = token.partition(",")
                nx = abs_token(left, f"{field_name}[{point_no}].x", "x")
                ny = abs_token(right, f"{field_name}[{point_no}].y", "y")
                set_token(idx, f"{nx},{ny}")
                pos += 1
            else:
                if pos + 1 >= len(indices):
                    break
                idx2 = indices[pos + 1]
                nx = abs_token(token, f"{field_name}[{point_no}].x", "x")
                ny = abs_token(tokens[idx2], f"{field_name}[{point_no}].y", "y")
                set_token(idx, nx)
                set_token(idx2, ny)
                pos += 2
            point_no += 1

    def convert_radius_options(start_index: int) -> None:
        for idx in range(start_index, len(tokens)):
            token = tokens[idx]
            if not _is_compact_option(token):
                continue
            key, _, value = token.partition("=")
            if key.strip() == "radius":
                set_token(idx, f"radius={radius_token(value, 'annotate.radius')}")

    if cmd in {"click", "double_click", "right_click", "middle_click"}:
        if len(tokens) < 3:
            return None
        set_token(1, abs_token(tokens[1], f"{cmd}.x", "x"))
        set_token(2, abs_token(tokens[2], f"{cmd}.y", "y"))

    elif cmd == "move":
        coord_indices = [i for i in range(1, len(tokens)) if not _is_compact_option(tokens[i])]
        if len(coord_indices) != 2:
            return None
        i, j = coord_indices
        if tokens[i].startswith(("+", "-")):
            set_token(i, delta_token(tokens[i], "move.dx", "x"))
            set_token(j, delta_token(tokens[j], "move.dy", "y"))
        else:
            set_token(i, abs_token(tokens[i], "move.x", "x"))
            set_token(j, abs_token(tokens[j], "move.y", "y"))

    elif cmd == "drag":
        if len(tokens) < 5:
            return None
        for idx, field_name, axis in (
            (1, "drag.x", "x"),
            (2, "drag.y", "y"),
            (3, "drag.to_x", "x"),
            (4, "drag.to_y", "y"),
        ):
            set_token(idx, abs_token(tokens[idx], field_name, axis))

    elif cmd == "mouse_down":
        rem = [i for i in range(1, len(tokens)) if not _is_compact_option(tokens[i])]
        if len(rem) == 2:
            set_token(rem[0], abs_token(tokens[rem[0]], "mouse_down.x", "x"))
            set_token(rem[1], abs_token(tokens[rem[1]], "mouse_down.y", "y"))
        else:
            return None

    elif cmd == "scroll":
        if len(tokens) < 2:
            return None
        if tokens[1].lower() == "px":
            for idx in range(2, len(tokens)):
                token = tokens[idx]
                if not _is_compact_option(token):
                    continue
                key, _, value = token.partition("=")
                key_name = key.strip()
                if key_name in {"x", "y"}:
                    set_token(idx, f"{key_name}={abs_token(value, f'scroll.{key_name}', key_name)}")
        else:
            coord_indices = []
            for idx in range(2, len(tokens)):
                low = tokens[idx].lower()
                if low.startswith("axis=") or low.startswith("fingers=") or "=" in low:
                    continue
                coord_indices.append(idx)
            if len(coord_indices) == 2:
                set_token(coord_indices[0], abs_token(tokens[coord_indices[0]], "scroll.x", "x"))
                set_token(coord_indices[1], abs_token(tokens[coord_indices[1]], "scroll.y", "y"))
            else:
                return None

    elif cmd == "annotate":
        if len(tokens) < 6:
            return None
        sentinel = {"-1", "none", "null"}
        for idx, field_name, axis in (
            (2, "annotate.x", "x"),
            (3, "annotate.y", "y"),
            (4, "annotate.to_x", "x"),
            (5, "annotate.to_y", "y"),
        ):
            if tokens[idx] in sentinel:
                continue
            set_token(idx, abs_token(tokens[idx], field_name, axis))
        convert_radius_options(6)

    elif cmd in {"box", "line", "platter"}:
        rem = [i for i in range(1, len(tokens)) if not _is_compact_option(tokens[i])]
        if len(rem) < 4:
            return None
        for idx, field_name, axis in (
            (rem[0], "annotate.x", "x"),
            (rem[1], "annotate.y", "y"),
            (rem[2], "annotate.to_x", "x"),
            (rem[3], "annotate.to_y", "y"),
        ):
            set_token(idx, abs_token(tokens[idx], field_name, axis))
        convert_radius_options(1)

    elif cmd == "circle":
        rem = [i for i in range(1, len(tokens)) if not _is_compact_option(tokens[i])]
        if len(rem) < 3:
            return None
        set_token(rem[0], abs_token(tokens[rem[0]], "annotate.x", "x"))
        set_token(rem[1], abs_token(tokens[rem[1]], "annotate.y", "y"))
        set_token(rem[2], radius_token(tokens[rem[2]], "annotate.radius"))
        convert_radius_options(1)

    elif cmd == "arc":
        rem = [i for i in range(1, len(tokens)) if not _is_compact_option(tokens[i])]
        if len(rem) < 5:
            return None
        set_token(rem[0], abs_token(tokens[rem[0]], "annotate.x", "x"))
        set_token(rem[1], abs_token(tokens[rem[1]], "annotate.y", "y"))
        set_token(rem[2], radius_token(tokens[rem[2]], "annotate.radius"))
        convert_radius_options(1)

    elif cmd == "polyline":
        rem = [i for i in range(1, len(tokens)) if not _is_compact_option(tokens[i])]
        if not rem:
            return None
        convert_point_tokens(rem, "annotate.points")
        convert_radius_options(1)

    elif cmd == "label":
        rem = [i for i in range(1, len(tokens)) if not _is_compact_option(tokens[i])]
        if len(rem) < 3:
            return None
        set_token(rem[0], abs_token(tokens[rem[0]], "annotate.x", "x"))
        set_token(rem[1], abs_token(tokens[rem[1]], "annotate.y", "y"))
        convert_radius_options(1)

    elif cmd in {"pen", "pen2", "pen3", "pen4", "pen5", "pen6", "pen7", "eraser"}:
        rem = [i for i in range(1, len(tokens)) if not _is_compact_option(tokens[i])]
        if not rem:
            return None
        convert_point_tokens(rem, "ink.points")

    elif cmd == "selection":
        if len(tokens) < 2:
            return None
        op = tokens[1].lower()
        if op == "select":
            rem = [i for i in range(2, len(tokens)) if not _is_compact_option(tokens[i])]
            if not rem:
                return None
            convert_point_tokens(rem, "ink.points")
        else:
            rem = [i for i in range(2, len(tokens)) if not _is_compact_option(tokens[i])]
            if len(rem) == 2:
                set_token(rem[0], abs_token(tokens[rem[0]], "ink.x", "x"))
                set_token(rem[1], abs_token(tokens[rem[1]], "ink.y", "y"))
            elif rem:
                return None

    elif cmd == "bg":
        if len(tokens) < 2:
            return None
        if tokens[1].lower() == "move":
            rem = [i for i in range(2, len(tokens)) if not _is_compact_option(tokens[i])]
            if len(rem) == 2:
                set_token(rem[0], abs_token(tokens[rem[0]], "ink.x", "x"))
                set_token(rem[1], abs_token(tokens[rem[1]], "ink.y", "y"))
            else:
                return None

    elif cmd == "text1":
        first_rem = 1
        while first_rem < len(tokens) and _is_compact_option(tokens[first_rem]):
            first_rem += 1
        if first_rem >= len(tokens):
            return None
        if "," in tokens[first_rem] and ":" in " ".join(tokens[first_rem:]):
            combined = " ".join(tokens[first_rem:])
            xy, _, text = combined.partition(":")
            x_str, _, y_str = xy.partition(",")
            nx = abs_token(x_str, "ink.x", "x")
            ny = abs_token(y_str, "ink.y", "y")
            return " ".join(tokens[:first_rem] + [f"{nx},{ny}:{text}"])
        if len(tokens) - first_rem < 3:
            return None
        set_token(first_rem, abs_token(tokens[first_rem], "ink.x", "x"))
        set_token(first_rem + 1, abs_token(tokens[first_rem + 1], "ink.y", "y"))

    elif cmd in {"ink_move", "ink_down", "ink_up"}:
        rem = [i for i in range(1, len(tokens)) if not _is_compact_option(tokens[i])]
        if len(rem) == 2:
            set_token(rem[0], abs_token(tokens[rem[0]], f"{cmd}.x", "x"))
            set_token(rem[1], abs_token(tokens[rem[1]], f"{cmd}.y", "y"))
        else:
            return None

    elif cmd == "hold":
        rem = [i for i in range(2, len(tokens)) if not _is_compact_option(tokens[i])]
        if len(rem) == 2:
            set_token(rem[0], abs_token(tokens[rem[0]], "hold.x", "x"))
            set_token(rem[1], abs_token(tokens[rem[1]], "hold.y", "y"))
        else:
            return None

    elif cmd == "append":
        rem = [i for i in range(1, len(tokens)) if not _is_compact_option(tokens[i])]
        if not rem:
            return None
        convert_point_tokens(rem, "append.points")

    elif cmd == "ink":
        if len(tokens) < 2:
            return None
        rem = [i for i in range(2, len(tokens)) if not _is_compact_option(tokens[i])]
        if not rem:
            return None
        convert_point_tokens(rem, "ink.points")

    elif cmd == "review":
        rem = [i for i in range(1, len(tokens)) if not _is_compact_option(tokens[i])]
        if len(rem) == 2:
            set_token(rem[0], abs_token(tokens[rem[0]], "review.x", "x"))
            set_token(rem[1], abs_token(tokens[rem[1]], "review.y", "y"))
        else:
            return None

    elif cmd == "confirm":
        if len(tokens) < 4:
            return None
        set_token(1, abs_token(tokens[1], "confirm.x", "x"))
        set_token(2, abs_token(tokens[2], "confirm.y", "y"))

    if not changed:
        return None
    return " ".join(new_tokens)


def _preprocess_compact_line(
    line: str,
    coord_space: str,
    frame: dict[str, int] | None,
    do_clamp: bool,
) -> str:
    stripped = line.strip()
    if not stripped:
        return line
    if stripped.startswith("{") and coord_space != "norm1000":
        raise ProtocolError(
            MALFORMED_OUTPUT,
            "JSON fallback lines are not allowed in compact output with non-norm1000 coordinates",
        )
    low = stripped.lower()
    if low.startswith(("#", "think:", "thought:", "//")):
        return line
    fence_prefix = ""
    if low.startswith("```"):
        # Support a fenced block whose opening fence and first command share a line.
        fence = re.match(r"(\s*```[A-Za-z0-9_-]*[ \t]+)(\S.*)", line, re.S)
        if not fence:
            return line
        fence_prefix, content = fence.group(1), fence.group(2)
        stripped = content.strip()
        if not stripped:
            return line
        low = stripped.lower()
        if low.startswith(("#", "think:", "thought:", "//")):
            return line
    match = _COMPACT_CONF_SUFFIX_RE.search(stripped)
    if match is not None:
        cmd_text = stripped[: match.start()].rstrip()
        suffix = stripped[match.start() :]
    else:
        cmd_text = stripped
        suffix = ""
    if not cmd_text:
        return line
    new_cmd = _transform_compact_command(cmd_text, coord_space, frame, do_clamp)
    if new_cmd is None:
        return line
    return fence_prefix + new_cmd + suffix


def _preprocess_compact_text(
    text: str,
    coord_space: str,
    frame: dict[str, int] | None,
    do_clamp: bool,
) -> str:
    lines = [_preprocess_compact_line(line, coord_space, frame, do_clamp) for line in text.splitlines()]
    return "\n".join(lines)


def _extract_compact_thought(text: str) -> str:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[A-Za-z0-9_-]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped)
    for line in stripped.splitlines():
        current = line.strip()
        if not current:
            continue
        low = current.lower()
        if low.startswith(("#", "//")):
            continue
        if low.startswith("think:"):
            return current.split(":", 1)[1].strip()
        if low.startswith("thought:"):
            return current.split(":", 1)[1].strip()
        return ""
    return ""


def _parse_compact_response(
    response: Any,
    profile: dict[str, Any],
    coord_space: str,
    max_actions: int,
    frame: dict[str, int] | None,
    clamp_policy: str,
) -> CanonicalResponse:
    if not isinstance(response, str):
        raise ProtocolError(MALFORMED_OUTPUT, "compact model response must be a string")
    thought = _extract_compact_thought(response)
    processed = _preprocess_compact_text(response, coord_space, frame, clamp_policy == "clamp")
    try:
        plans = parse_compact_plans_v2(processed, None, None)
    except (ActionError, OverflowError) as exc:
        message = str(exc)
        if "confidence" in message.lower():
            raise ProtocolError(INVALID_CONFIDENCE, message) from exc
        raise ProtocolError(MALFORMED_OUTPUT, message) from exc
    if not plans:
        raise ProtocolError(MALFORMED_OUTPUT, "compact response did not contain an action")
    if len(plans) > max_actions or len(plans) > MAX_ACTIONS_LIMIT:
        raise ProtocolError(
            TOO_MANY_ACTIONS,
            f"Compact response contains {len(plans)} actions; negotiated max_actions is {max_actions}",
        )
    confidence = plans[0].confidence
    _check_confidence_acceptance(profile, confidence)
    norm_profile = dict(profile)
    norm_profile["coord_space"] = "norm1000"
    norm_profile.pop("frame", None)
    actions = [
        canonicalize_action_v2(
            canonicalize_model_action_keys(plan.action.to_dict()), norm_profile, clamp_policy=clamp_policy
        )
        for plan in plans
    ]
    return CanonicalResponse(
        actions=actions,
        confidence=confidence,
        thought=thought,
        message="",
        format="compact",
        model_protocol=MODEL_OUTPUT_PROTOCOL,
    )


def _split_token_confidence(tokens: list[str]) -> tuple[list[str], float | None]:
    positions = [idx for idx, token in enumerate(tokens) if token == "<|conf|>"]
    if not positions:
        return tokens, None
    if len(positions) > 1:
        raise ProtocolError(INVALID_CONFIDENCE, "Only one response-level confidence scalar is allowed")
    idx = positions[0]
    prefix = tokens[:idx]
    suffix = tokens[idx:]
    body = suffix[1:]
    if body and body[-1] == "<|text_end|>":
        body_without_end = body[:-1]
    else:
        body_without_end = body
    for token in body_without_end:
        if token.startswith("<|") and token.endswith("|>"):
            raise ProtocolError(
                MALFORMED_OUTPUT,
                "Confidence extension must be the final token sequence at the end of the response",
            )
    try:
        confidence = parse_confidence_tokens(suffix)
    except ActionError as exc:
        raise ProtocolError(INVALID_CONFIDENCE, str(exc)) from exc
    if confidence is None:
        raise ProtocolError(INVALID_CONFIDENCE, "Missing confidence payload")
    return prefix, float(confidence)


def _decode_token_actions(tokens: list[str], max_actions: int) -> list[Any]:
    if not tokens:
        raise ProtocolError(MALFORMED_OUTPUT, "Empty action token sequence")
    has_bos = "<|chunk_bos|>" in tokens
    has_eos = "<|chunk_eos|>" in tokens
    if has_bos or has_eos:
        if tokens[0] != "<|chunk_bos|>" or tokens[-1] != "<|chunk_eos|>":
            raise ProtocolError(
                MALFORMED_OUTPUT,
                "Action chunk must start with <|chunk_bos|> and end with <|chunk_eos|>",
            )
        body = tokens[1:-1]
        if not body:
            raise ProtocolError(MALFORMED_OUTPUT, "Action chunk is empty")
        if "<|chunk_bos|>" in body or "<|chunk_eos|>" in body:
            raise ProtocolError(MALFORMED_OUTPUT, "Nested action chunk framing is not allowed")
        groups: list[list[str]] = []
        current: list[str] = []
        for token in body:
            if token == "<|act_sep|>":
                if not current:
                    raise ProtocolError(MALFORMED_OUTPUT, "Action chunk contains an empty action group")
                groups.append(current)
                current = []
            else:
                current.append(token)
        if not current:
            raise ProtocolError(MALFORMED_OUTPUT, "Action chunk contains an empty action group")
        groups.append(current)
        if len(groups) > max_actions or len(groups) > MAX_ACTIONS_LIMIT:
            raise ProtocolError(
                TOO_MANY_ACTIONS,
                f"Action chunk contains {len(groups)} actions; negotiated max_actions is {max_actions}",
            )
        try:
            actions = decode_chunk_v2(tokens, COORD_BINS, COORD_BINS)
        except ActionError as exc:
            raise ProtocolError(MALFORMED_OUTPUT, str(exc)) from exc
        if len(actions) != len(groups):
            raise ProtocolError(MALFORMED_OUTPUT, "Action chunk token grouping mismatch")
        return actions

    if "<|act_sep|>" in tokens:
        raise ProtocolError(MALFORMED_OUTPUT, "<|act_sep|> requires <|chunk_bos|>/<|chunk_eos|> framing")
    try:
        actions = [decode_action_v2(tokens, COORD_BINS, COORD_BINS)]
    except ActionError as exc:
        raise ProtocolError(MALFORMED_OUTPUT, str(exc)) from exc
    if len(actions) > max_actions or len(actions) > MAX_ACTIONS_LIMIT:
        raise ProtocolError(TOO_MANY_ACTIONS, "Action token response exceeds negotiated max_actions")
    return actions


def _parse_tokens_response(
    response: Any,
    profile: dict[str, Any],
    coord_space: str,
    max_actions: int,
    frame: dict[str, int] | None,
    clamp_policy: str,
) -> CanonicalResponse:
    if isinstance(response, str):
        tokens = response.split()
    elif isinstance(response, (list, tuple)):
        tokens = []
        for idx, token in enumerate(response):
            if not isinstance(token, str):
                raise ProtocolError(MALFORMED_OUTPUT, f"action_tokens[{idx}] must be a string")
            tokens.append(token)
    else:
        raise ProtocolError(MALFORMED_OUTPUT, "action_tokens response must be a string or list of tokens")

    tokens, confidence = _split_token_confidence(tokens)
    _check_confidence_acceptance(profile, confidence)
    decoded = _decode_token_actions(tokens, max_actions)
    norm_profile = dict(profile)
    norm_profile["coord_space"] = "norm1000"
    norm_profile.pop("frame", None)
    actions = [
        canonicalize_action_v2(
            canonicalize_model_action_keys(action.to_dict()), norm_profile, clamp_policy=clamp_policy
        )
        for action in decoded
    ]
    return CanonicalResponse(
        actions=actions,
        confidence=confidence,
        thought="",
        message="",
        format="action_tokens",
        model_protocol=MODEL_OUTPUT_PROTOCOL,
    )


def parse_response_v2(
    response: Any,
    profile: Any,
    *,
    frame: Any = None,
    clamp_policy: Any = None,
) -> CanonicalResponse:
    """Parse and canonicalize one model response according to a v2 profile.

    Supports ``json``, ``compact`` and ``action_tokens`` response formats.  The
    entire response is validated before any action is returned.
    """
    fmt, coord_space, max_actions = _resolve_parse_profile(profile)
    resolved_policy = _resolve_clamp_policy(profile, clamp_policy)
    effective_frame = None
    if coord_space == "pixel":
        effective_frame = _resolve_pixel_frame(profile, frame)

    if fmt == "json":
        return _parse_json_response(response, profile, coord_space, max_actions, effective_frame, resolved_policy)
    if fmt == "compact":
        return _parse_compact_response(response, profile, coord_space, max_actions, effective_frame, resolved_policy)
    if fmt == "action_tokens":
        return _parse_tokens_response(response, profile, coord_space, max_actions, effective_frame, resolved_policy)
    raise ProtocolError(UNSUPPORTED_PROFILE, f"Unsupported output format {fmt!r}")


_BENIGN_EXTRA_MODEL_FIELDS = frozenset({"reasoning", "explanation", "thought", "observation", "description"})
_NORM_COORD_FIELDS = frozenset({"x", "y", "to_x", "to_y"})


def extract_json_object(text: str) -> str | None:
    """Strip markdown fences/trailing commas and return the first balanced JSON object."""
    from ..actions import _strip_trailing_commas

    if not isinstance(text, str) or not text.strip():
        return None
    cleaned = text.strip()

    def _first_balanced(src: str) -> str | None:
        start = src.find("{")
        if start < 0:
            return None
        depth = 0
        in_str = False
        escaped = False
        for idx in range(start, len(src)):
            ch = src[idx]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return _strip_trailing_commas(src[start : idx + 1])
        return None

    if cleaned.startswith("{"):
        direct = _first_balanced(cleaned)
        if direct is not None:
            return direct
    fence = re.search(r"```(?:json)?\s*(.*?)```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    return _first_balanced(cleaned)


def sanitize_model_action(raw: dict[str, Any], *, clamp_boundary: bool = True) -> dict[str, Any]:
    """Tolerant adapter-boundary cleanup before strict wire ``validate_v3_action``.

    When ``clamp_boundary`` is True (used for raw model decoders such as
    TLive-Omni), integer coordinates within ``[-5, 0)`` or ``(1000, 1005]`` are
    clamped to ``0`` / ``1000``. Normalized gateway adapters pass
    ``clamp_boundary=False`` so out-of-range values fail closed.
    """
    if not isinstance(raw, dict):
        raise ProtocolError(INVALID_ACTION, "Model action must be a JSON object")
    out: dict[str, Any] = {}
    for key, val in raw.items():
        if val is None or key in _BENIGN_EXTRA_MODEL_FIELDS:
            continue
        if key in _NORM_COORD_FIELDS and isinstance(val, (int, float)) and not isinstance(val, bool):
            if not math.isfinite(val):
                raise ProtocolError(INVALID_ACTION, f"Coordinate {key!r} must be finite")
            if clamp_boundary:
                ival = int(round(val))
                if -5 <= ival < 0:
                    ival = 0
                elif 1000 < ival <= 1005:
                    ival = 1000
                elif ival < -5 or ival > 1005:
                    raise ProtocolError(COORDINATE_OUT_OF_RANGE, f"Coordinate {key!r}={val!r} outside [-5, 1005]")
            else:
                if not float(val).is_integer():
                    raise ProtocolError(INVALID_ACTION, f"Coordinate {key!r}={val!r} must be an integer")
                ival = int(val)
                if ival < 0 or ival > 1000:
                    raise ProtocolError(COORDINATE_OUT_OF_RANGE, f"Coordinate {key!r}={val!r} outside [0, 1000]")
            out[key] = ival
            continue
        if isinstance(val, float) and math.isfinite(val) and val.is_integer():
            out[key] = int(val)
            continue
        out[key] = val
    return canonicalize_model_action_keys(out)


def canonicalize_response(
    response: Any,
    profile: Any,
    *,
    frame: Any = None,
    clamp_policy: Any = None,
) -> CanonicalResponse:
    """Alias for :func:`parse_response_v2`."""
    return parse_response_v2(response, profile, frame=frame, clamp_policy=clamp_policy)


__all__ = [
    "CLIENT_PROTOCOL",
    "DEFAULT_MAX_ACTIONS",
    "MAX_ACTIONS_LIMIT",
    "MODEL_OUTPUT_PROTOCOL",
    "SUPPORTED_COORD_SPACES",
    "SUPPORTED_FORMATS",
    "CanonicalResponse",
    "build_profile",
    "canonicalize_action_v2",
    "canonicalize_model_action_keys",
    "canonicalize_response",
    "default_client_capabilities",
    "extract_json_object",
    "negotiate_profile",
    "parse_model_profile",
    "parse_response_v2",
    "sanitize_model_action",
    "validate_client_capabilities",
    "validate_model_profile",
]
