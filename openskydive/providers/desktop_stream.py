"""Incrementally read one Chat Completions desktop function call."""

from __future__ import annotations

import json
from io import StringIO
from typing import Any

from ..protocol import ProtocolError, validate_v3_action
from ..protocol.actions_v3 import ACTION_FIELDS
from ..protocol.client_v2 import build_profile, canonicalize_action_v2, canonicalize_model_action_keys
from .base import ProviderError

MAX_ARGUMENT_CHARS = 128 * 1024


def _unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(items)
    if len(items) != len(obj):
        raise ProviderError("Duplicate field in desktop response.")
    return obj


def _reject_constant(value: str) -> None:
    raise ProviderError(f"Invalid number {value} in desktop response.")


def load_desktop_json(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise ProviderError("Invalid JSON in desktop response.") from exc
    if not isinstance(data, dict):
        raise ProviderError("Expected a desktop response object.")
    return data


class UnexpectedDesktopFields(ProviderError):
    """A single action included fields belonging to other action kinds."""


def validate_desktop_step(
    step: Any, *, vision_only: bool, frame_size: tuple[int, int] | None = None,
) -> dict[str, Any]:
    """Validate against v3 and preserve exact source pixels for history and local dispatch."""
    if not isinstance(step, dict) or not isinstance(step.get("type"), str):
        raise ProviderError("Invalid desktop step.")
    kind = step["type"]
    if kind not in ACTION_FIELDS:
        raise ProviderError("Invalid desktop step.")
    if vision_only and kind == "open_app":
        raise ProviderError("Screen-only mode does not permit launching apps directly.")
    check = {k: v for k, v in step.items() if v is not None}
    if check.keys() - ACTION_FIELDS[kind]:
        raise UnexpectedDesktopFields("Unexpected fields for this desktop action.")
    if kind == "scroll":
        # Some tool models report wheel motion in pixels in the notch field.
        amount = check.get("amount")
        if type(amount) is int and 50 < abs(amount) <= 5000:
            check["amount"] = (1 if amount > 0 else -1) * max(3, min(50, round(abs(amount) / 40)))
    try:
        check = canonicalize_model_action_keys(check)
        if frame_size is None:
            valid = validate_v3_action(check)
        else:
            frame = {"width": frame_size[0], "height": frame_size[1]}
            profile = build_profile(coord_space="pixel", frame=frame)
            valid = canonicalize_action_v2(check, profile)
            # The canonical grid is coarser than a 1920-pixel-wide screenshot.
            # Keep each original integer for direct dispatch after validation.
            for name in ("x", "y", "to_x", "to_y", "radius", "dx", "dy"):
                if name in valid:
                    if type(check[name]) is not int:
                        raise ProviderError(f"{name} must be an integer pixel value.")
                    valid[name] = check[name]
            for name in ("points", "path"):
                if name in valid:
                    if any(type(n) is not int for point in check[name] for n in point):
                        raise ProviderError(f"{name} requires integer pixel pairs.")
                    valid[name] = check[name]
    except ProtocolError as exc:
        raise ProviderError(f"Invalid desktop step: {exc}") from exc
    if kind == "wait" and "duration_ms" in valid:
        valid["duration_ms"] = min(15000, valid["duration_ms"])
    return valid


class DesktopCall:
    """Accumulate a bounded call. A valid prefix never authorizes an action."""

    def __init__(self, *, vision_only: bool, frame_size: tuple[int, int] | None = None) -> None:
        self.frame_size = frame_size
        self.vision_only = vision_only
        self.call_id = ""
        self.name = ""
        self._args = StringIO()

    def feed(self, calls: Any) -> None:
        if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
            raise ProviderError("Expected one desktop tool call.")
        call = calls[0]
        index = call.get("index", 0)
        if type(index) is not int or index != 0 or call.get("type") not in (None, "function"):
            raise ProviderError("Unexpected tool call index or type.")
        call_id = call.get("id")
        if call_id is not None and call_id != "":
            if not isinstance(call_id, str) or len(call_id) > 512 or (self.call_id and self.call_id != call_id):
                raise ProviderError("Invalid or changing desktop tool call ID.")
            self.call_id = call_id
        fn = call.get("function")
        if not isinstance(fn, dict):
            raise ProviderError("Missing desktop function.")
        name, fragment = fn.get("name"), fn.get("arguments")
        if any(value is not None and not isinstance(value, str) for value in (name, fragment)):
            raise ProviderError("Invalid desktop function delta.")
        self.name += name or ""
        if not "desktop".startswith(self.name):
            raise ProviderError("Unexpected function, expected desktop.")
        if self._args.tell() + len(fragment or "") > MAX_ARGUMENT_CHARS:
            raise ProviderError("Desktop arguments exceed the size limit.")
        self._args.write(fragment or "")

    def finish(self) -> dict[str, Any]:
        if self.name != "desktop":
            raise ProviderError("Incomplete desktop tool call.")
        return decode_desktop(self._args.getvalue(), vision_only=self.vision_only, frame_size=self.frame_size)


def decode_desktop(text: str, *, vision_only: bool, frame_size: tuple[int, int] | None = None) -> dict[str, Any]:
    """Validate the same complete proposal for HTTP tools and Codex structured output."""
    if len(text) > MAX_ARGUMENT_CHARS:
        raise ProviderError("Desktop arguments exceed the size limit.")
    data = load_desktop_json(text)
    if data.keys() - {"thought", "message", "steps"} or any(
        not isinstance(data[key], str) for key in ("thought", "message") if key in data
    ):
        raise ProviderError("Unexpected desktop arguments.")
    steps = data.get("steps")
    if not isinstance(steps, list) or len(steps) != 1:
        raise ProviderError("Expected exactly one desktop step.")
    steps[0] = validate_desktop_step(steps[0], vision_only=vision_only, frame_size=frame_size)
    return data
