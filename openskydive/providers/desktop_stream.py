"""Validate desktop response envelopes, visible text and Chat Completions calls."""

from __future__ import annotations

import json
import re
from io import StringIO
from typing import Any

from ..drawing import MAX_DRAWING_ACTIONS, drawing_sequence
from ..protocol import ProtocolError, validate_v3_action
from ..protocol.actions_v3 import ACTION_FIELDS
from ..protocol.client_v2 import build_profile, canonicalize_action_v2, canonicalize_model_action_keys
from ..protocol.errors import COORDINATE_OUT_OF_RANGE
from .base import ProviderError

MAX_ARGUMENT_CHARS = 128 * 1024


def _unique_object(items: list[tuple[str, Any]]) -> dict[str, Any]:
    obj = dict(items)
    if len(items) != len(obj):
        raise ProviderError("Duplicate field in desktop response.")
    return obj


def _reject_constant(value: str) -> None:
    raise ProviderError(f"Invalid number {value} in desktop response.")


def load_response_document(text: str) -> Any:
    """Preserve Gemini's array transport without allowing duplicate object fields."""
    try:
        return json.loads(text, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as exc:
        raise ProviderError("Invalid JSON in desktop response.") from exc


def load_desktop_json(text: str) -> dict[str, Any]:
    data = load_response_document(text)
    if not isinstance(data, dict):
        raise ProviderError("Expected a desktop response object.")
    return data


def unwrap_json_reply(text: str) -> str:
    """Accept one optional code fence around the entire model reply."""
    fenced = re.fullmatch(r"\s*```(?:json)?\s*(\{.*\})\s*```\s*", text, flags=re.S | re.I)
    return fenced[1] if fenced else text


def validate_pixel_reply(text: str) -> str:
    """Validate the full document before the controller can scan an action prefix."""
    if "{" not in text:  # Plain text probes cannot contain an action object.
        return text
    body = unwrap_json_reply(text)
    data = load_desktop_json(body)
    if data.get("action") is not None and data.get("actions") is not None:
        raise ProviderError("Ambiguous desktop action reply.")
    return body


async def read_desktop_json(resp: Any, *, allow_array: bool = False) -> Any:
    """Decode a complete JSON response strictly as UTF-8 without honoring declared charsets."""
    try:
        raw = (await resp.read()).decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ProviderError("Invalid UTF-8 in desktop response.") from exc
    return load_response_document(raw) if allow_array else load_desktop_json(raw)


class VisibleText:
    """Hold bounded text until the provider validates the entire reply."""

    def __init__(self) -> None:
        self._text = StringIO()

    def append(self, text: Any) -> None:
        if not isinstance(text, str) or self._text.tell() + len(text) > MAX_ARGUMENT_CHARS:
            raise ProviderError("Invalid or oversized desktop response text.")
        self._text.write(text)

    def result(self) -> str:
        text = self._text.getvalue()
        if not text.strip():
            raise ProviderError("The provider returned no visible text.")
        return text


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
                        raise ProtocolError(COORDINATE_OUT_OF_RANGE, f"{name} must be an integer pixel value.")
                    valid[name] = check[name]
            for name in ("points", "path"):
                if name in valid:
                    if any(type(n) is not int for point in check[name] for n in point):
                        raise ProtocolError(COORDINATE_OUT_OF_RANGE, f"{name} requires integer pixel pairs.")
                    valid[name] = check[name]
    except ProtocolError as exc:
        raise ProviderError(f"Invalid desktop step: {exc}") from exc
    if kind == "wait" and "duration_ms" in valid:
        valid["duration_ms"] = min(15000, valid["duration_ms"])
    return valid


class DesktopCall:
    """Accumulate a bounded call. A valid prefix never authorizes an action."""

    def __init__(self, *, vision_only: bool, frame_size: tuple[int, int] | None = None,
                 expected_name: str | tuple[str, ...] = "desktop") -> None:
        self.expected_names = (expected_name,) if isinstance(expected_name, str) else expected_name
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
        if not any(name.startswith(self.name) for name in self.expected_names):
            raise ProviderError(f"Unexpected function, expected {' or '.join(self.expected_names)}.")
        if self._args.tell() + len(fragment or "") > MAX_ARGUMENT_CHARS:
            raise ProviderError("Desktop arguments exceed the size limit.")
        self._args.write(fragment or "")

    def arguments(self) -> str:
        if self.name not in self.expected_names:
            raise ProviderError(f"Incomplete {' or '.join(self.expected_names)} tool call.")
        return self._args.getvalue()

    def history_arguments(self, parsed: dict[str, Any]) -> str:
        """Serialize an already validated call in its original tool schema."""
        return json.dumps(parsed, ensure_ascii=False)

    def finish(self, *, drawing: bool = False) -> dict[str, Any]:
        return decode_desktop(self.arguments(), vision_only=self.vision_only, frame_size=self.frame_size,
                              drawing=drawing)


def decode_desktop(text: str, *, vision_only: bool, frame_size: tuple[int, int] | None = None,
                   drawing: bool = False) -> dict[str, Any]:
    """Validate the same complete proposal for HTTP tools and Codex structured output."""
    if len(text) > MAX_ARGUMENT_CHARS:
        raise ProviderError("Desktop arguments exceed the size limit.")
    data = load_desktop_json(text)
    if data.keys() - {"thought", "message", "steps"} or any(
        not isinstance(data[key], str) for key in ("thought", "message") if key in data
    ):
        raise ProviderError("Unexpected desktop arguments.")
    steps = data.get("steps")
    if not isinstance(steps, list) or not steps or len(steps) > (MAX_DRAWING_ACTIONS if drawing else 1):
        raise ProviderError("Expected exactly one desktop step.")
    data["steps"] = [validate_desktop_step(s, vision_only=vision_only, frame_size=frame_size) for s in steps]
    if len(steps) > 1 and not drawing_sequence(data["steps"]):
        raise ProviderError("Expected overlay marks with an optional final done.")
    return data
