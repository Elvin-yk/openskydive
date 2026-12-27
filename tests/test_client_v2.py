"""Tests for ``openskydive.protocol.client_v2`` (client compatibility protocol v2)."""

from __future__ import annotations

import json
import math

import pytest

from openskydive.action_codec_v2 import encode_action_v2, encode_chunk_v2
from openskydive.actions import normalize_action
from openskydive.compact_v2 import encode_action_compact_v2
from openskydive.protocol.actions_v3 import (
    CANONICAL_ACTION_TYPES,
    validate_v3_action,
)
from openskydive.protocol.client_v2 import (
    CLIENT_PROTOCOL,
    DEFAULT_MAX_ACTIONS,
    MAX_ACTIONS_LIMIT,
    MODEL_OUTPUT_PROTOCOL,
    SUPPORTED_COORD_SPACES,
    SUPPORTED_FORMATS,
    CanonicalResponse,
    build_profile,
    canonicalize_action_v2,
    canonicalize_response,
    default_client_capabilities,
    negotiate_profile,
    parse_model_profile,
    parse_response_v2,
    validate_client_capabilities,
    validate_model_profile,
)
from openskydive.protocol.errors import (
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

ALL_ACTION_TYPES = list(CANONICAL_ACTION_TYPES)


def v3_samples() -> list[dict]:
    return [
        {"type": "open_app", "text": "Notes"},
        {"type": "click", "x": 100, "y": 200, "label": "Save", "button": "middle", "click_count": 2},
        {"type": "double_click", "x": 100, "y": 200, "label": "Open"},
        {"type": "right_click", "x": 100, "y": 200, "label": "Menu"},
        {"type": "middle_click", "x": 100, "y": 200, "label": "Tab"},
        {"type": "move", "x": 100, "y": 200, "speed": 1200},
        {"type": "move", "dx": 50, "dy": -25, "speed": 800.5},
        {"type": "drag", "x": 10, "y": 20, "to_x": 300, "to_y": 400, "path": [[10, 20], [150, 200], [300, 400]], "label": "drag", "button": "left", "speed": 250},
        {"type": "mouse_down", "x": 10, "y": 20, "button": "right"},
        {"type": "mouse_up", "button": "right"},
        {"type": "release"},
        {"type": "scroll", "amount": -4, "axis": "horizontal", "fingers": 3, "x": 500, "y": 600},
        {"type": "scroll", "dx": -40, "dy": 120, "x": 10, "y": 20},
        {"type": "type", "text": "hello\nworld", "mode": "keystrokes", "interval_ms": 25},
        {"type": "key", "keys": "ctrl+shift+s", "hold_ms": 50},
        {"type": "key_down", "keys": "shift"},
        {"type": "key_up", "keys": "shift"},
        {"type": "key_up"},
        {"type": "wait", "duration_ms": 750},
        {"type": "wait", "until_monotonic": 12.5},
        {"type": "annotate", "shape": "circle", "x": 100, "y": 200, "to_x": 150, "to_y": 250, "text": "hi", "ttl_ms": 5000},
        {"type": "annotate", "shape": "circle", "x": 100, "y": 200, "radius": 50},
        {"type": "annotate", "shape": "arc", "x": 100, "y": 200, "radius": 50, "start_degrees": 0, "end_degrees": 180, "color": "#ff0000"},
        {"type": "annotate", "shape": "polyline", "points": [[10, 20], [100, 200], [300, 400]], "stroke": "blue", "fill": "#00ff0080", "id": "p1", "canvas_id": "c1"},
        {"type": "annotate", "shape": "label", "x": 10, "y": 20, "text": "Title", "style": "headline", "font": "Arial", "size": 24, "emphasized": True, "id": "l1"},
        {"type": "annotate", "shape": "platter", "x": 10, "y": 20, "to_x": 200, "to_y": 100, "tint": "#22222280", "radius": 12},
        {"type": "annotate", "shape": "line", "x": 10, "y": 20, "to_x": 100, "to_y": 200, "stroke": "blue", "width": 3},
        {"type": "annotate", "shape": "rect", "x": 10, "y": 20, "to_x": 100, "to_y": 200, "fill": "#ff0000"},
        {"type": "annotate", "shape": "arrow", "x": 10, "y": 20, "to_x": 100, "to_y": 200},
        {"type": "annotate", "shape": "text", "x": 10, "y": 20, "text": "Hello", "color": "red"},
        {"type": "annotate", "shape": "text", "text": "Hello"},
        {"type": "annotate", "shape": "highlight", "x": 10, "y": 20, "to_x": 100, "to_y": 100},
        {"type": "ink", "tool": "pen3", "points": [[10, 20], [100, 200], [300, 400]], "color": "red", "width": 3, "speed": 500, "id": "p1", "canvas_id": "c1"},
        {"type": "ink", "tool": "eraser", "points": [[10, 20]], "width": 20, "speed": 100},
        {"type": "ink", "tool": "selection", "op": "select", "points": [[10, 20], [100, 20], [100, 100]]},
        {"type": "ink", "tool": "selection", "op": "paste", "x": 10, "y": 20},
        {"type": "ink", "tool": "selection", "op": "copy"},
        {"type": "ink", "tool": "bg", "op": "on", "color": "yellow"},
        {"type": "ink", "tool": "bg", "op": "off"},
        {"type": "ink", "tool": "bg", "op": "move", "x": 10, "y": 20, "speed": 300},
        {"type": "ink", "tool": "bg", "op": "down", "color": "red", "width": 5},
        {"type": "ink", "tool": "bg", "op": "up"},
        {"type": "ink", "tool": "bg", "op": "lift"},
        {"type": "ink", "tool": "text1", "x": 10, "y": 20, "text": "Hi there", "color": "#ffffff", "size": 20},
        {"type": "ink_move", "x": 100, "y": 200, "speed": 500},
        {"type": "ink_down", "x": 100, "y": 200, "tool": "pen3", "color": "red", "width": 4, "speed": 500, "id": "s1", "canvas_id": "c1"},
        {"type": "ink_up", "x": 300, "y": 400, "speed": 600},
        {"type": "stroke", "tool": "pen5", "color": "blue", "width": 6, "speed": 800},
        {"type": "hold", "x": 100, "y": 200, "duration_ms": 300, "speed": 400},
        {"type": "append", "points": [[100, 200], [200, 300]], "speed": 700},
        {"type": "fill", "color": "yellow", "id": "f1", "canvas_id": "c1"},
        {"type": "canvas", "op": "create", "id": "c1", "title": "Board"},
        {"type": "canvas", "op": "select", "id": "c1"},
        {"type": "canvas_list"},
        {"type": "clear"},
        {"type": "inspect"},
        {"type": "review", "x": 10, "y": 20, "duration_ms": 1000},
        {"type": "review"},
        {"type": "confirm", "x": 10, "y": 20, "duration_ms": 1000, "label": "Send"},
        {"type": "confirm_cancel"},
        {"type": "stop"},
        {"type": "hangup"},
        {"type": "task_activate", "task_id": 3},
        {"type": "task_dismiss", "task_id": 3},
        {"type": "task_finish", "task_id": 3, "text": "ok"},
        {"type": "ask", "text": "Which?"},
        {"type": "done", "text": "All set."},
        {"type": "noop", "text": "idle"},
    ]


def _code(fn) -> str:
    with pytest.raises(ProtocolError) as exc:
        fn()
    assert exc.value.code != "internal"
    return exc.value.code


def _profile(
    *,
    fmt: str = "json",
    coord_space: str = "unit_float",
    frame: dict | None = None,
    supported_action_types: list[str] | None = None,
    confidence: bool = True,
    max_actions: int = DEFAULT_MAX_ACTIONS,
    strict: bool = True,
) -> dict:
    raw: dict = {
        "protocol": MODEL_OUTPUT_PROTOCOL,
        "format": fmt,
        "coord_space": coord_space,
        "supported_action_types": list(ALL_ACTION_TYPES) if supported_action_types is None else supported_action_types,
        "confidence": confidence,
        "max_actions": max_actions,
        "strict": strict,
    }
    if frame is not None:
        raw["frame"] = frame
    return validate_model_profile(raw)


def _caps(**overrides) -> dict:
    raw = default_client_capabilities()
    raw.update(overrides)
    return validate_client_capabilities(raw)


def _raw_profile(**overrides) -> dict:
    raw: dict = {
        "protocol": MODEL_OUTPUT_PROTOCOL,
        "format": "json",
        "coord_space": "norm1000",
        "supported_action_types": ["click"],
    }
    raw.update(overrides)
    return raw


# ---------------------------------------------------------------------------
# Constants, profile validation, capabilities, negotiation
# ---------------------------------------------------------------------------


def test_protocol_constants():
    assert MODEL_OUTPUT_PROTOCOL == "openskydive.model_output.v2.1"
    assert CLIENT_PROTOCOL == "openskydive.client_compat.v2.1"
    assert SUPPORTED_FORMATS == ("json", "compact", "action_tokens")
    assert SUPPORTED_COORD_SPACES == ("norm1000", "unit_float", "pixel", "grid100")
    assert MAX_ACTIONS_LIMIT == 8
    assert DEFAULT_MAX_ACTIONS == 3
    assert len(CANONICAL_ACTION_TYPES) == 40


def test_validate_model_profile_defaults_and_normalization():
    raw = {
        "protocol": MODEL_OUTPUT_PROTOCOL,
        "format": "json",
        "coord_space": "norm1000",
        "supported_action_types": ["click", "done"],
    }
    out = validate_model_profile(raw)
    assert out == {
        "protocol": MODEL_OUTPUT_PROTOCOL,
        "format": "json",
        "coord_space": "norm1000",
        "supported_action_types": ["click", "done"],
        "confidence": False,
        "max_actions": 3,
        "strict": True,
    }
    assert "frame" not in out
    assert parse_model_profile(raw) == out

    with_frame = validate_model_profile(_raw_profile(frame={"width": 1280, "height": 720}))
    assert with_frame["frame"] == {"width": 1280, "height": 720}
    assert with_frame["confidence"] is False
    assert with_frame["strict"] is True

    pixel = validate_model_profile(
        {
            "protocol": MODEL_OUTPUT_PROTOCOL,
            "format": "compact",
            "coord_space": "pixel",
            "frame": {"width": 1280, "height": 720},
            "supported_action_types": ["click"],
            "confidence": True,
            "max_actions": 8,
            "strict": False,
        }
    )
    assert pixel["frame"] == {"width": 1280, "height": 720}
    assert pixel["confidence"] is True
    assert pixel["max_actions"] == 8
    assert pixel["strict"] is False


@pytest.mark.parametrize(
    "profile, code",
    [
        ([], MALFORMED_OUTPUT),
        ({"format": "json", "coord_space": "norm1000", "supported_action_types": ["click"]}, MALFORMED_OUTPUT),
        (_raw_profile(protocol="openskydive.model_output.v1"), UNSUPPORTED_PROFILE),
        (_raw_profile(protocol=123), MALFORMED_OUTPUT),
        (_raw_profile(extra=1), MALFORMED_OUTPUT),
        ({k: v for k, v in _raw_profile().items() if k != "format"}, MALFORMED_OUTPUT),
        ({k: v for k, v in _raw_profile().items() if k != "coord_space"}, MALFORMED_OUTPUT),
        (_raw_profile(format="xml"), UNSUPPORTED_PROFILE),
        (_raw_profile(format=1), MALFORMED_OUTPUT),
        (_raw_profile(coord_space="pixels"), UNSUPPORTED_PROFILE),
        (_raw_profile(coord_space=1), MALFORMED_OUTPUT),
        (_raw_profile(supported_action_types=[]), UNSUPPORTED_PROFILE),
        (_raw_profile(supported_action_types=["click", "teleport"]), UNSUPPORTED_PROFILE),
        (_raw_profile(supported_action_types=["click", "click"]), MALFORMED_OUTPUT),
        (_raw_profile(supported_action_types="click"), MALFORMED_OUTPUT),
        (_raw_profile(supported_action_types=["click", 1]), MALFORMED_OUTPUT),
        (_raw_profile(coord_space="pixel"), MALFORMED_OUTPUT),
        (_raw_profile(coord_space="pixel", frame={"width": 1280}), MALFORMED_OUTPUT),
        (_raw_profile(coord_space="pixel", frame={"width": 0, "height": 720}), MALFORMED_OUTPUT),
        (_raw_profile(coord_space="pixel", frame={"width": True, "height": 720}), MALFORMED_OUTPUT),
        (_raw_profile(coord_space="pixel", frame={"width": 1280, "height": 720, "extra": 1}), MALFORMED_OUTPUT),
        (_raw_profile(frame={"width": -1, "height": 720}), MALFORMED_OUTPUT),
        (_raw_profile(frame="1280x720"), MALFORMED_OUTPUT),
        (_raw_profile(confidence="yes"), MALFORMED_OUTPUT),
        (_raw_profile(max_actions=True), MALFORMED_OUTPUT),
        (_raw_profile(max_actions=0), MALFORMED_OUTPUT),
        (_raw_profile(max_actions=9), MALFORMED_OUTPUT),
        (_raw_profile(max_actions="3"), MALFORMED_OUTPUT),
        (_raw_profile(strict=1), MALFORMED_OUTPUT),
    ],
)
def test_validate_model_profile_errors(profile, code):
    assert _code(lambda: validate_model_profile(profile)) == code


def test_validate_client_capabilities_and_helpers():
    minimal = {
        "protocol": CLIENT_PROTOCOL,
        "accepted_formats": ["json", "compact"],
        "accepted_coord_spaces": ["norm1000", "unit_float"],
        "supported_action_types": ["click", "done"],
    }
    out = validate_client_capabilities(minimal)
    assert out == {
        "protocol": CLIENT_PROTOCOL,
        "accepted_formats": ["json", "compact"],
        "accepted_coord_spaces": ["norm1000", "unit_float"],
        "supported_action_types": ["click", "done"],
        "allow_grid100": False,
        "allow_legacy_aliases": False,
        "clamp_policy": "reject",
        "max_actions": 3,
        "accept_confidence": True,
        "closed_loop_reobserve": True,
        "max_frame_width": 4096,
        "max_frame_height": 4096,
    }

    full = default_client_capabilities()
    assert full["protocol"] == CLIENT_PROTOCOL
    assert full["accepted_formats"] == list(SUPPORTED_FORMATS)
    assert full["accepted_coord_spaces"] == ["norm1000", "unit_float", "pixel"]
    assert full["supported_action_types"] == ALL_ACTION_TYPES
    assert full["allow_grid100"] is False
    assert full["allow_legacy_aliases"] is False
    assert full["clamp_policy"] == "reject"
    assert full["max_actions"] == 3
    assert full["accept_confidence"] is True
    assert full["closed_loop_reobserve"] is True
    assert full["max_frame_width"] == 4096 and full["max_frame_height"] == 4096

    subset = default_client_capabilities(
        supported_action_types=["click", "done"],
        max_actions=2,
        accept_confidence=False,
        formats=["json"],
    )
    assert subset["accepted_formats"] == ["json"]
    assert subset["supported_action_types"] == ["click", "done"]
    assert subset["max_actions"] == 2
    assert subset["accept_confidence"] is False


@pytest.mark.parametrize(
    "caps, code",
    [
        ([], MALFORMED_OUTPUT),
        ({"accepted_formats": ["json"], "accepted_coord_spaces": ["norm1000"], "supported_action_types": ["click"]}, MALFORMED_OUTPUT),
        (
            {
                "protocol": "openskydive.client_compat.v1",
                "accepted_formats": ["json"],
                "accepted_coord_spaces": ["norm1000"],
                "supported_action_types": ["click"],
            },
            UNSUPPORTED_PROFILE,
        ),
        (
            {
                "protocol": CLIENT_PROTOCOL,
                "accepted_formats": ["json"],
                "accepted_coord_spaces": ["norm1000"],
                "supported_action_types": ["click"],
                "extra": True,
            },
            MALFORMED_OUTPUT,
        ),
        (
            {
                "protocol": CLIENT_PROTOCOL,
                "accepted_formats": [],
                "accepted_coord_spaces": ["norm1000"],
                "supported_action_types": ["click"],
            },
            UNSUPPORTED_PROFILE,
        ),
        (
            {
                "protocol": CLIENT_PROTOCOL,
                "accepted_formats": ["xml"],
                "accepted_coord_spaces": ["norm1000"],
                "supported_action_types": ["click"],
            },
            UNSUPPORTED_PROFILE,
        ),
        (
            {
                "protocol": CLIENT_PROTOCOL,
                "accepted_formats": ["json", "json"],
                "accepted_coord_spaces": ["norm1000"],
                "supported_action_types": ["click"],
            },
            MALFORMED_OUTPUT,
        ),
        (
            {
                "protocol": CLIENT_PROTOCOL,
                "accepted_formats": ["json"],
                "accepted_coord_spaces": ["unit_float", "pixel"],
                "supported_action_types": ["click"],
            },
            UNSUPPORTED_PROFILE,
        ),
        (
            {
                "protocol": CLIENT_PROTOCOL,
                "accepted_formats": ["json"],
                "accepted_coord_spaces": ["norm1000", "pixels"],
                "supported_action_types": ["click"],
            },
            UNSUPPORTED_PROFILE,
        ),
        (
            {
                "protocol": CLIENT_PROTOCOL,
                "accepted_formats": ["json"],
                "accepted_coord_spaces": ["norm1000"],
                "supported_action_types": [],
            },
            UNSUPPORTED_PROFILE,
        ),
        (
            {
                "protocol": CLIENT_PROTOCOL,
                "accepted_formats": ["json"],
                "accepted_coord_spaces": ["norm1000"],
                "supported_action_types": ["click", "click"],
            },
            MALFORMED_OUTPUT,
        ),
        (
            {
                "protocol": CLIENT_PROTOCOL,
                "accepted_formats": ["json"],
                "accepted_coord_spaces": ["norm1000"],
                "supported_action_types": ["click"],
                "clamp_policy": "repair",
            },
            MALFORMED_OUTPUT,
        ),
        (
            {
                "protocol": CLIENT_PROTOCOL,
                "accepted_formats": ["json"],
                "accepted_coord_spaces": ["norm1000"],
                "supported_action_types": ["click"],
                "max_actions": True,
            },
            MALFORMED_OUTPUT,
        ),
        (
            {
                "protocol": CLIENT_PROTOCOL,
                "accepted_formats": ["json"],
                "accepted_coord_spaces": ["norm1000"],
                "supported_action_types": ["click"],
                "max_actions": 9,
            },
            MALFORMED_OUTPUT,
        ),
        (
            {
                "protocol": CLIENT_PROTOCOL,
                "accepted_formats": ["json"],
                "accepted_coord_spaces": ["norm1000"],
                "supported_action_types": ["click"],
                "max_frame_width": 0,
            },
            MALFORMED_OUTPUT,
        ),
        (
            {
                "protocol": CLIENT_PROTOCOL,
                "accepted_formats": ["json"],
                "accepted_coord_spaces": ["norm1000"],
                "supported_action_types": ["click"],
                "accept_confidence": 1,
            },
            MALFORMED_OUTPUT,
        ),
    ],
)
def test_validate_client_capabilities_errors(caps, code):
    assert _code(lambda: validate_client_capabilities(caps)) == code


def test_negotiation_intersection_limits_and_policies():
    model = _profile(
        coord_space="unit_float",
        frame={"width": 1280, "height": 720},
        supported_action_types=["click", "middle_click", "move", "drag", "done"],
        confidence=True,
        max_actions=4,
        strict=False,
    )
    client = default_client_capabilities(
        supported_action_types=["click", "move", "done"],
        max_actions=3,
        accept_confidence=True,
    )
    negotiated = negotiate_profile(model, client)
    assert negotiated == {
        "protocol": MODEL_OUTPUT_PROTOCOL,
        "client_protocol": CLIENT_PROTOCOL,
        "format": "json",
        "coord_space": "unit_float",
        "frame": {"width": 1280, "height": 720},
        "supported_action_types": ["click", "move", "done"],
        "max_actions": 3,
        "confidence": True,
        "accept_confidence": True,
        "strict": False,
        "clamp_policy": "reject",
        "closed_loop_reobserve": True,
        "allow_legacy_aliases": False,
    }

    # min(model.max_actions, client.max_actions)
    small_model = _profile(supported_action_types=["click"], max_actions=2)
    big_client = default_client_capabilities(supported_action_types=["click"], max_actions=5)
    assert negotiate_profile(small_model, big_client)["max_actions"] == 2

    # policy pass-through from client capabilities
    client2 = default_client_capabilities(supported_action_types=["click"])
    client2.update(
        {
            "clamp_policy": "clamp",
            "closed_loop_reobserve": False,
            "allow_legacy_aliases": True,
        }
    )
    client2 = validate_client_capabilities(client2)
    negotiated2 = negotiate_profile(_profile(supported_action_types=["click"]), client2)
    assert negotiated2["clamp_policy"] == "clamp"
    assert negotiated2["closed_loop_reobserve"] is False
    assert negotiated2["allow_legacy_aliases"] is True
    assert "frame" not in negotiated2


@pytest.mark.parametrize(
    "model_confidence, client_accept, expected",
    [
        (True, True, True),
        (True, False, False),
        (False, True, False),
        (False, False, False),
    ],
)
def test_negotiation_confidence_conjunction(model_confidence, client_accept, expected):
    model = build_profile(
        coord_space="norm1000",
        supported_action_types=["click"],
        confidence=model_confidence,
    )
    client = default_client_capabilities(supported_action_types=["click"], accept_confidence=client_accept)
    negotiated = negotiate_profile(model, client)
    assert negotiated["accept_confidence"] is expected
    assert negotiated["confidence"] is model_confidence


def test_negotiation_grid100_and_pixel_frame_and_protocol_errors():
    model_click = build_profile(coord_space="norm1000", supported_action_types=["click"])

    # No common action types -> unsupported_profile
    assert _code(lambda: negotiate_profile(model_click, default_client_capabilities(supported_action_types=["done"]))) == UNSUPPORTED_PROFILE

    # Format mismatch -> unsupported_profile
    compact_model = build_profile(
        format="compact", coord_space="norm1000", supported_action_types=["click"]
    )
    assert _code(lambda: negotiate_profile(compact_model, default_client_capabilities(formats=["json"], supported_action_types=["click"]))) == UNSUPPORTED_PROFILE

    # Coord space mismatch -> unsupported_profile
    client_norm = _caps(
        accepted_coord_spaces=["norm1000"],
        supported_action_types=["click"],
    )
    unit_model = build_profile(coord_space="unit_float", supported_action_types=["click"])
    assert _code(lambda: negotiate_profile(unit_model, client_norm)) == UNSUPPORTED_PROFILE

    # v1 protocol profiles/capabilities are not negotiated v2
    v1_profile = _raw_profile(protocol="openskydive.model_output.v1")
    assert _code(lambda: negotiate_profile(v1_profile, default_client_capabilities(supported_action_types=["click"]))) == UNSUPPORTED_PROFILE

    # grid100 requires both accepted_coord_spaces and allow_grid100
    grid_model = build_profile(coord_space="grid100", supported_action_types=["click"])
    client_default = default_client_capabilities(supported_action_types=["click"])
    assert _code(lambda: negotiate_profile(grid_model, client_default)) == UNSUPPORTED_PROFILE

    client_grid_off = default_client_capabilities(supported_action_types=["click"])
    client_grid_off["accepted_coord_spaces"] = ["norm1000", "grid100"]
    client_grid_off["allow_grid100"] = False
    client_grid_off = validate_client_capabilities(client_grid_off)
    assert _code(lambda: negotiate_profile(grid_model, client_grid_off)) == UNSUPPORTED_PROFILE

    client_grid_on = default_client_capabilities(supported_action_types=["click"])
    client_grid_on["accepted_coord_spaces"] = ["norm1000", "grid100"]
    client_grid_on["allow_grid100"] = True
    client_grid_on = validate_client_capabilities(client_grid_on)
    assert negotiate_profile(grid_model, client_grid_on)["coord_space"] == "grid100"

    # pixel requires a frame; bad/missing frame -> frame_mismatch in negotiation
    pixel_no_frame = _raw_profile(coord_space="pixel")
    assert _code(lambda: negotiate_profile(pixel_no_frame, client_default)) == FRAME_MISMATCH
    pixel_too_large = _raw_profile(coord_space="pixel", frame={"width": 4097, "height": 720})
    assert _code(lambda: negotiate_profile(pixel_too_large, client_default)) == FRAME_MISMATCH

    pixel_ok = validate_model_profile(
        _raw_profile(coord_space="pixel", frame={"width": 1280, "height": 720})
    )
    negotiated = negotiate_profile(pixel_ok, client_default)
    assert negotiated["coord_space"] == "pixel"
    assert negotiated["frame"] == {"width": 1280, "height": 720}


# ---------------------------------------------------------------------------
# Coordinate conversion and canonicalize_action_v2
# ---------------------------------------------------------------------------


def test_reference_vectors():
    norm = _profile(coord_space="norm1000")
    unit = _profile(coord_space="unit_float")
    pixel = _profile(coord_space="pixel", frame={"width": 1280, "height": 720})

    # norm1000 click
    r = parse_response_v2(
        json.dumps({"action": {"type": "click", "x": 322, "y": 634}}),
        norm,
    )
    assert isinstance(r, CanonicalResponse)
    assert r.actions == [{"type": "click", "x": 322, "y": 634}]
    assert r.single == {"type": "click", "x": 322, "y": 634}
    assert r.format == "json"
    assert r.model_protocol == MODEL_OUTPUT_PROTOCOL

    # unit_float click -> (250, 500)
    r = parse_response_v2({"action": {"type": "click", "x": 0.25, "y": 0.5}}, unit)
    assert r.actions[0] == {"type": "click", "x": 250, "y": 500}

    # pixel 1280x720 click 412,456 -> (322, 634)
    r = parse_response_v2({"action": {"type": "click", "x": 412, "y": 456}}, pixel)
    assert r.actions[0] == {"type": "click", "x": 322, "y": 634}

    # out-of-range unit_float rejected unless explicit clamp
    assert _code(lambda: parse_response_v2({"action": {"type": "click", "x": 1.2, "y": 0.5}}, unit)) == COORDINATE_OUT_OF_RANGE
    clamped = parse_response_v2({"action": {"type": "click", "x": 1.2, "y": 0.5}}, unit, clamp_policy="clamp")
    assert clamped.actions[0] == {"type": "click", "x": 1000, "y": 500}

    # pixel move deltas use the same per-axis extent ratio (height 720 -> -50)
    r = parse_response_v2(
        {"action": {"type": "move", "dx": 64, "dy": -36, "speed": 1200}},
        pixel,
    )
    assert r.actions[0] == {"type": "move", "dx": 50, "dy": -50, "speed": 1200.0}

    # scroll pixel dx/dy are logical pixels and never rescaled
    r = parse_response_v2({"action": {"type": "scroll", "dx": -40, "dy": 120}}, norm)
    assert r.actions[0] == {"type": "scroll", "dx": -40, "dy": 120}

    # mixed scroll modes / wait modes rejected
    assert _code(lambda: parse_response_v2({"action": {"type": "scroll", "amount": 4, "dy": 120}}, norm)) == INVALID_ACTION
    assert _code(lambda: parse_response_v2({"action": {"type": "wait", "duration_ms": 500, "until_monotonic": 12.5}}, norm)) == INVALID_ACTION

    # click button/count canonical fields
    r = parse_response_v2(
        {"action": {"type": "click", "x": 500, "y": 500, "button": "middle", "click_count": 2}},
        norm,
    )
    assert r.actions[0] == {"type": "click", "x": 500, "y": 500, "button": "middle", "click_count": 2}

    # atomic ink
    r = parse_response_v2({"action": {"type": "ink", "tool": "pen3", "points": [[100, 200]], "speed": 500}}, norm)
    assert r.actions[0] == {"type": "ink", "tool": "pen3", "points": [[100, 200]], "speed": 500}

    # low-level ink 3-action sequence fits max_actions=3
    sequence = {
        "actions": [
            {"type": "ink_down", "x": 100, "y": 200, "tool": "pen3", "color": "red"},
            {"type": "append", "points": [[200, 300], [300, 400]]},
            {"type": "ink_up"},
        ]
    }
    r = parse_response_v2(sequence, norm)
    assert [a["type"] for a in r.actions] == ["ink_down", "append", "ink_up"]
    assert r.actions[1]["points"] == [[200, 300], [300, 400]]
    assert r.single is None

    # selection down no color; eraser no color; empty stroke/append invalid
    assert _code(lambda: parse_response_v2({"action": {"type": "ink_down", "x": 100, "y": 200, "tool": "selection", "color": "red"}}, norm)) == INVALID_ACTION
    assert _code(lambda: parse_response_v2({"action": {"type": "ink", "tool": "eraser", "color": "red", "points": [[100, 200]]}}, norm)) == INVALID_ACTION
    assert _code(lambda: parse_response_v2({"action": {"type": "stroke"}}, norm)) == INVALID_ACTION
    assert _code(lambda: parse_response_v2({"action": {"type": "append", "points": []}}, norm)) == INVALID_ACTION

    # 3 actions + single response confidence
    r = parse_response_v2(
        {
            "actions": [
                {"type": "click", "x": 1, "y": 2},
                {"type": "move", "x": 3, "y": 4},
                {"type": "key", "keys": "enter"},
            ],
            "confidence": 82.4,
        },
        norm,
    )
    assert len(r.actions) == 3
    assert r.confidence == 82.4

    # 4 actions > max_actions=3
    assert _code(
        lambda: parse_response_v2(
            {"actions": [{"type": "click", "x": i, "y": 2} for i in range(4)]},
            norm,
        )
    ) == TOO_MANY_ACTIONS

    # per-action confidences array rejected
    assert _code(
        lambda: parse_response_v2(
            {"actions": [{"type": "click", "x": 1, "y": 2}], "confidences": [86.0]},
            norm,
        )
    ) == INVALID_CONFIDENCE


@pytest.mark.parametrize(
    "coord_space, frame, action, code",
    [
        ("norm1000", None, {"type": "click", "x": 1001, "y": 0}, COORDINATE_OUT_OF_RANGE),
        ("norm1000", None, {"type": "click", "x": -1, "y": 0}, COORDINATE_OUT_OF_RANGE),
        ("norm1000", None, {"type": "click", "x": 1.0, "y": 0}, COORDINATE_OUT_OF_RANGE),
        ("norm1000", None, {"type": "click", "x": True, "y": 0}, COORDINATE_OUT_OF_RANGE),
        ("norm1000", None, {"type": "click", "x": "5", "y": 0}, COORDINATE_OUT_OF_RANGE),
        ("norm1000", None, {"type": "click", "y": 0}, INVALID_ACTION),
        ("unit_float", None, {"type": "click", "x": 1.2, "y": 0.5}, COORDINATE_OUT_OF_RANGE),
        ("unit_float", None, {"type": "click", "x": -0.1, "y": 0.5}, COORDINATE_OUT_OF_RANGE),
        ("unit_float", None, {"type": "click", "x": True, "y": 0.5}, COORDINATE_OUT_OF_RANGE),
        ("unit_float", None, {"type": "click", "x": float("nan"), "y": 0.5}, COORDINATE_OUT_OF_RANGE),
        ("unit_float", None, {"type": "click", "x": float("inf"), "y": 0.5}, COORDINATE_OUT_OF_RANGE),
        ("unit_float", None, {"type": "click", "x": "0.5", "y": 0.5}, COORDINATE_OUT_OF_RANGE),
        ("pixel", {"width": 1280, "height": 720}, {"type": "click", "x": 1280, "y": 0}, COORDINATE_OUT_OF_RANGE),
        ("pixel", {"width": 1280, "height": 720}, {"type": "click", "x": 0, "y": -1}, COORDINATE_OUT_OF_RANGE),
        ("pixel", {"width": 1280, "height": 720}, {"type": "click", "x": True, "y": 0}, COORDINATE_OUT_OF_RANGE),
        ("pixel", {"width": 1280, "height": 720}, {"type": "click", "x": float("nan"), "y": 0}, COORDINATE_OUT_OF_RANGE),
        ("grid100", None, {"type": "click", "x": 100, "y": 0}, COORDINATE_OUT_OF_RANGE),
        ("grid100", None, {"type": "click", "x": -1, "y": 0}, COORDINATE_OUT_OF_RANGE),
        ("grid100", None, {"type": "click", "x": 1.0, "y": 0}, COORDINATE_OUT_OF_RANGE),
        ("grid100", None, {"type": "click", "x": True, "y": 0}, COORDINATE_OUT_OF_RANGE),
        ("grid100", None, {"type": "move", "dx": 1001, "dy": 0}, COORDINATE_OUT_OF_RANGE),
        ("norm1000", None, {"type": "move", "dx": 1.0, "dy": 0}, COORDINATE_OUT_OF_RANGE),
        ("norm1000", None, {"type": "ink", "tool": "pen", "points": [[1001, 0]]}, COORDINATE_OUT_OF_RANGE),
        ("norm1000", None, {"type": "annotate", "shape": "circle", "x": 10, "y": 20, "radius": 1001}, COORDINATE_OUT_OF_RANGE),
    ],
)
def test_canonicalize_coordinate_errors(coord_space, frame, action, code):
    profile = _profile(coord_space=coord_space, frame=frame)
    assert _code(lambda: canonicalize_action_v2(action, profile)) == code


def test_canonicalize_conversions_clamping_deltas_and_frame_mismatch():
    norm = _profile(coord_space="norm1000")
    unit = _profile(coord_space="unit_float")
    pixel = _profile(coord_space="pixel", frame={"width": 1280, "height": 720})
    grid = _profile(coord_space="grid100")

    # norm1000 clamping
    assert canonicalize_action_v2({"type": "click", "x": -5, "y": 1500}, norm, clamp_policy="clamp") == {
        "type": "click",
        "x": 0,
        "y": 1000,
    }
    # unit_float clamping
    assert canonicalize_action_v2({"type": "click", "x": 1.2, "y": -0.2}, unit, clamp_policy="clamp") == {
        "type": "click",
        "x": 1000,
        "y": 0,
    }
    # pixel clamping and endpoints
    assert canonicalize_action_v2({"type": "click", "x": -5, "y": 2000}, pixel, clamp_policy="clamp") == {
        "type": "click",
        "x": 0,
        "y": 1000,
    }
    assert canonicalize_action_v2({"type": "click", "x": 0, "y": 719}, pixel) == {
        "type": "click",
        "x": 0,
        "y": 1000,
    }
    # grid100 cell centers + clamping
    assert canonicalize_action_v2({"type": "click", "x": 0, "y": 99}, grid) == {
        "type": "click",
        "x": 5,
        "y": 995,
    }
    assert canonicalize_action_v2({"type": "click", "x": 150, "y": -3}, grid, clamp_policy="clamp") == {
        "type": "click",
        "x": 995,
        "y": 5,
    }
    # grid100 relative deltas are already canonical norms in [-1000, 1000]
    assert canonicalize_action_v2({"type": "move", "dx": 250, "dy": -1000}, grid) == {
        "type": "move",
        "dx": 250,
        "dy": -1000,
    }
    assert _code(lambda: canonicalize_action_v2({"type": "move", "dx": 1001, "dy": 0}, grid)) == COORDINATE_OUT_OF_RANGE

    # unit_float and pixel relative deltas
    assert canonicalize_action_v2({"type": "move", "dx": 0.05, "dy": -0.025}, unit) == {
        "type": "move",
        "dx": 50,
        "dy": -25,
    }
    assert _code(lambda: canonicalize_action_v2({"type": "move", "dx": 1.2, "dy": 0}, unit)) == COORDINATE_OUT_OF_RANGE
    assert canonicalize_action_v2({"type": "move", "dx": 64, "dy": -36}, pixel) == {
        "type": "move",
        "dx": 50,
        "dy": -50,
    }
    assert _code(lambda: canonicalize_action_v2({"type": "move", "dx": 2000, "dy": 0}, pixel)) == COORDINATE_OUT_OF_RANGE
    clamped_delta = canonicalize_action_v2(
        {"type": "move", "dx": 2000, "dy": 0}, pixel, clamp_policy="clamp"
    )
    assert clamped_delta == {"type": "move", "dx": 1000, "dy": 0}

    # pixel radius uses x extent; points/path/anchors convert per axis
    assert canonicalize_action_v2(
        {"type": "annotate", "shape": "circle", "x": 100, "y": 200, "radius": 64},
        pixel,
    )["radius"] == 50
    assert canonicalize_action_v2(
        {"type": "drag", "x": 0, "y": 0, "to_x": 1279, "to_y": 719, "path": [[0, 0], [1279, 719]]},
        pixel,
    ) == {
        "type": "drag",
        "x": 0,
        "y": 0,
        "to_x": 1000,
        "to_y": 1000,
        "path": [[0, 0], [1000, 1000]],
    }
    scroll = canonicalize_action_v2(
        {"type": "scroll", "dx": -40, "dy": 120, "x": 412, "y": 456},
        pixel,
    )
    assert scroll == {"type": "scroll", "dx": -40, "dy": 120, "x": 322, "y": 634}

    # frame mismatch / missing frame
    assert _code(
        lambda: canonicalize_action_v2(
            {"type": "click", "x": 1, "y": 2},
            pixel,
            frame={"width": 1920, "height": 1080},
        )
    ) == FRAME_MISMATCH
    raw_pixel = {"coord_space": "pixel", "supported_action_types": ["click"]}
    assert _code(lambda: canonicalize_action_v2({"type": "click", "x": 1, "y": 2}, raw_pixel)) == FRAME_MISMATCH
    assert canonicalize_action_v2(
        {"type": "click", "x": 0, "y": 0},
        raw_pixel,
        frame={"width": 1280, "height": 720},
    ) == {"type": "click", "x": 0, "y": 0}


def test_canonicalize_aliases_and_supported_types():
    deny = _profile(coord_space="norm1000")
    allow = negotiate_profile(
        build_profile(coord_space="norm1000", supported_action_types=ALL_ACTION_TYPES),
        _caps(supported_action_types=ALL_ACTION_TYPES, allow_legacy_aliases=True),
    )

    assert _code(lambda: canonicalize_action_v2({"type": "left_click", "x": 1, "y": 2}, deny)) == UNSUPPORTED_ACTION
    assert canonicalize_action_v2({"type": "left_click", "x": 1, "y": 2}, allow) == {"type": "click", "x": 1, "y": 2}

    assert _code(lambda: canonicalize_action_v2({"type": "hotkey", "keys": "return"}, deny)) == UNSUPPORTED_ACTION
    assert canonicalize_action_v2({"type": "hotkey", "keys": "return"}, allow) == {"type": "key", "keys": "enter"}
    assert _code(lambda: canonicalize_action_v2({"type": "key", "keys": "return"}, deny)) == INVALID_ACTION
    assert canonicalize_action_v2({"type": "key", "keys": "return"}, allow) == {"type": "key", "keys": "enter"}

    box = {"type": "annotate", "shape": "box", "x": 1, "y": 2, "to_x": 3, "to_y": 4}
    assert _code(lambda: canonicalize_action_v2(box, deny)) == INVALID_ACTION
    assert canonicalize_action_v2(box, allow)["shape"] == "rect"

    ink = {"type": "ink", "tool": "pen1", "points": [[1, 2]]}
    assert _code(lambda: canonicalize_action_v2(ink, deny)) == INVALID_ACTION
    assert canonicalize_action_v2(ink, allow)["tool"] == "pen"

    assert _code(lambda: canonicalize_action_v2({"type": "text", "text": "hi"}, deny)) == UNSUPPORTED_ACTION
    assert canonicalize_action_v2({"type": "text", "text": "hi"}, allow) == {"type": "type", "text": "hi"}

    # Unknown action type and profile-subset rejection
    assert _code(lambda: canonicalize_action_v2({"type": "teleport"}, deny)) == UNSUPPORTED_ACTION
    assert _code(lambda: canonicalize_action_v2({"type": "click", "x": 1, "y": 2}, _profile(supported_action_types=["done"]))) == UNSUPPORTED_ACTION
    assert _code(lambda: canonicalize_action_v2({"type": "click", "x": 1, "y": 2, "unknown": 1}, deny)) == INVALID_ACTION
    assert _code(lambda: canonicalize_action_v2([], deny)) == INVALID_ACTION
    assert _code(lambda: canonicalize_action_v2({"x": 1, "y": 2}, deny)) == INVALID_ACTION


def test_all_40_action_types_canonicalize_and_token_roundtrip():
    samples = v3_samples()
    assert {sample["type"] for sample in samples} == set(CANONICAL_ACTION_TYPES)
    norm = _profile(
        coord_space="norm1000",
        supported_action_types=ALL_ACTION_TYPES,
        max_actions=8,
    )
    for raw in samples:
        out = canonicalize_action_v2(raw, norm)
        expected = validate_v3_action(raw)
        assert out == expected
        assert all(value is not None for value in out.values())

    token_profile = _profile(
        fmt="action_tokens",
        coord_space="norm1000",
        supported_action_types=ALL_ACTION_TYPES,
        max_actions=8,
    )
    for raw in samples:
        expected = validate_v3_action(raw)
        action = normalize_action(expected, 1001, 1001)
        tokens = encode_action_v2(action, 1001, 1001)
        response = parse_response_v2(tokens, token_profile)
        assert response.actions == [expected]


def test_compact_roundtrip_sampled_actions():
    compact_profile = _profile(
        fmt="compact",
        coord_space="norm1000",
        supported_action_types=ALL_ACTION_TYPES,
        max_actions=8,
    )
    cases = [
        {"type": "click", "x": 10, "y": 20, "label": "Save", "button": "middle", "click_count": 2},
        {"type": "move", "dx": 12, "dy": -8, "speed": 500},
        {"type": "scroll", "dx": -40, "dy": 120, "x": 10, "y": 20},
        {"type": "type", "text": "hello world", "mode": "keystrokes", "interval_ms": 20},
        {"type": "key", "keys": "ctrl+s", "hold_ms": 150},
        {"type": "wait", "until_monotonic": 12.5},
        {"type": "annotate", "shape": "circle", "x": 100, "y": 200, "radius": 50, "color": "red"},
        {"type": "annotate", "shape": "polyline", "points": [[10, 20], [100, 200]], "stroke": "blue", "id": "p1", "canvas_id": "c1"},
        {"type": "annotate", "shape": "platter", "x": 10, "y": 20, "to_x": 200, "to_y": 100, "tint": "#222222", "radius": 12},
        {"type": "ink", "tool": "pen3", "points": [[10, 20], [100, 200]], "color": "red", "width": 3, "speed": 500},
        {"type": "ink", "tool": "selection", "op": "select", "points": [[10, 20], [100, 20], [100, 100]]},
        {"type": "ink", "tool": "text1", "x": 10, "y": 20, "text": "Hi there", "color": "#ffffff", "size": 20},
        {"type": "canvas", "op": "create", "id": "c1", "title": "Board"},
        {"type": "review", "x": 10, "y": 20, "duration_ms": 1000},
        {"type": "confirm", "x": 10, "y": 20, "duration_ms": 1000, "label": "Send"},
        {"type": "task_finish", "task_id": 3, "text": "ok"},
        {"type": "ink_move", "x": 100, "y": 200, "speed": 500},
        {"type": "ink_down", "x": 100, "y": 200, "tool": "pen3", "color": "red", "width": 4, "speed": 500},
        {"type": "ink_up", "x": 300, "y": 400, "speed": 600},
        {"type": "stroke", "tool": "pen5", "color": "blue", "width": 6, "speed": 800},
        {"type": "hold", "x": 100, "y": 200, "duration_ms": 300, "speed": 400},
        {"type": "append", "points": [[100, 200], [200, 300]], "speed": 700},
        {"type": "fill", "color": "yellow", "id": "f1", "canvas_id": "c1"},
    ]
    for raw in cases:
        expected = validate_v3_action(raw)
        line = encode_action_compact_v2(expected)
        response = parse_response_v2(line, compact_profile)
        assert response.actions == [expected]


# ---------------------------------------------------------------------------
# JSON response envelope and errors
# ---------------------------------------------------------------------------


def test_parse_json_envelope_validation():
    profile = _profile(coord_space="norm1000")

    response = parse_response_v2(
        json.dumps(
            {
                "schema": MODEL_OUTPUT_PROTOCOL,
                "thought": "plan",
                "message": "doing it",
                "coord_space": "norm1000",
                "x_trace_id": "abc",
                "action": {"type": "click", "x": 10, "y": 20},
            }
        ),
        profile,
    )
    assert response.actions == [{"type": "click", "x": 10, "y": 20}]
    assert response.thought == "plan"
    assert response.message == "doing it"
    assert response.confidence is None

    assert parse_response_v2(
        {"action": {"type": "click", "x": 10, "y": 20}, "thought": "t", "message": "m"},
        profile,
    ).thought == "t"

    assert _code(
        lambda: parse_response_v2({"action": {"type": "click", "x": 1, "y": 2}, "schema": "openskydive.model_output.v1"}, profile)
    ) == MALFORMED_OUTPUT
    assert _code(
        lambda: parse_response_v2({"action": {"type": "click", "x": 1, "y": 2}, "coord_space": "pixel"}, profile)
    ) == AMBIGUOUS_COORD_SPACE
    assert _code(
        lambda: parse_response_v2({"action": {"type": "click", "x": 1, "y": 2}, "extra": 1}, profile)
    ) == MALFORMED_OUTPUT
    assert _code(
        lambda: parse_response_v2({"action": {"type": "click", "x": 1, "y": 2}, "thought": 5}, profile)
    ) == MALFORMED_OUTPUT
    assert _code(
        lambda: parse_response_v2({"action": {"type": "click", "x": 1, "y": 2}, "message": []}, profile)
    ) == MALFORMED_OUTPUT

    # exactly one of action / actions, non-empty actions list of objects
    assert _code(
        lambda: parse_response_v2(
            {"action": {"type": "click", "x": 1, "y": 2}, "actions": [{"type": "click", "x": 1, "y": 2}]},
            profile,
        )
    ) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2({}, profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2({"actions": []}, profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2({"actions": "click"}, profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2({"actions": [1]}, profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2({"action": "click"}, profile)) == MALFORMED_OUTPUT

    # parse failures
    assert _code(lambda: parse_response_v2("not json", profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2("[]", profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2("", profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2(123, profile)) == MALFORMED_OUTPUT

    # action-level errors
    assert _code(
        lambda: parse_response_v2({"action": {"type": "key", "keys": "enter"}}, _profile(supported_action_types=["click"]))
    ) == UNSUPPORTED_ACTION
    assert _code(lambda: parse_response_v2({"action": {"type": "teleport"}}, profile)) == UNSUPPORTED_ACTION
    assert _code(lambda: parse_response_v2({"action": {"type": "click", "x": 1, "y": 2, "nope": 1}}, profile)) == INVALID_ACTION
    assert _code(lambda: parse_response_v2({"action": {"type": "click", "x": 1001, "y": 2}}, profile)) == COORDINATE_OUT_OF_RANGE


def test_parse_json_confidence_validation():
    profile = _profile(coord_space="norm1000")
    for value in (0, 100, 82.4, 82):
        response = parse_response_v2({"action": {"type": "click", "x": 1, "y": 2}, "confidence": value}, profile)
        assert response.confidence == float(value)

    for bad in (True, False, "80", None, float("nan"), float("inf"), -0.1, 100.1):
        assert _code(
            lambda bad=bad: parse_response_v2({"action": {"type": "click", "x": 1, "y": 2}, "confidence": bad}, profile)
        ) == INVALID_CONFIDENCE

    for confidences in ([86.0], [], None, [1, 2]):
        assert _code(
            lambda confidences=confidences: parse_response_v2(
                {"action": {"type": "click", "x": 1, "y": 2}, "confidences": confidences},
                profile,
            )
        ) == INVALID_CONFIDENCE

    # duplicate JSON confidence key
    duplicate_json = '{"action":{"type":"click","x":1,"y":2},"confidence":80,"confidence":90}'
    assert _code(lambda: parse_response_v2(duplicate_json, profile)) == INVALID_CONFIDENCE
    assert _code(lambda: parse_response_v2('{"action":{"type":"click","x":1,"y":2},"confidence":NaN}', profile)) == INVALID_CONFIDENCE

    # confidence disallowed when negotiation disabled it
    model_no_conf = build_profile(coord_space="norm1000", supported_action_types=["click"], confidence=False)
    negotiated = negotiate_profile(model_no_conf, default_client_capabilities(supported_action_types=["click"]))
    assert negotiated["accept_confidence"] is False
    assert _code(
        lambda: parse_response_v2({"action": {"type": "click", "x": 1, "y": 2}, "confidence": 80}, negotiated)
    ) == MALFORMED_OUTPUT


# ---------------------------------------------------------------------------
# Compact format parsing
# ---------------------------------------------------------------------------


def test_parse_compact_basic_and_multiaction():
    profile = _profile(fmt="compact", coord_space="norm1000", max_actions=3)
    response = parse_response_v2(
        "think: inspect screen\n# comment\nclick 322 634 conf=82.4",
        profile,
    )
    assert response.format == "compact"
    assert response.thought == "inspect screen"
    assert response.message == ""
    assert response.confidence == 82.4
    assert response.actions == [{"type": "click", "x": 322, "y": 634, "label": "ui element"}]

    multi = parse_response_v2("click 10 20 Target\nkey enter conf=75", profile)
    assert [a["type"] for a in multi.actions] == ["click", "key"]
    assert multi.actions[0]["label"] == "Target"
    assert multi.confidence == 75.0

    # optional think line absent / code fence handling
    fenced = parse_response_v2("```compact\nclick 1 2\n```", profile)
    assert fenced.actions[0]["x"] == 1 and fenced.actions[0]["y"] == 2


def test_parse_compact_type_preserves_literal_text_and_options():
    profile = _profile(fmt="compact", coord_space="norm1000", max_actions=8)
    response = parse_response_v2(
        "\n".join(
            [
                "type S3_FILE_URL=",
                "type log2=",
                "type E=m",
                "type y=",
                "type bear ",
                "type  11 ",
                "type mode=keystrokes interval_ms=20 hello there",
                "type text=hello",
            ]
        ),
        profile,
    )
    assert response.actions == [
        {"type": "type", "text": "S3_FILE_URL="},
        {"type": "type", "text": "log2="},
        {"type": "type", "text": "E=m"},
        {"type": "type", "text": "y="},
        {"type": "type", "text": "bear "},
        {"type": "type", "text": " 11 "},
        {"type": "type", "text": "hello there", "mode": "keystrokes", "interval_ms": 20},
        {"type": "type", "text": "hello"},
    ]

    for text in ("S3_FILE_URL=", "log2=", "E=m", "y=", "bear ", " 11 ", " The New York Times", "E=m conf=80"):
        line = encode_action_compact_v2({"type": "type", "text": text})
        parsed = parse_response_v2(line, profile)
        assert parsed.actions == [{"type": "type", "text": text}]


def test_parse_compact_coordinate_spaces():
    pixel = _profile(
        fmt="compact",
        coord_space="pixel",
        frame={"width": 1280, "height": 720},
        max_actions=3,
    )
    response = parse_response_v2(
        "click 412 456\nmove +64 -36 speed=1200\nscroll px 120 -40 x=412 y=456",
        pixel,
    )
    assert response.actions[0] == {"type": "click", "x": 322, "y": 634, "label": "ui element"}
    assert response.actions[1] == {"type": "move", "dx": 50, "dy": -50, "speed": 1200.0}
    assert response.actions[2] == {"type": "scroll", "dx": -40, "dy": 120, "x": 322, "y": 634}

    unit = _profile(fmt="compact", coord_space="unit_float", max_actions=5)
    response = parse_response_v2(
        "click 0.25 0.5\nmove +0.05 -0.025 speed=500\npen3 color=red 0.1,0.2 0.3,0.4\n"
        "circle 0.1 0.2 0.05 color=red\nannotate circle 0.1 0.2 -1 -1 radius=0.05 hi",
        unit,
    )
    assert response.actions[0] == {"type": "click", "x": 250, "y": 500, "label": "ui element"}
    assert response.actions[1] == {"type": "move", "dx": 50, "dy": -25, "speed": 500.0}
    assert response.actions[2]["points"] == [[100, 200], [300, 400]]
    assert response.actions[3] == {"type": "annotate", "shape": "circle", "x": 100, "y": 200, "radius": 50, "color": "red"}
    assert response.actions[4] == {"type": "annotate", "shape": "circle", "x": 100, "y": 200, "radius": 50, "text": "hi"}

    grid = _profile(fmt="compact", coord_space="grid100", max_actions=1)
    response = parse_response_v2("click 0 99", grid)
    assert response.actions[0]["x"] == 5 and response.actions[0]["y"] == 995


def test_parse_compact_errors_and_confidence():
    profile = _profile(fmt="compact", coord_space="norm1000", max_actions=3)
    unit = _profile(fmt="compact", coord_space="unit_float")
    pixel = _profile(fmt="compact", coord_space="pixel", frame={"width": 1280, "height": 720})

    assert _code(lambda: parse_response_v2(123, profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2("click 10 20\nbogus 1 2", profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2("click 10", profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2("stroke", profile)) == MALFORMED_OUTPUT

    # strict numeric coordinate tokens
    assert _code(lambda: parse_response_v2("click 322.5 634", profile)) == COORDINATE_OUT_OF_RANGE
    assert _code(lambda: parse_response_v2("click 1001 0", profile)) == COORDINATE_OUT_OF_RANGE

    # unit_float/pixel range validation + clamp
    assert _code(lambda: parse_response_v2("click 1.2 0.5", unit)) == COORDINATE_OUT_OF_RANGE
    clamped = parse_response_v2("click 1.2 0.5", unit, clamp_policy="clamp")
    assert clamped.actions[0]["x"] == 1000 and clamped.actions[0]["y"] == 500
    assert _code(lambda: parse_response_v2("click 1300 800", pixel)) == COORDINATE_OUT_OF_RANGE
    clamped_pixel = parse_response_v2("click 1300 800", pixel, clamp_policy="clamp")
    assert clamped_pixel.actions[0]["x"] == 1000 and clamped_pixel.actions[0]["y"] == 1000

    # confidence validation: one scalar on final line only
    assert _code(lambda: parse_response_v2("click 10 20 conf=101", profile)) == INVALID_CONFIDENCE
    assert _code(lambda: parse_response_v2("click 10 20 conf=abc", profile)) == INVALID_CONFIDENCE
    assert _code(lambda: parse_response_v2("click 10 20 conf=80\nclick 30 40 conf=70", profile)) == INVALID_CONFIDENCE
    assert _code(lambda: parse_response_v2("click 10 20 conf=80\nkey enter", profile)) == INVALID_CONFIDENCE

    # max actions and unsupported action type
    four = "click 1 2\nclick 3 4\nclick 5 6\nclick 7 8"
    assert _code(lambda: parse_response_v2(four, profile)) == TOO_MANY_ACTIONS
    limit_two = _profile(
        fmt="compact", coord_space="norm1000", supported_action_types=["click"], max_actions=2
    )
    assert _code(lambda: parse_response_v2("click 1 2\nclick 3 4\nclick 5 6", limit_two)) == TOO_MANY_ACTIONS
    click_only = _profile(fmt="compact", coord_space="norm1000", supported_action_types=["click"])
    assert _code(lambda: parse_response_v2("key enter", click_only)) == UNSUPPORTED_ACTION


# ---------------------------------------------------------------------------
# action_tokens format parsing
# ---------------------------------------------------------------------------


MANUAL_CLICK_TOKENS = [
    "<|act_click|>",
    "<|x_322|>",
    "<|y_634|>",
    "<|empty|>",
    "<|none|>",
    "<|none|>",
]


def test_parse_action_tokens_basic_chunk_and_confidence():
    profile = _profile(fmt="action_tokens", coord_space="norm1000", max_actions=3)

    response = parse_response_v2(MANUAL_CLICK_TOKENS, profile)
    assert response.format == "action_tokens"
    assert response.actions == [{"type": "click", "x": 322, "y": 634}]
    assert response.confidence is None

    response_str = parse_response_v2(" ".join(MANUAL_CLICK_TOKENS) + " <|conf|> 82.4 <|text_end|>", profile)
    assert response_str.actions == [{"type": "click", "x": 322, "y": 634}]
    assert response_str.confidence == 82.4

    response_no_end = parse_response_v2(list(MANUAL_CLICK_TOKENS) + ["<|conf|>", "80"], profile)
    assert response_no_end.confidence == 80.0

    # chunk framing with low-level ink sequence
    actions = [
        normalize_action({"type": "ink_down", "x": 100, "y": 200, "tool": "pen3"}, 1001, 1001),
        normalize_action({"type": "append", "points": [[200, 300], [300, 400]]}, 1001, 1001),
        normalize_action({"type": "ink_up"}, 1001, 1001),
    ]
    chunk = encode_chunk_v2(actions, 1001, 1001)
    assert chunk[0] == "<|chunk_bos|>" and chunk[-1] == "<|chunk_eos|>"
    response_chunk = parse_response_v2(chunk, profile)
    assert [a["type"] for a in response_chunk.actions] == ["ink_down", "append", "ink_up"]
    assert response_chunk.actions[0]["tool"] == "pen3"
    assert response_chunk.actions[1]["points"] == [[200, 300], [300, 400]]

    # single action via encoder helper
    encoded = encode_action_v2(normalize_action({"type": "click", "x": 322, "y": 634}, 1001, 1001), 1001, 1001)
    assert parse_response_v2(encoded, profile).actions == [{"type": "click", "x": 322, "y": 634}]


def test_parse_action_tokens_errors():
    profile = _profile(fmt="action_tokens", coord_space="norm1000", max_actions=3)
    click_only = _profile(
        fmt="action_tokens", coord_space="norm1000", supported_action_types=["click"]
    )

    assert _code(lambda: parse_response_v2([], profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2("", profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2(123, profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2(["<|act_click|>", 1], profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2(["<|act_click|>", "<|x_001|>"], profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2(["<|act_click|>", "<|x_1001|>", "<|y_001|>", "<|empty|>", "<|none|>", "<|none|>"], profile)) == MALFORMED_OUTPUT

    # chunk framing errors
    assert _code(lambda: parse_response_v2(["<|chunk_bos|>", *MANUAL_CLICK_TOKENS], profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2([*MANUAL_CLICK_TOKENS, "<|chunk_eos|>"], profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2(["<|chunk_bos|>", "<|chunk_eos|>"], profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2(["<|chunk_bos|>", "<|chunk_bos|>", *MANUAL_CLICK_TOKENS, "<|chunk_eos|>"], profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2(["<|chunk_bos|>", "<|act_sep|>", *MANUAL_CLICK_TOKENS, "<|chunk_eos|>"], profile)) == MALFORMED_OUTPUT
    assert _code(lambda: parse_response_v2([*MANUAL_CLICK_TOKENS, "<|act_sep|>"], profile)) == MALFORMED_OUTPUT

    # too many actions in a chunk
    four = encode_chunk_v2(
        [normalize_action({"type": "click", "x": i * 100, "y": 100}, 1001, 1001) for i in range(4)],
        1001,
        1001,
    )
    assert _code(lambda: parse_response_v2(four, profile)) == TOO_MANY_ACTIONS

    # unsupported action type
    key_tokens = encode_action_v2(normalize_action({"type": "key", "keys": "enter"}, 1001, 1001), 1001, 1001)
    assert _code(lambda: parse_response_v2(key_tokens, click_only)) == UNSUPPORTED_ACTION

    # confidence extension errors
    assert _code(lambda: parse_response_v2(list(MANUAL_CLICK_TOKENS) + ["<|conf|>", "101"], profile)) == INVALID_CONFIDENCE
    assert _code(lambda: parse_response_v2(list(MANUAL_CLICK_TOKENS) + ["<|conf|>", "abc"], profile)) == INVALID_CONFIDENCE
    assert _code(lambda: parse_response_v2(list(MANUAL_CLICK_TOKENS) + ["<|conf|>", "<|text_end|>"], profile)) == INVALID_CONFIDENCE
    assert _code(
        lambda: parse_response_v2(
            list(MANUAL_CLICK_TOKENS) + ["<|conf|>", "80", "<|text_end|>", "<|conf|>", "70"],
            profile,
        )
    ) == INVALID_CONFIDENCE
    assert _code(
        lambda: parse_response_v2(
            list(MANUAL_CLICK_TOKENS) + ["<|conf|>", "80", "<|act_click|>"],
            profile,
        )
    ) == MALFORMED_OUTPUT

    # confidence rejected when negotiation disables confidence
    model_no_conf = build_profile(
        format="action_tokens",
        coord_space="norm1000",
        supported_action_types=["click"],
        confidence=False,
    )
    negotiated = negotiate_profile(
        model_no_conf,
        default_client_capabilities(supported_action_types=["click"]),
    )
    assert negotiated["accept_confidence"] is False
    assert _code(
        lambda: parse_response_v2(list(MANUAL_CLICK_TOKENS) + ["<|conf|>", "80"], negotiated)
    ) == MALFORMED_OUTPUT


def test_parse_alias_and_build_profile_helpers():
    normalized = validate_model_profile(
        {
            "protocol": MODEL_OUTPUT_PROTOCOL,
            "format": "json",
            "coord_space": "norm1000",
            "supported_action_types": ["click"],
        }
    )
    response = canonicalize_response({"action": {"type": "click", "x": 1, "y": 2}}, normalized)
    assert isinstance(response, CanonicalResponse)
    assert response.actions == [{"type": "click", "x": 1, "y": 2}]

    built = build_profile(
        format="compact",
        coord_space="unit_float",
        supported_action_types=["click"],
        confidence=True,
        max_actions=2,
    )
    assert built["format"] == "compact"
    assert built["coord_space"] == "unit_float"
    assert built["confidence"] is True
    assert built["max_actions"] == 2

    pixel = build_profile(
        coord_space="pixel",
        supported_action_types=["click"],
        frame={"width": 1280, "height": 720},
    )
    assert pixel["frame"] == {"width": 1280, "height": 720}


def test_model_output_key_aliases_are_canonicalized_before_wire_validation():
    compact = _profile(
        fmt="compact",
        coord_space="norm1000",
        supported_action_types=ALL_ACTION_TYPES,
        max_actions=3,
    )
    assert parse_response_v2("key win+r", compact).actions == [{"type": "key", "keys": "meta+r"}]
    assert parse_response_v2("key return", compact).actions == [{"type": "key", "keys": "enter"}]
    assert parse_response_v2("key ctrl + shift + s hold_ms=50", compact).actions == [
        {"type": "key", "keys": "ctrl+shift+s", "hold_ms": 50},
    ]
    # Engineering capability: compact annotation/ink outputs parse to base actions.
    assert parse_response_v2("circle 500 500 100", compact).actions == [
        {"type": "annotate", "shape": "circle", "x": 500, "y": 500, "radius": 100},
    ]
    assert parse_response_v2("pen 100 200 120 220", compact).actions == [
        {"type": "ink", "tool": "pen", "points": [[100, 200], [120, 220]]},
    ]

    json_profile = _profile(fmt="json", coord_space="norm1000", supported_action_types=["key"])
    assert parse_response_v2({"action": {"type": "key", "keys": "win+r"}}, json_profile).actions == [
        {"type": "key", "keys": "meta+r"},
    ]
    token_profile = _profile(
        fmt="action_tokens", coord_space="norm1000", supported_action_types=["key"]
    )
    assert parse_response_v2(["<|act_key|>", "win+r", "<|none|>"], token_profile).actions == [
        {"type": "key", "keys": "meta+r"},
    ]


def test_model_output_key_down_up_aliases_and_legacy_aliases():
    compact = _profile(
        fmt="compact",
        coord_space="norm1000",
        supported_action_types=["key", "key_down", "key_up", "click", "wait", "done", "noop", "annotate"],
        max_actions=3,
    )
    assert parse_response_v2("key_down win\nkey_up return", compact).actions == [
        {"type": "key_down", "keys": "meta"},
        {"type": "key_up", "keys": "enter"},
    ]

    json_profile = _profile(
        fmt="json",
        coord_space="norm1000",
        supported_action_types=["key_down", "key_up"],
    )
    assert parse_response_v2(
        {"actions": [
            {"type": "key_down", "keys": "win"},
            {"type": "key_up", "keys": "return"},
        ]},
        json_profile,
    ).actions == [
        {"type": "key_down", "keys": "meta"},
        {"type": "key_up", "keys": "enter"},
    ]

    token_profile = _profile(
        fmt="action_tokens",
        coord_space="norm1000",
        supported_action_types=["key_down", "key_up"],
        max_actions=3,
    )
    encoded = encode_chunk_v2(
        [
            normalize_action({"type": "key_down", "keys": "win"}, 1001, 1001),
            normalize_action({"type": "key_up", "keys": "return"}, 1001, 1001),
        ],
        1001,
        1001,
    )
    assert parse_response_v2(encoded, token_profile).actions == [
        {"type": "key_down", "keys": "meta"},
        {"type": "key_up", "keys": "enter"},
    ]

    allow = negotiate_profile(
        build_profile(coord_space="norm1000", supported_action_types=ALL_ACTION_TYPES),
        _caps(supported_action_types=ALL_ACTION_TYPES, allow_legacy_aliases=True),
    )
    deny = _profile(coord_space="norm1000")
    assert canonicalize_action_v2({"type": "press", "keys": "return"}, allow) == {
        "type": "key", "keys": "enter",
    }
    assert canonicalize_action_v2({"type": "single_click", "x": 1, "y": 2}, allow) == {
        "type": "click", "x": 1, "y": 2,
    }
    assert canonicalize_action_v2({"type": "sleep", "duration_ms": 10}, allow) == {
        "type": "wait", "duration_ms": 10,
    }
    assert canonicalize_action_v2({"type": "finish", "text": "ok"}, allow) == {
        "type": "done", "text": "ok",
    }
    assert canonicalize_action_v2({"type": "idle"}, allow) == {"type": "noop"}
    assert canonicalize_action_v2(
        {"type": "annotate", "shape": "rectangle", "x": 1, "y": 2, "to_x": 3, "to_y": 4},
        allow,
    )["shape"] == "rect"
    assert _code(lambda: canonicalize_action_v2({"type": "press", "keys": "enter"}, deny)) == UNSUPPORTED_ACTION


def test_parse_compact_thought_comment_confidence_and_inline_fence():
    compact = _profile(
        fmt="compact",
        coord_space="norm1000",
        supported_action_types=ALL_ACTION_TYPES,
        max_actions=3,
    )
    response = parse_response_v2("think: may contain conf=80\nclick 1 2 conf=90", compact)
    assert response.thought == "may contain conf=80"
    assert response.confidence == 90.0
    assert response.actions[0]["x"] == 1

    response = parse_response_v2("click 1 2 conf=90\nthought: done after", compact)
    assert response.confidence == 90.0
    assert response.actions[0]["x"] == 1

    assert _code(
        lambda: parse_response_v2("click 1 2 conf=90\nclick 3 4", compact)
    ) == INVALID_CONFIDENCE

    pixel = _profile(
        fmt="compact",
        coord_space="pixel",
        frame={"width": 1280, "height": 720},
        supported_action_types=["click"],
    )
    assert parse_response_v2("```compact click 412 456", pixel).actions == [
        {"type": "click", "x": 322, "y": 634, "label": "ui element"},
    ]


def test_action_token_three_action_chunk_with_single_confidence():
    profile = _profile(
        fmt="action_tokens",
        coord_space="norm1000",
        supported_action_types=["click", "key", "done"],
        max_actions=3,
    )
    actions = [
        normalize_action({"type": "click", "x": 1, "y": 2}, 1001, 1001),
        normalize_action({"type": "key", "keys": "ctrl+s"}, 1001, 1001),
        normalize_action({"type": "done", "text": "ok"}, 1001, 1001),
    ]
    chunk = encode_chunk_v2(actions, 1001, 1001) + ["<|conf|>", "82.5", "<|text_end|>"]
    for response in (chunk, " ".join(chunk)):
        parsed = parse_response_v2(response, profile)
        assert [a["type"] for a in parsed.actions] == ["click", "key", "done"]
        assert parsed.actions[1]["keys"] == "ctrl+s"
        assert parsed.confidence == 82.5
