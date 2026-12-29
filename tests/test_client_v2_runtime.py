"""Client runtime support for every openskydive.actions.v3.1 action.

These tests exercise the client compatibility boundary: canonical v3 actions
are denormalized to pixel actions and executed by the virtual desktop, plus
Windows dispatch mappings for the new v2 input actions.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from openskydive.actions import Action
from openskydive.backends.base import ActionResult
from openskydive.backends.browser import BrowserRuntime
from openskydive.backends.real import RealRuntime
from openskydive.backends.virtual import VirtualRuntime
from openskydive.gateway.adapters import AdapterRegistry, StepProviderAdapter, SessionConfig, TurnRequest
from openskydive.protocol.actions_v3 import (
    CANONICAL_ACTION_TYPES,
    action_v3_to_pixel,
    validate_v3_action,
)
from openskydive.protocol.client_v2 import (
    default_client_capabilities,
    negotiate_profile,
    parse_response_v2,
)
from openskydive.protocol import encode_frame_message, validate_frame_message
from openskydive.providers.base import Provider, Usage

from time_limits import HANG_S


def _v3_samples() -> list[dict]:
    return [
        {"type": "open_app", "text": "Notes"},
        {"type": "click", "x": 100, "y": 200, "label": "Save", "button": "left", "click_count": 1},
        {"type": "double_click", "x": 100, "y": 200, "label": "Open"},
        {"type": "right_click", "x": 100, "y": 200, "label": "Menu"},
        {"type": "middle_click", "x": 100, "y": 200, "label": "Tab"},
        {"type": "move", "x": 100, "y": 200, "speed": 1200},
        {"type": "drag", "x": 10, "y": 20, "to_x": 300, "to_y": 400, "path": [[10, 20], [150, 200], [300, 400]], "label": "drag", "button": "left", "speed": 250},
        {"type": "mouse_down", "x": 10, "y": 20, "button": "right"},
        {"type": "mouse_up", "button": "right"},
        {"type": "release"},
        {"type": "scroll", "amount": -4, "axis": "horizontal", "fingers": 2, "x": 500, "y": 600},
        {"type": "scroll", "dx": -40, "dy": 120, "x": 10, "y": 20},
        {"type": "type", "text": "hello\nworld", "mode": "keystrokes", "interval_ms": 25},
        {"type": "key", "keys": "ctrl+shift+s", "hold_ms": 50},
        {"type": "key_down", "keys": "shift"},
        {"type": "key_up", "keys": "shift"},
        {"type": "wait", "duration_ms": 1},
        {"type": "wait", "until_monotonic": 0.0},
        {"type": "annotate", "shape": "line", "x": 10, "y": 20, "to_x": 100, "to_y": 200, "stroke": "blue", "width": 3},
        {"type": "annotate", "shape": "circle", "x": 100, "y": 200, "radius": 50},
        {"type": "annotate", "shape": "arc", "x": 100, "y": 200, "radius": 50, "start_degrees": 0, "end_degrees": 180, "color": "#ff0000"},
        {"type": "annotate", "shape": "polyline", "points": [[10, 20], [100, 200], [300, 400]], "stroke": "blue", "fill": "#00ff0080", "id": "p1", "canvas_id": "c1"},
        {"type": "annotate", "shape": "label", "x": 10, "y": 20, "text": "Title", "style": "headline", "font": "Arial", "size": 24, "emphasized": True, "id": "l1"},
        {"type": "annotate", "shape": "platter", "x": 10, "y": 20, "to_x": 200, "to_y": 100, "tint": "#22222280", "radius": 12},
        {"type": "annotate", "shape": "arrow", "x": 10, "y": 20, "to_x": 100, "to_y": 200},
        {"type": "annotate", "shape": "text", "x": 10, "y": 20, "text": "Hello", "color": "red"},
        {"type": "annotate", "shape": "rect", "x": 10, "y": 20, "to_x": 100, "to_y": 200, "fill": "#ff0000"},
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
        {"type": "hold", "x": 100, "y": 200, "duration_ms": 5, "speed": 400},
        {"type": "append", "points": [[100, 200], [200, 300]], "speed": 700},
        {"type": "fill", "color": "yellow", "id": "f1", "canvas_id": "c1"},
        {"type": "canvas", "op": "create", "id": "c1", "title": "Board"},
        {"type": "canvas", "op": "select", "id": "c1"},
        {"type": "canvas_list"},
        {"type": "clear"},
        {"type": "inspect"},
        {"type": "review", "x": 10, "y": 20, "duration_ms": 1000},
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


def _one_per_type() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for raw in _v3_samples():
        out.setdefault(raw["type"], raw)
    return out


def test_v3_samples_cover_all_40_actions():
    assert set(_one_per_type()) == set(CANONICAL_ACTION_TYPES)
    assert len(CANONICAL_ACTION_TYPES) == 40


def test_direct_json_and_desktop_tools_share_the_canonical_vocabulary():
    from openskydive.providers.base import PlanContext
    from openskydive.providers.desktop_stream import decode_desktop
    from openskydive.providers.openai_compat import _decode_json_schema, _desktop_tool, _pixel_action_schema

    ctx = PlanContext("Test", 1, Image.new("RGB", (1001, 1001)), (1001, 1001), accept_norm1000=True)
    options = _pixel_action_schema(ctx)["properties"]["action"]["anyOf"]
    assert {t for opt in options for t in opt["properties"]["type"]["enum"]} == set(CANONICAL_ACTION_TYPES)
    steps = _desktop_tool(vision_only=False)["function"]["parameters"]["properties"]["steps"]
    assert set(steps["items"]["properties"]["type"]["enum"]) == set(CANONICAL_ACTION_TYPES)
    for sample in _v3_samples():
        expected = validate_v3_action(sample)
        result = _decode_json_schema(json.dumps({"action": sample}), ctx)
        assert json.loads(result)["action"] == expected
        call = decode_desktop(json.dumps({"steps": [sample]}), vision_only=False, frame_size=ctx.pixel_frame)
        assert call["steps"] == [expected]


def test_virtual_runtime_executes_every_canonical_action():
    async def run():
        rt = VirtualRuntime()
        rt.desktop.focus = "notes:editor"
        rt.desktop.overlay.apply(Action(type="canvas", op="create", drawing_id="c1", title="Board"))
        samples = _one_per_type()
        samples["canvas"] = {"type": "canvas", "op": "create", "id": "c2", "title": "Board 2"}
        results: dict[str, ActionResult] = {}
        for atype, raw in samples.items():
            canonical = validate_v3_action(raw)
            pixel = action_v3_to_pixel(canonical, 1280, 800)
            if atype == "open_app":
                rt.desktop.active_app = None
            if atype in {"append", "ink_up"}:
                rt.desktop.overlay.lift()
                rt.desktop.overlay.apply(Action(type="ink_down", x=100, y=200, tool="pen", color="red"))
            if atype == "fill":
                rt.desktop.overlay.lift()
                rt.desktop.overlay.clear()
                rt.desktop.overlay.apply(Action(type="ink", tool="selection", op="select",
                                                points=[[100, 100], [400, 100], [400, 400], [100, 400]]))
                raw = {"type": "fill", "color": "yellow"}
                pixel = action_v3_to_pixel(validate_v3_action(raw), 1280, 800)
            if atype == "stroke":
                # Keep a stroke config valid without needing an active down tool.
                raw = {"type": "stroke", "tool": "pen5", "color": "blue"}
                pixel = action_v3_to_pixel(validate_v3_action(raw), 1280, 800)
            if atype in {"type", "key"}:
                rt.desktop.focus = "notes:editor"
            if atype == "canvas_list":
                rt.desktop.overlay.apply(Action(type="canvas", op="select", drawing_id="c1"))
            result = await rt.execute(pixel)
            results[atype] = result
            if atype in {"confirm", "review"}:
                assert not result.ok and result.code == "confirmation_required", (atype, result)
            else:
                assert result.ok, (atype, result.detail)
        rt.close()
        assert set(results) == set(CANONICAL_ACTION_TYPES)
    asyncio.run(run())


def test_virtual_runtime_paint_flow_draws_line_circle_and_fill():
    from openskydive.protocol.actions_v3 import pixel_to_norm1000

    def nx(v):
        return pixel_to_norm1000(v, 1280)

    def ny(v):
        return pixel_to_norm1000(v, 800)

    async def run():
        rt = VirtualRuntime()
        rt.desktop.active_app = None
        raw_actions = [
            {"type": "clear"},
            {"type": "ink", "tool": "pen2", "points": [[nx(100), ny(100)], [nx(500), ny(100)]], "color": "#ff0000", "width": 10},
            {"type": "annotate", "shape": "circle", "x": nx(300), "y": ny(300), "radius": nx(60), "color": "#0000ff", "width": 6},
            {"type": "ink", "tool": "selection", "op": "select",
             "points": [[nx(600), ny(200)], [nx(800), ny(200)], [nx(800), ny(400)], [nx(600), ny(400)]]},
            {"type": "fill", "color": "#ffff00"},
        ]
        for raw in raw_actions:
            pixel = action_v3_to_pixel(validate_v3_action(raw), 1280, 800)
            res = await rt.execute(pixel)
            assert res.ok, (raw, res.detail)
        img = await rt.capture()
        r, g, b = img.getpixel((300, 100))
        assert r > 180 and g < 120 and b < 120, (r, g, b)
        # circle border at x=360, y=300 should be blue-ish (or partially blended)
        r2, g2, b2 = img.getpixel((360, 300))
        assert b2 > 150 and r2 < 140, (r2, g2, b2)
        # interior selection fill at 700,300 is yellow-ish
        r3, g3, b3 = img.getpixel((700, 300))
        assert r3 > 180 and g3 > 180 and b3 < 120, (r3, g3, b3)
        rt.close()
    asyncio.run(run())


def test_client_capabilities_and_v2_profile_negotiation():
    rt = VirtualRuntime()
    caps = rt.client_capabilities()
    assert caps["protocol"] == "openskydive.client_compat.v2.1"
    assert len(caps["supported_action_types"]) == 40
    assert caps["max_actions"] == 8

    model_profile = {
        "protocol": "openskydive.model_output.v2.1",
        "format": "json",
        "coord_space": "norm1000",
        "supported_action_types": list(CANONICAL_ACTION_TYPES),
        "confidence": True,
        "max_actions": 3,
    }
    negotiated = negotiate_profile(model_profile, caps)
    assert negotiated["coord_space"] == "norm1000"
    assert negotiated["max_actions"] == 3 and negotiated["accept_confidence"] is True

    browser = BrowserRuntime("https://example.org/", (320, 400))
    bcaps = browser.client_capabilities()
    assert set(bcaps["supported_action_types"]) < set(CANONICAL_ACTION_TYPES)
    assert "ink" not in bcaps["supported_action_types"]
    assert "open_app" not in bcaps["supported_action_types"]


# --------------------------------------------------------------- real Windows


class _FakeTime:
    def sleep(self, seconds):
        return None


def _capture_inputs(monkeypatch):
    from openskydive.backends import real

    calls: list[list[tuple]] = []

    def fake_send(inputs):
        snap = []
        for inp in inputs:
            if inp.type == 0:
                snap.append(("mouse", int(inp.mi.dwFlags), int(inp.mi.mouseData)))
            else:
                snap.append(("key", int(inp.ki.wVk), int(inp.ki.wScan), int(inp.ki.dwFlags)))
        calls.append(snap)

    monkeypatch.setattr(real, "_send_inputs", fake_send)
    monkeypatch.setattr(real, "time", _FakeTime())
    return calls


@pytest.mark.skipif(not __import__("sys").platform == "win32", reason="Windows dispatch")
def test_windows_v2_input_dispatch_mappings(monkeypatch):
    from openskydive.backends import real

    calls = _capture_inputs(monkeypatch)
    rt = RealRuntime.__new__(RealRuntime)
    rt._size = (1280, 800)
    rt._overlay = None
    rt._overlay_apply = lambda *a, **k: ActionResult(True, "overlay ok")
    rt._move_to_win = lambda *a, **k: None
    rt._cursor_pos_win = lambda: (100, 100)
    rt.input_obscured = lambda *a, **k: False

    # middle click with count 2
    res = rt._execute_windows(Action(type="click", x=50, y=60, button="middle", click_count=2), speed=0)
    assert res.ok
    flags = [ev[1] for call in calls for ev in call if ev[0] == "mouse"]
    assert real.MOUSEEVENTF_MIDDLEDOWN in flags and real.MOUSEEVENTF_MIDDLEUP in flags
    assert flags.count(real.MOUSEEVENTF_MIDDLEDOWN) == 2

    # relative move from current cursor
    calls.clear()
    res = rt._execute_windows(Action(type="move", dx=25, dy=-10), speed=0)
    assert res.ok
    # mouse down / up / release roundtrip
    calls.clear()
    res = rt._execute_windows(Action(type="mouse_down", x=10, y=20, button="right"), speed=0)
    assert res.ok and rt._held_mouse == ["right"]
    res = rt._execute_sync(Action(type="release"), 0, 1000)
    assert res.ok and rt._held_mouse == []
    ups = [ev[1] for call in calls for ev in call if ev[0] == "mouse"]
    assert real.MOUSEEVENTF_RIGHTUP in ups

    # key_down / key_up tracking
    calls.clear()
    res = rt._execute_windows(Action(type="key_down", keys="shift"), speed=0)
    assert res.ok and 0x10 in rt._held_vks
    res = rt._execute_windows(Action(type="key_up", keys="shift"), speed=0)
    assert res.ok and 0x10 not in rt._held_vks
    ups_k = [ev for call in calls for ev in call if ev[0] == "key" and ev[3] & real.KEYEVENTF_KEYUP]
    assert any(ev[1] == 0x10 for ev in ups_k)

    # pixel scroll maps to wheel events; multi-finger fails closed
    calls.clear()
    res = rt._execute_windows(Action(type="scroll", dx=0, dy=200), speed=0)
    assert res.ok
    wheel = [ev for call in calls for ev in call if ev[0] == "mouse" and ev[1] == real.MOUSEEVENTF_WHEEL]
    assert wheel and wheel[0][2] != 0
    res = rt._execute_windows(Action(type="scroll", amount=1, fingers=3), speed=0)
    assert not res.ok and res.code == "unsupported_action"

    # control actions never self-approve
    res = rt._execute_sync(Action(type="confirm", x=10, y=20, duration_ms=100), 0, 1000)
    assert not res.ok and res.code == "confirmation_required"
    res = rt._execute_sync(Action(type="task_finish", task_id=4, text="done"), 0, 1000)
    assert res.ok


# ----------------------------------------------------- gateway v2 model profile


class _V2Provider(Provider):
    def __init__(self, chunks: list[str]):
        super().__init__()
        self.chunks = chunks

    async def stream_raw(self, ctx):
        for chunk in self.chunks:
            yield chunk


def _frame(session_id: str, seq: int = 1):
    img = Image.new("RGB", (320, 240), "white")
    msg, _ = encode_frame_message(img, session_id=session_id, frame_seq=seq, screen_size=img.size)
    return validate_frame_message(msg, expected_session_id=session_id)


@pytest.mark.parametrize("fmt,response", [
    ("json", json.dumps({
        "thought": "paint",
        "actions": [
            {"type": "ink_down", "x": 100, "y": 200, "tool": "pen3", "color": "red"},
            {"type": "append", "points": [[200, 300], [300, 400]]},
            {"type": "ink_up"},
        ],
        "confidence": 82.4,
    })),
    ("compact", "ink_down 100 200 tool=pen3 color=red\nappend 200,300 300,400\nink_up conf=82.4"),
    ("action_tokens", " ".join(__import__("openskydive.action_codec_v2", fromlist=["encode_chunk_v2"]).encode_chunk_v2(
        [
            Action(type="ink_down", x=100, y=200, tool="pen3", color="red"),
            Action(type="append", points=[[200, 300], [300, 400]]),
            Action(type="ink_up"),
        ], 1001, 1001,
    ) + ["<|conf|>", "82.4", "<|text_end|>"])),
])
def test_gateway_v2_model_profile_parses_new_actions(fmt, response):
    async def run():
        profile = {
            "protocol": "openskydive.model_output.v2.1",
            "format": fmt,
            "coord_space": "norm1000",
            "supported_action_types": list(CANONICAL_ACTION_TYPES),
            "confidence": True,
            "max_actions": 3,
        }
        provider = _V2Provider([response[i:i + 7] for i in range(0, len(response), 7)])
        adapter = StepProviderAdapter(route="v2-test", provider_factory=lambda: provider)
        session = await adapter.open(SessionConfig(
            session_id="s_v2", task="paint", metadata={"model_profile": profile},
        ))
        req = TurnRequest(session_id="s_v2", turn_id="t1", obs_seq=1, step=1, frame=_frame("s_v2"))
        events = [ev async for ev in session.infer(req)]
        await session.close()
        actions = [ev.data["action"] for ev in events if ev.kind == "action"]
        assert [a["type"] for a in actions] == ["ink_down", "append", "ink_up"]
        action_events = [ev for ev in events if ev.kind == "action"]
        assert action_events[0].data.get("confidence") == 82.4
        assert "confidence" not in action_events[1].data
        assert all(ev.data.get("response_action_count") == 3 for ev in action_events)
        assert events[-1].kind == "turn_completed"
    asyncio.run(run())


def test_agent_control_actions_inspect_and_confirm_never_self_approve():
    from openskydive.agent import AgentEngine
    from openskydive.config import Settings
    from openskydive.providers.base import Provider
    from openskydive.store import Store

    class Script(Provider):
        def __init__(self, *replies):
            super().__init__()
            self.replies = replies
            self.requests = []

        async def stream_raw(self, ctx):
            self.requests.append(ctx)
            yield json.dumps({"actions": self.replies[len(self.requests) - 1]})

    async def scenario():
        cfg = Settings(
            local_fast_commands=False, cursor_speed=0, step_delay_ms=0, monitor="off",
            grounding_anchor=False, ui_settle=False,
        )
        # inspect forces a fresh observation; confirm surfaces the handshake and
        # only continues after user approval; neither sends desktop input.
        plan = Script(
            [{"type": "inspect"}],
            [{"type": "confirm", "x": 10, "y": 20, "duration_ms": 1000, "label": "Send"}],
            [{"type": "done", "text": "ok"}],
        )
        rt = VirtualRuntime()
        store = Store(":memory:")
        engine = AgentEngine(cfg, rt, store, provider=plan)
        seen: list[dict] = []

        async def on_event(event):
            seen.append(event)
            if event["type"] == "confirm_request":
                engine.resolve_confirmation(True, event["data"]["request_id"])

        engine.broadcaster = on_event
        try:
            result = await asyncio.wait_for(engine.run_task("inspect and confirm"), HANG_S)
        finally:
            await engine.close()
            store.close()
            rt.close()
        assert result["status"] == "done", result["events"][-4:]
        types = [e["type"] for e in seen]
        assert "confirm_request" in types and "confirm_result" in types
        confirm_result = next(e for e in seen if e["type"] == "confirm_result")
        assert confirm_result["data"]["approved"] is True
        # No desktop input executed: only release is issued on done/control paths.
        assert len(plan.requests) == 3
        action_types = [e["data"].get("action", {}).get("type") for e in seen if e["type"] == "action"]
        assert action_types[0] == "inspect"
        assert action_types[1] == "confirm"

    asyncio.run(scenario())


def test_agent_confidence_calibration_loaded_and_length_aware(tmp_path):
    from openskydive.agent import AgentEngine
    from openskydive.confidence import CalibrationSample, LengthCalibrator, decide_route
    from openskydive.config import Settings
    from openskydive.providers.base import Provider
    from openskydive.store import Store

    class Script(Provider):
        def __init__(self, response: dict):
            super().__init__()
            self.response = response
            self.requests = 0

        async def stream_raw(self, ctx):
            self.requests += 1
            yield json.dumps(self.response)

    # Deliberately miscalibrated length 1 (raw 95 -> 0.80) and length 3
    # (raw 85.7375 -> 0.95), so routing must use the length-3 table and compare
    # equivalent per-step quality against target 0.90.
    samples = [
        CalibrationSample(95, 1, True),
        CalibrationSample(95, 1, True),
        CalibrationSample(95, 1, True),
        CalibrationSample(95, 1, True),
        CalibrationSample(95, 1, False),
    ] * 2 + [CalibrationSample(85.7375, 3, True)] * 9 + [CalibrationSample(85.7375, 3, False)]
    calibrator = LengthCalibrator().fit(samples)
    assert calibrator.calibrate(95, 1) == pytest.approx(0.8)
    assert calibrator.calibrate(85.7375, 3) == pytest.approx(0.9)
    path = tmp_path / "calibrator.json"
    calibrator.save(path)

    async def scenario():
        cfg = Settings(
            local_fast_commands=False, cursor_speed=0, step_delay_ms=0, monitor="off",
            grounding_anchor=False, ui_settle=False,
            confidence_calibration_path=str(path), confidence_target_per_step=0.90,
        )
        provider = Script({
            "actions": [
                {"type": "wait", "duration_ms": 0},
                {"type": "wait", "duration_ms": 0},
                {"type": "done", "text": "ok"},
            ],
            "confidence": 85.7375,
        })
        # Wait calls do not touch the virtual desktop during this short check.
        rt = VirtualRuntime()
        store = Store(":memory:")
        engine = AgentEngine(cfg, rt, store, provider=provider)
        seen: list[dict] = []
        engine.broadcaster = lambda ev: _append_event(seen, ev)
        try:
            result = await asyncio.wait_for(engine.run_task("check confidence"), HANG_S)
            status = engine.status()
        finally:
            await engine.close()
            store.close()
            rt.close()
        assert result["status"] == "done", result["events"][-4:]
        assert "confidence_decision" not in status
        assert not [e for e in seen if e["type"] == "confidence_decision"]

        # Same raw 95 for a single action uses the independent length-1 table -> L2.
        single = decide_route(calibrator, 95, 1, 0.90)
        assert single.calibrated_joint_success == pytest.approx(0.8)
        assert single.route == "L2"
        # Raw 85.7375 for 3 actions matches the target joint 0.729 -> L1.
        assert decide_route(calibrator, 85.7375, 3, 0.90).route == "L1"
        assert decide_route(None, 95, 1, 0.90).route == "L1"
        assert decide_route(None, 85.7375, 3, 0.90).route == "L1"

    async def _append_event(seen_list, event):
        seen_list.append(event)

    asyncio.run(scenario())


def test_settings_confidence_fields_roundtrip_update(tmp_path):
    from openskydive.config import Settings, load_settings, save_settings

    settings = Settings()
    settings.update({"confidence_target_per_step": 0.93, "confidence_calibration_path": str(tmp_path / "t.json")})
    assert settings.confidence_target_per_step == pytest.approx(0.93)
    assert settings.confidence_calibration_path == str(tmp_path / "t.json")
    saved = save_settings(settings, tmp_path / "config.json")
    restored = load_settings(saved)
    assert restored.confidence_target_per_step == pytest.approx(0.93)
    assert restored.confidence_calibration_path == str(tmp_path / "t.json")
    # Invalid target resets to the conservative default; path remains optional.
    bad = Settings(); bad.update({"confidence_target_per_step": 7})
    assert bad.confidence_target_per_step == pytest.approx(0.90)
