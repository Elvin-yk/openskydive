"""Focused regression tests for Steps 1-5 engineering optimizations."""

from __future__ import annotations

import asyncio
import base64
from io import BytesIO
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image
import pytest

from openskydive.actions import Action
from openskydive.agent import AgentEngine, SessionInfo
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.gateway.adapters import SessionConfig, TurnRequest
from openskydive.gateway.tlive_omni import _TLiveOmniSession, _history_feedback_note, _history_to_compact
from openskydive.grounding import RefinementResult
from openskydive.protocol import FramePacket
from openskydive.providers import flash
from openskydive.providers.base import ParsedPlan, PlanContext, ProviderError, build_system_prompt, prepare_screen_jpeg
from openskydive.providers.desktop_stream import validate_desktop_step
from openskydive.providers.openai_compat import DESKTOP_TOOL_DEFINITION, OpenAICompatProvider, _normalized_prompt
from openskydive.safety import SafetyPolicy
from openskydive.store import Store


def _engine(*, settings: Settings | None = None, runtime=None) -> tuple[AgentEngine, list[dict]]:
    events: list[dict] = []

    async def broadcast(ev):
        events.append(ev)

    eng = AgentEngine(
        settings or Settings(provider="mock", step_delay_ms=0, cursor_speed=0),
        runtime or VirtualRuntime(),
        Store(":memory:"),
        broadcaster=broadcast,
    )
    return eng, events


# ----------------------------------------------------------------- Step 1: scroll & open_app
def test_scroll_prompt_and_schema_specify_notch_bounds():
    ctx = PlanContext("Scroll", 1, Image.new("RGB", (1280, 720)), (1280, 720))
    prompt = build_system_prompt(ctx, normalized=True)
    assert "[-50, 50]" in prompt and "NOT pixels" in prompt
    amount_schema = DESKTOP_TOOL_DEFINITION["function"]["parameters"]["properties"]["steps"]["items"]["properties"]["amount"]
    assert amount_schema["minimum"] == -50 and amount_schema["maximum"] == 50
    assert "NOT pixels" in amount_schema["description"]
    assert "-50..50" in flash._ACTIONS["scroll"]


@pytest.mark.parametrize("raw,expected", [
    (3, 3),
    (-5, -5),
    (51, 3),
    (-51, -3),
    (300, 8),
    (-400, -10),
    (5000, 50),
    (-5000, -50),
])
def test_validate_desktop_step_scales_pixel_like_scroll_amounts(raw, expected):
    step = validate_desktop_step({"type": "scroll", "x": 500, "y": 500, "amount": raw}, vision_only=True)
    assert step["amount"] == expected


@pytest.mark.parametrize("bad", [0, True, False, 5001, -5001, "100", 12.5])
def test_validate_desktop_step_rejects_invalid_scroll_amounts(bad):
    with pytest.raises(ProviderError):
        validate_desktop_step({"type": "scroll", "x": 500, "y": 500, "amount": bad}, vision_only=True)


def test_open_app_prompt_guidance_is_restricted_to_unrestricted_non_vision():
    img = Image.new("RGB", (1280, 720))
    unrestricted = PlanContext("Open notepad", 1, img, (1280, 720))
    assert "open_app" in build_system_prompt(unrestricted, normalized=True)
    assert "open_app" in build_system_prompt(unrestricted, normalized=False)
    assert "open_app" in _normalized_prompt(unrestricted)

    for ctx in (
        PlanContext("Open", 1, img, (1280, 720), metadata={"vision_only": True}),
        PlanContext("Inspect", 1, img, (1280, 720), metadata={"read_only": True}),
        PlanContext("Review", 1, img, (1280, 720), metadata={"review_only": True}),
        PlanContext("Point", 1, img, (1280, 720), metadata={"requires_annotation": True}),
        PlanContext("Click taskbar", 1, img, (1280, 720), metadata={"entry_stage": "taskbar"}),
        PlanContext("Type literal", 1, img, (1280, 720), metadata={"entry_stage": "literal"}),
        PlanContext("Arrow", 1, img, (1280, 720), metadata={"next_arrow": "down", "arrow_index": 0, "arrow_count": 2}),
    ):
        assert "open_app" not in build_system_prompt(ctx, normalized=True)
        assert "open_app" not in _normalized_prompt(ctx)

    turn = flash.FlashTurn(view=flash.View((0, 0, 1280, 720)))
    assert "open_app" not in flash._prompt(unrestricted, turn)


# ----------------------------------------------------------------- Step 2: 4K clarity tiering
def test_prepare_screen_jpeg_uses_444_subsampling_by_default():
    img = Image.new("RGB", (64, 48), (20, 120, 220))
    with patch.object(Image.Image, "save", wraps=img.save) as spy:
        raw = prepare_screen_jpeg(img, max_width=64, quality=82)
    assert raw[:2] == b"\xff\xd8"
    assert spy.call_args.kwargs["subsampling"] == 0


@pytest.mark.parametrize("history,metadata", [
    ([], {"mode": "real", "retry_envelope": True}),
    ([{"ok": False, "action": {"type": "click"}}], {"mode": "real"}),
    ([{"ok": True, "repeat_warning": True, "action": {"type": "click"}}], {"mode": "real"}),
    ([{"ok": True, "screen_changed": False, "action": {"type": "click"}}], {"mode": "real"}),
])
def test_recovery_boost_upgrades_hd_points_false_to_1920(history, metadata):
    size = (3840, 2160)
    ctx = PlanContext("Click Save", 2, Image.new("RGB", size), size, history=history, metadata=metadata)
    client = OpenAICompatProvider(model="deepseek-flash", base_url="https://api.deepseek.com/v1", json_format="normalized", hd_points=False)
    blocks = client._images(ctx)
    with Image.open(BytesIO(base64.b64decode(blocks[-1]["image_url"]["url"].split(",")[1]))) as jpeg:
        assert jpeg.size == ctx.request_frame_size == (1920, 1080)


# ----------------------------------------------------------------- Step 3: adaptive thinking
def test_adaptive_thinking_escalates_only_on_recovery_or_corrections():
    img = Image.new("RGB", (1280, 720))
    client = OpenAICompatProvider(model="deepseek-flash", base_url="https://api.deepseek.com/v1", json_format="normalized")
    normal = PlanContext("Click Save", 1, img, (1280, 720))
    assert client._payload(normal)["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in client._payload(normal)

    # Single format retry or single unchanged frame stay fast (thinking disabled).
    for stay_fast in (
        PlanContext("Click Save", 2, img, (1280, 720), metadata={"retry_envelope": True}),
        PlanContext("Click Save", 2, img, (1280, 720), history=[{"ok": True, "screen_changed": False, "action": {"type": "click"}}]),
    ):
        assert client._payload(stay_fast)["thinking"] == {"type": "disabled"}
        assert "reasoning_effort" not in client._payload(stay_fast)

    for ctx in (
        PlanContext(
            "Click Save",
            3,
            img,
            (1280, 720),
            history=[
                {"ok": True, "screen_changed": False, "action": {"type": "click"}},
                {"ok": True, "screen_changed": False, "action": {"type": "click"}},
            ],
        ),
        PlanContext("Click Save", 2, img, (1280, 720), history=[{"ok": True, "repeat_warning": True, "action": {"type": "click"}}]),
        PlanContext("Click Save", 2, img, (1280, 720), history=[{"ok": False, "action": {"type": "click"}}]),
        PlanContext("Click Save", 2, img, (1280, 720), corrections=["Try the top bar"]),
    ):
        payload = client._payload(ctx)
        assert payload["thinking"] == {"type": "enabled"}
        assert payload["reasoning_effort"] == "low"

    # Suppressed on review_only / next_arrow / retry_truncated / non-official hosts.
    for blocked in (
        PlanContext("Check", 2, img, (1280, 720), metadata={"review_only": True}, corrections=["Fix"]),
        PlanContext("Arrow", 2, img, (1280, 720), metadata={"next_arrow": "down", "arrow_index": 0, "arrow_count": 2}, corrections=["Fix"]),
        PlanContext("Retry", 2, img, (1280, 720), metadata={"retry_truncated": True}, corrections=["Fix"]),
    ):
        assert client._payload(blocked)["thinking"] == {"type": "disabled"}

    other = OpenAICompatProvider(model="deepseek-flash", base_url="https://example.org/v1", json_format="normalized")
    assert "thinking" not in other._payload(PlanContext("Click", 2, img, (1280, 720), corrections=["Fix"]))


def test_tools_mode_preserves_reasoning_content_and_retries_without_reasoning_effort():
    async def scenario():
        seen: list[dict] = []

        async def handler(request: web.Request):
            body = await request.json()
            seen.append(body)
            if len(seen) == 1:
                return web.json_response({"error": {"message": "unsupported reasoning_effort"}}, status=400)
            if len(seen) == 2:
                sse = (
                    'data: {"choices":[{"index":0,"delta":{"reasoning_content":"Inspecting Save button."}}]}\n\n'
                    'data: {"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"c1","type":"function",'
                    '"function":{"name":"desktop","arguments":"{\\"steps\\":[{\\"type\\":\\"click\\",\\"x\\":100,\\"y\\":200}]}"}}]}}]}\n\n'
                    'data: {"choices":[{"index":0,"finish_reason":"tool_calls","delta":{}}]}\n\n'
                    'data: [DONE]\n\n'
                )
                return web.Response(text=sse, content_type="text/event-stream")
            return web.json_response({
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "Done."}}]
            })

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        async with TestServer(app) as server:
            base = str(server.make_url("/v1"))
            client = OpenAICompatProvider(
                model="deepseek-flash",
                base_url=base,
                api_key="test",
                tool_calling=True,
                reuse_connections=True,
            )
            # Simulate official flash host check without real network traffic.
            client._official_flash = True
            try:
                img = Image.new("RGB", (1280, 720))
                ctx1 = PlanContext("Save", 1, img, (1280, 720), history=[{"ok": False, "action": {"type": "click"}}])
                chunks1 = [c async for c in client.stream_raw(ctx1)]
                assert len(chunks1) == 1
                assert seen[0]["thinking"] == {"type": "enabled"}
                assert seen[0]["reasoning_effort"] == "low"
                assert "reasoning_effort" not in seen[1]
                assert seen[1]["thinking"] == {"type": "enabled"}
                assert client._conv_messages[-1]["reasoning_content"] == "Inspecting Save button."

                ctx2 = PlanContext(
                    "Save",
                    2,
                    img,
                    (1280, 720),
                    history=[{"action": {"type": "click", "x": 100, "y": 200}, "ok": True, "detail": "clicked"}],
                )
                chunks2 = [c async for c in client.stream_raw(ctx2)]
                assert len(chunks2) == 1
                sent_asst = [m for m in seen[2]["messages"] if m.get("role") == "assistant"]
                assert sent_asst[0]["reasoning_content"] == "Inspecting Save button."
            finally:
                await client.aclose()

    asyncio.run(scenario())


# ----------------------------------------------------------------- Step 4: UIA, settle, low-confidence
def test_observe_controls_times_out_silently_when_not_flash_and_not_sharing():
    async def scenario():
        rt = VirtualRuntime()

        async def slow_observe(window_id, size):
            await asyncio.sleep(1.0)

        rt.controls = SimpleNamespace(observe=slow_observe)
        eng, _ = _engine(settings=Settings(provider="mock", grounding_anchor=True, share_controls=False), runtime=rt)
        session = SimpleNamespace(revision=0)
        ctx = PlanContext("Click", 1, Image.new("RGB", (1280, 720)), (1280, 720))
        res = await eng._observe_controls(session, ctx, None, 0)
        assert res is None

    asyncio.run(scenario())


@pytest.mark.parametrize("action,expected_cap", [
    ({"type": "type", "text": "hello"}, 80),
    ({"type": "click", "x": 10, "y": 20}, 120),
    ({"type": "right_click", "x": 10, "y": 20}, 120),
    ({"type": "scroll", "x": 10, "y": 20, "amount": 3}, 120),
    ({"type": "key", "keys": "ctrl+s"}, 100),
    ({"type": "key", "keys": "enter"}, 250),
    ({"type": "key", "keys": "win"}, 250),
    ({"type": "key", "keys": "alt+tab"}, 250),
    ({"type": "open_app", "text": "notepad"}, 250),
    ({"type": "double_click", "x": 10, "y": 20}, 250),
    ({"type": "drag", "x": 1, "y": 2, "to_x": 30, "to_y": 40}, 250),
    ({"type": "move", "x": 10, "y": 20}, None),
    ({"type": "annotate", "shape": "circle", "x": 10, "y": 20, "text": "x"}, None),
    ({"type": "noop"}, None),
])
def test_settle_observation_tiers_cap_by_action_type(action, expected_cap):
    async def scenario():
        rt = VirtualRuntime()
        rt.mode = "real"
        sleeps: list[int] = []

        async def fake_sleep(ms, interrupted):
            sleeps.append(ms)
            return False

        rt.sleep_interruptible = fake_sleep
        eng, events = _engine(
            settings=Settings(provider="mock", ui_settle=True, ui_settle_timeout_ms=500),
            runtime=rt,
        )
        session = SimpleNamespace(history=[{"action": action}], revision=0)
        await eng._settle_observation(session)
        if expected_cap is None:
            assert sleeps == []
            assert events == []
        else:
            assert sleeps == [expected_cap]
            assert events[0]["type"] == "ui_settle"
            assert events[0]["data"]["settle_cap_ms"] == expected_cap

    asyncio.run(scenario())


def test_low_confidence_overrides_local_holo_skip_and_tags_grounding_event():
    async def scenario():
        eng, events = _engine(settings=Settings(provider="mock", step_delay_ms=0, cursor_speed=0, vision_only=True))
        eng._safety = SafetyPolicy(eng.settings.policy, vision_only=eng.settings.vision_only)
        refined = Action(type="click", x=420, y=310)
        fake_grounder = SimpleNamespace(
            base_url="local://holo",
            anchor_enabled=False,
            has_visual_grounder=True,
            refine=AsyncMock(return_value=RefinementResult(
                action=refined, refined=True, source="holo", original_xy=(400, 300), refined_xy=(420, 310), crop_box=(0, 0, 800, 600),
            )),
        )
        eng._get_grounder = lambda: fake_grounder
        session = SessionInfo(id="s-low-conf", task="Click Save", started_at=0.0)
        img = Image.new("RGB", (1280, 720))
        ctx = PlanContext("Click Save", 1, img, (1280, 720))
        ctx.flash = flash.FlashTurn(view=flash.View((0, 0, 1280, 720)))
        ctx.flash.refine = False
        plan = ParsedPlan(action=Action(type="click", x=400, y=300), confidence=40.0)
        assert eng._plan_meta(plan)["low_confidence"] is True

        outcome = await eng._handle_plan(session, ctx, plan)
        assert outcome in {"continue", "done", "replan"}
        fake_grounder.refine.assert_awaited_once()
        grounding_events = [e for e in events if e["type"] == "grounding"]
        assert len(grounding_events) == 1
        assert grounding_events[0]["data"]["low_confidence"] is True

    asyncio.run(scenario())


# ----------------------------------------------------------------- Step 5: flash fallback & tlive feedback
def test_flash_choose_view_falls_back_on_empty_window_and_repeat_or_no_change():
    img = Image.new("RGB", (1920, 1080))
    bounds = (100, 100, 900, 700)
    base = PlanContext("Click Save", 1, img, (1920, 1080), metadata={"mode": "real"})
    assert flash.choose_view(base, bounds).kind == "window"

    for ctx in (
        PlanContext("Click Save", 1, img, (1920, 1080), metadata={"mode": "real", "active_window": ""}),
        PlanContext("Click Save", 2, img, (1920, 1080), metadata={"mode": "real"},
                    history=[{"ok": True, "repeat_warning": True, "action": {"type": "click"}}]),
        PlanContext("Click Save", 2, img, (1920, 1080), metadata={"mode": "real"},
                    history=[{"ok": True, "screen_changed": False, "action": {"type": "click"}}]),
    ):
        assert flash.choose_view(ctx, bounds).kind == "screen"


def test_tlive_history_feedback_note_appends_to_user_messages():
    assert _history_feedback_note([]) is None
    assert _history_feedback_note([{"ok": True, "screen_changed": False, "action": {"type": "wait"}}]) is None
    assert "failed" in (_history_feedback_note([{"ok": False, "detail": "blocked"}]) or "")
    assert "no visible screen change" in (
        _history_feedback_note([{"ok": True, "screen_changed": False, "action": {"type": "click"}}]) or ""
    )
    assert "repeated action" in (
        _history_feedback_note([{"ok": True, "screen_changed": False, "repeat_warning": True, "action": {"type": "click"}}]) or ""
    )

    captured: dict = {}

    class FakeRuntime:
        calibrator = None

        def generate(self, **kwargs):
            captured.update(kwargs)
            return {"text": "done()", "actions": [], "parse_ok": False, "raw_confidence": None}

    async def scenario():
        cfg = SessionConfig(session_id="t1", task="Open app")
        sess = _TLiveOmniSession(cfg, FakeRuntime())
        history = [{"action": {"type": "click", "x": 100, "y": 200}, "ok": True, "screen_changed": False}]
        frame = FramePacket(
            session_id="t1",
            frame_seq=1,
            capture_ts_ms=0,
            mime="image/jpeg",
            width=1280,
            height=720,
            screen_width=1280,
            screen_height=720,
            data=b"\xff\xd8\xff\xd9",
        )
        req = TurnRequest(
            session_id="t1",
            turn_id="u1",
            obs_seq=1,
            step=1,
            frame=frame,
            history=history,
            user_messages=["be careful"],
        )
        _ = [ev async for ev in sess.infer(req)]
        assert captured["history_lines"] == _history_to_compact(history, (1280, 720))
        assert captured["user_messages"][0] == "be careful"
        assert "no visible screen change" in captured["user_messages"][1]

    asyncio.run(scenario())
