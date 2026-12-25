"""Focused regression tests for Steps 1-5 engineering optimizations."""

from __future__ import annotations

import asyncio
import base64
from io import BytesIO
import json
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import aiohttp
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
from openskydive.providers.base import NormalizedEnvelopeError, ParsedPlan, PlanContext, Provider, ProviderError, Usage, build_system_prompt, prepare_screen_jpeg
from openskydive.providers.desktop_stream import validate_desktop_step
from openskydive.providers.openai_compat import (
    DESKTOP_TOOL_DEFINITION, OpenAICompatProvider, _build_tool_system_prompt, _decode_inclusive, _normalized_prompt,
)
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
    ({"type": "click", "x": 10, "y": 20}, 180),
    ({"type": "right_click", "x": 10, "y": 20}, 180),
    ({"type": "scroll", "x": 10, "y": 20, "amount": 3}, 85),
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


# ----------------------------------------------------------------- Q&A / invalid_step recovery
def test_decode_inclusive_converts_recoverable_step_errors_to_retryable_envelope():
    ctx = PlanContext("What score?", 1, Image.new("RGB", (1280, 720)), (1280, 720))
    for bad in (
        '{"action":{"type":"answer","text":"1128"}}',
        '{"action":{"type":"noop","text":"ok"}}',
        '{"action":{"type":"scroll","direction":"down","amount":5}}',
    ):
        with pytest.raises(NormalizedEnvelopeError):
            _decode_inclusive(bad, ctx)

    # vision_only open_app refusal stays a non-retryable plain ProviderError.
    v_ctx = PlanContext("Open app", 1, Image.new("RGB", (1280, 720)), (1280, 720), metadata={"vision_only": True})
    with pytest.raises(ProviderError) as exc_info:
        _decode_inclusive('{"action":{"type":"open_app","text":"notepad"}}', v_ctx)
    assert not isinstance(exc_info.value, NormalizedEnvelopeError)

    # Prompts explicitly instruct using done for Q&A and wait for blank/loading pages.
    norm_prompt = build_system_prompt(ctx, normalized=True)
    tool_prompt = _build_tool_system_prompt(ctx)
    for text in (norm_prompt, tool_prompt):
        assert '"answer"' in text and "noop" in text
        assert "still loading" in text and "wait" in text.lower()
    retry_prompt = build_system_prompt(
        PlanContext("What score?", 1, Image.new("RGB", (1280, 720)), (1280, 720), metadata={"retry_envelope": True}),
        normalized=True,
    )
    assert '"type":"done"' in retry_prompt


def test_agent_recovers_from_qa_invalid_step_on_retry():
    class ScriptedAnswerThenDone(Provider):
        def __init__(self):
            super().__init__()
            self.calls = 0

        async def stream_raw(self, ctx):
            self.calls += 1
            if self.calls == 1:
                yield _decode_inclusive('{"action":{"type":"answer","text":"1128"}}', ctx)
            else:
                yield _decode_inclusive('{"action":{"type":"done","text":"1128"}}', ctx)

    async def scenario():
        prov = ScriptedAnswerThenDone()
        eng, events = _engine(
            settings=Settings(provider="deepseek", model="deepseek-flash", api_key="test",
                              openai_tool_calling=False, openai_json_format="normalized",
                              tier_mode="L3", monitor="off", step_delay_ms=0, cursor_speed=0),
        )
        eng._provider = prov
        eng._provider_override = prov
        result = await asyncio.wait_for(eng.run_task("What score is shown?"), timeout=5)
        assert result["status"] == "done"
        assert prov.calls == 2
        assert any(e["type"] == "reobserve" and e["data"].get("reason") == "invalid_envelope" for e in events)

    asyncio.run(scenario())


# ----------------------------------------------------------------- Multi-turn normalized, 4K crosshair, smart settle
def test_normalized_multiturn_frozen_prefix_hysteresis_d060_and_verify_reuse():
    async def scenario():
        seen: list[dict] = []

        async def handler(request: web.Request):
            body = await request.json()
            seen.append(body)
            idx = len(seen)
            if "[MODE: LOW_THINK_REFLECT]" in json.dumps(body["messages"][-1]):
                return web.json_response({
                    "choices": [{"index": 0, "message": {"content": '{"task_completed": true, "reason": "ok", "next_hint": ""}'}}]
                })
            if idx == 2:
                # Malformed turn must not be committed into _json_messages.
                return web.json_response({
                    "choices": [{"index": 0, "finish_reason": "stop", "message": {"content": '{"action":{"type":"answer","text":"bad"}}'}}]
                })
            return web.json_response({
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"content": f'{{"action":{{"type":"click","x":500,"y":500,"label":"Step{idx}"}}}}'}}]
            })

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        async with TestServer(app) as srv:
            client = OpenAICompatProvider(
                model="deepseek-flash",
                base_url=str(srv.make_url("/v1")),
                api_key="test",
                json_format="normalized",
                hd_points=True,
                reuse_connections=True,
            )
            img = Image.new("RGB", (3840, 2160), (240, 240, 240))
            try:
                # Turn 1: ephemeral control hints must NOT persist into Turn 2 (D060).
                ctx1 = PlanContext(
                    "Search 2048",
                    1,
                    img,
                    (3840, 2160),
                    metadata={"mode": "real", "control_hints": [["Button", "EphemeralHint", 500, 500]]},
                )
                out1 = [c async for c in client.stream_raw(ctx1)]
                assert len(out1) == 1
                assert "EphemeralHint" in json.dumps(seen[0]["messages"][1])
                assert "resolution 1920x1080" not in seen[0]["messages"][0]["content"]
                assert "resolution 1440x810" not in seen[0]["messages"][0]["content"]
                assert "normalized coordinates [0, 1000]" in seen[0]["messages"][0]["content"]
                with Image.open(BytesIO(base64.b64decode(seen[0]["messages"][1]["content"][-1]["image_url"]["url"].split(",")[1]))) as jpeg1:
                    assert jpeg1.size == (1440, 810)

                # Turn 2: rejected envelope must NOT be committed; recovery turn escalates to 1920 without changing Message 0.
                ctx2 = PlanContext(
                    "Search 2048",
                    2,
                    img,
                    (3840, 2160),
                    history=[{"action": {"type": "click", "x": 1920, "y": 1080}, "ok": True, "screen_changed": False}],
                    metadata={"mode": "real"},
                )
                with pytest.raises(NormalizedEnvelopeError):
                    _ = [c async for c in client.stream_raw(ctx2)]
                assert len(client._json_messages) == 3  # [sys, user1, asst1]
                assert seen[1]["messages"][0]["content"] == seen[0]["messages"][0]["content"]
                assert "EphemeralHint" not in json.dumps(seen[1]["messages"])
                with Image.open(BytesIO(base64.b64decode(seen[1]["messages"][-1]["content"][-1]["image_url"]["url"].split(",")[1]))) as jpeg2:
                    assert jpeg2.size == (1920, 1080)

                # Turns 3..5 valid: turns 1..4 stay strictly append-only; turn 6 (after 4 hist images) prunes back to 2 hist + current.
                hist = [{"action": {"type": "click", "x": 1920, "y": 1080}, "ok": True, "detail": "clicked"}]
                for step in (2, 3, 4, 5):
                    ctx = PlanContext("Search 2048", step, img, (3840, 2160), history=list(hist), metadata={"mode": "real"})
                    _ = [c async for c in client.stream_raw(ctx)]
                    hist.append({"action": {"type": "click", "x": 1920, "y": 1080}, "ok": True, "detail": f"s{step}"})

                # Request index 4 (step 4) has 3 historical images + 1 current = 4 images (append-only before watermark).
                step4_imgs = sum(
                    1
                    for m in seen[4]["messages"]
                    if m.get("role") == "user"
                    and isinstance(m.get("content"), list)
                    and any(p.get("type") == "image_url" for p in m["content"])
                )
                assert step4_imgs == 4
                assert seen[4]["messages"][0]["content"] == seen[0]["messages"][0]["content"]

                # Request index 5 (step 5) hits hist_imgs >= 4 -> prunes history to 2 recent + 1 current = 3 images.
                step5_imgs = sum(
                    1
                    for m in seen[5]["messages"]
                    if m.get("role") == "user"
                    and isinstance(m.get("content"), list)
                    and any(p.get("type") == "image_url" for p in m["content"])
                )
                assert step5_imgs == 3

                # verify_completion reuses the committed _json_messages prefix.
                verify_ctx = PlanContext("Search 2048", 6, img, (3840, 2160), history=list(hist), metadata={"mode": "real"})
                completed, reason, _ = await client.verify_completion(verify_ctx, "done")
                assert completed is True and reason == "ok"
                assert seen[6]["messages"][:-1] == client._json_messages
            finally:
                await client.aclose()

    asyncio.run(scenario())


def test_hd_points_normal_vs_single_marker_and_4k_crosshair():
    size = (3840, 2160)
    src = Image.new("RGB", size, (255, 255, 255))
    client = OpenAICompatProvider(
        model="deepseek-flash", base_url="https://api.deepseek.com/v1", json_format="normalized", hd_points=True,
    )
    normal_ctx = PlanContext("Click button", 1, src, size, metadata={"mode": "real"})
    marker_ctx = PlanContext("Mark button", 1, src, size, metadata={"mode": "real", "requires_annotation": True})
    recovery_ctx = PlanContext("Click button", 2, src, size, history=[{"ok": False, "action": {"type": "click"}}], metadata={"mode": "real"})
    for ctx, expected in ((normal_ctx, (1440, 810)), (marker_ctx, (1920, 1080)), (recovery_ctx, (1920, 1080))):
        blocks = client._images(ctx)
        with Image.open(BytesIO(base64.b64decode(blocks[-1]["image_url"]["url"].split(",")[1]))) as jpeg:
            assert jpeg.size == ctx.request_frame_size == expected

    # 4K hollow-center crosshair remains visible after downscaling to 1440x810 and does not mutate source.
    cross_ctx = PlanContext(
        "Click button", 2, src, size,
        metadata={"mode": "real", "show_last_pointer_marker": True, "last_pointer_xy": (1920, 1080)},
    )
    blocks = client._images(cross_ctx)
    with Image.open(BytesIO(base64.b64decode(blocks[-1]["image_url"]["url"].split(",")[1]))) as downscaled:
        assert downscaled.size == (1440, 810)
        # Arm at (1920 + 30, 1080) scales to (731, 405).
        r, g, b = downscaled.getpixel((731, 405))
        assert r > 180 and g < 100 and b < 100
        # Hollow center stays white.
        cr, cg, cb = downscaled.getpixel((720, 405))
        assert cr > 230 and cg > 230 and cb > 230
    assert src.getpixel((1950, 1080)) == (255, 255, 255)


def test_last_pointer_xy_clears_after_non_pointer_action():
    async def scenario():
        eng, _ = _engine(settings=Settings(provider="mock", step_delay_ms=0, cursor_speed=0, vision_only=True))
        eng._safety = SafetyPolicy(eng.settings.policy, vision_only=eng.settings.vision_only)
        session = SessionInfo(id="s-ptr", task="Click then type", started_at=0.0)
        img = Image.new("RGB", (1280, 720))
        ctx1 = PlanContext("Click then type", 1, img, (1280, 720))
        ctx2 = PlanContext("Click then type", 2, img, (1280, 720))

        await eng._handle_plan(session, ctx1, ParsedPlan(action=Action(type="click", x=400, y=300)))
        assert session.last_pointer_xy == (400, 300)
        await eng._handle_plan(session, ctx2, ParsedPlan(action=Action(type="key", keys="ctrl+l")))
        assert session.last_pointer_xy is None

    asyncio.run(scenario())


def test_settle_observation_waits_only_for_transient_title_and_fast_settles_normal_clicks():
    async def scenario():
        prev = Image.new("RGB", (480, 360), (10, 10, 10))
        final = Image.new("RGB", (480, 360), (20, 120, 220))
        titles = iter(["Untitled - Google Chrome", "Bilibili - Google Chrome"])
        sleeps: list[int] = []

        rt = VirtualRuntime()
        rt.mode = "real"

        async def fake_sleep(ms, interrupted):
            sleeps.append(ms)
            return False

        async def fake_capture():
            return final

        rt.sleep_interruptible = fake_sleep
        eng, events = _engine(settings=Settings(provider="mock", ui_settle=True, ui_settle_timeout_ms=400), runtime=rt)
        eng._prev_frame = prev
        eng._safe_foreground_window_title = lambda: next(titles, "Bilibili - Google Chrome")
        eng._capture_observation = fake_capture

        await eng._settle_observation(SimpleNamespace(history=[{"action": {"type": "click", "x": 50, "y": 50}}], revision=0))
        assert eng._pending_frame is None
        assert len(sleeps) == 2 and sleeps[0] == 180
        ev = events[0]["data"]
        assert ev["transient_title"] is True
        assert ev["screen_changed"] is True
        assert ev["stable_frames"] == 2

        # Ordinary non-transient click finishes in one fast 180ms sleep without extra capture.
        sleeps.clear()
        events.clear()
        eng._capture_observation = AsyncMock(side_effect=AssertionError("unexpected extra capture"))
        eng._safe_foreground_window_title = lambda: "2048 - Google Chrome"
        await eng._settle_observation(SimpleNamespace(history=[{"action": {"type": "click", "x": 50, "y": 50}}], revision=0))
        assert sleeps == [180]
        assert events[0]["data"].get("transient_title") is None

    asyncio.run(scenario())


# ----------------------------------------------------------------- Direct compact Fast-Action, TieredProvider, HUD mask, cache
def test_direct_compact_protocol_cross_task_memory_d060_and_system2_commit():
    from openskydive.providers.openai_compat import _decode_direct_compact

    async def scenario():
        seen: list[dict] = []
        replies = iter([
            "click 1495 172 New Game",
            "click 500 500\nclick 500 600",
            "not_a_command",
            "click 2500 100 OutOfRange",
            "open_url https://example.com",
            "key right",
            "key down",
            "key left",
            "key up",
            "done finished",
        ])

        async def handler(request: web.Request):
            body = await request.json()
            seen.append(body)
            if "[MODE: LOW_THINK_REFLECT]" in json.dumps(body["messages"][-1]):
                return web.json_response({
                    "usage": {"prompt_tokens": 500, "completion_tokens": 20, "total_tokens": 520, "prompt_cache_hit_tokens": 420},
                    "choices": [{"index": 0, "message": {"content": '{"task_completed": false, "should_continue": true, "next_action_plan": "click 500 565 Start New Game"}', "reasoning_content": "Check board."}}],
                })
            txt = next(replies)
            return web.json_response({
                "usage": {"prompt_tokens": 670, "completion_tokens": 8, "total_tokens": 678, "prompt_cache_hit_tokens": 512},
                "choices": [{"index": 0, "finish_reason": "stop", "message": {"content": txt}}],
            })

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        async with TestServer(app) as srv:
            client = OpenAICompatProvider(
                model="deepseek-flash",
                base_url=str(srv.make_url("/v1")),
                api_key="test",
                json_format="compact",
                hd_points=True,
                reuse_connections=True,
            )
            client._official_flash = True
            img = Image.new("RGB", (3840, 2160), (240, 240, 240))
            try:
                # Turn 1: fixed 1920x1080 q72 pixel, temp=0.1, thinking disabled, ephemeral control hint stripped (D060).
                ctx1 = PlanContext(
                    "Restart 2048", 1, img, (3840, 2160),
                    metadata={
                        "mode": "real",
                        "active_window": "2048 - Chrome",
                        "control_hints": [["Button", "CompactEphemeralHint", 500, 500]],
                        "show_last_pointer_marker": True,
                        "last_pointer_xy": (1920, 1080),
                    },
                )
                out1 = json.loads("".join([c async for c in client.stream_raw(ctx1)]))
                assert out1["action"]["type"] == "click"
                assert out1["action"]["x"] == round(1495 * 3840 / 1920)
                assert out1["action"]["y"] == round(172 * 2160 / 1080)
                assert out1["action"]["label"] == "New Game"
                assert seen[0]["temperature"] == 0.1
                assert seen[0]["thinking"] == {"type": "disabled"}
                assert seen[0]["max_tokens"] == 512
                assert "CompactEphemeralHint" in json.dumps(seen[0]["messages"][-1])
                assert "CompactEphemeralHint" not in json.dumps(client._compact_messages)
                assert "Active window: 2048 - Chrome" in json.dumps(seen[0]["messages"][1])
                assert "Screenshot resolution: 1920x1080 pixels" in json.dumps(seen[0]["messages"][1])
                assert "pixel (960, 540) in 1920x1080" in json.dumps(seen[0]["messages"][1])
                with Image.open(BytesIO(base64.b64decode(seen[0]["messages"][1]["content"][1]["image_url"]["url"].split(",")[1]))) as jpeg:
                    assert jpeg.size == (1920, 1080)
                assert client.last_usage.cached_input_tokens == 512

                # Multi-line batch, invalid command, and out-of-range pixel coordinate reject without committing.
                committed_len = len(client._compact_messages)
                ctx_bad = PlanContext("Restart 2048", 2, img, (3840, 2160), metadata={"mode": "real"})
                with pytest.raises(NormalizedEnvelopeError) as batch_exc:
                    _ = [c async for c in client.stream_raw(ctx_bad)]
                assert batch_exc.value.reason == "batch"
                with pytest.raises(NormalizedEnvelopeError) as inv_exc:
                    _ = [c async for c in client.stream_raw(ctx_bad)]
                assert inv_exc.value.reason == "invalid_step"
                with pytest.raises(NormalizedEnvelopeError) as oor_exc:
                    _ = [c async for c in client.stream_raw(ctx_bad)]
                assert oor_exc.value.reason == "invalid_step"
                assert len(client._compact_messages) == committed_len

                # Cross-task continuity: new task at step=1 appends onto SAME _compact_messages!
                ctx_next_task = PlanContext(
                    "Open example site", 1, img, (3840, 2160),
                    metadata={"mode": "real", "active_window": "Chrome"},
                )
                out_url = json.loads("".join([c async for c in client.stream_raw(ctx_next_task)]))
                assert out_url["action"] == {"type": "open_app", "text": "https://example.com"}
                assert len(seen[-1]["messages"]) == committed_len + 1
                assert seen[-1]["messages"][0]["content"] == seen[0]["messages"][0]["content"]

                # Mid-task stays strictly append-only even beyond 4 images!
                for step in range(2, 7):
                    ctx_m = PlanContext("Open example site", step, img, (3840, 2160), metadata={"mode": "real"})
                    _ = [c async for c in client.stream_raw(ctx_m)]
                mid_imgs = sum(
                    1
                    for m in client._compact_messages
                    if m.get("role") == "user"
                    and isinstance(m.get("content"), list)
                    and any(p.get("type") == "image_url" for p in m["content"])
                )
                assert mid_imgs == 7

                # System 2 shares & commits into _compact_messages!
                pre_s2 = len(client._compact_messages)
                done, reason, hint = await client.verify_completion(
                    PlanContext("Open example site", 7, img, (3840, 2160)), "done", trigger="done",
                )
                assert done is False and hint == "click 500 565 Start New Game" and reason == "Incomplete"
                assert len(client._compact_messages) == pre_s2 + 2
                assert client._compact_messages[-1]["reasoning_content"] == "Check board."

                # Post-task pruning reduces >6 images down to keep_recent_frames=3 and scrubs unimaged click coords.
                client.on_task_complete()
                post_imgs = sum(
                    1
                    for m in client._compact_messages
                    if m.get("role") == "user"
                    and isinstance(m.get("content"), list)
                    and any(p.get("type") == "image_url" for p in m["content"])
                )
                assert post_imgs == 3
                assert client._compact_messages[2]["content"] == "click <coord> New Game"
                assert "1495 172" not in json.dumps(client._compact_messages[:3])

                # accept_norm1000=True converts pixel (960, 540) in 1920x1080 to canonical norm1000 (500, 500).
                ctx_norm = PlanContext("t", 1, img, (3840, 2160), accept_norm1000=True)
                ctx_norm.request_frame_size = (1920, 1080)
                decoded_norm = json.loads(_decode_direct_compact("click 960 540 Center", ctx_norm))
                assert decoded_norm["action"] == {"type": "click", "x": 500, "y": 500, "label": "Center"}
                assert ctx_norm.response_is_norm1000 is True

                # Label-less click omits fabricated "ui element".
                decoded = json.loads(_decode_direct_compact("click 250 400", PlanContext("t", 1, img, (1000, 1000))))
                assert "label" not in decoded["action"]
            finally:
                await client.aclose()

    asyncio.run(scenario())


def test_direct_compact_error_rollback_and_length_truncation_retry():
    async def scenario():
        replies = iter([
            ("stop", "click 960 540 Center"),
            ("stop", "click 100 100 BadClick"),
            ("length", "click 500 500"),
            ("stop", "done recovered"),
        ])

        async def handler(request: web.Request):
            reason, txt = next(replies)
            return web.json_response({
                "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
                "choices": [{"index": 0, "finish_reason": reason, "message": {"content": txt}}],
            })

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        async with TestServer(app) as srv:
            client = OpenAICompatProvider(
                model="deepseek-flash",
                base_url=str(srv.make_url("/v1")),
                api_key="test",
                json_format="compact",
                reuse_connections=True,
            )
            img = Image.new("RGB", (1920, 1080), (240, 240, 240))
            try:
                # Task 1 succeeds -> kept in memory.
                ctx_ok = PlanContext("Task OK", 1, img, (1920, 1080), metadata={"mode": "real"})
                _ = [c async for c in client.stream_raw(ctx_ok)]
                client.on_task_complete(status="done")
                good_len = len(client._compact_messages)

                # Task 2 errors -> rolled back cleanly so BadClick cannot poison Task 3.
                ctx_err = PlanContext("Task Fail", 1, img, (1920, 1080), metadata={"mode": "real"})
                _ = [c async for c in client.stream_raw(ctx_err)]
                assert len(client._compact_messages) == good_len + 2
                client.on_task_complete(status="error")
                assert len(client._compact_messages) == good_len
                assert "BadClick" not in json.dumps(client._compact_messages)

                # finish_reason="length" raises retryable NormalizedEnvelopeError("truncated").
                with pytest.raises(NormalizedEnvelopeError) as trunc_exc:
                    _ = [c async for c in client.stream_raw(PlanContext("Task Retry", 1, img, (1920, 1080)))]
                assert trunc_exc.value.reason == "truncated"
                assert trunc_exc.value.outcome == "invalid_envelope"

                # AgentEngine retries once cleanly with retry_truncated=True.
                seen_meta: list[dict] = []

                class TruncThenDone(Provider):
                    def __init__(self):
                        super().__init__()
                        self.calls = 0

                    async def stream_raw(self, ctx):
                        self.calls += 1
                        seen_meta.append(dict(ctx.metadata))
                        if self.calls == 1:
                            raise NormalizedEnvelopeError("truncated")
                        yield '{"action":{"type":"done","text":"recovered"}}'

                prov = TruncThenDone()
                eng, events = _engine(
                    settings=Settings(
                        provider="deepseek", model="deepseek-flash", api_key="test",
                        openai_tool_calling=False, openai_json_format="compact",
                        tier_mode="L3", monitor="off", step_delay_ms=0, cursor_speed=0,
                        local_fast_commands=False,
                    ),
                )
                eng._provider = prov
                eng._provider_override = prov
                result = await asyncio.wait_for(eng.run_task("Recover truncated turn"), timeout=5)
                assert result["status"] == "done"
                assert prov.calls == 2
                assert seen_meta[1].get("retry_envelope") is True
                assert seen_meta[1].get("retry_truncated") is True
                assert any(e["type"] == "model_format" and e["data"].get("reason") == "truncated" for e in events)
            finally:
                await client.aclose()

    asyncio.run(scenario())


def test_tiered_provider_forwards_cache_tokens_verify_and_task_complete():
    from openskydive.tiers import TierPolicy, TieredProvider

    async def scenario():
        l3 = SimpleNamespace(
            name="deepseek",
            last_usage=Usage(input_tokens=100, output_tokens=10, total_tokens=110, cached_input_tokens=80),
            verify_completion=AsyncMock(return_value=(False, "still loading", "wait 1000")),
            on_task_complete=SimpleNamespace(called=0),
        )
        calls = []
        l3.on_task_complete = lambda: calls.append("done")
        tiered = TieredProvider(l2=None, l3=l3, policy=TierPolicy(mode="L3"))
        tiered._copy_usage(l3)
        assert tiered.last_usage.cached_input_tokens == 80
        res = await tiered.verify_completion(
            PlanContext("t", 1, Image.new("RGB", (64, 64)), (64, 64)), "ok", trigger="loop", loop_note="repeat",
        )
        assert res == (False, "still loading", "wait 1000")
        assert tiered.last_usage.cached_input_tokens == 80
        tiered.on_task_complete()
        assert calls == ["done"]

    asyncio.run(scenario())


def test_changed_tiles_ignore_boxes_masks_hud_region():
    from openskydive.client.turns import changed_tiles

    before = Image.new("RGB", (1000, 600), (20, 20, 20))
    after = before.copy()
    # Change only inside bottom-right HUD region (780..1000, 468..600).
    after.paste((240, 240, 240), (800, 480, 990, 590))
    assert (changed_tiles(before, after) or 0) > 0
    assert changed_tiles(before, after, ignore_boxes=((780, 468, 1000, 600),)) == 0
    # Change outside masked region is still detected.
    after.paste((240, 240, 240), (100, 100, 260, 260))
    assert (changed_tiles(before, after, ignore_boxes=((780, 468, 1000, 600),)) or 0) > 0


def test_engine_reuses_cached_provider_and_recovers_loop_via_system2():
    class FakeReusableProvider(Provider):
        def __init__(self):
            super().__init__()
            self.closed = 0
            self.completed = 0
            self.verify_completion = AsyncMock(return_value=(False, "Button moved", "Click 500 600"))

        async def stream_raw(self, ctx):
            yield '{"action":{"type":"done","text":"ok"}}'

        def on_task_complete(self):
            self.completed += 1

        async def aclose(self):
            self.closed += 1

    async def scenario():
        created = []

        def fake_create(settings, **_kwargs):
            p = FakeReusableProvider()
            created.append(p)
            return p

        eng, events = _engine(
            settings=Settings(
                provider="deepseek", model="deepseek-flash", api_key="test",
                openai_tool_calling=False, openai_json_format="compact",
                system2_verify_done="auto", monitor="off", step_delay_ms=0, cursor_speed=0,
                local_fast_commands=False,
            ),
        )
        with patch("openskydive.agent.create_provider", side_effect=fake_create):
            r1 = await eng.run_task("Task 1")
            r2 = await eng.run_task("Task 2")
            assert r1["status"] == "done" and r2["status"] == "done"
            assert len(created) == 1
            assert created[0].completed == 2 and created[0].closed == 0

            # System 2 loop recovery intercepts 4th repeated unchanged action before loop_guard error.
            session = SessionInfo(id="s-loop", task="Click Save", started_at=0.0)
            click = Action(type="click", x=100, y=100)
            for i in range(1, 4):
                session.history.append({
                    "step": i, "action": click.to_dict(), "ok": True, "screen_changed": False,
                })
            eng._provider = created[0]
            eng._safety = SafetyPolicy("permissive", vision_only=False)
            ctx = PlanContext("Click Save", 4, Image.new("RGB", (1280, 720)), (1280, 720))
            outcome = await eng._handle_plan(session, ctx, ParsedPlan(action=click))
            assert outcome == "replan"
            assert any(e["type"] == "reobserve" and e["data"]["reason"] == "system2_loop_recovery" for e in events)
            assert created[0].verify_completion.await_args.kwargs["trigger"] == "loop"

            await eng.close()
            assert created[0].closed == 1

    asyncio.run(scenario())


def test_observe_controls_non_flash_bounds_observe_and_model_hints_when_sharing():
    async def scenario():
        rt = VirtualRuntime()
        rt.mode = "real"

        async def slow_observe(window_id, size):
            await asyncio.sleep(1.0)

        rt.controls = SimpleNamespace(observe=slow_observe, model_hints=AsyncMock())
        eng, _ = _engine(
            settings=Settings(provider="deepseek", model="deepseek-flash", api_key="test",
                              grounding_anchor=False, share_controls=True),
            runtime=rt,
        )
        eng._can_share_controls = lambda: True
        ctx = PlanContext("Click", 1, Image.new("RGB", (1280, 720)), (1280, 720))
        assert await eng._observe_controls(SimpleNamespace(revision=0), ctx, 1, 0) is None

        ready_snap = SimpleNamespace(window=1, size=(1280, 720), status="ready")

        async def fast_observe(window_id, size):
            return ready_snap

        async def slow_hints(snap):
            await asyncio.sleep(1.0)

        rt.controls = SimpleNamespace(observe=fast_observe, model_hints=slow_hints)
        eng._capture_block = lambda preview=True: None
        assert await eng._observe_controls(SimpleNamespace(revision=0), ctx, 1, 0) is None
        assert "control_hints" not in ctx.metadata

    asyncio.run(scenario())


# ----------------------------------------------------------------- Compact UI round-trip, warm frame, speech wakeup, L0 & VAD
def test_server_accepts_compact_output_format_and_dsml_strip(tmp_path):
    from openskydive.providers.openai_compat import _decode_direct_compact
    from openskydive.server import create_app

    async def scenario():
        app = create_app(
            Settings(provider="deepseek", model="deepseek-flash", api_key="k", policy="balanced"),
            runtime=VirtualRuntime(),
            store=Store(str(tmp_path / "srv.db")),
            persist_settings=False,
        )
        async with TestServer(app) as srv:
            async with aiohttp.ClientSession() as http:
                async with http.put(
                    srv.make_url("/api/settings"),
                    json={"openai_tool_calling": False, "openai_json_format": "compact"},
                ) as resp:
                    assert resp.status == 200
                    body = await resp.json()
                    assert body["openai_json_format"] == "compact"

    asyncio.run(scenario())

    img = Image.new("RGB", (1920, 1080))
    ctx = PlanContext("Fast forward", 1, img, (1920, 1080))
    with pytest.raises(NormalizedEnvelopeError) as exc:
        _decode_direct_compact('<｜DSML｜ calls>\n<｜DSML｜ invoke name="move">\n</｜DSML｜ calls>', ctx)
    assert exc.value.reason in {"syntax", "invalid_step"}


def test_agent_warm_frame_reuse_expiry_mismatch_and_speech_wakeup():
    async def scenario():
        rt = VirtualRuntime()
        rt.mode = "real"
        sz = rt.size
        warm_img = Image.new("RGB", sz, (11, 22, 33))
        fresh_img = Image.new("RGB", sz, (44, 55, 66))
        captures = 0

        async def fake_capture():
            nonlocal captures
            captures += 1
            return warm_img if captures == 1 else fresh_img

        rt.capture = fake_capture
        eng, _ = _engine(runtime=rt)
        eng.settings_in_front = lambda: False
        eng._foreground_id = lambda: 101
        eng._display_layout = lambda: (0, 0, *sz)

        # Fresh warm frame is consumed on step 0 without extra capture.
        eng.prewarm_observation()
        await asyncio.sleep(0.02)
        assert captures == 1
        session = SessionInfo(id="s-warm", task="Test", started_at=0.0, step=0)
        turn = await eng._observe_turn(session)
        assert turn is not None and turn.context.screen is warm_img and captures == 1

        # Mismatched window discards warm frame and captures fresh.
        eng.prewarm_observation()
        await asyncio.sleep(0.02)
        assert captures == 2
        eng._foreground_id = lambda: 202
        turn2 = await eng._observe_turn(SessionInfo(id="s-warm2", task="Test", started_at=0.0, step=0))
        assert turn2 is not None and turn2.context.screen is fresh_img and captures == 3

        # Step 1+ never reuses warm frame.
        eng._warm_frame = warm_img
        eng._warm_frame_at = time.monotonic()
        eng._warm_frame_window_id = 202
        eng._warm_frame_layout = (0, 0, *sz)
        turn3 = await eng._observe_turn(SessionInfo(id="s-warm3", task="Test", started_at=0.0, step=1))
        assert turn3 is not None and turn3.context.screen is fresh_img and eng._warm_frame is None

        # Speech waiting cleared interrupts wait immediately (both with and without active turn).
        eng._turn = None
        eng._speech_waiting.clear()
        assert eng._interrupted(session) is True
        eng._turn = turn3
        assert eng._interrupted(session) is True
        eng._speech_waiting.set()
        assert eng._interrupted(session) is False

    asyncio.run(scenario())


def test_local_commands_media_and_site_aliases():
    from openskydive.local_commands import LocalCommandRouter

    router = LocalCommandRouter()
    for phrase, expected_key in (
        ("暂停视频", "space"),
        ("快进", "right"),
        ("快进快进", "right"),
        ("全屏", "f"),
        ("退出全屏", "escape"),
        ("pause video", "space"),
    ):
        plans = router.match(phrase, runtime_mode="real")
        assert plans is not None and plans[0].action.type == "key" and plans[0].action.keys == expected_key, phrase

    for phrase, expected_url in (
        ("打开哔哩哔哩", "https://www.bilibili.com"),
        ("打开B站", "https://www.bilibili.com"),
        ("open github", "https://github.com"),
    ):
        plans = router.match(phrase, runtime_mode="real")
        assert plans is not None and plans[0].action.type == "open_app" and plans[0].action.text == expected_url, phrase


def test_sensevoice_fast_l0_endpoint_vs_general_command():
    import struct
    from openskydive.gateway.streaming_asr import SenseVoiceVadSession

    class FakeRec:
        def __init__(self, texts):
            self._texts = list(texts)
            self._idx = 0

        def create_stream(self):
            return SimpleNamespace(accept_waveform=lambda *_: None, result=SimpleNamespace(text=""))

        def decode_stream(self, stream):
            stream.result.text = self._texts[min(self._idx, len(self._texts) - 1)]
            self._idx += 1

    class FakeVad:
        def __init__(self, flags):
            self._flags = list(flags)
            self._pos = 0

        def accept_waveform(self, _):
            pass

        def is_speech_detected(self):
            val = self._flags[min(self._pos, len(self._flags) - 1)]
            self._pos += 1
            return val

        def empty(self):
            return True

        def pop(self):
            pass

        def reset(self):
            pass

    frame = struct.pack("<" + "h" * 512, *([1000] * 512))
    quiet = bytes(512 * 2)

    # Fast L0 phrase ("暂停视频") finalizes early after ~160ms silence (5..6 x 32ms frames).
    fast = SenseVoiceVadSession(
        FakeRec(["暂停视频", "暂停视频"]),
        FakeVad([True] * 12 + [False] * 6),
        idle_silence_ms=500,
        partial_interval_ms=0,
        min_partial_speech_ms=0,
        semantic_endpoint=True,
    )
    events = fast.feed_pcm16(frame * 12 + quiet * 6)
    assert [e["reason"] for e in events if e["type"] == "final"] == ["fast_l0"]

    # General command ("打开记事本。") still refuses early finalization at ~160ms silence.
    general = SenseVoiceVadSession(
        FakeRec(["打开记事本。", "打开记事本。"]),
        FakeVad([True] * 12 + [False] * 6),
        idle_silence_ms=500,
        partial_interval_ms=0,
        min_partial_speech_ms=0,
        semantic_endpoint=True,
    )
    events_gen = general.feed_pcm16(frame * 12 + quiet * 6)
    assert not any(e["type"] == "final" for e in events_gen)


def test_server_ws_voice_stop_keeps_listening_while_user_stop_closes(tmp_path):
    from openskydive.server import create_app

    async def scenario():
        stop_calls: list[tuple[str, bool]] = []
        eng, _ = _engine()

        async def fake_stop(reason: str = "user", *, keep_listening: bool = False) -> bool:
            stop_calls.append((reason, keep_listening))
            return True

        eng.stop = fake_stop
        app = create_app(
            Settings(provider="deepseek", model="deepseek-flash", api_key="k", policy="balanced"),
            runtime=VirtualRuntime(),
            store=Store(str(tmp_path / "stop.db")),
            engine=eng,
            persist_settings=False,
        )
        # Verify voice_stop preserves listening state (no voice_state=stopped),
        # while manual user stop triggers full stop_input shutdown.
        async with TestServer(app) as srv:
            async with aiohttp.ClientSession() as http:
                async with http.ws_connect(srv.make_url("/ws")) as ws:
                    await ws.receive_json()
                    await ws.send_json({"type": "voice_state", "state": "listening", "revision": 0})
                    await ws.send_json({"type": "stop", "reason": "voice_stop", "keep_listening": True})
                    await asyncio.sleep(0.05)
                    assert stop_calls[-1] == ("voice_stop", True)
                    await ws.send_json({"type": "stop", "reason": "user"})
                    seen_stopped = False
                    for _ in range(10):
                        msg = await asyncio.wait_for(ws.receive_json(), timeout=2.0)
                        if msg.get("type") == "voice_state" and msg.get("data", {}).get("state") == "stopped":
                            seen_stopped = True
                            break
                    assert seen_stopped is True
                    assert stop_calls[-1] == ("user", False)

    asyncio.run(scenario())


def test_direct_compact_safe_bursts_and_strict_batch_rejections():
    from openskydive.providers.openai_compat import _decode_direct_compact

    img = Image.new("RGB", (1920, 1080))
    # Allowed: 3 pure arrow keys and 2 scroll lines.
    ctx_nav = PlanContext("Play faster", 1, img, (1920, 1080))
    out_nav = json.loads(_decode_direct_compact("key left\nkey down\nkey left", ctx_nav))
    assert [a["keys"] for a in out_nav["actions"]] == ["left", "down", "left"]
    assert ctx_nav.metadata["safe_nav_burst"] == 3

    ctx_scroll = PlanContext("Scroll faster", 1, img, (1920, 1080))
    out_scroll = json.loads(_decode_direct_compact("scroll 3\nscroll 3", ctx_scroll))
    assert len(out_scroll["actions"]) == 2
    assert ctx_scroll.metadata["safe_nav_burst"] == 2

    # Allowed: up to 6 pure annotate lines when requires_annotation is unset.
    ctx_ann = PlanContext("Highlight areas", 1, img, (1920, 1080))
    ann_lines = "\n".join(f"annotate circle {100 + i * 50} 200 -1 -1 A{i}" for i in range(6))
    out_ann = json.loads(_decode_direct_compact(ann_lines, ctx_ann))
    assert len(out_ann["actions"]) == 6

    # Strictly rejected batches.
    bad_cases = [
        ("click 100 100\nclick 200 200", {}),
        ("key left\nkey enter", {}),
        ("key left\ndone ok", {}),
        ("annotate circle 100 100 -1 -1 A\nclick 100 100", {}),
        ("key left\nkey down\nkey left\nkey down\nkey right", {}),
        ("\n".join(f"annotate circle {100 + i * 50} 200 -1 -1 A{i}" for i in range(7)), {}),
        ("key left\nkey down", {"vision_only": True}),
        ("key left\nkey down", {"next_arrow": "left"}),
        ("annotate circle 100 100 -1 -1 A\nannotate circle 200 200 -1 -1 B", {"requires_annotation": True}),
    ]
    for raw, meta in bad_cases:
        ctx_bad = PlanContext("Test", 1, img, (1920, 1080), metadata=dict(meta))
        with pytest.raises(NormalizedEnvelopeError) as exc:
            _decode_direct_compact(raw, ctx_bad)
        assert exc.value.reason == "batch", f"{raw!r} {meta!r}"


def test_agent_safe_nav_burst_execution_cap_interrupt_and_fast_settle():
    from openskydive.client.turns import Turn

    async def scenario():
        img = Image.new("RGB", (1280, 800))

        def _ready_eng(**kw):
            e, ev = _engine(settings=Settings(provider="mock", step_delay_ms=0, cursor_speed=0, monitor="off", **kw))
            e._safety = SafetyPolicy("permissive", vision_only=e.settings.vision_only)
            return e, ev

        # 3-arrow burst runs on a single observation.
        eng, _ = _ready_eng()
        session = SessionInfo(id="s-burst", task="Play 2048 faster", started_at=0.0)
        ctx = PlanContext("Play 2048 faster", 1, img, (1280, 800), metadata={"safe_nav_burst": 3})
        turn = Turn(ctx, 0, 1.0, "2048")
        eng._turn = turn
        for k in ("left", "down", "left"):
            assert await eng._handle_plan(session, ctx, ParsedPlan(action=Action(type="key", keys=k), response_action_count=3)) == "continue"
        assert session.step == 3 and turn.nav_burst_sent == 3

        # 4-action cap enforced even if metadata asks for more.
        eng_cap, ev_cap = _ready_eng()
        s_cap = SessionInfo(id="s-cap", task="Play", started_at=0.0)
        c_cap = PlanContext("Play", 1, img, (1280, 800), metadata={"safe_nav_burst": 9})
        t_cap = Turn(c_cap, 0, 1.0, "2048")
        eng_cap._turn = t_cap
        for _ in range(4):
            assert await eng_cap._handle_plan(s_cap, c_cap, ParsedPlan(action=Action(type="key", keys="left"), response_action_count=5)) == "continue"
        assert await eng_cap._handle_plan(s_cap, c_cap, ParsedPlan(action=Action(type="key", keys="left"), response_action_count=5)) == "replan"
        assert t_cap.nav_burst_sent == 4
        assert any(e["type"] == "reobserve" and e["data"].get("reason") == "input_already_sent" for e in ev_cap)

        # Mid-burst speech interrupt stops immediately on next action.
        eng_int, _ = _ready_eng()
        s_int = SessionInfo(id="s-int", task="Play", started_at=0.0)
        c_int = PlanContext("Play", 1, img, (1280, 800), metadata={"safe_nav_burst": 3})
        eng_int._turn = Turn(c_int, 0, 1.0, "2048")
        assert await eng_int._handle_plan(s_int, c_int, ParsedPlan(action=Action(type="key", keys="left"), response_action_count=3)) == "continue"
        eng_int._speech_waiting.clear()
        assert await eng_int._handle_plan(s_int, c_int, ParsedPlan(action=Action(type="key", keys="down"), response_action_count=3)) == "replan"
        assert s_int.step == 1

        # D105 still blocks click + click and key left + done.
        eng_d105, ev_d105 = _ready_eng()
        s_d = SessionInfo(id="s-d105", task="Click", started_at=0.0)
        c_d = PlanContext("Click", 1, img, (1280, 800), metadata={"safe_nav_burst": 3})
        eng_d105._turn = Turn(c_d, 0, 1.0, "App")
        assert await eng_d105._handle_plan(s_d, c_d, ParsedPlan(action=Action(type="click", x=100, y=100))) == "continue"
        assert await eng_d105._handle_plan(s_d, c_d, ParsedPlan(action=Action(type="click", x=200, y=200))) == "replan"
        assert any(e["type"] == "reobserve" and e["data"].get("reason") == "input_already_sent" for e in ev_d105)

        eng_done, ev_done = _ready_eng()
        s_dn = SessionInfo(id="s-done", task="Play", started_at=0.0)
        c_dn = PlanContext("Play", 1, img, (1280, 800), metadata={"safe_nav_burst": 3})
        eng_done._turn = Turn(c_dn, 0, 1.0, "2048")
        assert await eng_done._handle_plan(s_dn, c_dn, ParsedPlan(action=Action(type="key", keys="left"))) == "continue"
        assert await eng_done._handle_plan(s_dn, c_dn, ParsedPlan(action=Action(type="done", text="ok"))) == "replan"
        assert any(e["type"] == "reobserve" and e["data"].get("reason") == "input_already_sent" for e in ev_done)

        # Faster settle caps: 55ms for pure arrow keys, 85ms for scroll.
        sleeps: list[int] = []
        rt = VirtualRuntime()
        rt.mode = "real"

        async def fake_sleep(ms, interrupted):
            sleeps.append(ms)
            return False

        rt.sleep_interruptible = fake_sleep
        eng_s, _ = _engine(settings=Settings(provider="mock", ui_settle=True, ui_settle_timeout_ms=400), runtime=rt)
        await eng_s._settle_observation(SimpleNamespace(history=[{"action": {"type": "key", "keys": "left"}}], revision=0))
        await eng_s._settle_observation(SimpleNamespace(history=[{"action": {"type": "scroll", "amount": 3}}], revision=0))
        assert sleeps == [55, 85]

    asyncio.run(scenario())
