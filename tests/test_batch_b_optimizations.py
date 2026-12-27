"""Focused unit tests for Batch B (frozen prefix, hysteresis compaction, System 2, role-aware safety, inspect crop, pointer marker)."""

from __future__ import annotations

import asyncio
import base64
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock

from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image
import pytest

from openskydive.actions import Action
from openskydive.agent import AgentEngine, SessionInfo
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.monitor import TwoTierSafety
from openskydive.protocol.actions_v3 import validate_v3_action
from openskydive.protocol.errors import ProtocolError
from openskydive.providers.base import ParsedPlan, PlanContext, Usage, build_history_text, build_system_prompt
from openskydive.providers.context_window import compact_hysteresis, estimate_messages_tokens, prune_old_images
from openskydive.providers.openai_compat import OpenAICompatProvider
from openskydive.safety import SafetyPolicy
from openskydive.store import Store


def _engine(*, settings: Settings | None = None, provider=None) -> tuple[AgentEngine, list[dict]]:
    events: list[dict] = []

    async def broadcast(ev):
        events.append(ev)

    eng = AgentEngine(
        settings or Settings(provider="mock", step_delay_ms=0, cursor_speed=0),
        VirtualRuntime(),
        Store(":memory:"),
        broadcaster=broadcast,
        provider=provider,
    )
    eng._safety = SafetyPolicy(eng.settings.policy, vision_only=eng.settings.vision_only)
    return eng, events


def test_frozen_message_0_system_prompt_is_byte_identical_across_steps():
    img = Image.new("RGB", (1280, 720))
    p1 = build_system_prompt(PlanContext("Search", 1, img, (1280, 720)), single_action=True)
    p2 = build_system_prompt(PlanContext("Search", 2, img, (1280, 720)), single_action=True)
    p3 = build_system_prompt(PlanContext("Search", 9, img, (1280, 720)), single_action=True)
    assert p1 == p2 == p3
    assert "Current step:" not in p1
    h2 = build_history_text(PlanContext("Search", 2, img, (1280, 720)), normalized=True)
    assert "Current step: 2" in h2


def test_context_window_prune_and_hysteresis_compaction():
    def user_img(idx: int) -> dict:
        return {
            "role": "user",
            "content": [
                {"type": "text", "text": f"step {idx}"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AA=="}},
            ],
        }

    msgs = [{"role": "system", "content": "SYS"}]
    for i in range(1, 6):
        msgs.append(user_img(i))
        msgs.append({"role": "assistant", "content": f"ok {i}"})
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"click {i}: OK"})

    # Keep latest 2 frames, strip earlier 3 while keeping text.
    pruned = prune_old_images(msgs, keep_recent_frames=2)
    img_flags = [
        any(p.get("type") == "image_url" for p in m["content"])
        for m in pruned
        if m["role"] == "user"
    ]
    assert img_flags == [False, False, False, True, True]
    assert pruned[1]["content"][0]["text"] == "step 1"

    # Below high_ratio (90%): strictly append-only (no compaction).
    big_budget = estimate_messages_tokens(msgs) * 2
    assert compact_hysteresis(msgs, max_tokens=big_budget) == msgs

    # Above high_ratio: compacts older turns back toward low_ratio while keeping system + latest turn.
    tight_budget = max(100, int(estimate_messages_tokens(msgs) * 0.65))
    compacted = compact_hysteresis(msgs, max_tokens=tight_budget, high_ratio=0.90, low_ratio=0.50, keep_recent_frames=2)
    assert compacted[0] == {"role": "system", "content": "SYS"}
    assert len(compacted) < len(msgs)
    assert "[Compacted earlier turns]" in str(compacted[1]["content"])
    assert compacted[-1] == msgs[-1]


def test_compact_hysteresis_true_low_watermark_and_coord_scrubbing():
    msgs = [{"role": "system", "content": "SYS"}]
    for i in range(18):
        msgs.append({
            "role": "user",
            "content": [{"type": "text", "text": f"Previous action: click ({100 + i}, {200 + i}) -> OK\nstep {i}"}],
        })
        msgs.append({"role": "assistant", "content": f"click {100 + i} {200 + i} Button{i}"})
    assert len(msgs) == 37
    # Triggers above 35 and folds down to <= 19 in one shot (no per-turn thrashing).
    compacted = compact_hysteresis(
        msgs, max_tokens=100000, high_ratio=0.90, low_ratio=0.50,
        keep_recent_frames=3, max_messages=35, target_messages=19,
    )
    assert len(compacted) <= 19
    summary = str(compacted[1]["content"])
    assert "[Compacted earlier turns]" in summary
    assert "click <coord> Button0" in summary
    assert "100 200" not in summary
    # Next 7 turns (+14 messages -> <= 33 <= 35) stay strictly append-only.
    grown = list(compacted)
    for j in range(7):
        grown.append({"role": "user", "content": [{"type": "text", "text": f"new {j}"}]})
        grown.append({"role": "assistant", "content": f"key down"})
    assert len(grown) <= 35
    assert compact_hysteresis(
        grown, max_tokens=100000, high_ratio=0.90, low_ratio=0.50,
        keep_recent_frames=3, max_messages=35, target_messages=19,
    ) == grown


def test_system2_verify_completion_auto_trigger_rejection_and_fail_safe():
    async def scenario():
        fake_provider = SimpleNamespace(
            last_usage=Usage(input_tokens=50, output_tokens=15, total_tokens=65, cached_input_tokens=20),
            verify_completion=AsyncMock(return_value=(False, "Result panel not open yet", "Click the first link")),
        )
        eng, events = _engine(
            settings=Settings(provider="mock", step_delay_ms=0, cursor_speed=0, system2_verify_done="auto"),
            provider=fake_provider,
        )
        eng._provider = fake_provider
        session = SessionInfo(id="s2", task="Open settings, then save", started_at=0.0)
        session.history.append({"step": 1, "action": {"type": "click", "x": 10, "y": 20}, "ok": True})
        ctx = PlanContext(session.task, 2, Image.new("RGB", (1280, 720)), (1280, 720))

        # First done triggers System 2 and gets rejected -> replan.
        outcome = await eng._handle_plan(session, ctx, ParsedPlan(action=Action(type="done", text="Done")))
        assert outcome == "replan"
        assert session.system2_checks == 1
        fake_provider.verify_completion.assert_awaited_once()
        assert any(e["type"] == "reobserve" and e["data"]["reason"] == "system2_rejected_done" for e in events)
        assert any(item.get("kind") == "system2_review" for item in session.history)

        # Second done never loops (max 1 System 2 check per task).
        outcome2 = await eng._handle_plan(session, ctx, ParsedPlan(action=Action(type="done", text="Done")))
        assert outcome2 == "done"
        assert fake_provider.verify_completion.await_count == 1

    asyncio.run(scenario())


def test_system2_verify_completion_provider_http_and_fail_safe():
    async def scenario():
        async def handler(request: web.Request):
            body = await request.json()
            assert "[MODE: LOW_THINK_REFLECT]" in body["messages"][1]["content"][1]["text"]
            return web.json_response({
                "usage": {"prompt_tokens": 120, "completion_tokens": 20, "total_tokens": 140, "prompt_cache_hit_tokens": 80},
                "choices": [{"index": 0, "message": {"content": '{"task_completed": false, "reason": "Still empty", "next_hint": "Type hello"}'}}],
            })

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        async with TestServer(app) as server:
            client = OpenAICompatProvider(model="deepseek-flash", base_url=str(server.make_url("/v1")), api_key="k", json_format="json_object")
            ctx = PlanContext("Type hello", 2, Image.new("RGB", (640, 480)), (640, 480))
            completed, reason, hint = await client.verify_completion(ctx, "typed")
            assert completed is False and reason == "Still empty" and hint == "Type hello"
            assert client.last_usage.cached_input_tokens == 80

            bad = OpenAICompatProvider(model="deepseek-flash", base_url="http://127.0.0.1:1/v1", api_key="k", json_format="json_object")
            ok, why, _ = await bad.verify_completion(ctx, "typed")
            assert ok is True and why == "verifier_skipped"

    asyncio.run(scenario())


def test_role_aware_safety_denoising_and_terminal_enter_guards():
    policy = SafetyPolicy("balanced", vision_only=False)
    # Read-only navigation TabItem is exempt from "external" false positives.
    assert policy.assess(Action(type="click", x=10, y=10, label="Publish"), control_role="TabItem").decision == "allow"
    # Never exempt destructive actions even on TabItem.
    assert policy.assess(Action(type="click", x=10, y=10, label="Delete"), control_role="TabItem").decision == "confirm"
    # vision_only ignores control_role.
    vision_policy = SafetyPolicy("balanced", vision_only=True)
    assert vision_policy.assess(Action(type="click", x=10, y=10, label="Publish"), control_role="TabItem").decision == "confirm"
    # Enter confirmed in messaging/terminal windows, allowed in browser/notepad.
    assert policy.assess(Action(type="key", keys="enter"), active_window="Weixin").decision == "confirm"
    assert policy.assess(Action(type="key", keys="enter"), active_window="Windows PowerShell").decision == "confirm"
    assert policy.assess(Action(type="key", keys="ctrl+w"), active_window="Windows Terminal").decision == "confirm"
    assert policy.assess(Action(type="key", keys="enter"), active_window="Google Chrome").decision == "allow"
    assert policy.assess(Action(type="key", keys="enter"), active_window="Notepad").decision == "allow"

    # TwoTierSafety forwards control_role.
    async def check_two_tier():
        tier = TwoTierSafety(policy, monitor_provider=None)
        verdict, _ = await tier.assess(Action(type="click", x=10, y=10, label="Reply"), control_role="ListItem")
        assert verdict.decision == "allow"

    asyncio.run(check_two_tier())


def test_inspect_action_v3_box_validation_and_consecutive_cap():
    assert validate_v3_action({"type": "inspect"}) == {"type": "inspect"}
    assert validate_v3_action({"type": "inspect", "x": 100, "y": 200, "to_x": 400, "to_y": 500}) == {
        "type": "inspect", "x": 100, "y": 200, "to_x": 400, "to_y": 500,
    }
    for bad in (
        {"type": "inspect", "x": 100, "y": 200},
        {"type": "inspect", "x": 400, "y": 200, "to_x": 100, "to_y": 500},
        {"type": "inspect", "x": 100, "y": 500, "to_x": 400, "to_y": 500},
    ):
        with pytest.raises(ProtocolError):
            validate_v3_action(bad)

    async def scenario():
        eng, _ = _engine()
        session = SessionInfo(id="insp", task="Inspect", started_at=0.0)
        box_action = Action(type="inspect", x=100, y=100, to_x=300, to_y=300)
        await eng._handle_control_action(
            session, ParsedPlan(action=box_action), box_action, {"type": "inspect"}, 1,
            gateway_turn_id=None, gateway_action_id=None,
        )
        assert session.pending_inspect_crop == (100, 100, 300, 300) and session.consecutive_inspects == 1
        await eng._handle_control_action(
            session, ParsedPlan(action=box_action), box_action, {"type": "inspect"}, 2,
            gateway_turn_id=None, gateway_action_id=None,
        )
        assert session.consecutive_inspects == 2
        session.pending_inspect_crop = None
        await eng._handle_control_action(
            session, ParsedPlan(action=box_action), box_action, {"type": "inspect"}, 3,
            gateway_turn_id=None, gateway_action_id=None,
        )
        assert session.pending_inspect_crop is None  # capped at 2 consecutive zooms

    asyncio.run(scenario())


def test_pointer_marker_defaults_off_and_draws_only_on_copy():
    assert Settings().show_last_pointer_marker is False
    src = Image.new("RGB", (200, 200), (255, 255, 255))
    client = OpenAICompatProvider(model="deepseek-flash", base_url="https://api.deepseek.com/v1", json_format="json_object")
    ctx_off = PlanContext("Click", 2, src, (200, 200), metadata={"last_pointer_xy": (100, 100)})
    blocks_off = client._images(ctx_off)
    with Image.open(BytesIO(base64.b64decode(blocks_off[-1]["image_url"]["url"].split(",")[1]))) as im_off:
        assert im_off.getpixel((110, 100))[0] > 240

    crop = Image.new("RGB", (80, 80), (10, 20, 30))
    ctx_on = PlanContext(
        "Click",
        2,
        src,
        (200, 200),
        metadata={"show_last_pointer_marker": True, "last_pointer_xy": (100, 100), "inspect_crop_image": crop, "inspect_crop_box_norm": [0, 0, 400, 400]},
    )
    blocks_on = client._images(ctx_on)
    assert len(blocks_on) == 2
    with Image.open(BytesIO(base64.b64decode(blocks_on[0]["image_url"]["url"].split(",")[1]))) as im_on:
        r, g, b = im_on.getpixel((110, 100))
        assert r > 180 and g < 100 and b < 100
        # Hollow center stays white.
        assert im_on.getpixel((100, 100))[1] > 220
    # Original source image is strictly untouched.
    assert src.getpixel((110, 100)) == (255, 255, 255)
