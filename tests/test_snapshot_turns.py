"""Regression tests for the shared A task loop on both HTTP and gateway paths."""

import asyncio
import json
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from openskydive.actions import Action, ParsedPlan
from openskydive.agent import AgentEngine, SessionInfo
from openskydive.backends.base import ActionResult
from openskydive.backends.windows_text import NotepadRange
from openskydive.client.continuous import ContinuousTurns
from openskydive.client.scope import STEP_ABSTENTION, TaskScope
from openskydive.client.turns import changed_tiles, wait_for_editor
from openskydive.config import Settings
from openskydive.providers.base import Provider, Usage
from openskydive.providers.openai_compat import OpenAICompatProvider
from openskydive.ui_elements import Control, ControlSnapshot, EditorFocus

from controller_fixture import CLICK, DONE, Script, assisted, desktop
from time_limits import HANG_S




def test_live_foreground_change_reobserves_without_error():
    async def scenario():
        state = {"window": 1}

        class ChangingForeground(Provider):
            name = "changing-foreground"

            def __init__(self):
                super().__init__()
                self.requests = []

            async def stream_raw(self, ctx):
                self.requests.append(ctx)
                if len(self.requests) == 1:
                    # Foreground changes while the first proposal is being prepared.
                    state["window"] = 2
                    yield json.dumps({"actions": [CLICK]})
                else:
                    yield json.dumps({"actions": [DONE]})

        provider = ChangingForeground()
        async with desktop("direct", provider, takeover_guard=False) as (engine, rt):
            rt.mode = "real"
            rt.foreground_window_id = lambda: state["window"]
            rt.foreground_window_title = lambda: "Test application"
            rt.capture_foreground = lambda: ("Test application", False)
            live = object.__new__(ContinuousTurns)
            live.bound = False
            live.listening = False
            live.executed = set()
            sid = engine.start_task("Click Notes")
            engine._gateway_turns = live
            await asyncio.wait_for(engine._runner, HANG_S)
            assert engine.session.status == "done"
            events = engine.store.get_events(sid)
            assert [e["data"]["reason"] for e in events if e["type"] == "reobserve"] == [
                "foreground_changed",
            ]
            assert not any(e["type"] == "error" for e in events)
            assert len(provider.requests) == 2
            rt.execute.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_local_shortcut_guard_expires_even_without_an_observation(transport):
    async def scenario():
        plan = Script([DONE])
        checks = []
        async with desktop(transport, plan) as (engine, rt):
            engine.settings.local_fast_commands = True
            rt.supports_dispatch_guard = True

            async def press(action, *, dispatch_guard, **kwargs):
                checks.append(await asyncio.to_thread(dispatch_guard))
                return ActionResult()

            rt.execute.side_effect = press
            result = await asyncio.wait_for(engine.run_task("press up"), HANG_S)
            assert result["status"] == "done" and not plan.requests and checks == [True]
            assert not rt.execute.await_args.kwargs["dispatch_guard"]()
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("interrupt", ["stop", "revision", "takeover", "size", "retire"])
def test_worker_dispatch_guard_expires_in_the_middle_of_an_action(transport, interrupt, monkeypatch):
    async def scenario():
        plan = Script([CLICK], [DONE])
        checks = []
        async with desktop(transport, plan, policy="permissive", takeover_guard=False) as (engine, rt):
            assisted(engine, rt)
            rt.supports_dispatch_guard = True

            async def moved(action, *, dispatch_guard, **kwargs):
                checks.append(await asyncio.to_thread(dispatch_guard))
                if interrupt == "stop":
                    await engine.stop()
                elif interrupt == "revision":
                    await engine.send_message("Only report what is visible")
                elif interrupt == "takeover":
                    engine._ownership = "user"
                elif interrupt == "size":
                    monkeypatch.setattr(type(rt), "size", property(lambda self: (123, 456)))
                else:
                    engine._turn = None
                checks.append(await asyncio.to_thread(dispatch_guard))
                return ActionResult(False, "No further input.", cancelled=True)

            rt.execute.side_effect = moved
            await asyncio.wait_for(engine.run_task("Click Notes"), HANG_S)
            assert checks == [True, False]
            assert rt.execute.await_count == 1
            assert not rt.execute.await_args.kwargs["dispatch_guard"]()
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("tail", [DONE, {"type": "type", "text": "obsolete"}])
def test_input_retires_every_remaining_proposal(transport, tail):
    async def scenario():
        provider = Script([CLICK, tail], [{"type": "done", "text": "fresh"}])
        async with desktop(transport, provider) as (engine, rt):
            result = await engine.run_task("Open Notes")
            rt.execute.assert_awaited_once()
            assert len(provider.requests) == 2
            assert [ev["data"]["text"] for ev in result["events"] if ev["type"] == "done"] == ["fresh"]
            assert [ev["data"]["reason"] for ev in result["events"] if ev["type"] == "reobserve"] == [
                "input_already_sent",
            ]

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("title,owner,blocked", [
    ("Project / OpenSkydive - Chromium", False, False),
    ("Project / OpenSkydive - Chromium", None, False),
    ("Project / OpenSkydive - Chromium", True, True),
    ("OpenSkydive 设置", False, True),
    ("Confidential - Chromium", False, True),
])
def test_input_focus_uses_the_owner_and_keeps_explicit_protections(transport, title, owner, blocked):
    async def scenario():
        plan = Script([{"type": "key", "keys": "ctrl+l"}], [{"type": "type", "text": "example"}], [DONE])
        async with desktop(transport, plan, focus_guard_windows="Confidential") as (engine, rt):
            assisted(engine, rt)
            rt.foreground_window_title = lambda: title
            rt.capture_foreground = lambda: (title, owner)
            result = await asyncio.wait_for(engine.run_task("Search for the OpenSkydive Confidential manual"), HANG_S)
            events = [e["data"] for e in result["events"] if e["type"] == "action"]
            if blocked:
                rt.execute.assert_not_awaited()
                assert any(e.get("focus_blocked") for e in events)
            else:
                assert [c.args[0].type for c in rt.execute.await_args_list] == ["key", "type"]
                assert not any(e.get("focus_blocked") for e in events)
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("stage", ["observed", "bound", "moved"])
def test_hud_occlusion_never_becomes_input_or_native_activation(transport, stage):
    async def scenario():
        plan = Script([CLICK])
        async with desktop(transport, plan) as (engine, rt):
            controls = assisted(engine, rt, native=True)
            checks = {"observed": 1, "bound": 2, "moved": 3}
            rt.input_obscured = Mock(side_effect=[False] * (checks[stage] - 1) + [True])
            result = await asyncio.wait_for(engine.run_task("Click Notes"), HANG_S)
            assert any(e["data"].get("code") == "client_obscured" for e in result["events"])
            rt.execute.assert_not_awaited()
            controls.activate.assert_not_awaited()
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("sharing,anchor,vision", [
    (True, True, False), (False, True, False), (True, False, False), (False, False, False), (True, True, True),
])
def test_shared_control_observation_is_pinned_and_independent(transport, sharing, anchor, vision):
    async def scenario():
        plan = Script([{"type": "wait", "duration_ms": 1}], [DONE])
        async with desktop(transport, plan) as (engine, rt):
            controls = assisted(engine, rt)
            engine.settings.update({"grounding_anchor": anchor, "share_controls": sharing, "vision_only": vision})
            rt.metadata = lambda: {"mode": "real", "ui_elements": ["private"], "controls": [123],
                                   "control_hints": [["Button", "private", 3, 3]]}
            snap = controls.observe.return_value
            controls.observe.side_effect = [snap, replace(snap, items=())]
            controls.model_hints = AsyncMock(side_effect=[[["Button", "Visible", 200, 320]], []])
            assert "control_hints" not in engine._planner_metadata(initial=True)
            result = await asyncio.wait_for(engine.run_task("Describe this screen"), HANG_S)
            assert result["status"] == "done", result["events"][-3:]
            first, second = plan.requests
            assert ("control_hints" in first.metadata) == (sharing and not vision)
            assert "control_hints" not in second.metadata
            observations = [e["data"] for e in result["events"] if e["type"] == "observation"]
            counts = [o.get("control_hint_count") for o in observations]
            assert counts == ([1, 0] if sharing and not vision else [None, None])
            assert "private" not in str(first.metadata) and "controls" not in first.metadata
            assert "Visible" not in str(result["events"])
            assert controls.observe.await_count == (2 if not vision and (sharing or anchor) else 0)
            assert controls.model_hints.await_count == (2 if sharing and not vision else 0)
            rt.execute.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_correction_during_capture_discards_frame_and_persists_until_next_task(transport):
    async def scenario():
        plan = Script([{"type": "noop"}], [DONE], [DONE])
        async with desktop(transport, plan) as (engine, rt):
            frames = 0

            async def capture():
                nonlocal frames
                frames += 1
                if frames == 1:
                    assert await engine.send_message("Use the second result")
                return Image.new("RGB", rt.size, (0, 0, 0) if frames == 1 else (255, 255, 255))

            rt.capture = capture
            result = await asyncio.wait_for(engine.run_task("Check the first result"), HANG_S)
            assert result["status"] == "done" and frames == 3
            assert [c.corrections for c in plan.requests] == [["Use the second result"]] * 2
            assert all(c.screen.getpixel((1, 1))[0] > 250 for c in plan.requests)
            assert [e["data"]["revision"] for e in result["events"] if e["type"] == "observation"] == [1, 1]
            assert (await engine.run_task("New request"))["status"] == "done"
            assert plan.requests[-1].corrections == []

    asyncio.run(scenario())


def test_gateway_correction_while_sending_frame_never_requests_that_frame():
    async def scenario():
        plan = Script([DONE])
        async with desktop("gateway", plan) as (engine, _):
            async def hook(ev):
                if ev["type"] != "gateway_session":
                    return
                client = engine._gateway
                send = client.send_frame

                async def interpose(*args, **kwargs):
                    frame = await send(*args, **kwargs)
                    if frame[0] == 1:
                        await engine.send_message("cancel that")
                    return frame

                client.send_frame = interpose

            engine.broadcaster = hook
            result = await asyncio.wait_for(engine.run_task("Check a window"), HANG_S)
            assert result["status"] == "done"
            assert [c.corrections for c in plan.requests] == [["cancel that"]]
            assert [e["data"]["obs_seq"] for e in result["events"] if e["type"] == "observation"] == [2]

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", [
    "approve", "later_move", "ordinary_click", "no_evidence", "replaced",
    "hotkey", "hotkey_takeover", "hotkey_conflict",
])
def test_pointer_approval_does_not_swallow_a_takeover(transport, case):
    async def scenario():
        plan = Script([CLICK], [DONE])
        async with desktop(transport, plan, policy="strict", takeover_guard=True) as (engine, rt):
            rt.mode = "real"
            rt.foreground_window_title = lambda: "Original"
            rt.cursor_pos = lambda: (540, 280)
            seq = 5
            rt.physical_mouse_seq = lambda: seq
            rt.pointer_press_count = lambda: 8
            rt.approval_click_seq = lambda before: 17 if before == 8 and case != "no_evidence" else None
            frame = Image.new("RGB", rt.size, "black")
            rt.capture = AsyncMock(side_effect=lambda: frame.copy())
            pauses = []

            async def approve(ev):
                nonlocal seq
                if ev["type"] == "confirm_request":
                    if case != "hotkey":
                        seq = 17
                    assert not engine.resolve_confirmation(True, "stale", hud_click=True)
                    assert engine.resolve_confirmation(
                        True, ev["data"]["request_id"], hud_hotkey=case.startswith("hotkey"),
                        hud_click=case not in {"ordinary_click", "hotkey", "hotkey_takeover"},
                    )
                    if case == "later_move":
                        seq += 1
                    if case == "replaced":
                        frame.paste("white", (0, 0, 220, 220))
                if ev["type"] == "state" and ev["data"].get("reason") == "mouse_takeover":
                    pauses.append(True)
                    await engine.stop()

            engine.broadcaster = approve
            result = await asyncio.wait_for(engine.run_task("Click the control"), HANG_S)
            assert bool(pauses) == (case in {"later_move", "no_evidence", "hotkey_takeover", "hotkey_conflict"})
            assert rt.execute.await_count == int(case in {"approve", "ordinary_click", "replaced", "hotkey"})
            if case == "approve":
                assert result["status"] == "done"

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_guide_move_has_only_an_annotation(transport):
    async def scenario():
        plan = Script([{"type": "move", "x": 90, "y": 100}, DONE])
        async with desktop(transport, plan, policy="guide") as (engine, rt):
            result = await asyncio.wait_for(engine.run_task("Point out the icon"), HANG_S)
            assert result["status"] == "done"
            assert [c.args[0].type for c in rt.execute.await_args_list] == ["annotate"]
            assert any(e["type"] == "annotation" for e in result["events"])

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("command", [
    "请帮我指出保存按钮在哪里", "Point out the Notes icon", "只标注，不要点击", "请把保存按钮圈出来",
    "标记 chrome 位置", "请标一下任务栏上的图标", "Mark the Notes icon",
])
def test_read_only_request_narrows_even_permissive_mode_before_planning(transport, command):
    async def scenario():
        plan = Script([CLICK, {"type": "key", "keys": "enter"}])
        async with desktop(transport, plan, policy="permissive") as (engine, rt):
            engine.settings.local_fast_commands = True
            engine._local_router.match = Mock(side_effect=AssertionError("live command routing"))
            result = await asyncio.wait_for(engine.run_task(command), HANG_S)
            assert result["status"] == "done" and result["verification"] == "unknown"
            assert "Read-only task" in plan.requests[0].instructions
            assert plan.requests[0].metadata.get("requires_annotation") is True
            assert [c.args[0].type for c in rt.execute.await_args_list] == ["annotate"]
            assert [e["data"]["action"]["type"] for e in result["events"] if e["type"] == "safety"] == ["annotate"]
            assert any(e["type"] == "done" and e["data"]["reason"] == "preview_only" for e in result["events"])

    asyncio.run(scenario())


@pytest.mark.parametrize("mode,reply", [
    ("virtual", "好"), ("virtual", "cancel"), ("real", "cancel"), ("browser", "cancel"),
])
def test_delayed_reply_cannot_resolve_a_different_confirmation(mode, reply):
    async def scenario():
        async with desktop("direct", Script()) as (engine, runtime):
            runtime.mode = mode
            engine.session = SessionInfo("s", "test", 0)
            engine._runner = asyncio.current_task()
            engine.state = "waiting_confirmation"
            engine._confirm_id = "first"
            engine._confirm_future = asyncio.get_running_loop().create_future()
            engine._pending_confirm_payload = {"request_id": "first", "category": "strict"}
            started, release = asyncio.Event(), asyncio.Event()

            async def publish(*args):
                started.set()
                await release.wait()

            engine._emit = publish
            try:
                pending = asyncio.create_task(engine.send_message(reply))
                await asyncio.wait_for(started.wait(), HANG_S)
                engine._confirm_future.set_result(False)
                engine._confirm_id = "second"
                engine._pending_confirm_payload = {"request_id": "second", "category": "strict"}
                engine._confirm_future = asyncio.get_running_loop().create_future()
                release.set()
                assert not await pending and not engine._confirm_future.done()
                assert engine.resolve_confirmation(False, "second")
            finally:
                release.set()
                engine._runner = None
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_a_speech_onset_rejects_late_proposals_without_waiting_for_a_final(transport):
    async def scenario():
        started, release, late = asyncio.Event(), asyncio.Event(), asyncio.Event()

        class Delayed(Provider):
            async def stream_raw(self, ctx):
                started.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    pass  # A provider can still deliver a buffered proposal.
                late.set()
                yield json.dumps({"actions": [CLICK]})

        async with desktop(transport, Delayed(), vision_only=True) as (engine, rt):
            task = asyncio.create_task(engine.run_task("Click Notes"))
            try:
                await asyncio.wait_for(started.wait(), HANG_S)
                cancel = asyncio.create_task(engine.stop("speech_onset", keep_listening=True))
                await asyncio.wait_for(engine._cancel.wait(), HANG_S)
                release.set()
                await asyncio.wait_for(late.wait(), HANG_S)
                assert await asyncio.wait_for(cancel, HANG_S)
                result = await asyncio.wait_for(task, HANG_S)
                assert result["status"] == "stopped" and result["stop_reason"] == "speech_onset"
                assert not await engine.send_message("yes")
                rt.execute.assert_not_awaited()
            finally:
                release.set()
                if not task.done():
                    await engine.stop()
                    await task

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["real", "browser"])
@pytest.mark.parametrize("category", [
    "destructive", "financial", "system", "external", "sensitive_app", "protected_document", "native_speech",
    "voice_replace", "voice_field", "voice_selection", "visual_disagreement", "unverified_target",
    "replaced_target", "strict", "other",
])
def test_sensitive_desktop_confirmation_needs_the_visible_request_id(category, mode):
    async def scenario():
        async with desktop("direct", Script()) as (engine, runtime):
            runtime.mode = mode
            engine.session = SessionInfo("s", "test", 0)
            engine._runner = asyncio.current_task()
            engine.state = "waiting_confirmation"
            engine._confirm_id = "current"
            engine._confirm_future = asyncio.get_running_loop().create_future()
            try:
                assert not engine.resolve_confirmation(True, "current")
                engine._pending_confirm_payload = {"request_id": "current", "category": category}
                for reply in ("好", "对", "行", "发送", "go ahead", "confirm"):
                    assert not await engine.send_message(reply)
                assert not engine.session.corrections
                assert not engine.resolve_confirmation(True)
                assert not engine.resolve_confirmation(True, "old")
                assert not engine.resolve_confirmation("false", "current")
                assert engine.resolve_confirmation(True, "current")
                assert not engine.resolve_confirmation(True, "current")
            finally:
                engine._runner = None
    asyncio.run(scenario())
