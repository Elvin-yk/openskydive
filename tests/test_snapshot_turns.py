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
from openskydive.providers.openai_compat import OpenAICompatProvider, _decode_inclusive
from openskydive.tiers import TieredProvider
from openskydive.ui_elements import Control, ControlSnapshot, EditorFocus

from controller_fixture import CLICK, DONE, Script, assisted, desktop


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
            await asyncio.wait_for(engine._runner, 5)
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
            result = await asyncio.wait_for(engine.run_task("press up"), 5)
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
            await asyncio.wait_for(engine.run_task("Click Notes"), 5)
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
    ("Project / OpenSkydive - Chromium", None, True),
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
            result = await asyncio.wait_for(engine.run_task("Search for the OpenSkydive Confidential manual"), 6)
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
            result = await asyncio.wait_for(engine.run_task("Click Notes"), 6)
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
            result = await asyncio.wait_for(engine.run_task("Describe this screen"), 6)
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
@pytest.mark.parametrize("native", [True, False])
@pytest.mark.parametrize("label", [None, "ui element", "按钮"])
def test_unlabeled_click_binds_one_hit_without_sending_the_local_name(transport, native, label):
    async def scenario():
        click = {"type": "click", "x": 93, "y": 103}
        if label:
            click["label"] = label
        plan = Script([click], [DONE])
        async with desktop(transport, plan) as (engine, rt):
            controls = assisted(engine, rt, native=native)
            snap = controls.observe.return_value
            item = replace(snap.items[0], name="Local only caption")
            controls.observe.return_value = replace(snap, items=(item,))
            result = await asyncio.wait_for(engine.run_task("Open the selected panel"), 6)
            assert result["status"] == "done", result["events"][-3:]
            assert controls.verify.await_args.args[1] == item
            if native:
                controls.activate.assert_awaited_once()
                rt.execute.assert_not_awaited()
            else:
                controls.activate.assert_not_awaited()
                assert (rt.execute.await_args.args[0].x, rt.execute.await_args.args[0].y) == item.center
            assert "Local only caption" not in str(plan.requests[-1].metadata)
            assert "Local only caption" not in str(plan.requests[-1].history)

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", ["ambiguous", "partial", "distance", "changed", "again", "budget", "replaced"])
def test_single_control_recovery_uses_a_fresh_request(transport, case):
    async def scenario():
        first = {**CLICK, "x": 600} if case == "distance" else CLICK
        plan = Script([first, CLICK], [CLICK])
        async with desktop(transport, plan, max_steps=1 if case == "budget" else 5) as (engine, rt):
            controls = assisted(engine, rt, native=True)
            snap = controls.observe.return_value
            item = snap.items[0]
            changed = replace(snap, items=(replace(item, runtime_id=(123, 99)),))
            duplicate = replace(snap, items=(item, replace(item, runtime_id=(123, 15))))
            first_snap = snap
            if case in {"ambiguous", "again", "budget", "replaced"}:
                first_snap = duplicate
            if case == "partial":
                first_snap = replace(snap, status="partial")
            if case == "changed":
                controls.verify.side_effect = [False, True]
            controls.observe.side_effect = [first_snap, duplicate if case == "again" else changed]
            engine.settings.update({"share_controls": True})
            controls.model_hints = AsyncMock(side_effect=lambda s: [["Button", "Fresh" if s == changed else "Prior", 92, 87]])

            async def receive(event):
                if case == "replaced" and event["type"] == "reobserve":
                    controls.foreground.return_value = (124, 12)

            engine.broadcaster = receive
            result = await asyncio.wait_for(engine.run_task("Click Notes"), 6)
            attempts = [e["data"] for e in result["events"] if e["type"] == "reobserve"]
            assert len(attempts) == (0 if case == "budget" else 1)
            if case in {"budget", "again", "replaced"}:
                assert result["status"] == "error"
                controls.activate.assert_not_awaited()
                assert len(plan.requests) == (2 if case == "again" else 1)
            else:
                assert result["status"] == "done", result["events"][-3:]
                original, new = plan.requests
                assert new.metadata["control_feedback"] == case and new.step == 2
                assert original.screen is not new.screen and "Prior" not in str(new.metadata)
                assert new.metadata["control_hints"][0][1] == "Fresh"
                assert new.history[-1]["kind"] == "denied" and not new.history[-1]["ok"]
                assert "No input sent" in new.history[-1]["detail"]
                controls.activate.assert_awaited_once()
                assert controls.activate.await_args.args[1].runtime_id == (123, 99)
            rt.execute.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_user_correction_gets_a_fresh_control_check_without_replaying_the_previous_goal(transport):
    async def scenario():
        next_click = {**CLICK, "label": "Tasks"}
        plan = Script([CLICK], [next_click], [next_click])
        async with desktop(transport, plan) as (engine, rt):
            controls = assisted(engine, rt, native=True)
            snapshot = controls.observe.return_value
            old = snapshot.items[0]
            new = replace(old, name="Tasks", runtime_id=(123, 98))
            controls.observe.side_effect = [
                replace(snapshot, items=(old, replace(old, runtime_id=(123, 46)))),
                replace(snapshot, items=(new, replace(new, runtime_id=(123, 99)))),
                replace(snapshot, items=(new,)),
            ]
            retries = []

            async def correct(event):
                if event["type"] == "reobserve" and event["data"]["reason"] == "control_retry":
                    retries.append(event["data"]["feedback"])
                    if len(retries) == 1:
                        await engine.send_message("Click Tasks")

            engine.broadcaster = correct
            result = await asyncio.wait_for(engine.run_task("Click Notes"), 6)
            assert result["status"] == "done", result["events"][-3:]
            assert retries == ["ambiguous", "ambiguous"]
            for kind in ("observation", "model_proposal"):
                observed = [e["data"] for e in result["events"] if e["type"] == kind]
                assert [d["revision"] for d in observed if d.get("path_start", True)] == [0, 1]
            assert [c.metadata.get("control_feedback") for c in plan.requests] == [None, None, "ambiguous"]
            assert plan.requests[-1].corrections == ["Click Tasks"]
            controls.activate.assert_awaited_once()
            assert controls.activate.await_args.args[1] == new
            rt.execute.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("replaced_twice", [True, False])
def test_control_changes_during_overlay_require_fresh_approval_and_consume_retry(transport, replaced_twice):
    async def scenario():
        plan = Script([CLICK], [CLICK])
        async with desktop(transport, plan, policy="strict") as (engine, rt):
            controls = assisted(engine, rt)
            controls.current = Mock(side_effect=[False, not replaced_twice])
            approvals = []

            async def approve(event):
                if event["type"] == "confirm_request":
                    rid = event["data"]["request_id"]
                    if approvals:
                        assert not engine.resolve_confirmation(True, approvals[0])
                    approvals.append(rid)
                    assert engine.resolve_confirmation(True, rid)

            engine.broadcaster = approve
            result = await asyncio.wait_for(engine.run_task("Click Notes"), 6)
            assert len(set(approvals)) == len(plan.requests) == 2
            assert plan.requests[1].metadata["control_feedback"] == "changed"
            assert result["status"] == ("error" if replaced_twice else "done")
            assert rt.execute.await_count == int(not replaced_twice)

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("choice", ["reobserve", "clarify", "point", "deny", "stop", "cancel", "mark"])
def test_unverified_click_alternatives_never_approve_the_old_action(transport, choice):
    async def scenario():
        plan = Script([CLICK], [CLICK])
        async with desktop(transport, plan) as (engine, rt):
            controls = assisted(engine, rt)
            snap = controls.observe.return_value
            item = replace(snap.items[0], name="Revised" if choice == "clarify" else "Notes")
            controls.observe.side_effect = [replace(snap, items=()), replace(snap, items=(item,))]
            seen = []

            async def answer(event):
                data = event["data"]
                if event["type"] == "confirm_request":
                    seen.append(data["request_id"])
                    assert len(seen) == 1
                    assert data["alternatives"] == ["reobserve", "point", "clarify"]
                    assert not engine.resolve_confirmation(False, "stale", alternative="point")
                    assert not engine.resolve_confirmation(True, seen[0], alternative="reobserve")
                    assert not engine.resolve_confirmation(False, seen[0], alternative="unknown")
                    assert engine.resolve_confirmation(False, seen[0], alternative=(
                        "" if choice == "deny" else "clarify" if choice in {"stop", "cancel", "mark"} else choice
                    ))
                    assert not engine.resolve_confirmation(True, seen[0])
                if event["type"] == "ask":
                    assert engine.state == "waiting_user"
                    if choice == "stop":
                        await engine.stop()
                    else:
                        assert await engine.send_message({"cancel": "取消", "mark": "只标注 Notes"}.get(choice, "Revised"))

            engine.broadcaster = answer
            result = await asyncio.wait_for(engine.run_task('Click "Notes"'), 6)
            assert len(seen) == 1
            if choice in {"deny", "stop", "cancel"}:
                assert result["status"] == "stopped" and len(plan.requests) == 1
                rt.execute.assert_not_awaited()
                return
            assert result["status"] == "done", result["events"][-5:]
            assert len(plan.requests) == 2
            assert not any(e["data"].get("approved") for e in result["events"] if e["type"] == "confirm_result")
            rt.execute.assert_awaited_once()
            action = rt.execute.await_args.args[0]
            if choice in {"point", "mark"}:
                assert action.type == "annotate" and plan.requests[1].metadata.get("read_only")
            else:
                assert action.type == "click" and action.label == item.name
            if choice == "reobserve":
                assert plan.requests[1].metadata["control_feedback"] == "unverified"
            if choice == "clarify":
                assert [e["data"]["text"] for e in result["events"] if e["type"] == "user_message"] == ["Revised"]

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", ["missing", "partial", "different", "denied", "uncertain", "exception"])
def test_coordinate_recovery_fails_closed_and_never_repeats_an_uncertain_dispatch(transport, case):
    async def scenario():
        click = {"type": "click", "x": 93, "y": 103}
        plan = Script([click], [click], [DONE])
        async with desktop(transport, plan) as (engine, rt):
            controls = assisted(engine, rt)
            snap = controls.observe.return_value
            if case in {"missing", "partial"}:
                controls.observe.side_effect = [
                    replace(snap, items=snap.items * 2),
                    replace(snap, items=(), status="empty" if case == "missing" else "partial"),
                ]
            elif case == "different":
                controls.verify.return_value = False
                controls.observe.side_effect = [snap, replace(snap, items=(replace(snap.items[0], name="Other"),))]
            elif case == "denied":
                controls.observe.return_value = replace(snap, items=(replace(snap.items[0], enabled=False),))
            elif case == "exception":
                rt.execute.side_effect = OSError("No receipt")
            else:
                rt.execute.return_value = ActionResult(False, "No receipt")
            result = await asyncio.wait_for(engine.run_task("Open the selected panel"), 6)
            assert result["status"] == "error", result["events"][-3:]
            assert len(plan.requests) == (2 if case in {"missing", "partial", "different"} else 1)
            if case in {"uncertain", "exception"}:
                rt.execute.assert_awaited_once()
                assert any(e["data"].get("code") == "click_uncertain" for e in result["events"])
            else:
                rt.execute.assert_not_awaited()
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", ["generic", "wrong_label", "missing", "ambiguous", "distant", "changed",
                                  "repeat", "uncertain", "no_click", "wrong_action"])
def test_requested_click_binds_the_user_label_once(transport, case):
    async def scenario():
        click = {**CLICK, "label": "Delete" if case == "wrong_label" else "ui element"}
        if case == "distant":
            click.update(x=590, y=450)
        first = {"no_click": DONE, "wrong_action": {"type": "key", "keys": "enter"}}.get(case, click)
        plan = Script([first], [click if case == "repeat" else DONE])
        async with desktop(transport, plan, policy="balanced") as (engine, rt):
            controls = assisted(engine, rt)
            snapshot = controls.observe.return_value
            if case in {"ambiguous", "missing"}:
                items = snapshot.items * 2 if case == "ambiguous" else ()
                controls.observe.return_value = ControlSnapshot(snapshot.window, snapshot.size, items)
            if case == "changed":
                controls.verify.return_value = False
            if case == "uncertain":
                rt.execute.return_value = ActionResult(False, "No receipt")
            confirmations = []

            async def decline(event):
                if event["type"] == "confirm_request":
                    confirmations.append(event["data"]["category"])
                    engine.resolve_confirmation(False, event["data"]["request_id"])

            engine.broadcaster = decline
            result = await asyncio.wait_for(engine.run_task("请点击“Notes”按钮。"), 6)
            assert confirmations == (["unverified_target"] if case == "missing" else [])
            if case in {"generic", "wrong_label", "repeat", "uncertain"}:
                rt.execute.assert_awaited_once()
                action = rt.execute.await_args.args[0]
                assert (action.label, action.x, action.y) == ("Notes", *snapshot.items[0].center)
                assert controls.verify.await_count >= 1
                assert len(plan.requests) == 1
                assert result["status"] == ("error" if case == "uncertain" else "done")
                if case != "uncertain":
                    done = next(e["data"] for e in result["events"] if e["type"] == "done")
                    assert (done["reason"], done["verification"]) == ("click_dispatched", "unknown")
            else:
                rt.execute.assert_not_awaited()
                if case in {"no_click", "wrong_action"}:
                    assert result["status"] == "error"
            controls.activate.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", ["corrected", "repeat", "focus"])
def test_keyboard_play_uses_only_a_model_selected_arrow(transport, case):
    async def scenario():
        arrow = {"type": "key", "keys": "right"}
        plan = Script([CLICK], [CLICK if case == "repeat" else arrow], [arrow if case == "focus" else DONE])
        async with desktop(transport, plan, policy="balanced") as (engine, rt):
            controls = assisted(engine, rt)

            async def moved(event):
                if event["type"] == "action" and case == "focus":
                    controls.foreground.return_value = (777, 99)

            engine.broadcaster = moved
            result = await asyncio.wait_for(engine.run_task("你自己玩一会 2048"), 6)
            assert "arrow keys" in plan.requests[0].instructions
            assert any(e["type"] == "reobserve" and e["data"]["reason"] == "direction_conflict"
                       for e in result["events"])
            assert [c.args[0].keys for c in rt.execute.await_args_list] == ([] if case == "repeat" else ["right"])
            assert result["status"] == ("done" if case == "corrected" else "error")

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("source", ["voice", "text"])
@pytest.mark.parametrize("task", [
    "点击搜索结果的第一条链接。", "打开第一条链接。", "点击B站。", "打开B站。", "点击第一个标签的关闭按钮",
    "Click the first search result", "Open the first search result",
])
def test_l0_off_preserves_the_request_and_uses_the_same_visual_hit(transport, source, task):
    async def scenario():
        # Simulate a title whose visible and accessible forms differ.
        point = {**CLICK, "label": "Visible title • Site"}
        plan = Script([point], [DONE])
        async with desktop(transport, plan) as (engine, rt):
            controls = assisted(engine, rt)
            engine._local_router.match = Mock(side_effect=AssertionError("L0 must not run"))
            snap = controls.observe.return_value
            link = replace(snap.items[0], name="Title of a result - Site - opens in new tab", role="Hyperlink")
            controls.observe.return_value = replace(snap, items=(link,))
            result = await asyncio.wait_for(engine.run_task(task, source=source), 6)
            assert result["status"] == "done", result["events"][-4:]
            assert plan.requests[0].task == task and not plan.requests[0].corrections
            path = "direct" if transport == "direct" else "step"
            trace = [e["data"] for e in result["events"] if e["type"] in {"observation", "model_proposal"}]
            assert trace[0]["path_start"] and trace[0]["planner"] == path
            assert trace[1] == {"step": 1, "kind": "click", "planner": path,
                                "revision": 0, "obs_seq": trace[0]["obs_seq"]}
            assert not any(d.get("path_start") or d.get("kind") for d in trace[2:])
            assert not any(e["type"] in {"confirm_request", "reobserve"} for e in result["events"])
            assert not any(e["type"] == "tier" and e["data"]["tier"] == "L0" for e in result["events"])
            rt.execute.assert_awaited_once()
            action = rt.execute.await_args.args[0]
            assert (action.x, action.y, action.label) == (*link.center, point["label"])
            controls.verify.assert_awaited_once()
            controls.activate.assert_not_awaited()
            engine._local_router.match.assert_not_called()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case,risk", [
    ("unbound", ""), ("competing", ""), ("disabled", ""), ("explicit", ""),
    ("sensitive", "Delete"), ("sensitive", "Discard changes"), ("sensitive", "Don’t Save"), ("sensitive", "不保存"),
])
def test_descriptive_click_never_bypasses_independent_evidence_or_safety(transport, case, risk):
    async def scenario():
        click = {**CLICK, "label": "Item icon"}
        plan = Script([click], [click])
        async with desktop(transport, plan) as (engine, rt):
            controls = assisted(engine, rt)
            snap = controls.observe.return_value
            item = snap.items[0]
            others = ()
            if case == "sensitive":
                item = replace(item, name=risk)
            elif case == "disabled":
                item = replace(item, enabled=False)
            elif case == "competing":
                others = (replace(item, runtime_id=(1, 3), name=click["label"], box=(160, 90, 215, 124)),)
            controls.observe.return_value = replace(snap, items=() if case == "unbound" else (item, *others))
            prompts = []

            async def decline(event):
                if event["type"] == "confirm_request":
                    prompts.append(event["data"]["category"])
                    engine.resolve_confirmation(False, event["data"]["request_id"])

            engine.broadcaster = decline
            task = 'Click "Close panel"' if case == "explicit" else "点击第一条链接。"
            result = await asyncio.wait_for(engine.run_task(task), 6)
            if case == "unbound":
                assert result["status"] == "done" and len(plan.requests) == 1
                rt.execute.assert_awaited_once()
                action = rt.execute.await_args.args[0]
                assert (action.x, action.y) == (click["x"], click["y"])
                return
            rt.execute.assert_not_awaited()
            assert prompts == {"sensitive": ["destructive"], "explicit": ["unverified_target"]}.get(case, [])
            if case in ("competing", "disabled"):
                assert result["status"] == "error"
                assert len(plan.requests) == (2 if case == "competing" else 1)
                err = next(e["data"] for e in result["events"] if e["type"] == "error")
                assert err["cause"] == ("mismatch" if case == "competing" else "disabled")

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("task_text,label", [
    ("点击删除按钮", ""), ("Click Discard changes", ""), ("点击第一个图标", "Delete"),
])
def test_unbound_click_keeps_risk_from_either_description(transport, task_text, label):
    async def scenario():
        action = {"type": "click", "x": 450, "y": 220}
        if label:
            action["label"] = label
        plan = Script([action])
        async with desktop(transport, plan, policy="balanced") as (engine, rt):
            controls = assisted(engine, rt)
            controls.observe.return_value = replace(controls.observe.return_value, status="empty", items=())
            categories = []

            async def decline(event):
                if event["type"] == "confirm_request":
                    categories.append(event["data"]["category"])
                    engine.resolve_confirmation(False, event["data"]["request_id"])

            engine.broadcaster = decline
            await asyncio.wait_for(engine.run_task(task_text), 5)
            assert categories == ["destructive"]
            rt.execute.assert_not_awaited()
            controls.activate.assert_not_awaited()

    asyncio.run(scenario())


def test_literal_click_distinguishes_names_from_relative_descriptions():
    for task in ('Click "Save"', "点击“保存”按钮", "点击名为保存", "Click the button named Save",
                 "点击任务栏里的浏览器"):
        assert TaskScope().restrict(task).exact_click
    for task in ("点击搜索结果的第一条链接。", "Click the tab next to 'Save'", "点击“保存”左侧的按钮",
                 "点击第一个搜索结果", "点击下载按钮", "点击上面的输入框", "点击地址栏的搜索图标"):
        scope = TaskScope().restrict(task)
        assert scope.click_target and not scope.exact_click
    for task in ("点击链接进入主页", "Click the first result to open the page", "点击第一条链接，然后输入文字",
                 "点击输入框输入新闻", "点击B站搜索视频", "点击B站进入首页", "点击第一条后帮我总结"):
        assert not TaskScope().restrict(task).click_target


def test_input_restrictions_do_not_invent_a_task_or_a_target():
    assert TaskScope().restrict("Play 2048 for a while").arrows_only
    assert TaskScope().restrict("只用方向键").arrows_only
    for text in ("打开 https://play2048.co", "输入 2048", "Play a video", "点击新游戏然后按上下左右", "2048 在哪？",
                 "Click the control", "Click the center", "点击中间"):
        scope = TaskScope().restrict(text)
        assert not scope.arrows_only and not scope.click_target
    assert TaskScope().restrict("点击保存").restrict("点击取消").click_target == "取消"
    assert TaskScope().restrict("请帮我点击“保存”按钮").click_target == "保存"
    assert TaskScope().restrict("点击保存").restrict("只标注关闭按钮").read_only
    assert not TaskScope(read_only=True).restrict("点击保存").click_target


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_normalized_http_recovery_preserves_the_next_direction(transport):
    async def scenario():
        def arrow(name):
            return {"action": {"type": "key", "keys": name}}

        # The extra direction, batch and early completion must not advance the sequence.
        script = [
            {"action": CLICK}, arrow("up"), arrow("up"), arrow("down"),
            {"actions": [arrow("right")["action"], arrow("down")["action"]]},
            arrow("left"), arrow("right"), {"action": DONE}, arrow("left"), arrow("left"),
        ]
        prompts = []

        async def reply(request):
            data = await request.json()
            assert data["response_format"] == {"type": "json_object"}
            prompts.append(data["messages"][0]["content"])
            return web.json_response({
                "choices": [{"index": 0, "message": {"content": json.dumps(script[len(prompts) - 1])}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15},
            })

        model = web.Application()
        model.router.add_post("/v1/chat/completions", reply)
        async with TestServer(model) as http:
            provider = OpenAICompatProvider(model="fixture", base_url=str(http.make_url("/v1")),
                                            api_key="local", json_format="normalized")
            async with desktop(transport, provider, policy="balanced") as (engine, rt):
                rt.capture = AsyncMock(side_effect=lambda: Image.new("RGB", rt.size))
                result = await asyncio.wait_for(engine.run_task("重新开始游戏，然后按我说的，上下左右左左"), 8)
                assert result["status"] == "done"
                assert [c.args[0].keys for c in rt.execute.await_args_list] == [
                    None, "up", "down", "left", "right", "left", "left",
                ]
                assert len(prompts) == 10 and engine.session.input_tokens == 110
                assert "Nothing was dispatched" in prompts[5] and "2 of 6" in prompts[5]
                assert "4 of 6" in prompts[8]
                assert [ev["data"]["reason"] for ev in result["events"] if ev["type"] == "model_format"] == [
                    "batch", "premature_done",
                ]

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", ["correct", "extra_key", "early_done", "wrong_again", "window", "interrupt", "failure"])
def test_ordered_directions_count_receipts_only(transport, case):
    async def scenario():
        expected = ["up", "down", "left", "right", "left", "left"]
        replies = [[CLICK]] + [[{"type": "key", "keys": k}] for k in expected]
        if case in {"extra_key", "wrong_again"}:
            replies.insert(2, [{"type": "key", "keys": "up"}])
        if case in {"early_done", "wrong_again"}:
            replies.insert(2, [DONE])
        plan = Script(*replies)
        async with desktop(transport, plan, policy="balanced") as (engine, rt):
            controls = assisted(engine, rt)
            rt.capture = AsyncMock(side_effect=lambda: Image.new("RGB", rt.size))
            engine.settings.ui_settle = True
            engine.settings.local_fast_commands = True
            if case == "failure":
                rt.execute.side_effect = [ActionResult(), ActionResult(False, "Application rejected key")]

            async def observe(event):
                if event["type"] == "key_progress" and event["data"]["sent"] == 1:
                    if case == "window":
                        controls.foreground.return_value = (126, 22)
                    if case == "interrupt":
                        await engine.stop()

            engine.broadcaster = observe
            result = await asyncio.wait_for(engine.run_task("重新开始游戏，然后按我说的，上下左右左左"), 8)
            keys = [c.args[0].keys for c in rt.execute.await_args_list if c.args[0].type == "key"]
            assert rt.execute.await_args_list[0].args[0].type == "click"
            counts = [e["data"]["sent"] for e in result["events"] if e["type"] == "key_progress"]
            if case in {"correct", "extra_key", "early_done"}:
                assert result["status"] == "done", result["events"][-4:]
                assert keys == expected and counts == [1, 2, 3, 4, 5, 6]
                assert plan.requests[-1].response_types == ("key", "ask")
                assert plan.requests[-1].next_arrow == "left"
                assert "5 of 6" in plan.requests[-1].direction_instruction
                assert not any(e["type"] == "loop_guard" for e in result["events"])
            else:
                assert result["status"] in {"stopped", "error"}
                assert keys == ["up"]
                assert counts == ([] if case == "failure" else [1])

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_unchanged_autonomous_directions_request_focus_and_reject_restart(transport):
    async def scenario():
        replies = [[{"type": "key", "keys": k}] for k in ["up", "left", "down", "right", "left", "down"]]
        replies.insert(3, [{**CLICK, "label": "New Game"}])
        plan = Script(*replies)
        async with desktop(transport, plan, policy="balanced") as (engine, rt):
            assisted(engine, rt)
            rt.capture = AsyncMock(side_effect=lambda: Image.new("RGB", rt.size))
            engine.settings.ui_settle = True
            async def stop_when_stalled(event):
                if event["type"] == "ask":
                    await engine.stop()

            engine.broadcaster = stop_when_stalled
            result = await asyncio.wait_for(engine.run_task("继续自己玩，直到超过100分"), 6)
            assert result["status"] == "stopped" and any(e["type"] == "ask" for e in result["events"])
            assert "focus" in plan.requests[3].direction_instruction
            assert len(plan.requests) == 6
            assert [c.args[0].keys for c in rt.execute.await_args_list] == ["up", "left", "down", "right", "left"]

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_declining_a_literal_key_ends_the_sequence(transport):
    async def scenario():
        plan = Script([{"type": "key", "keys": "left"}], [{"type": "key", "keys": "right"}])
        async with desktop(transport, plan, policy="strict") as (engine, rt):
            async def reject(event):
                if event["type"] == "confirm_request":
                    assert engine.resolve_confirmation(False, event["data"]["request_id"])

            engine.broadcaster = reject
            result = await asyncio.wait_for(engine.run_task("press left right"), 4)
            assert result["status"] == "stopped" and len(plan.requests) == 1
            rt.execute.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("local", [True, False])
def test_literal_key_order_is_shared_by_l0_and_model_turns(local):
    async def scenario():
        plan = Script([{"type": "key", "keys": "up"}], [{"type": "key", "keys": "up"}])
        async with desktop("direct", plan, policy="balanced") as (engine, rt):
            engine.settings.local_fast_commands = local
            result = await asyncio.wait_for(engine.run_task("press up up", source="voice"), 4)
            assert result["status"] == "done"
            assert [c.args[0].keys for c in rt.execute.await_args_list] == ["up", "up"]
            assert len(plan.requests) == (0 if local else 2)
            assert any(e["type"] == "tier" and e["data"]["tier"] == "L0" for e in result["events"]) == local
            for kind in ("observation", "model_proposal"):
                assert any(e["type"] == kind for e in result["events"]) != local
            assert engine.status()["planner"] == ("l0" if local else "direct")
            assert engine.status()["first_proposal"] == ("" if local else "key")

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_previous_shortcut_cannot_be_reported_for_a_new_model_task(transport):
    async def scenario():
        plan = Script([DONE])
        async with desktop(transport, plan) as (engine, rt):
            engine.settings.local_fast_commands = True
            local = await asyncio.wait_for(engine.run_task("press up"), 5)
            assert local["status"] == "done" and not plan.requests
            assert engine.status()["tier"]["tier"] == "L0" and engine.status()["planner"] == "l0"
            engine.settings.local_fast_commands = False
            trace = []

            async def inspect(event):
                if event["type"] in ("task", "observation", "model_proposal"):
                    status = engine.status()
                    trace.append((status["planner"], status["first_proposal"], status["tier"]))

            engine.broadcaster = inspect
            result = await asyncio.wait_for(engine.run_task("press up"), 5)
            path = "step" if transport == "gateway" else "direct"
            assert trace == [("", "", None), (path, "", None), (path, "done", None)]
            assert result["status"] == "done" and len(plan.requests) == 1
            assert engine.status()["first_proposal"] == "done"
            rt.execute.assert_awaited_once()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", ["repair", "repeat", "budget", "stop", "max_steps", "coordinates"])
def test_normalized_envelope_recovery_never_dispatches_a_partial_response(transport, case):
    class Responses(Script):
        async def stream_raw(self, ctx):
            self.requests.append(ctx)
            self.last_usage = Usage(11, 3, 14)
            if case == "coordinates":
                raw = '{"action":{"type":"click","x":1001,"y":0}}'
            elif len(self.requests) == 1 or case == "repeat":
                raw = '{"actions":[{"type":"key","keys":"up"},{"type":"done","text":"private-fixture"}]}'
            else:
                raw = '{"action":{"type":"done","text":"Review complete"}}'
            yield _decode_inclusive(raw, ctx)

    async def scenario():
        provider = Responses()
        async with desktop(transport, provider, temporal_context=True,
                           budget_tokens=10 if case == "budget" else 0,
                           max_steps=1 if case == "max_steps" else 8) as (engine, rt):
            rt.capture = AsyncMock(side_effect=lambda: Image.new("RGB", rt.size))

            async def interrupt(ev):
                if case == "stop" and ev["type"] == "reobserve":
                    await engine.stop()

            engine.broadcaster = interrupt
            result = await asyncio.wait_for(engine.run_task("Continue the task"), 5)
            assert "private-fixture" not in str(result)
            rt.execute.assert_not_awaited()
            assert result["status"] == {"repair": "done", "budget": "stopped", "stop": "stopped"}.get(case, "error")
            count = 2 if case in {"repair", "repeat"} else 1
            assert len(provider.requests) == rt.capture.await_count == count
            if count == 2:
                assert provider.requests[1].metadata["retry_envelope"] is True
                assert provider.requests[1].prev_screen is None
                assert provider.requests[1].step == 2
                assert engine.session.input_tokens == 22

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("native", [True, False])
def test_windows_anchor_is_local_and_dispatches_once(transport, native):
    async def scenario():
        plan = Script([CLICK], [DONE])
        async with desktop(transport, plan) as (engine, rt):
            controls = assisted(engine, rt, native=native)
            result = await asyncio.wait_for(engine.run_task("Click Notes"), 5)
            assert result["status"] == "done"
            assert all("ui_elements" not in c.metadata for c in plan.requests)
            controls.verify.assert_awaited_once()
            if native:
                controls.activate.assert_awaited_once()
                rt.execute.assert_not_awaited()
            else:
                controls.activate.assert_not_awaited()
                rt.execute.assert_awaited_once()
            for event in result["events"]:
                if event["type"] in {"safety", "action"} and event["data"]["step"] == 1:
                    action = event["data"]["action"]
                    assert (action["x"], action["y"]) == (116, 107)
            assert any(e["type"] == "grounding" and e["data"]["source"] == "windows_uia" for e in result["events"])
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_windows_rechecks_control_after_pointer_motion(transport):
    async def scenario():
        plan = Script([CLICK], [DONE])
        async with desktop(transport, plan) as (engine, rt):
            controls = assisted(engine, rt)
            controls.verify.side_effect = [True, False]

            async def moved(action, *, target_guard, **kwargs):
                assert not await asyncio.to_thread(target_guard)
                return ActionResult(False, "Control replaced.", cancelled=True)

            rt.execute.side_effect = moved
            result = await asyncio.wait_for(engine.run_task("Click Notes"), 5)
            assert result["status"] == "stopped"
            assert controls.verify.await_count == 2 and len(plan.requests) == 1
            controls.activate.assert_not_awaited()
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", ["vision", "changed", "window", "unknown", "denied", "guide", "ambiguous", "moved"])
def test_windows_control_authorization_and_revalidation(transport, case):
    async def scenario():
        plan = Script([CLICK], [DONE])
        policy = {"denied": "strict", "moved": "strict", "guide": "guide"}.get(case, "balanced")
        async with desktop(transport, plan, vision_only=case == "vision", policy=policy) as (engine, rt):
            controls = assisted(engine, rt, native=True)
            rt.describe_point = Mock(side_effect=AssertionError("Unexpected tree read"))
            if case == "changed":
                controls.verify.return_value = False
            if case == "window":
                controls.foreground.side_effect = [(123, 12), (123, 12), (124, 12)]
            if case == "unknown":
                controls.activate.return_value = ActionResult(False, "Effect uncertain.", cancelled=True)
            if case == "ambiguous":
                snapshot = controls.observe.return_value
                controls.observe.return_value = ControlSnapshot(snapshot.window, snapshot.size, snapshot.items * 2)
            if case in {"denied", "moved"}:
                async def answer(event):
                    if event["type"] == "confirm_request":
                        controls.verify.assert_not_awaited()
                        controls.verify.return_value = False
                        engine.resolve_confirmation(case == "moved", event["data"]["request_id"])
                engine.broadcaster = answer
            result = await asyncio.wait_for(engine.run_task("Click Notes"), 5)
            rt.describe_point.assert_not_called()
            if case == "moved":
                controls.verify.assert_awaited_once()
            if case in {"changed", "moved", "window"}:
                cause = "foreground_changed" if case == "window" else "control_mismatch"
                assert any(e["type"] == "error" and e["data"].get("cause") == cause for e in result["events"])
            if case == "unknown":
                controls.activate.assert_awaited_once()
                assert len(plan.requests) == 1
            else:
                controls.activate.assert_not_awaited()
            if case == "vision":
                controls.observe.assert_not_awaited()
                rt.execute.assert_awaited_once()
            elif case == "guide":
                assert [call.args[0].type for call in rt.execute.await_args_list] == ["annotate"]
            else:
                rt.execute.assert_not_awaited()
                if case != "denied":
                    assert result["status"] == "error"
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("stream", [True, False])
def test_each_write_requires_a_new_observation(transport, stream):
    async def scenario():
        plan = Script([CLICK, {"type": "type", "text": "stale"}], [DONE])
        async with desktop(transport, plan, stream_actions=stream) as (engine, rt):
            result = await asyncio.wait_for(engine.run_task("Select a control"), 5)
            assert result["status"] == "done"
            assert [c.args[0].type for c in rt.execute.await_args_list] == ["click"]
            assert len(plan.requests) == 2
            events = result["events"]
            observations = [e["data"] for e in events if e["type"] == "observation"]
            assert [x["obs_seq"] for x in observations] == [1, 2]
            assert not any(x["realtime"] for x in observations)
            for kind in ("safety", "action"):
                ev, = [e["data"] for e in events if e["type"] == kind and e["data"]["action"]["type"] == "click"]
                assert ev["obs_seq"] == 1 and ev["revision"] == 0
            reported, = [e["data"] for e in events if e["type"] == "done"]
            assert reported["obs_seq"] == 2
            assert reported["verification"] == result["verification"] == "unknown"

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
            result = await asyncio.wait_for(engine.run_task("Check the first result"), 5)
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
            result = await asyncio.wait_for(engine.run_task("Check a window"), 5)
            assert result["status"] == "done"
            assert [c.corrections for c in plan.requests] == [["cancel that"]]
            assert [e["data"]["obs_seq"] for e in result["events"] if e["type"] == "observation"] == [2]

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", ["approve", "later_move", "ordinary_click", "no_evidence", "replaced"])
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
                    seq = 17
                    assert not engine.resolve_confirmation(True, "stale", hud_click=True)
                    assert engine.resolve_confirmation(True, ev["data"]["request_id"], hud_click=case != "ordinary_click")
                    if case == "later_move":
                        seq += 1
                    if case == "replaced":
                        frame.paste("white", (0, 0, 220, 220))
                if ev["type"] == "state" and ev["data"].get("reason") == "mouse_takeover":
                    pauses.append(True)
                    await engine.stop()

            engine.broadcaster = approve
            result = await asyncio.wait_for(engine.run_task("Click the control"), 5)
            assert bool(pauses) == (case in {"later_move", "ordinary_click", "no_evidence"})
            assert rt.execute.await_count == int(case == "approve")
            if case == "approve":
                assert result["status"] == "done"

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("change", ["window", "target", "unrelated"])
def test_human_approval_cannot_authorize_a_replaced_target(transport, change):
    async def scenario():
        plan = Script([CLICK], [DONE])
        async with desktop(transport, plan, policy="strict", stream_actions=False) as (engine, rt):
            # Simulate only the runtime capability flags. All capture/input stays in memory.
            rt.mode = "real"
            frame = Image.new("RGB", rt.size, "black")
            rt.capture = AsyncMock(side_effect=lambda: frame.copy())
            rt.foreground_window_title = lambda: "Original window"

            async def approve(ev):
                if ev["type"] == "confirm_request":
                    if change == "window":
                        rt.foreground_window_title = lambda: "Another window"
                    elif change == "target":
                        frame.paste("white", (0, 0, 180, 180))
                    else:
                        frame.paste("white", (400, 400, 500, 500))
                    assert engine.resolve_confirmation(True, ev["data"]["request_id"])

            engine.broadcaster = approve
            result = await asyncio.wait_for(engine.run_task("Click the control"), 5)
            assert result["status"] == "done"
            recheck = [e["data"] for e in result["events"] if e["type"] == "reobserve"]
            if change == "unrelated":
                rt.execute.assert_awaited_once()
                assert not recheck
            else:
                rt.execute.assert_not_awaited()
                assert recheck == [{"reason": "target_changed", "obs_seq": 1}]

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("mode", ["real", "browser"])
@pytest.mark.parametrize("change", ["target", "drag_end", "elsewhere", "unavailable", "stop"])
def test_unattended_pointer_input_rechecks_the_current_pixels(transport, mode, change):
    async def scenario():
        pointer = ({"type": "drag", "x": 90, "y": 90, "to_x": 240, "to_y": 270}
                   if change == "drag_end" else CLICK)
        plan = Script([pointer], [DONE])
        async with desktop(transport, plan, policy="permissive") as (engine, rt):
            rt.mode = mode
            frame = Image.new("RGB", rt.size, "black")
            rt.capture = AsyncMock(side_effect=frame.copy)

            async def check_target():
                current = frame.copy()
                if change == "unavailable":
                    raise OSError("screen unavailable")
                if change == "stop":
                    await engine.stop()
                elif change == "elsewhere":
                    current.paste("white", (520, 550, 600, 650))
                elif change == "drag_end":
                    current.paste("white", (210, 240, 270, 300))
                else:
                    current.paste("white", (60, 60, 145, 145))
                return current

            rt.capture_target = AsyncMock(side_effect=check_target)
            result = await asyncio.wait_for(engine.run_task("Adjust the control"), 5)
            rt.capture_target.assert_awaited_once()
            assert not any(e["type"] == "confirm_request" for e in result["events"])
            if change == "elsewhere":
                rt.execute.assert_awaited_once()
            else:
                rt.execute.assert_not_awaited()
                if change != "stop":
                    assert any(e["type"] == "reobserve" and e["data"]["reason"] == "target_changed"
                               for e in result["events"])
                else:
                    assert result["status"] == "stopped" and len(plan.requests) == 1

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_guide_move_has_only_an_annotation(transport):
    async def scenario():
        plan = Script([{"type": "move", "x": 90, "y": 100}, DONE])
        async with desktop(transport, plan, policy="guide") as (engine, rt):
            result = await asyncio.wait_for(engine.run_task("Point out the icon"), 5)
            assert result["status"] == "done"
            assert [c.args[0].type for c in rt.execute.await_args_list] == ["annotate"]
            assert any(e["type"] == "annotation" for e in result["events"])

    asyncio.run(scenario())


def test_direct_tier_event_matches_the_provider_duplicate_decision():
    async def scenario():
        model = Script([DONE])
        provider = TieredProvider(l2=None, l3=model, duplicate_l2=True)
        async with desktop("direct", provider) as (engine, rt):
            result = await engine.run_task("Describe the screen")
            assert result["status"] == "done" and len(model.requests) == 1
            decisions = [e["data"] for e in result["events"] if e["type"] == "tier"]
            assert len(decisions) == 1 and decisions[0]["tier"] == "L3"
            assert "duplicate" in decisions[0]["reason"]
            rt.execute.assert_not_awaited()
    asyncio.run(scenario())


def test_l0_partial_failure_never_replays_a_local_macro_through_the_model():
    async def scenario():
        plan = Script([DONE])
        async with desktop("direct", plan) as (engine, rt):
            engine.settings.local_fast_commands = True
            engine._local_router.match = Mock(return_value=[
                ParsedPlan(Action(type="key", keys="ctrl+a")),
                ParsedPlan(Action(type="type", text="replacement")),
                ParsedPlan(Action(type="done")),
            ])
            rt.execute.side_effect = [ActionResult(), ActionResult(ok=False, detail="input interrupted")]
            result = await asyncio.wait_for(engine.run_task("Replace selected words"), 5)
            assert result["status"] == "error" and not plan.requests
            assert rt.execute.await_count == 2
            assert any(e["data"].get("code") == "local_command_incomplete" for e in result["events"])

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
            result = await asyncio.wait_for(engine.run_task(command), 5)
            assert result["status"] == "done" and result["verification"] == "unknown"
            assert "Read-only task" in plan.requests[0].instructions
            assert plan.requests[0].metadata.get("requires_annotation") is True
            assert [c.args[0].type for c in rt.execute.await_args_list] == ["annotate"]
            assert [e["data"]["action"]["type"] for e in result["events"] if e["type"] == "safety"] == ["annotate"]
            assert any(e["type"] == "done" and e["data"]["reason"] == "preview_only" for e in result["events"])

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_single_mark_cannot_end_without_a_marker_but_questions_can_have_verbal_answers(transport):
    async def scenario():
        plan = Script([DONE])
        async with desktop(transport, plan, vision_only=True) as (engine, rt):
            result = await asyncio.wait_for(engine.run_task("Circle the search icon"), 5)
            assert len(plan.requests) == 1
            assert result["status"] == "error" and result["verification"] == "unknown"
            assert any(e["data"].get("code") == "missing_annotation" for e in result["events"])
            assert not any(e["type"] == "done" for e in result["events"])
            rt.execute.assert_not_awaited()
        async with desktop(transport, Script([DONE])) as (engine, rt):
            result = await asyncio.wait_for(engine.run_task("Where is the search icon?"), 5)
            assert result["status"] == "done" and result["verification"] == "unknown"
            rt.execute.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("task,correction", [
    ("点击红色按钮等等，改成只标注右边的蓝色按钮。", "只标注右边的蓝色按钮。"),
    ("点左边不对只圈出右边的蓝色按钮", "只圈出右边的蓝色按钮"),
    ("Click red and send. Wait, just point to the blue button.", "just point to the blue button."),
    ("Click red, actually only highlight blue.", "only highlight blue."),
])
def test_withdrawn_click_in_one_transcript_cannot_reach_dispatch(transport, task, correction):
    async def scenario():
        plan = Script([CLICK, {"type": "key", "keys": "enter"}])
        async with desktop(transport, plan, policy="permissive") as (engine, rt):
            engine.settings.local_fast_commands = True
            engine._local_router.match = Mock(side_effect=AssertionError("withdrawn command"))
            result = await asyncio.wait_for(engine.run_task(task), 5)
            assert engine.session.task == task
            assert plan.requests[0].task == correction
            assert plan.requests[0].metadata["requires_annotation"]
            assert [c.args[0].type for c in rt.execute.await_args_list] == ["annotate"]
            assert result["verification"] == "unknown"

    asyncio.run(scenario())


def test_correction_cannot_elevate_guide_or_turn_status_changes_into_markers():
    assert TaskScope().restrict("只标注红色按钮，改成点击蓝色按钮").read_only
    assert TaskScope().restrict("Click the icon. Wait, don't click.").read_only
    assert not TaskScope().restrict("Wait, mark this email as read").read_only
    assert not TaskScope().restrict("等等，改成标记邮件为已读").read_only
    assert not TaskScope().restrict("Wait for the dialog and click Continue").read_only


def test_marking_locations_preserves_multiple_targets_and_distinguishes_state_changes():
    for text in ("标记这封邮件为已读", "Mark as read", "Mark the task as complete"):
        assert not TaskScope().restrict(text).single_location
    both = TaskScope().restrict("标记工具栏和菜单")
    assert both.read_only and not both.single_location
    assert TaskScope().restrict("标记 Notes 位置").restrict("取消标记").review_only


def test_location_question_allows_one_marker_or_a_verbal_answer_without_granting_input():
    for text in ("找一下任务栏的 sublime text 在哪", "搜索框在哪儿？", "Where is the clock?"):
        scope = TaskScope().restrict(text)
        assert scope.read_only and scope.location_question and not scope.single_location
        assert scope.metadata() == {"read_only": True, "requires_annotation": False}
        assert scope.restrict("取消标注").review_only
        assert not scope.restrict("还有保存和关闭两个按钮").location_question
    assert not TaskScope().restrict("在哪个文件夹里创建一个文档").location_question


@pytest.mark.parametrize("text", [
    "点开任务栏里的浏览器。", "打开任务栏里的浏览器。", "点击任务栏里的浏览器。", "找到任务栏里的浏览器，然后点开。",
    "请切换到任务栏中的 Chrome", "Open the browser on the taskbar", "Click the taskbar Chrome icon.",
])
def test_taskbar_activation_is_one_explicit_click(text):
    scope = TaskScope().restrict(text)
    assert scope.taskbar_click and not scope.read_only
    assert "taskbar icon once" in scope.instructions("")


@pytest.mark.parametrize("text", [
    "打开浏览器", "打开任务栏里的浏览器，然后搜索测试", "打开桌面上的浏览器", "任务栏里的浏览器在哪？",
    "Open Chrome on the taskbar and type a query", "点击任务栏里的浏览器，打开后输入 test",
    "打开任务栏里的浏览器搜索天气", "打开任务栏里的 Chrome 访问网页", "Open taskbar Chrome to search for cats",
])
def test_taskbar_scope_does_not_truncate_other_goals(text):
    assert not TaskScope().restrict(text).taskbar_click


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("source", ["voice", "text"])
@pytest.mark.parametrize("case", ["unique", "ambiguous", "vision", "outside", "correction"])
def test_taskbar_launch_preserves_the_requested_icon_and_never_toggles_twice(transport, source, case):
    async def scenario():
        point = {"type": "click", "x": 570, "y": 770, "label": "Chrome browser taskbar icon"}
        off_bar = {**point, "y": 190}
        plan = Script([off_bar if case in {"outside", "correction"} else point], [off_bar if case == "outside" else point])
        async with desktop(transport, plan, vision_only=case == "vision") as (engine, rt):
            engine.settings.local_fast_commands = True
            controls = assisted(engine, rt, native=True)
            bar = (456, 99)
            chrome = Control((1, 2), "Button", "Google Chrome - 2 running windows", (554, 742, 612, 796), True)
            edge = replace(chrome, runtime_id=(1, 3), name="Microsoft Edge", box=(710, 742, 768, 796))
            controls.taskbar = Mock(return_value=bar)
            controls.top_window = lambda x, y: bar[0] if y > 740 else 123
            icons = (chrome, edge) if case == "ambiguous" else (chrome,)
            controls._call = AsyncMock(return_value=ControlSnapshot(bar, rt.size, icons))

            async def answer(event):
                if event["type"] == "ask":
                    assert case == "ambiguous" and not rt.execute.await_count
                    assert await engine.send_message("Chrome")

            engine.broadcaster = answer
            result = await asyncio.wait_for(engine.run_task("点开任务栏里的浏览器。", source=source), 6)
            assert not any(e["type"] == "tier" and e["data"].get("tier") == "L0" for e in result["events"])
            assert not any("running windows" in str(r.metadata) for r in plan.requests)
            controls.activate.assert_not_awaited()
            if case == "outside":
                assert result["status"] == "error" and len(plan.requests) == 2
                rt.execute.assert_not_awaited()
                return
            assert result["status"] == "done", result["events"][-3:]
            assert len(plan.requests) == (2 if case in {"ambiguous", "correction"} else 1)
            rt.execute.assert_awaited_once()
            click = rt.execute.await_args.args[0]
            assert click.type == "click"
            if case == "vision":
                controls.taskbar.assert_not_called()
                controls.observe.assert_not_awaited()
                controls._call.assert_not_awaited()
            else:
                assert (click.x, click.y) == chrome.center
                controls.verify.assert_awaited_once()
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_single_guide_marker_resolves_shell_button_without_more_model_turns(transport):
    async def scenario():
        point = {"type": "annotate", "shape": "circle", "text": "Editor", "x": 35, "y": 200}
        plan = Script([point], [point], [DONE])
        async with desktop(transport, plan, policy="guide") as (engine, rt):
            controls = assisted(engine, rt)
            bar = (456, 99)
            item = Control((1, 2), "Button", "Editor - 2 running windows", (554, 742, 612, 796), True, "Invoke")
            controls.taskbar = lambda: bar
            controls.top_window = lambda x, y: bar[0] if y > 740 else 123
            controls._call = AsyncMock(return_value=ControlSnapshot(bar, rt.size, (item,)))
            result = await asyncio.wait_for(engine.run_task("标记 Editor 位置"), 5)
            assert result["status"] == "done" and len(plan.requests) == 1
            assert "running windows" not in json.dumps(plan.requests[0].metadata)
            assert plan.requests[0].response_types == ("annotate", "ask")
            rt.execute.assert_awaited_once()
            marker = rt.execute.await_args.args[0]
            assert marker.type == "annotate" and (marker.x, marker.y) == item.center
            assert any(e["type"] == "grounding" and e["data"]["surface"] == "taskbar" for e in result["events"])
            controls.activate.assert_not_awaited()
    asyncio.run(scenario())


def test_read_only_multi_target_corrections_do_not_end_at_the_first_marker():
    one = TaskScope().restrict("请把登录按钮标注出来")
    assert one.read_only and one.single_location
    assert one.restrict("还有关闭和退出两个图标") == TaskScope(read_only=True)
    assert one.restrict("Circle both icons") == TaskScope(read_only=True)
    assert one.restrict("Click it instead") == one
    withdrawn = one.restrict("不用再标注了")
    assert withdrawn.read_only and withdrawn.review_only and not withdrawn.single_location
    assert not withdrawn.metadata()["text_submitted"]
    assert not withdrawn.metadata()["requires_annotation"]
    assert not TaskScope().restrict("ReadXonly").read_only


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("repeat", [True, False])
def test_matching_literal_requires_a_fresh_review_and_cannot_be_typed_again(transport, stream, repeat):
    async def scenario():
        write = {"type": "type", "text": "会议纪要"}
        plan = Script([write, DONE], [write] if repeat else [DONE])
        async with desktop(transport, plan, stream_actions=stream, policy="balanced") as (engine, rt):
            result = await asyncio.wait_for(engine.run_task("在编辑器里写下：会议纪要"), 5)
            assert result["status"] == ("error" if repeat else "done")
            assert result["verification"] == "unknown"
            assert len(plan.requests) == 2
            assert not plan.requests[0].metadata.get("review_only")
            assert plan.requests[1].response_types == ("ask", "done")
            assert "sent once" in plan.requests[1].instructions
            assert [c.args[0].type for c in rt.execute.await_args_list] == ["type"]
            if repeat:
                assert any(e["data"].get("code") == "input_already_sent" for e in result["events"])
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_unknown_input_outcome_stops_without_repeating(transport):
    async def scenario():
        write = {"type": "type", "text": "Double check"}
        plan = Script([write], [write])
        async with desktop(transport, plan) as (engine, rt):
            rt.execute.side_effect = TimeoutError("may have sent input")
            result = await asyncio.wait_for(engine.run_task('Type "Double check"'), 5)
            assert result["status"] == "error" and rt.execute.await_count == len(plan.requests) == 1
            assert any(e["data"].get("code") == "input_uncertain" for e in result["events"])
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("after_reply", [False, True])
def test_guide_reply_uses_new_pointer_baseline_and_finishes_one_marker(transport, after_reply):
    async def scenario():
        ask = {"type": "ask", "text": "Point to the editor instead?"}
        marker = {"type": "annotate", "shape": "circle", "x": 150, "y": 200, "text": "Editor"}
        plan = Script([ask], [marker], [marker])
        async with desktop(transport, plan, policy="guide", takeover_guard=True) as (engine, rt):
            rt.mode = "real"
            sequence = 1
            rt.cursor_pos = lambda: (sequence * 50, 100)
            rt.physical_mouse_seq = lambda: sequence
            pauses = []

            async def reply(event):
                nonlocal sequence
                if event["type"] == "ask":
                    sequence += 1
                    assert await engine.send_message("定位")
                    if after_reply:
                        sequence += 1
                if event["type"] == "state" and event["data"].get("reason") == "mouse_takeover":
                    pauses.append(sequence)
                    assert await engine.resume()

            engine.broadcaster = reply
            result = await asyncio.wait_for(engine.run_task("打开编辑器"), 5)
            assert result["status"] == "done"
            assert len(pauses) == int(after_reply)
            assert len(plan.requests) == 2 and plan.requests[1].response_types == ("annotate", "ask")
            assert [c.args[0].type for c in rt.execute.await_args_list] == ["annotate"]
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("first", ["ambiguous", "shortcut"])
@pytest.mark.parametrize("followup", ["query", "repeat", "changed"])
def test_windows_search_recovers_once_without_dispatching_the_rejected_action(transport, first, followup):
    async def scenario():
        launch = {**CLICK, "label": "Sublime Text"}
        rejected = launch if first == "ambiguous" else {"type": "key", "keys": "ctrl+n"}
        query = {"type": "type", "text": "Sublime Text"}
        write = {"type": "type", "text": "hello world"}
        plan = Script([rejected, write], [rejected if followup == "repeat" else query], [launch], [write], [DONE])
        async with desktop(transport, plan) as (engine, rt):
            controls = assisted(engine, rt)
            foreground = controls.foreground()
            search, editor = foreground, (456, 20)
            controls.foreground.side_effect = lambda: foreground
            rt.editor_window_role = lambda win, app: "editor" if win == editor else "search"
            item = Control((12, 1), "Button", "Sublime Text", (72, 90, 150, 120), True)
            duplicate = Control((12, 2), "Button", "Sublime Text", (80, 230, 160, 290), True)

            async def refresh(win, size):
                items = (item, duplicate) if not rt.execute.await_count else ()
                return ControlSnapshot(win, size, items)

            async def act(action, **kwargs):
                nonlocal foreground
                if action.type == "click":
                    foreground = editor
                return ActionResult()

            async def on_event(event):
                nonlocal foreground
                if event["type"] == "reobserve" and followup == "changed":
                    foreground = (search[0] + 1, search[1])

            controls.observe.side_effect = refresh
            rt.execute.side_effect = act
            engine.broadcaster = on_event
            result = await asyncio.wait_for(engine.run_task("在 Sublime Text 输入 hello world"), 5)
            retries = [e for e in result["events"] if e["data"].get("reason") == "search_conflict"]
            assert len(retries) == 1
            assert plan.requests[1].history[-1]["kind"] == "denied"
            assert "application name" in plan.requests[1].history[-1]["detail"]
            if followup == "query":
                assert result["status"] == "done"
                assert [(a.args[0].type, a.args[0].text) for a in rt.execute.await_args_list] == [
                    ("type", "Sublime Text"), ("click", None), ("type", "hello world"),
                ]
            else:
                assert result["status"] == "error" and len(plan.requests) == 2
                rt.execute.assert_not_awaited()
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("load", ["ready", "timeout", "stop"])
def test_sparse_search_observations_are_local_and_bounded(transport, load):
    async def scenario():
        query = {"type": "type", "text": "Notepad"}
        plan = Script([query], [query])
        async with desktop(transport, plan) as (engine, rt):
            controls = assisted(engine, rt)
            rt.editor_window_role = lambda win, app: "search"
            sparse = controls.observe.return_value
            full = ControlSnapshot(sparse.window, sparse.size, sparse.items * 2)
            if load == "ready":
                controls.observe.side_effect = [sparse, sparse, full]

            async def interrupt(event):
                if event["data"].get("reason") == "search_loading" and load == "stop":
                    await engine.stop()

            engine.broadcaster = interrupt
            result = await asyncio.wait_for(engine.run_task("Open Notepad and type Sample"), 3)
            waits = [e for e in result["events"] if e["data"].get("reason") == "search_loading"]
            assert waits and rt.execute.await_count == 1
            if load == "stop":
                assert len(plan.requests) == 1 and result["status"] == "stopped"
            else:
                assert len(plan.requests) == 2 and result["status"] == "error"
                assert any(e["data"].get("code") == "search_query_sent" for e in result["events"])
                if load == "ready":
                    assert len(waits) == 1 and controls.observe.await_count == 3
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("wrong_window", [False, True])
def test_editor_launch_waits_through_transient_windows_and_pins_destination(transport, wrong_window):
    async def scenario():
        search, transient, editor = (10, 101), (11, 102), (12, 103)
        initial = (9, 100)
        foreground = initial
        launch = {**CLICK, "label": "Sublime Text"}
        text = {"type": "type", "text": "test"}
        plan = Script([{**CLICK, "label": "Start"}], [{"type": "type", "text": "sublime text"}],
                      [launch, text], [text], [DONE])
        async with desktop(transport, plan) as (engine, rt):
            controls = assisted(engine, rt)
            controls.foreground.side_effect = lambda: foreground
            controls.observe.side_effect = lambda win, size: ControlSnapshot(win, size)
            rt.editor_window_role = lambda win, app: (
                "search" if win == search else "editor" if win[1] == editor[1] else "other"
            )
            frames = []

            async def capture():
                frames.append(foreground)
                return Image.new("RGB", rt.size)

            async def act(action, **kwargs):
                nonlocal foreground
                if action.label == "Start":
                    foreground = search
                elif action.type == "click":
                    foreground = transient

                    def ready():
                        nonlocal foreground
                        foreground = editor

                    asyncio.get_running_loop().call_later(0.06, ready)
                if action.type == "type":
                    assert kwargs["target_guard"]()
                return ActionResult()

            async def replace_window(event):
                nonlocal foreground
                if wrong_window and event["type"] == "editor_wait":
                    foreground = (13, editor[1])

            rt.capture = capture
            rt.execute.side_effect = act
            engine.broadcaster = replace_window
            result = await asyncio.wait_for(engine.run_task("打开 sublime text 并在里面输入 test"), 5)
            assert transient not in frames
            assert [e["data"]["ready"] for e in result["events"] if e["type"] == "editor_wait"] == [True]
            actions = [c.args[0] for c in rt.execute.await_args_list]
            assert [a.label for a in actions if a.type == "click"] == ["Start", "Sublime Text"]
            if wrong_window:
                assert result["status"] == "error" and len(actions) == 3
                assert any(e["data"].get("code") == "entry_target_mismatch" for e in result["events"])
            else:
                assert result["status"] == "done"
                assert [a.text for a in actions if a.type == "type"] == ["sublime text", "test"]
                # Start and the search result each require one extra local
                # target read, without another provider call or transient frame.
                assert frames == [initial, initial, search, search, search, editor, editor]
                assert len(plan.requests) == 5
                assert plan.requests[-1].response_types == ("ask", "done")
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("role,proposed", [("unknown", "test"), ("other", "test"), ("search", "test"),
                                            ("editor", "sublime text"), ("editor", "extra text")])
def test_editor_input_needs_matching_process_and_text(transport, role, proposed):
    async def scenario():
        plan = Script([{"type": "type", "text": proposed}], [DONE])
        async with desktop(transport, plan, vision_only=True) as (engine, rt):
            controls = assisted(engine, rt)
            rt.foreground_window_title = lambda: "Sublime Text"
            rt.editor_window_role = lambda win, app: role
            result = await asyncio.wait_for(engine.run_task("在 sublime text 输入 test"), 5)
            assert result["status"] == "error" and len(plan.requests) == 1
            assert any(e["data"].get("code") == "entry_target_mismatch" for e in result["events"])
            assert plan.requests[0].metadata == {"vision_only": True, "mode": "real"}
            controls.observe.assert_not_awaited()
            rt.execute.assert_not_awaited()
    asyncio.run(scenario())


@pytest.mark.parametrize("task,editor,literal", [
    ("打开 sublime text 并在里面输入 test", "sublime text", "test"),
    ("在 Sublime Text 输入 test", "sublime text", "test"),
    ("请在记事本中输入：你好", "notepad", "你好"),
    ("打开记事本然后输入你好", "notepad", "你好"),
    ('Open Notepad then write "A, B and C!"', "notepad", "A, B and C!"),
    ('Open Notepad and type "X" then type "Y"', "", ""),
    ('Open Visual Studio Code and type "Sample"', "vscode", "Sample"),
    ("在 Word 里输入 hello 然后回车", "", ""),
])
def test_single_editor_entry_scope(task, editor, literal):
    scope = TaskScope().restrict(task)
    assert (scope.editor, scope.literal) == (editor, literal)


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("interrupt", ["stop", "correction", "takeover"])
def test_interruption_during_editor_startup_discards_queued_text(transport, interrupt):
    async def scenario():
        marker = {"type": "annotate", "shape": "circle", "x": 150, "y": 200, "text": "Editor"}
        plan = Script([{**CLICK, "label": "Notepad"}, {"type": "type", "text": "old"}], [marker])
        async with desktop(transport, plan, takeover_guard=True) as (engine, rt):
            controls = assisted(engine, rt)
            controls.observe.side_effect = lambda win, size: ControlSnapshot(win, size)
            sequence = 1
            rt.cursor_pos = lambda: (50, 50)
            rt.physical_mouse_seq = lambda: sequence
            waiting = asyncio.Event()

            def role(window, editor):
                if rt.execute.await_count:
                    waiting.set()
                return "search"

            async def on_event(event):
                if event["type"] == "state" and event["data"].get("reason") == "mouse_takeover":
                    assert interrupt == "takeover"
                    assert await engine.stop()

            rt.editor_window_role = role
            engine.broadcaster = on_event
            task = asyncio.create_task(engine.run_task("Open Notepad and type old"))
            await asyncio.wait_for(waiting.wait(), 3)
            if interrupt == "stop":
                assert await engine.stop()
            elif interrupt == "correction":
                assert await engine.send_message("定位")
            else:
                sequence += 1
            result = await asyncio.wait_for(task, 3)
            actions = [c.args[0].type for c in rt.execute.await_args_list]
            if interrupt == "correction":
                assert result["status"] == "done" and actions == ["click", "annotate"]
            else:
                assert result["status"] == "stopped" and actions == ["click"]
            assert not any(e["type"] == "editor_wait" for e in result["events"])
    asyncio.run(scenario())


def test_editor_wait_has_bounded_timeout_and_obeys_interrupts():
    async def scenario():
        foreground = Mock(return_value=(8, 54))
        assert await wait_for_editor(foreground, lambda w: True, lambda: True) is None
        foreground.assert_not_called()
        assert await wait_for_editor(foreground, lambda w: False, lambda: False, timeout=0.02) is None
        assert foreground.called
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("early_done", [False, True])
def test_editor_failure_cannot_repeat_launch_or_report_success(transport, early_done, monkeypatch):
    async def scenario():
        wait = AsyncMock(return_value=None)
        monkeypatch.setattr("openskydive.agent.wait_for_editor", wait)
        launch = {"type": "key", "keys": "enter"}
        plan = Script([DONE if early_done else launch], [launch])
        async with desktop(transport, plan) as (engine, rt):
            assisted(engine, rt)
            rt.editor_window_role = lambda win, app: "search"
            result = await asyncio.wait_for(engine.run_task("Open Notepad and type sample"), 5)
            assert result["status"] == "error" and len(plan.requests) == 1
            expected = "entry_not_sent" if early_done else "editor_timeout"
            assert any(e["data"].get("code") == expected for e in result["events"])
            assert rt.execute.await_count == wait.await_count == int(not early_done)
    asyncio.run(scenario())


def test_editor_l0_honors_destination_and_preserves_literal_without_a_model():
    async def scenario():
        plan = Script([DONE])
        async with desktop("direct", plan) as (engine, rt):
            controls = assisted(engine, rt)
            engine.settings.local_fast_commands = engine.settings.local_macros = True
            editor = (77, 72)
            rt.editor_window_role = lambda win, app: "editor" if win == editor else "other"

            async def act(action, **kwargs):
                if action.type == "open_app":
                    controls.foreground.return_value = editor
                if action.type == "type":
                    assert kwargs["target_guard"]()
                return ActionResult()

            rt.execute.side_effect = act
            assert not engine._local_router.match("Open Notepad and type A then press Enter", runtime_mode="real")
            result = await asyncio.wait_for(engine.run_task('Open Notepad and type "A  B!"'), 5)
            assert result["status"] == "done" and not plan.requests
            assert [(c.args[0].type, c.args[0].text) for c in rt.execute.await_args_list] == [
                ("open_app", "notepad"), ("type", "A  B!"),
            ]
            controls.observe.assert_not_awaited()
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("outcome", ["matched", "mismatch", "unknown", "changed", "blocked", "interrupted", "vision"])
def test_editor_readback_is_local_and_cannot_authorize_or_repeat_input(transport, outcome):
    async def scenario():
        plan = Script([{"type": "type", "text": "hello"}], [DONE])
        async with desktop(transport, plan, policy="strict", vision_only=outcome == "vision") as (engine, rt):
            controls = assisted(engine, rt)
            controls.keyboard_focus = Mock(return_value=71)
            rt.editor_window_role = lambda win, app: "editor"
            focus = EditorFocus(71, (123456789, 99), (2, 7))
            if outcome != "vision":
                controls.editor_focus = AsyncMock(return_value=None if outcome == "blocked" else focus)
                controls.verify_insertion = AsyncMock(return_value=outcome)
            else:
                controls._call = AsyncMock(side_effect=AssertionError("No access to UI Automation in vision-only"))
            approvals = []

            async def confirm(event):
                if event["type"] == "confirm_request":
                    approvals.append(event["data"]["request_id"])
                    if outcome == "changed":
                        controls.editor_focus.return_value = EditorFocus(71, focus.runtime_id, (3, 6))
                    engine.resolve_confirmation(True, approvals[-1])

            async def send(action, *, target_guard, **kwargs):
                assert target_guard()
                if outcome == "interrupted":
                    controls.keyboard_focus.return_value = 72
                    assert not target_guard()
                    return ActionResult(False, "Editor focus changed", cancelled=True)
                return ActionResult()

            engine.broadcaster = confirm
            rt.execute.side_effect = send
            result = await asyncio.wait_for(engine.run_task("在记事本输入 hello"), 5)
            assert result["verification"] == "unknown"
            assert len(approvals) == int(outcome != "blocked")
            assert rt.execute.await_count == int(outcome not in {"changed", "blocked"})
            assert "123456789" not in str(result) and "123456789" not in str(plan.requests)
            if outcome in {"changed", "blocked", "interrupted", "mismatch"}:
                assert result["status"] == "error" and len(plan.requests) == 1
                error = {"changed": "entry_focus_changed", "blocked": "entry_focus",
                         "interrupted": "input_uncertain", "mismatch": "entry_mismatch"}[outcome]
                assert any(e["data"].get("code") == error for e in result["events"])
                if outcome != "mismatch":
                    controls.verify_insertion.assert_not_awaited()
            elif outcome == "matched":
                assert result["status"] == "done" and len(plan.requests) == 1
                assert result["text_verification"] == "matched"
                assert any(e["type"] == "done" and e["data"]["reason"] == "entry_checked"
                           for e in result["events"])
            else:
                assert result["status"] == "done" and len(plan.requests) == 2
                assert result["text_verification"] == "unknown"
                assert plan.requests[-1].response_types == ("ask", "done")
                if outcome == "vision":
                    controls.observe.assert_not_awaited()
                    controls._call.assert_not_awaited()
    asyncio.run(scenario())


@pytest.mark.parametrize("task,editor,literal", [
    ("点击任务栏的 sublime text, 然后在里面输入 test", "sublime text", "test"),
    ("点击任务栏的 sublime text, 打开后输入 test", "sublime text", "test"),
    ("请点击任务栏上的记事本图标，打开后输入：你好", "notepad", "你好"),
    ('Click the VS Code icon on the taskbar, then type "Hello!"', "vscode", "Hello!"),
    ("Click the taskbar Word button and type notes", "word", "notes"),
    ("点击任务栏的 Sublime Text，然后输入 test 并保存", "", ""),
    ("点击任务栏中的浏览器，打开后输入 test", "", "test"),
    ("圈出任务栏上的 Sublime Text 图标", "", ""),
])
def test_explicit_taskbar_entry_is_narrow(task, editor, literal):
    scope = TaskScope().restrict(task)
    assert (scope.editor, scope.taskbar_editor, scope.literal) == (editor, bool(editor), literal)


def test_settings_and_untitled_titles_are_scoped_to_the_document(tmp_path, monkeypatch):
    from openskydive.client.documents import client_settings_visible, untitled_document

    monkeypatch.setenv("OPENSKYDIVE_HOME", str(tmp_path))
    assert client_settings_visible(f"{tmp_path / 'config.json'} • - Editor")
    assert client_settings_visible(r"C:\Home\.OpenSkydive\CONFIG.JSON - Editor")
    assert not client_settings_visible("D:/app/.openskydive/config.json.bak - Editor")
    assert not client_settings_visible("config.json - unrelated project")
    assert untitled_document("Untitled-1 - Visual Studio Code")
    assert untitled_document("未命名 3 — Editor")
    assert not untitled_document("untitled.txt - Sublime Text")
    assert not untitled_document("untitled - D:/.openskydive/config.json - Editor")


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", [
    "approve", "deny", "changed", "protected", "stop", "normal", "switch", "takeover", "nonempty", "other_tab", "launch",
])
def test_taskbar_entry_withholds_settings_and_checks_the_new_document(transport, case, monkeypatch):
    async def scenario():
        launch = {"type": "click", "x": 750, "y": 699, "label": "Sublime Text"}
        plan = Script([launch], [{"type": "type", "text": "test"}], [DONE])
        private = r"X:\private-fixture\.openskydive\config.json - Sublime Text (UNREGISTERED)"
        editor = (52, 31)
        shell = (99, 200)
        title = "Desktop"
        sequence = 1
        recorder = Mock(step_count=0)
        recorder.save_frame.side_effect = lambda step, jpeg: "fixture.jpg"
        recorder.finish.return_value = "fixture"
        monkeypatch.setattr("openskydive.agent.TrajectoryRecorder", Mock(return_value=recorder))
        async with desktop(transport, plan, policy="balanced", record_trajectory=True,
                           temporal_context=True, takeover_guard=True) as (engine, rt):
            controls = assisted(engine, rt, native=True)
            engine.settings.ui_settle = True
            if case == "protected":
                engine.settings.focus_guard_windows = "private-fixture"
            rt.cursor_pos = lambda: (610, 710)
            rt.physical_mouse_seq = lambda: sequence
            rt.foreground_window_title = lambda: title
            rt.metadata = lambda: {"mode": "real", "active_window": title}
            rt.editor_window_role = lambda window, app: "editor" if window == editor else "other"
            controls.keyboard_focus = lambda win: 40
            controls.editor_focus = AsyncMock(return_value=EditorFocus(40, extent=(2, 0) if case == "nonempty" else None))
            controls.taskbar = lambda: shell
            controls.top_window.return_value = shell[0]
            button = Control((55, 77), "Button", "Sublime Text - 1 running window", (574, 680, 636, 718), True)
            controls._call = AsyncMock(return_value=ControlSnapshot(shell, rt.size, (button,)))
            controls.observe.side_effect = lambda window, size: ControlSnapshot(window, size)
            captured = []
            approvals = []

            async def capture():
                captured.append(title)
                return Image.new("RGB", rt.size, "blue" if title == "Desktop" else "white")

            async def act(action, **kwargs):
                nonlocal title
                if action.type == "click":
                    assert (action.x, action.y) == button.center
                    controls.foreground.return_value = editor
                    title = "untitled - Sublime Text" if case == "normal" else private
                elif action.type == "key":
                    assert action.keys == "ctrl+n" and title == private and kwargs["target_guard"]()
                    title = "untitled - Sublime Text (UNREGISTERED)"
                else:
                    assert title.startswith("untitled") and kwargs["target_guard"]()
                    title = "test • - Sublime Text"
                    assert kwargs["target_guard"]()
                return ActionResult()

            async def answer(event):
                nonlocal title, sequence
                if (case == "other_tab" and event["type"] == "reobserve"
                        and event["data"]["reason"] == "new_document_ready"):
                    title = "untitled-2 - Sublime Text"
                if event["type"] != "confirm_request":
                    return
                data = event["data"]
                approvals.append(data["category"])
                assert data["action"]["keys"] == "ctrl+n"
                if case == "stop":
                    await engine.stop()
                    return
                if case == "changed":
                    title = "Unrelated document"
                if case == "switch":
                    controls.foreground.return_value = (53, editor[1])
                if case == "takeover":
                    sequence += 1
                engine.resolve_confirmation(case != "deny", data["request_id"])

            rt.capture = capture
            rt.execute.side_effect = act
            engine.broadcaster = answer
            task = "点开任务栏的sublime text" if case == "launch" else "点击任务栏的 sublime text, 然后在里面输入 test"
            result = await asyncio.wait_for(engine.run_task(task), 5)
            assert private not in captured
            assert "private-fixture" not in str(result) + str(plan.requests) + str(recorder.mock_calls)
            assert plan.requests[0].response_types == ("click", "ask")
            assert approvals == ([] if case in {"protected", "normal", "launch"} else ["protected_document"])
            controls.activate.assert_not_awaited()
            if case == "launch":
                assert result["status"] == "done" and rt.execute.await_count == 1
                assert len(plan.requests) == recorder.save_frame.call_count == 1
                assert any(e["data"].get("reason") == "editor_activated" for e in result["events"])
            elif case in {"approve", "normal"}:
                assert result["status"] == "done", result["events"][-4:]
                assert [c.args[0].type for c in rt.execute.await_args_list] == (
                    ["click", "key", "type"] if case == "approve" else ["click", "type"])
                assert len(plan.requests) == recorder.save_frame.call_count == 3
                assert plan.requests[1].prev_screen is None
                assert plan.requests[1].response_types == ("type", "ask")
                assert plan.requests[2].response_types == ("ask", "done")
            elif case in {"other_tab", "nonempty"}:
                assert result["status"] == "error" and rt.execute.await_count == 2
                assert len(plan.requests) == recorder.save_frame.call_count == 1
                assert any(e["data"].get("code") == "new_document_unconfirmed" for e in result["events"])
                assert "untitled-2 - Sublime Text" not in captured
            else:
                assert result["status"] in {"stopped", "error"}
                assert len(plan.requests) == recorder.save_frame.call_count == rt.execute.await_count == 1
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", [
    "blank", "type", "wrong_editor", "guide", "denied", "vision", "no_assist", "unsafe", "custom", "unqualified",
])
def test_explicit_new_document_on_protected_start_needs_local_approval(transport, case):
    async def scenario():
        provider = Script([{"type": "type", "text": "test"}], [DONE])
        task = "在 sublime text 中新建一个文档，并输入 test" if case == "type" else "在 sublime text 中新建文档"
        if case == "unsafe":
            task += "，然后输入 test 并保存"
        if case == "unqualified":
            task = "新建文档"
        async with desktop(transport, provider, policy="guide" if case == "guide" else "balanced",
                           vision_only=case == "vision") as (engine, rt):
            controls = assisted(engine, rt)
            engine.settings.grounding_anchor = case != "no_assist"
            engine.settings.focus_guard_windows = "private-fixture" if case == "custom" else ""
            title = r"X:\private-fixture\.openskydive\config.json - Sublime Text"
            controls.keyboard_focus = lambda win: 4
            controls.editor_focus = AsyncMock(return_value=EditorFocus(4))
            rt.foreground_window_title = lambda: title
            rt.editor_window_role = lambda win, app: "other" if case == "wrong_editor" else "editor"
            approvals = []

            async def answer(event):
                if event["type"] == "confirm_request":
                    assert event["data"]["category"] == "protected_document"
                    approvals.append(event["data"]["request_id"])
                    engine.resolve_confirmation(case != "denied", approvals[-1])

            async def execute(action, **kwargs):
                nonlocal title
                assert kwargs["target_guard"]()
                if action.type == "key":
                    assert action.keys == "ctrl+n"
                    title = "untitled - Sublime Text"
                else:
                    assert action.type == "type" and action.text == "test" and title.startswith("untitled")
                return ActionResult()

            async def capture():
                assert title.startswith("untitled")
                return Image.new("RGB", rt.size)

            engine.broadcaster = answer
            rt.execute.side_effect = execute
            rt.capture = AsyncMock(side_effect=capture)
            result = await asyncio.wait_for(engine.run_task(task), 4)
            assert len(approvals) == int(case in {"blank", "type", "denied"})
            assert "private-fixture" not in str(result) + str(provider.requests)
            assert len(provider.requests) == rt.capture.await_count == (2 if case == "type" else 0)
            assert rt.execute.await_count == {"blank": 1, "type": 2}.get(case, 0)
            assert (result["status"] == "done") == (case in {"blank", "type"})

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("changed_during_capture", [False, True])
def test_visible_settings_never_become_a_planning_or_recording_frame(transport, changed_during_capture):
    async def scenario():
        plan = Script([DONE])
        async with desktop(transport, plan, vision_only=True) as (engine, rt):
            assisted(engine, rt)
            private = r"X:\private-fixture\.openskydive\config.json - Sublime Text"
            title = "Desktop" if changed_during_capture else private
            rt.foreground_window_title = lambda: title

            async def capture():
                nonlocal title
                title = private
                return Image.new("RGB", rt.size)

            rt.capture = AsyncMock(side_effect=capture)
            result = await asyncio.wait_for(engine.run_task("Describe the screen"), 3)
            assert result["status"] == "error" and not plan.requests
            assert rt.capture.await_count == int(changed_during_capture)
            assert "private-fixture" not in str(result)
            assert any(e["data"].get("code") == "protected_document" for e in result["events"])
            rt.execute.assert_not_awaited()
    asyncio.run(scenario())


def test_small_visual_change_cannot_verify_text():
    before = Image.new("RGB", (3840, 2160))
    after = before.copy()
    after.paste("white", (120, 158, 138, 174))
    assert changed_tiles(before, after) == 1
    assert changed_tiles(before, before) == 0
    assert changed_tiles(before, before.crop((0, 0, 100, 100))) is None

    async def scenario():
        plan = Script([{"type": "type", "text": "test"}], [DONE])
        async with desktop("direct", plan) as (engine, rt):
            rt.mode = "real"
            engine.settings.ui_settle = True
            rt.capture = AsyncMock(side_effect=lambda: (after if rt.execute.await_count else before).crop(
                (0, 0, *rt.size)
            ))
            result = await asyncio.wait_for(engine.run_task("Type test"), 5)
            assert result["status"] == "done" and rt.execute.await_count == 1
            assert result["verification"] == "unknown"
            events = [e["data"] for e in result["events"] if e["type"] == "ui_settle"]
            assert len(events) == 1 and events[0]["changed_tiles"] == 1
            assert not events[0]["screen_changed"] and events[0]["text_verification"] == "unknown"
    asyncio.run(scenario())


@pytest.mark.parametrize("text,op,value", [
    ('在记事本的当前文档末尾追加“保留。 ”。', "append", "保留。 "),
    ('Append "this and that" to the active Notepad document.', "append", "this and that"),
    ("Replace all text in the current Notepad document with Updated today.", "replace", "Updated today"),
    ('把记事本当前文档的全部内容替换为“定稿。”', "replace", "定稿。"),
    ('In the current Notepad document, type Team A.', "insert", "Team A."),
    ("请在记事本中输入：项目排期", "insert", "项目排期"),
    ("在记事本里输入本次版本说明", "insert", "本次版本说明"),
    ("打开记事本然后输入你好", "", "你好"),
    ("Replace the selected text with hi", "", ""),
    ("Replace all text in the current Notepad document with X and press Enter", "", ""),
    ("Append here to the active browser document", "", ""),
    ("Do not replace all text in the current Notepad document with y", "", ""),
    ("在记事本当前文档末尾追加明天然后回车", "", ""),
    ('在记事本当前文档末尾追加“abc”并保存', "", ""),
])
def test_current_document_only_accepts_an_explicit_single_edit(text, op, value):
    scope = TaskScope().restrict(text)
    assert (scope.document_op, scope.literal) == (op, value)
    if op:
        corrected = scope.restrict("wait, change it")
        assert corrected.read_only and corrected.review_only and not corrected.literal
        assert not TaskScope(read_only=True).restrict(text).document_op


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", [
    "append", "replace", "early", "wrong", "changed", "partial", "missing", "mismatch", "stale", "declined",
    "voice-deny", "voice-approve", "voice-correct", "voice-tab", "voice-stop",
])
def test_notepad_requires_a_fresh_pinned_range_and_a_single_write(transport, case):
    async def scenario():
        append = case == "append"
        goal = ("Append Review to the current Notepad document" if append
                else "Replace all text in the current Notepad document with Review.")
        key = {"type": "key", "keys": "ctrl+end" if append else "ctrl+a"}
        write = {"type": "type", "text": "Wrong" if case == "wrong" else "Review"}
        plan = Script([write if case == "early" else key], [write], [DONE])
        policy = "strict" if case == "declined" else "balanced"
        async with desktop(transport, plan, policy=policy, vision_only=True) as (engine, rt):
            controls = assisted(engine, rt)
            controls.keyboard_focus = lambda win: 71
            controls._call = AsyncMock(side_effect=AssertionError("No UIA"))
            rt.editor_window_role = lambda win, app: "editor"
            rt.foreground_window_title = lambda: "Private tab"
            state = NotepadRange((123, 12), 71, "Private tab", 5, 0, 0)
            rt.notepad_selection = lambda win: None if case == "missing" else state
            inputs = []
            voice = case.startswith("voice-")
            approvals = []
            refused = []

            async def collect(event):
                nonlocal state
                if event["type"] == "confirm_request":
                    data = event["data"]
                    rid = data["request_id"]
                    approvals.append((data["category"], data["reason"], list(inputs)))
                    if voice:
                        refused.extend([await engine.send_message("好。"), await engine.send_message("yes"),
                                        engine.resolve_confirmation(True), engine.resolve_confirmation(True, "stale")])
                        if case == "voice-correct":
                            await engine.send_message("不要输入，只标注")
                            refused.append(engine.resolve_confirmation(True, rid))
                            return
                        if case == "voice-stop":
                            await engine.stop()
                            refused.append(engine.resolve_confirmation(True, rid))
                            return
                        if case == "voice-tab":
                            state = replace(state, title="Different tab")
                    engine.resolve_confirmation(case in ("voice-approve", "voice-tab"), rid)
                if event["type"] == "observation" and inputs == ["key"] and case == "changed":
                    state = replace(state, title="Another tab")

            async def send(action, *, target_guard, **kwargs):
                nonlocal state
                if case == "stale":
                    state = replace(state, handle=99)
                    assert not target_guard()
                    return ActionResult(False, "changed", cancelled=True)
                if not target_guard():
                    return ActionResult(False, "changed", cancelled=True)
                assert kwargs.get("document_range") == (state if action.type == "type" else None)
                inputs.append(action.type)
                if action.type == "key":
                    state = state.prepared(action.keys)
                    if case == "partial":
                        state = replace(state, end=3)
                elif case != "mismatch":
                    state = state.inserted(action.text)
                return ActionResult(True)

            rt.execute.side_effect = send
            engine.broadcaster = collect
            result = await asyncio.wait_for(engine.run_task(goal, source="voice" if voice else "text"), 6)
            controls._call.assert_not_awaited()
            assert "Private tab" not in str(plan.requests)
            if voice:
                assert len(approvals) == 1 and approvals[0][0] == "voice_replace" and approvals[0][2] == []
                assert '"Review"' in approvals[0][1] and "Private tab" not in approvals[0][1]
                assert len(refused) >= 4 and not any(refused)
                assert not engine.resolve_confirmation(True, engine._last_confirm_id)
                if case == "voice-deny":
                    assert len(plan.requests) == 1 and result["status"] == "stopped"
            if case in {"append", "replace", "voice-approve"}:
                assert inputs == ["key", "type"] and len(plan.requests) == 3
                assert result["status"] == "done" and result["text_verification"] == "unknown"
            else:
                if case != "voice-correct":
                    assert result["status"] != "done"
                assert inputs == (["key", "type"] if case == "mismatch" else
                                  ["key"] if case in {"wrong", "changed", "partial"} else [])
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
                await asyncio.wait_for(started.wait(), 1)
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
                await asyncio.wait_for(started.wait(), 4)
                cancel = asyncio.create_task(engine.stop("speech_onset", keep_listening=True))
                await asyncio.wait_for(engine._cancel.wait(), 1)
                release.set()
                await asyncio.wait_for(late.wait(), 3)
                assert await asyncio.wait_for(cancel, 4)
                result = await asyncio.wait_for(task, 4)
                assert result["status"] == "stopped" and result["stop_reason"] == "speech_onset"
                assert not await engine.send_message("yes")
                rt.execute.assert_not_awaited()
            finally:
                release.set()
                if not task.done():
                    await engine.stop()
                    await task

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("source", ["text", "voice"])
@pytest.mark.parametrize("case", [
    "remove", "duplicate", "no_match", "repeat", "changed_tab", "denied", "correction", "stop",
    "late_key", "partial", "changed_value", "unknown", "after_approval", "opt_out", "disabled", "cancelled_key",
])
def test_notepad_fragment_edit_is_local_bound_and_verified(transport, source, case):
    async def scenario():
        plan = Script([CLICK])
        async with desktop(transport, plan, local_macros=case != "disabled") as (engine, rt):
            controls = assisted(engine, rt)
            controls.keyboard_focus = lambda win: 71
            engine.settings.grounding_anchor = case != "opt_out"
            engine.settings.local_fast_commands = True
            rt.foreground_window_title = lambda: "Fixture - Notepad"
            rt.editor_window_role = lambda win, app: "editor"
            rt.capture = AsyncMock(side_effect=AssertionError("No screenshot"))
            text = {"no_match": "River draft。", "repeat": "Blue Blue draft。"}.get(case, "Blue draft。")
            start = text
            state = NotepadRange((123, 12), 71, "Fixture - Notepad", len(text), len(text), len(text))
            rt.notepad_selection = lambda win: state
            rt.checked_notepad_text = Mock(side_effect=lambda expected: text if state == expected else None)
            prompts, rejected, sent, dispatched = [], [], [], []
            duplicate = case in {"duplicate", "partial"}
            command = "记事本里面把那个Blue draft再复制一遍。" if duplicate else "记事本里面的Blue去掉。"

            async def collect(event):
                nonlocal state, text
                data = event["data"]
                if event["type"] == "confirm_request":
                    prompts.append((data["category"], rt.checked_notepad_text.call_count, len(sent)))
                    rejected.extend([await engine.send_message("好"), engine.resolve_confirmation(True),
                                     engine.resolve_confirmation(True, "other")])
                    if case == "changed_tab":
                        state = replace(state, handle=105)
                    if case == "correction":
                        await engine.send_message("只标记位置")
                    if case == "stop":
                        await engine.stop("speech_onset")
                    engine.resolve_confirmation(case != "denied", data["request_id"])
                elif event["type"] == "safety" and data["action"].get("keys") == "delete":
                    if case == "changed_value":
                        text = "Grey draft。"
                    if case == "late_key":
                        await engine.stop("speech_onset")
                elif event["type"] == "action" and case == "after_approval":
                    engine.settings.local_macros = False

            async def send(action, *, target_guard, **kwargs):
                nonlocal state, text
                dispatched.append(action.type)
                if not target_guard():
                    return ActionResult(False, "changed", cancelled=True)
                a, b = state.start, state.end
                key = action.keys
                sent.append(key or action.type)
                if key == "ctrl+home":
                    a = b = 0
                elif key == "left":
                    a = b = a - 1
                elif key == "shift+right":
                    b += 1
                elif key == "delete":
                    text = text[:a] + text[b:]
                    b = a
                    if case == "unknown":
                        text = text.replace("d", "g")
                elif action.type == "type":
                    assert kwargs["document_range"] == state
                    literal = action.text[:1] if case == "partial" else action.text
                    text = text[:a] + literal + text[b:]
                    a = b = a + len(literal)
                else:
                    return ActionResult(False, "Unexpected key")
                state = replace(state, length=len(text), start=a, end=b)
                return ActionResult(True, cancelled=case == "cancelled_key")

            rt.execute = AsyncMock(side_effect=send)
            engine.broadcaster = collect
            result = await asyncio.wait_for(engine.run_task(command, source=source), 4)
            assert not plan.requests and not rt.capture.await_count
            assert not any(rejected)
            assert prompts == ([] if case in {"disabled", "opt_out"} else [("notepad_edit", 0, 0)])
            if case == "denied":
                assert result["stop_reason"] == "edit_declined"
            if case in {"late_key", "stop"}:
                assert result["stop_reason"] == "speech_onset"
            if case in {"disabled", "opt_out", "denied", "stop", "correction"}:
                assert rt.checked_notepad_text.call_count == 0
            assert start not in json.dumps(result["events"], ensure_ascii=False)
            success = case in {"remove", "duplicate"}
            assert (result["text_verification"] == "matched") == success
            assert (result["status"] == "done") == success, (result["stop_reason"], sent, dispatched)
            assert sent.count("delete") + sent.count("type") == int(success or case in {"partial", "unknown"})
            if case == "remove":
                assert text == " draft。"
            elif case == "duplicate":
                assert text == "Blue draftBlue draft。"
            elif case not in {"partial", "unknown", "changed_value"}:
                assert text == start
            if case in {"changed_tab", "denied", "stop", "correction", "repeat", "no_match", "disabled", "opt_out"}:
                assert not dispatched
            if case in {"after_approval", "cancelled_key"}:
                assert len(sent) == 1
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("transcript,code", [
    ("在示例视频里面输入Green Valley。", "dictation_destination"),
    ("将记录簿活动文档的全部内容替换为蓝天。", "dictation_destination"),
    ("在便签当前文档末尾添加数字。", "dictation_destination"),
    ("把計時本當前文檔的所有文字替換成周五件。", "dictation_destination"),
    ("在技師本當前文檔的結尾添加工理。", "dictation_destination"),
    ("在記事本當前文檔末尾追加藍天。", "dictation_ambiguous"),
    ("在即時本中輸入,明天開會。", "dictation_ambiguous"),
    ("Append paper to the active Notepaid document.", "dictation_ambiguous"),
    ("A pen another paragraph to the active Notepad document.", "dictation_ambiguous"),
    ("將即是本活動文盪的全部內容替換為批准。", "dictation_destination"),
    ("在记事本当前文当末尾追加样本。", "dictation_ambiguous"),
    ("呃，记事本里面输入。", "dictation_incomplete"),
    ("鄂记事本里面输入。", "dictation_incomplete"),
    ("2记事本里面输入蓝天。", "dictation_ambiguous"),
    ("记事本里面输入底稿并发送", "dictation_ambiguous"),
    ("写入 75 然后发送", "dictation_ambiguous"),
    ("呃，点击。", "speech_fragment"),
    ("在这。", "speech_fragment"),
    ("Please select.", "speech_fragment"),
    ("Do not submit the form.", "speech_fragment"),
    ("不要提交表单。", "speech_fragment"),
    ("Do not submit the form. In the city field, Taipong Kong.", "speech_target"),
    ("指选中示例点TXT。", "speech_target"),
    ("只選重計畫點TXT。", "speech_target"),
    ("指選重計畫表CSV。", "speech_target"),
    ("請只選中草稿，不要打開。", "speech_target"),
    ("幫我取消勾選更新，別提交。", "speech_target"),
    ("SelectBlue Dot Text without opening it.", "speech_target"),
    ("Check the Alerts; do not submit the form.", "speech_target"),
    ("Unchecked Daily news, do not submit.", "speech_target"),
    ("Select two files, without opening them.", "speech_target"),
    ("复制这个文本再粘贴。", "edit_needs_phrase"),
    ("复制记事本中的内容然后粘贴。", "edit_needs_phrase"),
    ("Copy this text and paste it.", "edit_needs_phrase"),
])
def test_spoken_entry_does_not_guess_or_plan_before_the_destination_is_clear(transport, transcript, code):
    async def scenario():
        plan = Script([CLICK])
        async with desktop(transport, plan) as (engine, rt):
            assisted(engine, rt)
            engine.settings.local_fast_commands = True
            rt.foreground_window_title = lambda: "Untitled - Notepad"
            rt.editor_window_role = lambda win, app: "editor"
            rt.capture = AsyncMock(side_effect=AssertionError("No screenshot"))
            result = await engine.run_task(transcript, source="voice")
            assert result["status"] == "stopped"
            assert result["stop_reason"] == code
            assert [e["data"]["code"] for e in result["events"] if e["type"] == "error"] == [code]
            error, = [e["data"] for e in result["events"] if e["type"] == "error"]
            assert error["spoken_draft"] is True
            if code == "dictation_destination":
                name = transcript[slice(*error["edit_range"])]
                assert name and name not in json.dumps(error, ensure_ascii=False)
            assert not plan.requests and not rt.capture.await_count and not rt.execute.await_count
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("variant", [
    "review", "followup", "quoted", "no-review", "broken", "repeated", "vision_only",
    "guide", "grounding_anchor", "focus_guard", "takeover_guard",
])
def test_only_a_user_selected_notepad_name_with_required_review_can_be_drafted(transport, variant):
    async def scenario():
        plan = Script([DONE])
        async with desktop(transport, plan) as (engine, rt):
            assisted(engine, rt)
            rt.foreground_window_title = lambda: "Private tab - Notepad"
            rt.editor_window_role = lambda win, app: "editor"
            if variant == "guide":
                engine.settings.policy = "guide"
            elif variant in {"grounding_anchor", "focus_guard", "takeover_guard", "vision_only"}:
                setattr(engine.settings, variant, variant == "vision_only")
            if variant != "guide":
                rt.capture = AsyncMock(side_effect=AssertionError("No screenshot"))
            transcript = {
                "followup": "在📔计时本里输入日出然后按回车。",
                "quoted": "在📔计时本里输入“日出”。",
                "no-review": "在📔计时本里输入日出",
                "broken": "在📔计时本当前文档莫伟追加日出。",
                "repeated": "在📔计时本里输入📔计时本。",
            }.get(variant, "在📔计时本里输入日出。")
            result = await engine.run_task(transcript, source="voice")
            if variant == "guide":
                # Guide retains its own read-only observation path.
                assert plan.requests and not rt.execute.await_count
                assert all(e["type"] != "confirm_request" and e["data"].get("cause") != "review_notepad"
                           for e in result["events"])
                return
            assert result["status"] == "stopped" and result["stop_reason"] == "dictation_destination"
            error, = [e["data"] for e in result["events"] if e["type"] == "error"]
            assert (error.get("cause") == "review_notepad") == (variant == "review"), error
            assert ("edit_range" in error) == (variant != "repeated")
            if variant == "review":
                assert transcript[slice(*error["edit_range"])] == "📔计时本"
            assert "Private tab" not in str(error) and "计时本" not in str(error)
            assert not plan.requests and not rt.capture.await_count and not rt.execute.await_count
            assert engine.session.task == transcript
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("foreground", ["virtual", "unrelated"])
@pytest.mark.parametrize("transcript", [
    "将日记簿活动文档的全部内容替换为六月。",
    "在备忘录当前文档的结尾添加蓝天。",
    "把計時本當前文檔的所有文字替換成周五件。",
    "在技師本當前文檔莫偉追加週三下午3點評審。",
    "在計師本當前文檔默尾追加測試。",
    "請在記事本裡輸入123。",
    "在即時本中輸入,明天開會。",
    "Replace all text in the active Notebook Pro document with Sample.",
    "Append sample to the current document.",
])
def test_unbound_spoken_document_edit_cannot_reach_general_planning(transport, foreground, transcript):
    async def scenario():
        plan = Script([{"type": "key", "keys": "ctrl+a"}])
        async with desktop(transport, plan, policy="permissive") as (engine, rt):
            if foreground == "unrelated":
                assisted(engine, rt)
                rt.foreground_window_title = lambda: "Home"
                rt.editor_window_role = lambda window, editor: "unknown"
            engine.settings.local_fast_commands = True
            rt.capture = AsyncMock(side_effect=AssertionError("No screenshot"))
            result = await engine.run_task(transcript, source="voice")
            assert result["status"] == "stopped" and result["stop_reason"] == "dictation_ambiguous"
            assert not plan.requests and not rt.capture.await_count and not rt.execute.await_count
            assert not any(e["type"] == "confirm_request" for e in result["events"])

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("transcript", ["键入 0075。", "Please type 0075。"])
@pytest.mark.parametrize("fault", ["none", "brief_absence", "missing", "different", "caret", "mouse", "stop"])
def test_bare_notepad_voice_requires_review_before_proposing_any_input(transport, transcript, fault):
    async def scenario():
        plan = Script([{"type": "type", "text": "0075"}], [DONE])
        async with desktop(transport, plan) as (engine, rt):
            controls = assisted(engine, rt)
            controls.keyboard_focus = lambda window: 71
            controls.editor_focus = AsyncMock(return_value=EditorFocus(71))
            if fault == "brief_absence":
                controls.foreground.side_effect = lambda: None if controls.foreground.call_count == 1 else (123, 12)
            rt.editor_window_role = lambda win, app: "editor"
            rt.foreground_window_title = lambda: "Scratch - Notepad"
            contents = ""
            rt.notepad_selection = lambda win: NotepadRange(
                (123, 12), 71, "Scratch - Notepad", len(contents), len(contents), len(contents),
            )

            async def insert(action, *, target_guard, **kwargs):
                nonlocal contents
                assert target_guard() and action.type == "type"
                contents += action.text
                return ActionResult(True)

            rt.execute.side_effect = insert
            engine.settings.local_fast_commands = True
            reviews = []

            async def collect(event):
                if event["type"] == "confirm_request":
                    data = event["data"]
                    assert not plan.requests and not rt.execute.await_count
                    reviews.append((data["category"], data["voice_text"]))
                    if fault == "brief_absence":
                        title = rt.foreground_window_title
                        rt.foreground_window_title = Mock(side_effect=lambda: (
                            "" if rt.foreground_window_title.call_count == 1 else title()
                        ))
                    if fault in {"missing", "stop"}:
                        controls.foreground.return_value = None
                        if fault == "stop":
                            asyncio.get_running_loop().call_later(.01, lambda: asyncio.create_task(engine.stop()))
                    if fault == "different":
                        controls.foreground.side_effect = [(123, 15), (123, 12), (123, 12)]
                    if fault == "mouse":
                        rt.mouse_button_down = lambda: True
                    if fault == "caret":
                        rt.notepad_selection = lambda win: NotepadRange(win, 80, "Scratch - Notepad", 0, 0, 0)
                    assert engine.resolve_confirmation(True, data["request_id"], voice_text="0075")

            engine.broadcaster = collect
            result = await asyncio.wait_for(engine.run_task(transcript, source="voice"), 4)
            assert reviews == [("voice_text", "0075。")]
            if fault not in {"none", "brief_absence"}:
                assert result["status"] == "stopped" and not plan.requests
                assert not rt.execute.await_count and not contents
                errors = [event["data"] for event in result["events"] if event["type"] == "error"]
                if fault == "stop":
                    assert not errors and result["stop_reason"] == "user"
                else:
                    assert result["stop_reason"] == "dictation_target"
                    assert [e["cause"] for e in errors] == [{
                        "missing": "foreground_unavailable", "different": "window_changed",
                        "caret": "caret_changed", "mouse": "pointer_down",
                    }[fault]]
                    assert "Scratch" not in str(errors)
                return
            assert result["status"] == "done"
            assert len(plan.requests) == 2 and all("0075。" not in ctx.task for ctx in plan.requests)
            assert contents == "0075" and rt.execute.await_count == 1
    asyncio.run(scenario())


@pytest.mark.parametrize("source", ["voice", "text"])
@pytest.mark.parametrize("task", ["操作那个项目", "只读，只用文字描述当前窗口，不要操作。"])
def test_step_abstention_ends_before_next_independent_shortcut(source, task):
    async def scenario():
        plan = Script([{"type": "ask", "text": STEP_ABSTENTION}])
        async with desktop("gateway", plan) as (engine, rt):
            engine.settings.local_fast_commands = True
            result = await asyncio.wait_for(engine.run_task(task, source=source), 3)
            assert result["status"] == "stopped" and result["stop_reason"] == "step_abstained"
            assert not engine.active and not rt.execute.await_count
            assert all(e["type"] not in ("ask", "done") for e in result["events"])
            rt.execute.return_value = ActionResult(True)
            next_task = await engine.run_task("按下回车。", source=source)
            assert next_task["status"] == "done" and next_task["session_id"] != result["session_id"]
            assert len(plan.requests) == rt.execute.await_count == 1
            assert rt.execute.await_args.args[0].keys == "enter"
    asyncio.run(scenario())


def test_step_abstention_after_input_hands_off_without_repeating_the_operation():
    async def scenario():
        plan = Script([CLICK], [{"type": "ask", "text": STEP_ABSTENTION}])
        async with desktop("gateway", plan) as (engine, rt):
            rt.execute.return_value = ActionResult(True)
            result = await asyncio.wait_for(engine.run_task("Work with the selected item"), 3)
            assert result["status"] == "stopped" and result["stop_reason"] == "unverified_result"
            assert rt.execute.await_count == 1
            assert all(e["type"] not in ("ask", "done") for e in result["events"])
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", ["caret", "selected", "other", "strict", "changed", "stopped", "tab", "approved", "no_title"])
def test_enter_shortcut_preserves_focus_and_does_not_auto_submit(transport, case):
    async def scenario():
        plan = Script([DONE])
        async with desktop(transport, plan, policy="strict" if case == "strict" else "balanced") as (engine, rt):
            controls = assisted(engine, rt)
            engine.settings.local_fast_commands = True
            controls.keyboard_focus = lambda win: 71
            state = NotepadRange((123, 12), 71, "Notes", 7, 3, 5 if case == "selected" else 3)
            other_app = case in {"other", "strict", "tab", "approved"}
            rt.notepad_selection = lambda win: None if other_app else state
            rt.foreground_window_title = lambda: "" if case == "no_title" else "Notes"
            keys, prompts, denied = [], [], []

            async def collect(event):
                if event["type"] == "confirm_request":
                    prompts.append(event["data"]["category"])
                    denied.extend([await engine.send_message("好"), engine.resolve_confirmation(True)])
                    if case == "tab":
                        rt.foreground_window_title = lambda: "Another tab"
                    engine.resolve_confirmation(case in {"approved", "tab"}, event["data"]["request_id"])
                if event["type"] == "safety" and case == "stopped":
                    await engine.stop("speech_onset")

            async def send(action, *, target_guard, **kwargs):
                nonlocal state
                if case == "changed":
                    state = replace(state, handle=72)
                if not target_guard():
                    return ActionResult(False, "Focus changed")
                keys.append(action.keys)
                return ActionResult(True)

            engine.broadcaster = collect
            rt.execute = AsyncMock(side_effect=send)
            await engine.run_task("按下回车键。", source="voice")
            assert keys == (["enter"] if case in {"caret", "approved"} else [])
            assert prompts == (["voice_enter"] if other_app else [])
            assert not any(denied) and not plan.requests
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", ["insert", "field", "decline", "cancel", "correction", "second",
                                  "wrong", "submit", "label", "target", "changed", "reject", "unsafe",
                                  "caret", "tab", "selection", "stale", "after_review", "no_probe", "at_dispatch"])
def test_a_transcript_review_before_planning_and_exact_single_dispatch(transport, case):
    async def scenario():
        field = case in {"field", "submit", "label", "second"}
        transcript = ("do not submit the form in the favorite color field type silva" if field
                      else "in the active notepad document type in title case silva")
        if case == "unsafe":
            transcript += " and press enter"
        corrected = "Silver  Moon"
        write = {"type": "type", "text": "silva" if case == "wrong" else corrected}
        click = dict(CLICK, label="Submit" if case == "label" else "Favorite color")
        actions = ([click] if field else []) + [write]
        if case == "submit":
            actions.append({"type": "key", "keys": "enter"})
        if case == "second":
            actions.append(write)
        if case == "reject":
            actions = [DONE]
        plan = Script(*([a] for a in actions), [DONE])
        async with desktop(transport, plan, vision_only=True) as (engine, rt):
            rt.execute.return_value = ActionResult(True)
            rt.capture = AsyncMock(wraps=rt.capture)
            requests, refused = [], []
            engine.settings.local_fast_commands = True
            if case in {"target", "changed", "caret", "tab", "selection", "stale", "no_probe", "at_dispatch"}:
                controls = assisted(engine, rt)
                controls.keyboard_focus = lambda win: 71
                controls._call = AsyncMock(side_effect=AssertionError("No UIA"))
                rt.editor_window_role = lambda win, app: "editor"
                rt.foreground_window_title = lambda: "Original tab"
                state = NotepadRange((123, 12), 71, "Original tab", 10, 3, 4 if case == "selection" else 3)
                if case != "no_probe":
                    rt.notepad_selection = lambda win: state
                if case == "stale":
                    capture = rt.capture

                    async def change_then_capture(*args, **kwargs):
                        nonlocal state
                        state = replace(state, start=7, end=7)
                        return await capture(*args, **kwargs)

                    rt.capture = AsyncMock(side_effect=change_then_capture)
                if case == "at_dispatch":
                    blocked = []

                    async def dispatch(action, *, target_guard, **kwargs):
                        blocked.append(not target_guard())
                        return ActionResult(False, "guard failed", cancelled=True)

                    rt.execute.side_effect = dispatch

            async def collect(event):
                nonlocal state
                if event["type"] == "confirm_request":
                    data = event["data"]
                    rid = data["request_id"]
                    requests.append(data["category"])
                    assert not plan.requests and not rt.capture.await_count and not rt.execute.await_count
                    assert data["voice_text"] == ("silva" if field else "Silva")
                    refused.extend([await engine.send_message("好"), engine.resolve_confirmation(True, rid),
                                    engine.resolve_confirmation(True, "stale", voice_text=corrected),
                                    engine.resolve_confirmation(True, voice_text=corrected),
                                    engine.resolve_confirmation(True, rid, voice_text="line\nenter"),
                                    engine.resolve_confirmation(False, rid, voice_text=corrected)])
                    if case == "target":
                        rt.foreground_window_title = lambda: "Other tab"
                    if case == "caret":
                        state = replace(state, start=2, end=2)
                    if case == "tab":
                        state = replace(state, handle=72)
                    if case == "cancel":
                        await engine.stop()
                    elif case == "correction":
                        await engine.send_message("Only point, do not type")
                    elif case == "decline":
                        engine.resolve_confirmation(False, rid)
                    else:
                        engine.resolve_confirmation(True, rid, voice_text=corrected)
                    refused.append(engine.resolve_confirmation(True, rid, voice_text="late"))
                elif event["type"] == "observation" and case == "changed":
                    rt.foreground_window_title = lambda: "Other tab"
                elif event["type"] == "confirm_result" and case == "after_review":
                    await engine.send_message("Stop typing and only point")
                elif event["type"] == "observation" and case == "at_dispatch":
                    state = replace(state, start=7, end=7)

            engine.broadcaster = collect
            result = await asyncio.wait_for(engine.run_task(transcript, source="voice"), timeout=5)
            assert requests == ([] if case in {"unsafe", "no_probe", "selection"} else ["voice_text"])
            if case in {"target", "tab", "selection", "no_probe", "caret"}:
                assert result["stop_reason"] == "dictation_target"
            if case == "decline":
                assert result["stop_reason"] == "dictation_declined"
            if case == "cancel":
                assert result["stop_reason"] == "user"
            if case == "unsafe":
                assert result["stop_reason"] == "dictation_ambiguous"
            assert not any(refused)
            assert not engine.resolve_confirmation(True, engine._last_confirm_id, voice_text="later")
            if case in {"decline", "correction", "cancel", "target", "unsafe", "tab", "caret", "selection",
                        "no_probe", "after_review"}:
                assert result["status"] == "stopped" and not plan.requests and not rt.execute.await_count
                return
            if case == "stale":
                assert result["status"] == "error" and not plan.requests and not rt.execute.await_count
                return
            assert plan.requests and all(corrected in ctx.task and "silva" not in ctx.task.lower()
                                         for ctx in plan.requests)
            assert engine.session.task == transcript
            if field:
                assert "Do not submit" in plan.requests[0].task
            sent = [call.args[0] for call in rt.execute.await_args_list]
            if case == "at_dispatch":
                assert blocked == [True] and result["status"] == "error"
                return
            if case in {"label", "wrong", "changed", "reject"}:
                assert not sent and result["status"] != "done"
                return
            assert [a.type for a in sent] == (["click", "type"] if field else ["type"])
            assert sent[-1].text == corrected
            assert (result["status"] == "done") is (case not in {"submit", "second"})

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("decision", ["accept", "deny", "changed", "append", "english_append", "wrong_key"])
def test_correcting_voice_text_scopes_preparation_and_never_approves_a_replacement(transport, decision):
    async def scenario():
        append = decision in {"append", "english_append", "wrong_key"}
        corrected = "下午三点评审" if append else "River Valley"
        key = "ctrl+end" if decision in {"append", "english_append"} else "ctrl+a"
        if decision == "english_append":
            corrected = "10:30"
        plan = Script([{"type": "key", "keys": key}], [{"type": "type", "text": corrected}], [DONE])
        async with desktop(transport, plan, vision_only=True) as (engine, rt):
            controls = assisted(engine, rt)
            controls.keyboard_focus = lambda win: 71
            controls._call = AsyncMock(side_effect=AssertionError("No UIA"))
            rt.editor_window_role = lambda win, app: "editor"
            rt.foreground_window_title = lambda: "Private tab"
            state = NotepadRange((123, 12), 71, "Private tab", 5, 0, 0)
            rt.notepad_selection = lambda win: state
            inputs, requests, invalid = [], [], []

            async def collect(event):
                nonlocal state
                if event["type"] != "confirm_request":
                    return
                data = event["data"]
                rid = data["request_id"]
                requests.append((data["category"], rid, list(inputs), data["reason"]))
                if data["category"] == "voice_text":
                    assert data["operation"] == ("append" if append else "replace")
                    engine.resolve_confirmation(True, rid, voice_text=corrected)
                else:
                    invalid.extend([engine.resolve_confirmation(True, requests[0][1]),
                                    engine.resolve_confirmation(True, rid, voice_text="Other"),
                                    await engine.send_message("行")])
                    if decision == "changed":
                        state = replace(state, title="Another tab")
                    engine.resolve_confirmation(decision != "deny", rid)

            async def execute(action, *, target_guard, **kwargs):
                nonlocal state
                if not target_guard():
                    return ActionResult(False, "changed", cancelled=True)
                inputs.append(action.type)
                state = state.prepared(action.keys) if action.type == "key" else state.inserted(action.text)
                return ActionResult(True)

            rt.execute.side_effect = execute
            engine.broadcaster = collect
            task = ("在记事本当前文档末尾追加下午3点评审。" if append
                    else "replace all text in the current notepad document with river vally")
            if decision == "english_append":
                task = "Append 1030 to the current Notepad document."
            result = await asyncio.wait_for(engine.run_task(task, source="voice"), 6)
            if append:
                assert [r[0] for r in requests] == ["voice_text"]
                assert inputs == (["key", "type"] if decision != "wrong_key" else [])
                assert (result["status"] == "done") is (decision != "wrong_key")
                return
            assert [r[0] for r in requests] == ["voice_text", "voice_replace"]
            assert requests[0][1] != requests[1][1] and not any(r[2] for r in requests)
            assert '"River Valley"' in requests[1][3] and not any(invalid)
            assert inputs == (["key", "type"] if decision == "accept" else [])
            assert (result["status"] == "done") is (decision == "accept")

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", ["verified", "control_changed", "not_edit", "wrong_name", "no_focus", "occupied",
                                  "unknown_extent", "duplicate",
                                  "pixels", "decline_click", "decline_write", "focus_changed"])
def test_spoken_field_checks_the_real_destination_independently_of_the_label(transport, case):
    async def scenario():
        click = dict(CLICK, label="Team name")
        plan = Script([click], [{"type": "type", "text": "Lake"}], [DONE])
        pixels = case in {"pixels", "decline_click", "decline_write", "focus_changed"}
        async with desktop(transport, plan, vision_only=pixels) as (engine, rt):
            controls = assisted(engine, rt)
            rt.foreground_window_title = lambda: "Profile"
            rt.execute.return_value = ActionResult(True)
            target = Control((1, 2), "Button" if case == "not_edit" else "Edit",
                             "Other" if case == "wrong_name" else "Team name", (70, 70, 140, 140), True)
            items = (target, replace(target, runtime_id=(8, 9))) if case == "duplicate" else (target,)
            controls.observe.return_value = ControlSnapshot((123, 12), rt.size, items)
            controls._call = AsyncMock(side_effect=AssertionError("No implicit UIA"))
            controls.keyboard_focus = lambda win: 0 if case == "no_focus" else 71
            if not pixels and case != "no_focus":
                extent = {"occupied": (3, 2), "unknown_extent": None}.get(case, (0, 0))
                focus = EditorFocus(71, (1, 3) if case == "control_changed" else target.runtime_id, extent)
                controls.editor_focus = AsyncMock(return_value=focus)
                controls.verify_insertion = AsyncMock(return_value="matched")
            requests, invalid = [], []

            async def collect(event):
                if event["type"] != "confirm_request":
                    return
                data = event["data"]
                rid = data["request_id"]
                requests.append(data["category"])
                if data["category"] == "voice_text":
                    engine.resolve_confirmation(True, rid, voice_text="Lake")
                    return
                invalid.extend([await engine.send_message("yes"), engine.resolve_confirmation(True)])
                kind = data["action"]["type"]
                if case == "focus_changed" and kind == "type":
                    controls.keyboard_focus = lambda win: 72
                reject = (case == "decline_click" and kind == "click") or (case == "decline_write" and kind == "type")
                engine.resolve_confirmation(not reject, rid)

            engine.broadcaster = collect
            result = await asyncio.wait_for(engine.run_task("In the team name field type lake", source="voice"), 6)
            inputs = [call.args[0].type for call in rt.execute.await_args_list]
            assert not any(invalid)
            if pixels:
                controls.observe.assert_not_awaited()
                assert requests == ["voice_text"] + ["voice_field"] * (1 if case == "decline_click" else 2)
            elif case == "unknown_extent":
                assert requests == ["voice_text", "voice_field"]
            else:
                assert requests == ["voice_text"]
            if case in {"verified", "pixels", "unknown_extent"}:
                assert inputs == ["click", "type"] and result["status"] == "done"
            elif case in {"not_edit", "wrong_name", "decline_click", "duplicate"}:
                assert not inputs and result["status"] != "done"
            else:
                assert inputs == ["click"] and result["status"] != "done"

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["virtual", "real", "browser"])
def test_headless_yes_never_approves_protected_or_spoken_document_changes(monkeypatch, tmp_path, mode):
    from openskydive import cli
    from openskydive.safety import Verdict

    async def request_confirmations(self, task):
        assert self.runtime.mode == "virtual"
        self.runtime.mode = mode
        self.settings.takeover_guard = False
        session = SessionInfo("test", task, 0)
        action = Action("key", keys="ctrl+a")
        categories = ("voice_text", "voice_replace", "voice_field", "voice_selection", "native_speech",
                      "protected_document", "unverified_target", "system", "external", "strict")
        for step, category in enumerate(categories, 1):
            verdict = Verdict("confirm", category, "Check this action.")
            trace = [{"tier": 1, "decision": "confirm", "category": category}]
            answer = await self._ask_confirmation(session, step, action, verdict, ParsedPlan(action), trace)
            assert answer is (category == "strict" or (
                mode == "virtual" and category in {"unverified_target", "system", "external"}))
        if mode != "virtual":
            trace.append({"tier": 2, "decision": "confirm", "category": "financial"})
            assert not await self._ask_confirmation(session, 11, action, verdict, ParsedPlan(action), trace)
        return {"status": "done"}

    monkeypatch.setattr(cli, "load_settings", Settings)
    monkeypatch.setattr(cli, "db_path", lambda: tmp_path / "events.sqlite")
    monkeypatch.setattr(AgentEngine, "run_task", request_confirmations)
    args = cli.build_parser().parse_args(["run", "test", "--demo", "--yes", "--json"])
    assert asyncio.run(asyncio.wait_for(cli._run_headless(args), timeout=5)) == 0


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


def test_resuming_after_takeover_cannot_reuse_a_prepared_document():
    async def scenario():
        async with desktop("direct", Script()) as (engine, runtime):
            runtime.mode = "real"
            session = engine.session = SessionInfo("s", "test", 0)
            session.prepared_edit = NotepadRange((123, 12), 71, "Private tab", 5, 0, 5)
            engine._runner = asyncio.current_task()
            try:
                async def resume(kind, data):
                    if data.get("state") == "paused":
                        assert session.prepared_edit is None
                        assert await engine.resume()
                engine._emit = resume
                await asyncio.wait_for(engine._wait_for_mouse_idle(session, (0, 0)), 2)
                assert session.prepared_edit is None
            finally:
                engine._runner = None
    asyncio.run(scenario())


def test_input_and_selection_verbs_must_introduce_a_directive():
    for task in ("Click the file type field", "Open the Select All menu", "点击选中项的右侧按钮",
                 "点击输入 设置", 'Click "Find and select File"', "点击“打开并输入 文本”"):
        scope = TaskScope().restrict(task)
        assert not scope.literal and not scope.selection_only, task
    for task in ("Open the app then type hello", "Please type hello", "在搜索栏里输入 hello", "请帮我输入：hello"):
        assert TaskScope().restrict(task).literal == "hello"
    for task in ("Open the list and select File", "Select File", "请选中报告", "打开列表，然后选中报告"):
        assert TaskScope().restrict(task).selection_only


def test_explicit_followup_steps_are_not_restricted_to_one_literal_or_selection():
    for task in ["Type hello and press Enter", "输入：hello 然后回车", "Type X twice", "Select an item then click Share"]:
        scope = TaskScope().restrict(task)
        assert not scope.literal and not scope.selection_only
    scope = TaskScope().restrict("Open the app and type Hello world")
    assert not scope.after_dispatch(Action(type="type", text="Search")).review_only
    assert scope.after_dispatch(Action(type="type", text="Hello world")).review_only


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("danger", [CLICK, {"type": "key", "keys": "shift+delete"}])
def test_selection_only_cannot_escalate_into_a_destructive_confirmation(transport, danger):
    async def scenario():
        plan = Script([danger])
        async with desktop(transport, plan, policy="permissive", vision_only=True) as (engine, rt):
            rt.describe_point = Mock(return_value="Delete selected rows")
            result = await asyncio.wait_for(engine.run_task("Open the list and select yesterday's report"), 5)
            assert len(plan.requests) == 1
            assert result["status"] == "error"
            assert plan.requests[0].metadata == {"mode": "virtual", "vision_only": True, "selection_only": True}
            assert not any(e["type"] == "confirm_request" for e in result["events"])
            assert any(e["data"].get("code") == "selection_scope" for e in result["events"])
            rt.execute.assert_not_awaited()
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_read_only_correction_invalidates_old_approval_and_cannot_be_relaxed(transport):
    async def scenario():
        plan = Script([CLICK], [CLICK])
        async with desktop(transport, plan, policy="strict") as (engine, rt):
            async def correct(ev):
                if ev["type"] == "confirm_request":
                    await engine.send_message("不要点击，只标注")
                    await engine.send_message("use the other one")
                    assert not engine.resolve_confirmation(True, ev["data"]["request_id"])

            engine.broadcaster = correct
            result = await asyncio.wait_for(engine.run_task("Click Notes"), 5)
            assert result["status"] == "done"
            assert len(plan.requests) == 2
            assert [c.args[0].type for c in rt.execute.await_args_list] == ["annotate"]
            assert [e["data"]["revision"] for e in result["events"] if e["type"] == "action"] == [2]

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
def test_disabled_control_labels_stay_out_of_observations(transport):
    async def scenario():
        plan = Script([DONE])
        async with desktop(transport, plan) as (engine, rt):
            rt.mode = "real"
            rt.metadata = lambda: {"mode": "real", "elements": [{"label": "private control"}]}
            rt.ui_elements = Mock(return_value=[{"label": "private control"}])
            result = await asyncio.wait_for(engine.run_task("Inspect the window"), 5)
            assert result["status"] == "done"
            assert "private control" not in json.dumps(plan.requests[0].metadata)
            rt.ui_elements.assert_not_called()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize(("utterance", "content"), [
    ("在便签里写下明早九点。", "明早九点"),
    ("帮我输入项目计划", "项目计划"),
    ("Type Good Morning.", "good morning"),
])
def test_final_transcript_without_separator_or_period_cannot_repeat_entry(transport, utterance, content):
    async def scenario():
        write = {"type": "type", "text": content}
        plan = Script([write], [write], [DONE])
        async with desktop(transport, plan, policy="balanced") as (engine, rt):
            result = await asyncio.wait_for(engine.run_task(utterance, source="voice"), 5)
            assert [c.args[0].text for c in rt.execute.await_args_list] == [content]
            assert engine.session.task == utterance
            assert result["status"] == "error" and result["text_verification"] == "unknown"
            assert plan.requests[1].response_types == ("ask", "done")
            assert any(e["data"].get("code") == "input_already_sent" for e in result["events"])
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("task", ["Open Ca.", "请打开图册。"])
def test_transcribed_launch_cannot_type_an_unrelated_target(transport, task):
    async def scenario():
        plan = Script([{"type": "type", "text": "unrequested.txt"}], [DONE])
        async with desktop(transport, plan, policy="balanced") as (engine, rt):
            result = await asyncio.wait_for(engine.run_task(task, source="voice"), 5)
            assert result["status"] == "error"
            assert any(e["data"].get("code") == "spoken_launch_mismatch" for e in result["events"])
            rt.execute.assert_not_called()
    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("proposal", ["Calendar", "Notes"])
def test_spoken_launch_checks_the_latest_revision_after_delivery(transport, proposal):
    async def scenario():
        plan = Script([CLICK], [{"type": "type", "text": proposal}], [DONE])
        async with desktop(transport, plan, policy="balanced") as (engine, rt):
            async def correct(event):
                if event["type"] == "model_proposal" and event["data"]["revision"] == 0:
                    assert await engine.send_message("Open Calendar")

            engine.broadcaster = correct
            result = await asyncio.wait_for(engine.run_task("Open Notes", source="voice"), 6)
            assert plan.requests[1].corrections == ["Open Calendar"]
            assert [ev["data"]["revision"] for ev in result["events"] if ev["type"] == "model_proposal"] == [0, 1]
            if proposal == "Calendar":
                assert result["status"] == "done", result["events"][-4:]
                rt.execute.assert_awaited_once()
                assert rt.execute.await_args.args[0].text == proposal
            else:
                assert result["status"] == "error"
                assert any(e["data"].get("code") == "spoken_launch_mismatch" for e in result["events"])
                rt.execute.assert_not_awaited()

    asyncio.run(scenario())


def test_transcription_guards_do_not_infer_literals_or_relax_destination_checks():
    for task in ("切换输入法", "输入框在哪里", "打开输入设置", "在搜索框里输入文件然后回车", "键入甲两次"):
        assert not TaskScope().restrict(task).literal
    editor = TaskScope(editor="notepad", literal="Good Morning.")
    assert not editor.matches_entry("good morning", "editor", pinned=True)
    assert not editor.after_dispatch(Action(type="type", text="notepad")).review_only
    assert TaskScope().conflicts_with_spoken_launch("Open Calendar", Action(type="type", text="Calendar\n"))
    assert TaskScope().conflicts_with_spoken_launch("打开第一条链接。", Action(type="type", text="unrelated"))
    assert not TaskScope().conflicts_with_spoken_launch("打开浏览器搜索天气", Action(type="type", text="天气"))
    for task, query in (("Please open Calendar.", "calendar"), ("请打开日历。", "日历"),
                        ("Open the app and type a message", "search"), ("打开图册然后搜索照片", "照片")):
        assert not TaskScope().conflicts_with_spoken_launch(task, Action(type="type", text=query))


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("case", [
    "exact", "voice", "voice-decline", "voice-tab", "voice-revoked", "voice-strict", "strict", "strict-decline",
    "opt-out", "opt-out-worker", "wrong-editor", "missing", "partial", "selected", "drift", "stale",
    "interrupted", "corrected", "unknown", "mismatch", "lost", "range-only", "late-revocation",
    "focus-timeout", "focus-denied", "verify-timeout",
])
def test_local_insertion_uses_one_verified_proposal_or_stops(transport, case):
    async def scenario():
        voice = case.startswith("voice")
        strict = "strict" in case
        plan = Script([DONE])
        async with desktop(transport, plan, local_macros=True,
                           policy="strict" if strict else "balanced") as (engine, rt):
            controls = assisted(engine, rt)
            controls.keyboard_focus = lambda win: 71
            engine.settings.local_fast_commands = True
            engine._open_gateway = AsyncMock(side_effect=AssertionError("Unexpected model connection"))
            rt.supports_dispatch_guard = True
            rt.editor_window_role = lambda win, app: "" if case == "wrong-editor" else "editor"
            rt.foreground_window_title = lambda: "Private - Notepad"
            state = NotepadRange((123, 12), 71, "Private - Notepad", 5, 1, 3 if case == "selected" else 1)
            rt.notepad_selection = lambda win: None if case == "missing" else state
            focus = EditorFocus(71, (8, 12), (1, 4))
            controls.editor_focus = AsyncMock(return_value=focus)
            if case == "focus-timeout":
                controls.editor_focus.return_value = None
                controls.status = "timeout"
            if case == "focus-denied":
                controls.editor_focus.return_value = EditorFocus(71)
            if case == "verify-timeout":
                controls.editor_focus.side_effect = [focus, None]
            if case == "partial":
                controls.editor_focus.return_value = replace(focus, extent=None)
            if case == "drift":
                controls.editor_focus.side_effect = [focus, replace(focus, runtime_id=(9, 12))]
            controls.verify_insertion = AsyncMock(return_value=case if case in {"unknown", "mismatch"} else "matched")
            value = "Silver  月台"
            command = "In the current Notepad document, type " + ("silva" if voice else f'"{value}"')
            sent, questions, checks = [], [], []

            async def collect(event):
                nonlocal state
                data = event["data"]
                if event["type"] == "confirm_request":
                    questions.append(data["category"])
                    rid = data["request_id"]
                    if data["category"] == "voice_text":
                        if case == "voice-tab":
                            state = replace(state, title="Another tab")
                        if case == "voice-revoked":
                            engine.settings.local_macros = False
                        if case == "voice-decline":
                            assert engine.resolve_confirmation(False, rid)
                        else:
                            assert not engine.resolve_confirmation(True, "old", voice_text=value)
                            assert engine.resolve_confirmation(True, rid, voice_text=value)
                    else:
                        assert data["action"]["text"] == value
                        assert engine.resolve_confirmation(case != "strict-decline", rid)
                if event["type"] == "observation":
                    if case == "opt-out":
                        engine.settings.local_macros = False
                    if case == "interrupted":
                        await engine.stop("speech_onset")
                    if case == "corrected":
                        await engine.send_message("Stop writing and only point")
                if event["type"] == "safety" and case == "late-revocation":
                    engine.settings.grounding_anchor = False

            async def write(action, *, target_guard, dispatch_guard, document_range, **kw):
                nonlocal state
                checks.append(dispatch_guard)
                assert dispatch_guard() and document_range == state and action.text == value
                if case == "stale":
                    state = replace(state, start=0, end=0)
                    assert not target_guard()
                    return ActionResult(False, "Changed", cancelled=True)
                assert target_guard()
                if case == "opt-out-worker":
                    engine.settings.local_macros = False
                    assert not dispatch_guard() and not target_guard()
                    return ActionResult(False, "Revoked", cancelled=True)
                sent.append(action)
                if case != "range-only":
                    state = state.inserted(action.text)
                return ActionResult(case != "lost")

            rt.execute.side_effect = write
            engine.broadcaster = collect
            result = await asyncio.wait_for(engine.run_task(command, source="voice" if voice else "text"), 5)
            assert not plan.requests and not any(e["type"] in {"model_proposal", "model_completion"}
                                                 for e in result["events"])
            engine._open_gateway.assert_not_awaited()
            # A single insertion needs the focused range only. An unrelated
            # slow sibling must never occupy the one UIA worker first.
            controls.observe.assert_not_awaited()
            if case in {"exact", "voice", "strict", "verify-timeout"}:
                first, last = controls.editor_focus.await_args_list
                assert first.kwargs["assisted"] and first.kwargs["focus_only"]
                assert last.kwargs["assisted"] and not last.kwargs.get("focus_only")
            if case in {"focus-timeout", "focus-denied", "partial"}:
                assert result["stop_reason"] == "entry_focus"
                assert controls.editor_focus.await_count == 1
            assert not any(check() for check in checks)
            assert rt.execute.await_count <= 1
            assert len(questions) == int(voice) + int(strict)
            if voice:
                assert questions[0] == "voice_text"
            if case in {"exact", "strict", "voice", "voice-strict", "unknown", "mismatch"}:
                assert len(sent) == 1 and sent[0].type == "type"
                assert controls.verify_insertion.await_args.args[:3] == (state.window, focus, value)
                expected = {"unknown": "stopped", "mismatch": "error"}.get(case, "done")
                assert result["status"] == expected, result["events"][-3:]
                assert engine.session.planner == "l0" and engine.session.first_proposal == ""
                if case == "unknown":
                    assert any(e["type"] == "error" and e["data"]["code"] == "unverified_result"
                               for e in result["events"])
            else:
                assert len(sent) == int(case in {"lost", "range-only"})
                assert result["status"] in {"stopped", "error"}
                controls.verify_insertion.assert_not_awaited()
            assert all(e["type"] != "done" for e in result["events"]) == (result["status"] != "done")

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("off", [
    "local_macros", "local_fast_commands", "grounding_anchor", "focus_guard", "takeover_guard",
    "guide", "vision_only", "unreviewed", "append", "replace", "field",
])
def test_local_insertion_is_not_an_implicit_route(transport, off):
    async def scenario():
        plan = Script([DONE])
        async with desktop(transport, plan, local_macros=True) as (engine, rt):
            controls = assisted(engine, rt)
            controls.keyboard_focus = lambda win: 71
            rt.editor_window_role = lambda win, name: "editor"
            rt.foreground_window_title = lambda: "Test - Notepad"
            rt.notepad_selection = lambda win: NotepadRange(win, 71, "Test - Notepad", 2, 1, 1)
            controls.editor_focus = AsyncMock(return_value=EditorFocus(71, (3, 21), (1, 1)))
            engine.settings.local_fast_commands = True
            if off == "guide":
                engine.settings.policy = off
            elif hasattr(engine.settings, off):
                setattr(engine.settings, off, off == "vision_only")
            command = {
                "append": 'Append "XYZ" to the current Notepad document',
                "replace": 'Replace all text in the current Notepad document with "XYZ"',
                "field": 'In the name field, type "XYZ"',
            }.get(off, 'In the current Notepad document, type "XYZ"')
            source = "voice" if off in {"unreviewed", "append", "replace"} else "text"
            await asyncio.wait_for(engine.run_task(command, source=source), 5)
            assert plan.requests and engine.session.planner != "l0"
            rt.execute.assert_not_awaited()

    asyncio.run(scenario())


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize(("operation", "case"), [
    (operation, case) for operation in ("append", "replace") for case in (
        "exact", "voice", "voice-deny-text", "voice-revoke", "budget", "selected", "focus-before",
        "revoke-worker", "receipt-lost", "unchanged", "interruption", "revoke", "tab", "editor", "caret",
        "focus-after", "unknown", "mismatch", "write-lost",
    )
] + [("replace", "voice-deny-selection")])
def test_local_edit_requires_one_verified_preparation_and_a_fresh_target(transport, operation, case, caplog):
    async def scenario():
        plan = Script([DONE])
        voice = case.startswith("voice")
        value = "Silver  月台"
        literal = "silver" if voice else f'"{value}"'
        key = "ctrl+a" if operation == "replace" else "ctrl+end"
        command = (f"Replace all text in the current Notepad document with {literal}" if operation == "replace"
                   else f"Append {literal} to the current Notepad document")
        async with desktop(transport, plan, local_macros=True,
                           max_steps=1 if case == "budget" else 2) as (engine, rt):
            controls = assisted(engine, rt)
            controls.keyboard_focus = lambda win: 71
            engine.settings.local_fast_commands = True
            engine._open_gateway = AsyncMock(side_effect=AssertionError("Unexpected model connection"))
            rt.supports_dispatch_guard = True
            rt.editor_window_role = lambda win, app: "editor"
            start = NotepadRange((123, 12), 71, "Private - Notepad", 5, 1, 2 if case == "selected" else 1)
            state, title = start, start.title
            rt.foreground_window_title = lambda: title
            rt.notepad_selection = lambda win: state
            questions, observed, sent, guards = [], [], [], []

            async def focus(win, *, assisted, replace_all=False, focus_only=False):
                assert assisted
                assert replace_all == (bool(sent) and operation == "replace")
                moved = ((not sent and case == "focus-before" and not focus_only)
                         or (sent and (case == "editor" or (case == "focus-after" and not focus_only))))
                return EditorFocus(71, (9, 12) if moved else (8, 12), (state.start, state.length - state.end))

            controls.editor_focus = AsyncMock(side_effect=focus)
            controls.verify_insertion = AsyncMock(return_value=case if case in {"unknown", "mismatch"} else "matched")

            async def collect(event):
                nonlocal state, title
                data = event["data"]
                if event["type"] == "confirm_request":
                    assert not sent
                    category = data["category"]
                    questions.append(category)
                    rid = data["request_id"]
                    if category == "voice_text":
                        assert data["operation"] == operation and data["voice_text"] == "silver"
                        if case == "voice-revoke":
                            engine.settings.local_macros = False
                        if case == "voice-deny-text":
                            assert engine.resolve_confirmation(False, rid)
                        else:
                            assert engine.resolve_confirmation(True, rid, voice_text=value)
                    else:
                        assert category == "voice_replace" and value in data["reason"]
                        assert data["action"]["keys"] == "ctrl+a"
                        assert not engine.resolve_confirmation(True)
                        assert engine.resolve_confirmation(case != "voice-deny-selection", rid)
                if event["type"] == "observation":
                    observed.append(data["planner"])
                    if sent and case == "interruption":
                        await engine.stop("speech_onset")
                    if sent and case == "revoke":
                        engine.settings.local_macros = False
                    if sent and case == "tab":
                        title = "*" + title
                    if sent and case == "caret":
                        state = start

            async def write(action, *, target_guard, dispatch_guard, document_range=None, **kw):
                nonlocal state
                assert dispatch_guard()
                guards.append(dispatch_guard)
                if case == "revoke-worker":
                    engine.settings.grounding_anchor = False
                    assert not target_guard() and not dispatch_guard()
                    return ActionResult(False, "Revoked", cancelled=True)
                assert target_guard()
                if not sent:
                    assert action.type == "key" and action.keys == key and not action.hold_ms and not document_range
                    assert observed == ["l0"] and state == start
                    sent.append(key)
                    if case != "unchanged":
                        state = start.prepared(key)
                    return ActionResult(case != "receipt-lost")
                assert observed == ["l0", "l0"] and state == document_range == start.prepared(key)
                assert action.type == "type" and action.text == value
                sent.append(action.text)
                state = state.inserted(action.text)
                return ActionResult(case != "write-lost")

            rt.execute.side_effect = write
            engine.broadcaster = collect
            result = await asyncio.wait_for(engine.run_task(command, source="voice" if voice else "text"), 5)
            engine._open_gateway.assert_not_awaited()
            controls.observe.assert_not_awaited()
            assert "broadcaster failed" not in caplog.text
            assert not plan.requests and not any(guard() for guard in guards)
            assert questions == (["voice_text"] if voice else []) + (
                ["voice_replace"] if case in {"voice", "voice-deny-selection"} and operation == "replace" else []
            )
            no_input = {"budget", "selected", "voice-deny-text", "voice-deny-selection", "voice-revoke",
                        "focus-before", "revoke-worker"}
            complete = {"exact", "voice", "unknown", "mismatch", "write-lost"}
            expected = [] if case in no_input else [key, value] if case in complete else [key]
            assert sent == expected, result["events"][-4:]
            assert rt.execute.await_count == len(expected) + (case == "revoke-worker")
            assert controls.verify_insertion.await_count == int(case in complete and case != "write-lost")
            if case in {"exact", "voice"}:
                assert result["status"] == "done" and result["steps"] == 2, result["events"][-4:]
                assert result["text_verification"] == "matched"
                assert [bool(c.kwargs.get("focus_only")) for c in controls.editor_focus.await_args_list] == [True, False] * 2
            else:
                assert result["status"] in {"error", "stopped"}
                assert all(e["type"] != "done" for e in result["events"])

    asyncio.run(scenario())
