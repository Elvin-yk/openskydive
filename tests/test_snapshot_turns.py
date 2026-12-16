"""Regression tests for the shared A task loop on both HTTP and gateway paths."""

import asyncio
import json
from contextlib import AsyncExitStack, asynccontextmanager
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp.test_utils import TestServer
from PIL import Image

from openskydive.actions import Action, ParsedPlan
from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult
from openskydive.backends.virtual import VirtualRuntime
from openskydive.backends.windows_uia import WindowsControls
from openskydive.client.scope import TaskScope
from openskydive.config import Settings
from openskydive.gateway import AdapterRegistry, StepProviderAdapter, create_gateway_app
from openskydive.gateway.stt import GatewaySTT
from openskydive.providers.base import Provider
from openskydive.store import Store
from openskydive.ui_elements import Control, ControlSnapshot


class Script(Provider):
    def __init__(self, *replies):
        super().__init__()
        self.replies = replies
        self.requests = []

    async def stream_raw(self, ctx):
        self.requests.append(ctx)
        yield json.dumps({"actions": self.replies[len(self.requests) - 1]})


DONE = {"type": "done", "text": "Reported by model"}
CLICK = {"type": "click", "x": 93, "y": 103, "label": "Notes"}


@asynccontextmanager
async def desktop(transport, provider, **settings):
    async with AsyncExitStack() as stack:
        cfg = Settings(local_fast_commands=False, cursor_speed=0, step_delay_ms=0,
                       monitor="off", grounding_anchor=False, ui_settle=False, **settings)
        if transport == "gateway":
            registry = AdapterRegistry()
            registry.register(StepProviderAdapter(route="test-only", provider_factory=lambda: provider))
            gw = create_gateway_app(registry=registry, stt=GatewaySTT(backend="off"))
            http = await stack.enter_async_context(TestServer(gw))
            cfg.update({"gateway_url": str(http.make_url("/")), "gateway_profile": "step"})
        rt = VirtualRuntime()
        rt.execute = AsyncMock(return_value=ActionResult())
        store = Store(":memory:")
        engine = AgentEngine(cfg, rt, store, provider=provider if transport == "direct" else None)
        try:
            yield engine, rt
        finally:
            await engine.close()
            store.close()
            rt.close()


def assisted(engine, runtime, *, native=False):
    engine.settings.grounding_anchor = True
    engine.settings.windows_uia_actions = native
    runtime.mode = "real"
    runtime.metadata = lambda: {"mode": "real", "active_window": "Fixture"}
    controls = runtime.controls = WindowsControls(Mock(return_value=(123, 12)), Mock(return_value=123))
    item = Control((123, 45), "Button", "Notes", (80, 90, 152, 124), True, "Invoke")
    controls.observe = AsyncMock(return_value=ControlSnapshot((123, 12), runtime.size, (item,)))
    controls.verify = AsyncMock(return_value=True)
    controls.activate = AsyncMock(return_value=ActionResult(True, "UIA Invoke dispatched. Effect unverified."))
    return controls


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
def test_guide_move_has_only_an_annotation(transport):
    async def scenario():
        plan = Script([{"type": "move", "x": 90, "y": 100}, DONE])
        async with desktop(transport, plan, policy="guide") as (engine, rt):
            result = await asyncio.wait_for(engine.run_task("Point out the icon"), 5)
            assert result["status"] == "done"
            assert [c.args[0].type for c in rt.execute.await_args_list] == ["annotate"]
            assert any(e["type"] == "annotation" for e in result["events"])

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


def test_marking_locations_preserves_multiple_targets_and_distinguishes_state_changes():
    for text in ("标记这封邮件为已读", "Mark as read", "Mark the task as complete"):
        assert not TaskScope().restrict(text).single_location
    both = TaskScope().restrict("标记工具栏和菜单")
    assert both.read_only and not both.single_location
    assert TaskScope().restrict("标记 Notes 位置").restrict("取消标记").review_only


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
