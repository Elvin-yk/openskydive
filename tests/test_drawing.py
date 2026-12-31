"""Drawing feedback with synthetic captures and loopback inference only."""

import asyncio
import base64
import json
import time
from io import BytesIO
from unittest.mock import AsyncMock

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from openskydive.actions import Action
from openskydive.agent import AgentEngine
from openskydive.backends.overlay_engine import OverlayEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.client.scope import TaskScope, clear_drawing_requested
from openskydive.config import Settings
from openskydive.drawing import (
    COMPACT_DRAWING_GUIDE, DRAWING_GUIDE, SKETCH_GUIDE, TARGET_GUIDE, drawing_action_limit,
    drawing_instructions, drawing_note, drawing_point_limit,
)
from openskydive.providers.base import ActionEnvelopeError, PlanContext, Provider, ProviderError
from openskydive.store import Store

from time_limits import HANG_S


@pytest.mark.parametrize("task", [
    "桌面画个椭圆", "呃，再画一朵花。", "嗯，不够圆，你再画圆一点",
    "画个圈。", "画一朵花。", "呃，画一朵向日葵。", "请在屏幕上画一个正方形", "在屏幕中间画一朵花",
    "Draw a flower on the screen", "Please sketch a house", "On my desktop, draw a square",
    "在屏幕上画一个中国结", "Draw the word hello",
    "在桌面画一朵向日葵。", "现在帮我画个自行车", "进入画画模式", "开启绘画模式，画个月亮",
    "能帮我画只猫吗", "你帮我在屏幕上画个圆", "画一个指向右上方的箭头",
    "Enter drawing mode", "Please switch to sketch mode and draw a bird",
    "进入标注模式", "开启桌面标注模式", "Enter annotation mode",
])
def test_drawing_scope(task):
    scope = TaskScope().restrict(task)
    assert scope.metadata() == {"drawing": True, "read_only": True}
    assert DRAWING_GUIDE in scope.instructions("")
    assert scope.restrict("add two more petals").drawing


@pytest.mark.parametrize("task", [
    "在画图里画一朵花", "在照片上画一个圈", "打开画图", "圈出保存按钮", "输入“画个圈”",
    "Draw a flower in Paint", "Open Paint and draw a flower", "Draw on my photo",
    "Type “draw a flower”", "Draw a conclusion", "Paint settings", "花时间看一下屏幕",
])
def test_drawing_does_not_replace_other_intents(task):
    assert not TaskScope().restrict(task).drawing


@pytest.mark.parametrize("task", [
    "画个箭头指向保存按钮", "在设置图标周围画个圈", "画个红框框住左边的菜单", "圈出设置按钮",
    "Draw an arrow pointing to the menu", "Draw a circle around Save", "Draw a line under the tab label",
])
def test_marking_visible_targets_uses_the_desktop(task):
    for initial in (TaskScope(), TaskScope().restrict("画一朵花")):
        scope = initial.restrict(task)
        assert scope.read_only and not scope.drawing


@pytest.mark.parametrize("task", [
    "在屏幕上画一只猫", "圈出保存按钮", "把这个按钮圈起来", "设置按钮在哪里", "不要点击，告诉我保存在哪", "只标注，不要操作",
    "打开记事本", "Draw a cat", "Circle the save button", "Point an arrow at the Wi-Fi icon", "Where is the save button?",
    "Open Notepad",
])
def test_spoken_hesitation_never_changes_what_a_request_permits(task):
    openings = ("um, ", "Uh ", "well, ", "Okay so ") if task.isascii() else ("嗯，", "呃 ", "那个，", "嗯那个，", "好的，")
    for initial in (TaskScope(), TaskScope().restrict("画一朵花"), TaskScope().restrict("圈出设置按钮")):
        typed = initial.restrict(task)
        for opening in openings:
            assert initial.restrict(opening + task) == typed, opening
    # The model still receives the user's own words.
    assert TaskScope().restrict("嗯，" + task).planning_text("嗯，" + task) == "嗯，" + task


@pytest.mark.parametrize("task", ["把这个按钮圈起来", "圈住保存按钮", "Point an arrow at the Wi-Fi icon"])
def test_everyday_requests_to_mark_a_control_stay_read_only(task):
    scope = TaskScope().restrict(task)
    assert scope.read_only and scope.single_location and not scope.drawing


@pytest.mark.parametrize("task", ["那个画是谁的", "那个画图软件在哪下载", "umbrella drawing app", "Welcome screen settings"])
def test_a_word_that_only_looks_like_a_hesitation_is_kept(task):
    assert not TaskScope().restrict(task).drawing


def test_drawing_corrections_preserve_the_canvas_until_a_change_of_intent():
    scope = TaskScope().restrict("进入画画模式")
    for correction in ("画一朵花", "不要画花茎", "再加两片叶子", "改成蓝色", "add two petals", "Draw petals around the center"):
        scope = scope.restrict(correction)
        assert scope.drawing and scope.read_only
    for new_task in ("退出画画模式", "不画了", "打开计算器", "Read the screen",
                     "在画图里画一朵花", "只用文字告诉我", "指出设置按钮", "退出绘图模式，帮我看一下屏幕"):
        revised = scope.restrict(new_task)
        assert not revised.drawing and revised.read_only


def test_repaired_drawing_instruction_drops_the_withdrawn_action():
    text = "打开画图，不对，在屏幕上画个圆。"
    scope = TaskScope().restrict(text)
    assert scope.drawing and scope.planning_text(text) == "在屏幕上画个圆。"


def test_drawing_frame_contains_only_held_marks_on_desktop():
    desktop = Image.new("RGB", (320, 200), "#103755")
    engine = OverlayEngine((320, 200))

    def mark(y, now):
        stroke = Action(type="ink", tool="pen", color="#ff0000", width=8, points=[[10, y], [200, y]])
        assert engine.apply(stroke, ttl_ms=4000, now=now).ok

    mark(40, 1)
    engine.begin_drawing()
    assert engine.drawing_frame(desktop) is desktop
    mark(80, 2)
    view = engine.drawing_frame(desktop)
    assert view.getpixel((100, 40)) == (16, 55, 85)
    assert view.getpixel((100, 80))[0] > 200
    assert desktop.getpixel((100, 80)) == (16, 55, 85)
    mark(120, 20)
    held = engine.snapshot(now=30)["items"]
    assert len(held) == 2 and all(item["expires_at"] is None for item in held)
    engine.finish_drawing(4000, now=30)
    assert engine.drawing_frame(desktop) is desktop
    assert [it["expires_at"] for it in engine.snapshot(now=33)["items"]] == [34, 34]
    assert not engine.snapshot(now=35)["items"]


def test_finished_drawing_outlives_a_later_timeout_until_cleared():
    desktop = Image.new("RGB", (320, 200), "#103755")
    engine = OverlayEngine((320, 200))

    def mark(y):
        stroke = Action(type="ink", tool="pen", color="#ff0000", width=8, points=[[10, y], [200, y]])
        assert engine.apply(stroke, ttl_ms=4000, now=1).ok

    engine.begin_drawing()
    mark(40)
    engine.finish_drawing(None, now=2)
    assert [item["kept"] for item in engine.snapshot(now=9000)["items"]] == [True]

    # The next task sees the drawing without owning it.
    engine.begin_drawing()
    mark(120)
    assert engine.earlier_drawing() and len(engine.drawing_ids()) == 1
    view = engine.drawing_frame(desktop)
    assert view.getpixel((100, 40))[0] > 200 and view.getpixel((100, 120))[0] > 200
    # A shared capture already shows it.
    shared = desktop.copy()
    shared.info["_client_overlay_visible"] = True
    assert engine.drawing_frame(shared).getpixel((100, 40)) == (16, 55, 85)
    engine.finish_drawing(4000, now=9000)
    assert len(engine.snapshot(now=9003)["items"]) == 2
    assert [item["points"][0][1] for item in engine.snapshot(now=9005)["items"]] == [40]

    # A failed follow-up holds the same marks but cannot expire them.
    engine.finish_drawing(None)
    engine.begin_drawing()
    engine.finish_drawing(4000, now=9100)
    assert [item["expires_at"] for item in engine.snapshot(now=9999)["items"]] == [None]
    engine.clear()
    assert not engine.snapshot()["items"] and not engine.earlier_drawing()
    engine.begin_drawing()
    assert engine.drawing_frame(desktop) is desktop


@pytest.mark.parametrize("text,clears", [
    ("清除", True), ("嗯，清除。", True), ("擦掉它", True), ("清除屏幕上的画", True), ("把画都清掉吧", True),
    ("删掉这幅画", True), ("把這幅畫擦掉", True), ("Clear", True), ("please clear it", True),
    ("Remove the drawing from the screen", True), ("wipe the sketch off the screen", True),
    ("删除", False), ("把全部删掉", False), ("清除缓存", False), ("清除搜索框", False), ("擦掉太阳", False),
    ("不要画了", False), ("delete it", False), ("clear the search box", False), ("Clear my calendar", False),
])
def test_short_clear_requests(text, clears):
    assert clear_drawing_requested(text) is clears


def test_finished_drawing_stays_through_other_tasks_until_the_user_clears_it():
    async def run():
        sun = dict(type="annotate", shape="circle", x=400, y=300, radius=30, fill="#ff0000")
        cloud = dict(type="annotate", shape="circle", x=700, y=300, radius=30, fill="#0000ff")
        done = dict(type="done", text="Complete")
        model = DrawingScript(done, [sun, done], done, [cloud, done], cloud, dict(type="click", x=1, y=1), dict(type="click", x=1, y=1))
        runtime, store = CleanCapture(), Store(":memory:")
        settings = Settings(monitor="off", takeover_guard=False, local_fast_commands=False, step_delay_ms=0,
                            ui_settle=False, annotate_ttl_ms=500)
        engine = AgentEngine(settings, runtime, store, provider=model)

        def shown():
            items = runtime.overlay_snapshot()["items"]
            assert all(item["sketch"] for item in items)
            return [(item["x"], item.get("kept", False)) for item in items]

        try:
            # Without a drawing on the screen a bare "clear" belongs to the application.
            await engine.run_task("清除")
            assert len(model.frames) == 1
            assert (await engine.run_task("画一个太阳"))["status"] == "done"
            await asyncio.sleep(0.6)
            assert shown() == [(400, True)]
            await engine.run_task("What is on the desktop?")
            assert shown() == [(400, True)]
            # A follow-up still works after an unrelated task.
            assert (await engine.run_task("给刚才的太阳加上一朵云"))["status"] == "done"
            assert model.frames[-1].drawing and model.frames[-1].metadata["earlier_drawing"]
            assert shown() == [(400, True), (700, True)]
            # A failed drawing leaves nothing of its own behind.
            assert (await engine.run_task("画两朵云"))["status"] == "error"
            await asyncio.sleep(0.6)
            assert shown() == [(400, True), (700, True)]
            count = len(model.frames)
            assert (await engine.run_task("清除"))["status"] == "done"
            assert not shown() and len(model.frames) == count
        finally:
            await engine.close()
            runtime.close()
            store.close()

    asyncio.run(run())


def test_marks_on_several_targets_still_expire():
    async def run():
        marks = [dict(type="annotate", shape="circle", x=x, y=300, radius=20) for x in (400, 700)]
        runtime, store = CleanCapture(), Store(":memory:")
        model = DrawingScript([*marks, dict(type="done", text="Complete")], *([dict(type="done", text="Complete")] * 3))
        engine = AgentEngine(Settings(monitor="off", takeover_guard=False), runtime, store, provider=model)
        try:
            assert (await engine.run_task("请圈出Notes和Files图标"))["status"] == "done"
            snapshot = runtime.overlay_snapshot()
            assert len(snapshot["items"]) == 2 and snapshot["expires_at_epoch"]
            assert not any(item.get("kept") or item.get("sketch") for item in snapshot["items"])
        finally:
            await engine.close()
            runtime.close()
            store.close()

    asyncio.run(run())


def test_drawing_rules_are_shared_across_units_and_do_not_prescribe_a_subject():
    instructions = TaskScope().restrict("Draw a kite").instructions("Keep the background visible.")
    for compact in (True, False):
        prompt = drawing_instructions(instructions, compact=compact)
        assert prompt.count(DRAWING_GUIDE) == 1
        assert prompt.count(COMPACT_DRAWING_GUIDE) == int(compact)
        assert drawing_instructions(prompt, compact=compact) == prompt
        assert "paint order" in prompt and "Keep the background visible." in prompt
        assert "petal" not in prompt and "flower" not in prompt
        assert "norm1000" not in prompt and "pixels" not in prompt
    assert "anchor coordinates" in SKETCH_GUIDE and "transparent" in TARGET_GUIDE


class DrawingScript(Provider):
    def __init__(self, *outputs):
        super().__init__()
        self.outputs = iter(outputs)
        self.frames = []

    async def stream_raw(self, ctx):
        self.frames.append(ctx)
        actions = next(self.outputs)
        yield json.dumps({"actions": actions} if isinstance(actions, list) else {"action": actions})


class CleanCapture(VirtualRuntime):
    """Simulate a visibly different desktop, keeping all input virtual."""

    mode = "real"

    async def capture(self):
        return Image.new("RGB", self.size, "#10d755")


@pytest.mark.parametrize("task,targets", [("请圈出Notes和Files图标", True), ("Draw a kite", False)])
def test_current_drawing_intent_selects_one_guide_without_changing_permissions(task, targets):
    async def run():
        runtime, store = CleanCapture(), Store(":memory:")
        model = DrawingScript([
            dict(type="annotate", shape="circle", x=400, y=300, radius=20),
            dict(type="annotate", shape="circle", x=500, y=300, radius=20),
            dict(type="done", text="Marked"),
        ])
        engine = AgentEngine(Settings(monitor="off", takeover_guard=False, vision_only=True),
                             runtime, store, provider=model)
        try:
            result = await engine.run_task(task)
            assert result["status"] == "done"
            first = model.frames[0]
            assert first.drawing and first.metadata["read_only"]
            note = drawing_note(first.metadata)
            assert (TARGET_GUIDE in note) == targets
            assert (SKETCH_GUIDE in note) != targets
            assert "at most 7 marks then done" in note
        finally:
            await engine.close()
            runtime.close()
            store.close()

    asyncio.run(run())


def test_unavailable_space_is_marked_before_the_first_stroke_and_only_inside_masks():
    engine = OverlayEngine((320, 200))
    engine.begin_drawing()
    frame = Image.new("RGB", (320, 200), "white")
    box = (217, 99, 319, 200)
    frame.info["_client_masks"] = (box,)
    frame.paste((40, 40, 40), box)
    view = engine.drawing_frame(frame)
    assert len(view.crop(box).getcolors()) == 2
    assert view.getpixel((216, 190)) == view.getpixel((319, 190)) == (255, 255, 255)
    assert frame.crop(box).getcolors() == [(102 * 101, (40, 40, 40))]
    assert view.info["_client_masks"] == (box,)
    assert "diagonal" not in DRAWING_GUIDE


@pytest.mark.parametrize("case", ["sketch", "icons", "edge", "settings", "unresponsive", "cancel"])
def test_first_sketch_frame_clears_a_centered_orb_without_moving_other_windows(case):
    from openskydive.backends.real import RealRuntime, _ShellWindows

    center = (550, 310, 730, 490)
    edge = (12, 310, 192, 490)
    moved = []

    class Desktop(CleanCapture):
        orb = edge if case == "edge" else center
        input_obscured = RealRuntime.input_obscured

        def _shell_windows(self):
            if case == "settings":
                return _ShellWindows(controls=(center,))
            return _ShellWindows(hud=self.orb)

        def hud_bounds(self, *, for_input=False):
            assert not for_input
            return self._shell_windows().hud

        async def capture(self):
            frame = await super().capture()
            frame.info["_client_masks"] = self._shell_windows().masks
            for box in frame.info["_client_masks"]:
                frame.paste((40, 40, 40), box)
            return frame

    async def run():
        model = DrawingScript([
            dict(type="annotate", shape="circle", x=640 if case == "sketch" else 350, y=400, radius=45),
            dict(type="done", text="Marked"),
        ])
        runtime, store = Desktop(), Store(":memory:")
        runtime.capture = AsyncMock(wraps=runtime.capture)
        runtime.execute = AsyncMock(wraps=runtime.execute)

        async def receive(event):
            if event["type"] == "hud_dodge":
                assert not model.frames
                moved.append(event["data"])
                if case == "cancel":
                    engine._cancel.set()
                elif case == "sketch":
                    runtime.orb = edge

        settings = Settings(monitor="off", takeover_guard=False, local_fast_commands=False,
                            step_delay_ms=0, ui_settle=False, vision_only=True)
        engine = AgentEngine(settings, runtime, store, provider=model, broadcaster=receive)
        try:
            task = "Highlight both icons" if case == "icons" else "Draw a circle"
            result = await asyncio.wait_for(engine.run_task(task), HANG_S)
            assert moved == ([{"x": 640, "y": 400}] if case in {"sketch", "cancel", "unresponsive"} else [])
            if case == "cancel":
                assert not model.frames and result["status"] != "done"
                runtime.capture.assert_not_awaited()
                runtime.execute.assert_not_awaited()
                return
            assert result["status"] == "done" and len(model.frames) == 1
            assert "gray diagonal stripes" in model.frames[0].instructions
            assert len(runtime.execute.await_args_list) == 1
            visible = model.frames[0].screen.getpixel((640, 400)) == (16, 215, 85)
            assert visible == (case in {"sketch", "edge"})
            events = result["events"]
            obs, = [e["data"] for e in events if e["type"] == "observation"]
            check, = [e["data"] for e in events if e["type"] == "drawing_checked"]
            assert obs["obs_seq"] == check["obs_seq"] and obs["revision"] == check["revision"]
            for data, count in [(obs, 0), (check, 1)]:
                stats = data["drawing_stats"]
                assert stats["capture_ms"] >= stats["projection_ms"] >= 0
                assert stats == {
                    "capture_ms": stats["capture_ms"], "projection_ms": stats["projection_ms"],
                    "held_marks": count, "mask_count": 1, "center_masked": not visible,
                    "shared_overlay": False,
                }
            assert "drawing_stats" not in model.frames[0].metadata
        finally:
            await engine.close()
            runtime.close()
            store.close()

    asyncio.run(run())


@pytest.mark.parametrize("movable", [True, False])
def test_covered_marks_reobserve_without_drawing_over_a_client_control(movable):
    from openskydive.backends.real import RealRuntime, _ShellWindows

    class Covered(CleanCapture):
        blocked = (350, 250, 450, 350)
        input_obscured = RealRuntime.input_obscured

        def _shell_windows(self):
            return _ShellWindows(hud=self.blocked if movable else None,
                                 controls=() if movable else (self.blocked,))

        def hud_bounds(self, *, for_input=False):
            assert not for_input
            return self._shell_windows().hud

        async def capture(self):
            img = await super().capture()
            img.info["_client_masks"] = self._shell_windows().masks
            img.paste((40, 40, 40), self.blocked)
            return img

    async def run():
        first = dict(type="annotate", shape="ellipse", x=320, y=255, to_x=480, to_y=345, rotation_degrees=33)
        retry = first if movable else dict(first, x=520, to_x=680)
        model = DrawingScript(first, retry, dict(type="done", text="Finished"))
        runtime, store = Covered(), Store(":memory:")
        runtime.execute = AsyncMock(wraps=runtime.execute)
        dodges = []

        async def on_event(event):
            if event["type"] == "hud_dodge":
                assert movable
                dodges.append(event["data"])
                runtime.blocked = (0, 0, 100, 100)

        settings = Settings(monitor="off", takeover_guard=False, local_fast_commands=False,
                            step_delay_ms=0, ui_settle=False, vision_only=True)
        engine = AgentEngine(settings, runtime, store, provider=model, broadcaster=on_event)
        try:
            result = await engine.run_task("Draw an ellipse")
            assert result["status"] == "done", [e for e in result["events"] if e["type"] == "error"]
            assert runtime.execute.await_count == 1
            assert runtime.execute.await_args.args[0].x == retry["x"]
            assert len(model.frames) == 3
            assert model.frames[1].metadata["drawing_marks"] == 0
            if movable:
                assert dodges == [{"x": 400, "y": 300}]
                assert model.frames[1].screen.getpixel((400, 300)) == (16, 215, 85)
            else:
                assert not dodges
                assert model.frames[1].metadata["drawing_feedback"] == "obscured_mark"
        finally:
            await engine.close()
            runtime.close()
            store.close()

    asyncio.run(run())


def test_capture_failure_reaches_neither_the_turn_provider_nor_action_dispatch():
    from openskydive.backends.windows_capture import CaptureUnavailable

    async def run():
        runtime, store, model = CleanCapture(), Store(":memory:"), DrawingScript()
        runtime.capture = AsyncMock(side_effect=CaptureUnavailable())
        runtime.execute = AsyncMock(wraps=runtime.execute)
        engine = AgentEngine(Settings(monitor="off", takeover_guard=False), runtime, store, provider=model)
        try:
            result = await engine.run_task("Draw a red circle")
            assert result["status"] == "error" and not model.frames
            assert [e["data"]["code"] for e in result["events"] if e["type"] == "error"] == ["capture_unavailable"]
            runtime.execute.assert_not_awaited()
        finally:
            await engine.close()
            runtime.close()
            store.close()

    asyncio.run(run())


def test_isolated_turn_frames_show_the_live_desktop_under_controls_and_translucent_marks():
    class Isolated(CleanCapture):
        async def capture(self):
            frame = Image.new("RGB", self.size, "blue" if model.frames else "white")
            frame.info["_client_obstructions"] = ((0, 0, 64, 64),)
            return frame

    async def run():
        runtime, store = Isolated(), Store(":memory:")
        engine = AgentEngine(Settings(monitor="off", takeover_guard=False, step_delay_ms=0),
                             runtime, store, provider=model)
        try:
            result = await engine.run_task("Draw a translucent red circle")
            assert result["status"] == "done"
            first, second = model.frames
            assert "diagonal stripes" not in first.instructions
            assert first.screen.getpixel((4, 4)) == (255, 255, 255)
            assert second.screen.getpixel((4, 4)) == (0, 0, 255)
            assert second.screen.getpixel((400, 300)) == (128, 0, 127)
            assert second.screen.info["_client_obstructions"] == ((0, 0, 64, 64),)
            stats = [event["data"]["drawing_stats"] for event in result["events"] if event["type"] == "observation"]
            assert [s["held_marks"] for s in stats] == [0, 1]
            assert not any(s["shared_overlay"] or s["mask_count"] for s in stats)
        finally:
            await engine.close()
            runtime.close()
            store.close()

    model = DrawingScript(dict(type="annotate", shape="circle", x=400, y=300, radius=45, fill="#ff000080"),
                          dict(type="done", text="Complete"))
    asyncio.run(run())


def test_shared_overlay_reconstructs_missing_and_partly_present_marks_after_a_tray_switch():
    class RemoteCapture(CleanCapture):
        async def capture(self):
            frame = await super().capture()
            if len(model.frames) in {1, 2}:
                frame.info["_client_overlay_visible"] = True
                # The first scanout still shows neither wheel. On the second
                # scanout the first wheel is present and the next one is late.
                if len(model.frames) == 2:
                    frame.putpixel((400, 300), model.frames[1].screen.getpixel((400, 300)))
                frame.putpixel((40, 20), (0, len(model.frames), 0))
            return frame

    async def run():
        runtime, store = RemoteCapture(), Store(":memory:")
        engine = AgentEngine(Settings(monitor="off", takeover_guard=False, step_delay_ms=0),
                             runtime, store, provider=model)
        try:
            result = await engine.run_task("Draw three circles")
            assert result["status"] == "done"
            stats = [e["data"]["drawing_stats"] for e in result["events"] if e["type"] == "observation"]
            assert [s["shared_overlay"] for s in stats] == [False, True, True, False]
            assert [s["held_marks"] for s in stats] == [0, 1, 2, 3]
            for i, turn in enumerate(model.frames[1:], 1):
                assert turn.screen.getpixel((400, 300)) == (255, 0, 0)
                if i < 3:
                    assert turn.screen.getpixel((40, 20)) == (0, i, 0)
                if i >= 2:
                    assert turn.screen.getpixel((500, 300)) == (255, 0, 0)
            assert engine.session.drawing_background is None
        finally:
            await engine.close()
            runtime.close()
            store.close()

    mark = dict(type="annotate", shape="circle", x=400, y=300, radius=30, fill="#ff0000")
    model = DrawingScript(mark, dict(mark, x=500), dict(mark, x=600), dict(type="done", text="Complete"))
    asyncio.run(run())


def test_shared_feedback_blends_once_preserves_masks_and_uses_fresh_unpainted_pixels():
    engine = OverlayEngine((320, 200), render_style="classic")
    engine.begin_drawing()
    assert engine.apply(Action(type="annotate", shape="circle", x=120, y=90, radius=50,
                               fill="#ff000080"), ttl_ms=4000).ok
    before = Image.new("RGB", (320, 200), "white")
    captured = engine.drawing_frame(before)
    once = captured.getpixel((120, 90))
    assert once == (255, 127, 127)
    captured.info["_client_overlay_visible"] = True
    captured.info["_client_masks"] = ((130, 70, 165, 100),)
    captured.paste((40, 40, 40), (130, 70, 165, 100))
    captured.putpixel((74, 44), (11, 22, 33))  # inside the bounding box, outside the ink
    captured.putpixel((118, 90), (255, 255, 255))  # a missing pixel
    view = engine.drawing_frame(captured, reference=before)
    assert view.getpixel((120, 90)) == view.getpixel((118, 90)) == once
    # Only the two gray hatch shades may be visible underneath the translucent red.
    shades = view.crop((131, 73, 150, 96)).getcolors()
    assert {rgb for _, rgb in shades} == {(148, 20, 20), (167, 39, 39)}
    assert view.getpixel((74, 44)) == (11, 22, 33)
    assert view.info["_client_masks"] == captured.info["_client_masks"]
    assert captured.getpixel((118, 90)) == before.getpixel((118, 90)) == (255, 255, 255)


def test_drawing_allows_equivalent_ellipses_and_repainting_and_resumes():
    async def run():
        center = dict(type="annotate", shape="circle", x=400, y=300, radius=30, fill="#0000ff")
        outer = dict(type="annotate", shape="ellipse", x=310, y=210, to_x=490, to_y=390, fill="#ff0000")
        done = dict(type="done", text="Complete")
        model = DrawingScript([center, outer], dict(outer, rotation_degrees=45), center, done,
                              dict(outer, x=530, to_x=590), done, center, done)
        runtime, store = CleanCapture(), Store(":memory:")
        runtime.execute = AsyncMock(wraps=runtime.execute)
        settings = Settings(monitor="off", takeover_guard=False, local_fast_commands=False,
                            step_delay_ms=0, ui_settle=False, annotate_ttl_ms=30000)
        engine = AgentEngine(settings, runtime, store, provider=model)
        try:
            result = await engine.run_task("在桌面画一朵向日葵")
            assert result["status"] == "done", [e["data"] for e in result["events"] if e["type"] == "error"]
            assert runtime.execute.await_count == 4
            assert [frame.metadata["drawing_marks"] for frame in model.frames] == [0, 2, 3, 4]
            assert not any(frame.metadata.get("drawing_feedback") for frame in model.frames)
            assert model.frames[2].screen.getpixel((400, 300)) == (255, 0, 0)
            assert model.frames[3].screen.getpixel((400, 300)) == (0, 0, 255)
            assert (await engine.run_task("给刚才的花加两片叶子"))["status"] == "done"
            assert model.frames[4].drawing and model.frames[4].screen.getpixel((400, 300)) == (0, 0, 255)
            assert (await engine.run_task("Draw a new picture"))["status"] == "done"
            # The finished flower is still on the screen, so the next drawing can avoid it.
            assert model.frames[6].metadata["earlier_drawing"] and not model.frames[4].metadata.get("earlier_drawing")
            assert model.frames[6].screen.getpixel((400, 300)) == (0, 0, 255)
        finally:
            await engine.close()
            runtime.close()
            store.close()

    asyncio.run(run())


@pytest.mark.parametrize("case", ["opaque", "transparent", "front", "partial", "budget", "targets"])
def test_layering_preserves_paint_order_and_checks_delivery_without_forcing_redraw(case):
    async def run():
        center = dict(type="annotate", shape="circle", x=400, y=300, radius=55, fill="#522211")
        left = dict(type="annotate", shape="ellipse", x=280, y=230, to_x=400, to_y=370,
                    fill="#ffd54f60" if case == "transparent" else "#ffd54f")
        right = dict(left, x=400, to_x=520)
        done = dict(type="done", text="Finished")
        marks = [left, right, center] if case == "front" else [center, left, right]
        if case == "partial":
            marks.pop()
        model = DrawingScript([*marks, done])
        runtime, store = CleanCapture(), Store(":memory:")
        runtime.execute = AsyncMock(wraps=runtime.execute)
        settings = Settings(monitor="off", takeover_guard=False, local_fast_commands=False,
                            max_steps=4 if case == "budget" else 9, step_delay_ms=0, ui_settle=False)
        engine = AgentEngine(settings, runtime, store, provider=model)
        try:
            result = await engine.run_task("请圈出Notes和Files图标" if case == "targets" else "Draw an emblem")
            assert result["status"] == "done", [e["data"] for e in result["events"] if e["type"] == "error"]
            assert len(model.frames) == 1
            assert not any(e["type"] == "reobserve" for e in result["events"])
            checks = [e["data"]["marks"] for e in result["events"] if e["type"] == "drawing_checked"]
            assert checks == [len(marks)]
            calls = [call.args[0] for call in runtime.execute.await_args_list]
            assert [a.to_dict() for a in calls] == marks
        finally:
            await engine.close()
            runtime.close()
            store.close()

    asyncio.run(run())


def test_similar_paths_and_exact_retracing_are_delivered_without_advice():
    async def run():
        first = dict(type="annotate", shape="polyline",
                     points=[[100, 500], [100, 320], [10, 210], [100, 60], [200, 200], [110, 300], [100, 500]])
        second = dict(first, points=[[100, 500], [100, 320], [30, 180], [100, 65], [180, 200], [100, 300]])
        model = DrawingScript(first, second, dict(first, points=list(reversed(first["points"]))),
                              dict(type="done", text="Finished"))
        runtime, store = CleanCapture(), Store(":memory:")
        runtime.execute = AsyncMock(wraps=runtime.execute)
        engine = AgentEngine(Settings(monitor="off", takeover_guard=False, step_delay_ms=0), runtime, store, provider=model)
        try:
            result = await engine.run_task("Draw two outlines")
            assert result["status"] == "done" and runtime.execute.await_count == 3
            assert not any(ctx.metadata.get("drawing_feedback") for ctx in model.frames)
            assert runtime.execute.await_args.args[0].points == list(reversed(first["points"]))
        finally:
            await engine.close()
            runtime.close()
            store.close()

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["ink", "shape", "polyline"])
def test_repainting_does_not_truncate_a_valid_batch(kind):
    async def run():
        points = [[60, 140], [200, 140]]
        mark = {
            "ink": dict(type="ink", tool="pen", points=points),
            "shape": dict(type="annotate", shape="ellipse", x=60, y=120, to_x=200, to_y=160),
            "polyline": dict(type="annotate", shape="polyline", points=points),
        }[kind]
        repaint = dict(mark, color="#aa5533", width=7)
        if kind == "ink":
            repaint.update(tool="pen7", points=points[::-1])
        if kind == "polyline":
            repaint["points"] = [*points, points[0]]
        if kind == "shape":
            repaint.update(fill="#223344", rotation_degrees=180)
        tail = dict(type="annotate", shape="line", x=50, y=300, to_x=220, to_y=300)
        marks = [mark, mark, mark, mark, repaint, repaint, tail]
        model = DrawingScript([*marks, dict(type="done", text="Finished")])
        runtime, store = CleanCapture(), Store(":memory:")
        runtime.execute = AsyncMock(wraps=runtime.execute)
        settings = Settings(monitor="off", takeover_guard=False, max_steps=8, step_delay_ms=0, ui_settle=False)
        assert settings.active_loop_guard
        engine = AgentEngine(settings, runtime, store, provider=model)
        try:
            result = await engine.run_task("Draw a layered sketch")
            assert result["status"] == "done" and len(model.frames) == 1
            assert [call.args[0].to_dict() for call in runtime.execute.await_args_list] == marks
            assert not any(e["type"] in {"loop_guard", "reobserve"} for e in result["events"])
            checks = [e["data"]["drawing_stats"] for e in result["events"] if e["type"] == "drawing_checked"]
            assert [check["held_marks"] for check in checks] == [7]
        finally:
            await engine.close()
            runtime.close()
            store.close()

    asyncio.run(run())


def test_repeated_strokes_across_observations_still_consume_steps():
    async def run():
        mark = {"type": "ink", "tool": "pen", "points": [[10, 20], [30, 40]]}
        model = DrawingScript(*([mark] * 5))
        runtime, store = VirtualRuntime(), Store(":memory:")
        runtime.execute = AsyncMock(wraps=runtime.execute)
        settings = Settings(monitor="off", local_fast_commands=False, step_delay_ms=0, ui_settle=False, max_steps=5)
        engine = AgentEngine(settings, runtime, store, provider=model)
        try:
            result = await asyncio.wait_for(engine.run_task("Draw a sketch"), HANG_S)
            assert result["status"] != "done"
            assert runtime.execute.await_count == len(model.frames) == settings.max_steps
            assert [f.metadata["drawing_action_limit"] for f in model.frames] == [5, 4, 3, 2, 1]
            assert not any(e["type"] in {"loop_guard", "reobserve"} for e in result["events"])
            assert runtime.overlay_snapshot()["expires_at_epoch"]
        finally:
            await engine.close()
            store.close()
            runtime.close()

    asyncio.run(run())


@pytest.mark.parametrize("tail", [
    {"type": "done", "text": "too early"}, {"type": "ask", "text": "Which one?"},
    {"type": "click", "x": 10, "y": 10},
    {"type": "ink", "tool": "eraser", "points": [[100, 100], [200, 200]]},
    {"type": "clear"}, {"type": "canvas", "op": "clear"},
])
def test_mixed_group_never_displays_a_prefix(tail):
    async def run():
        mark = dict(type="annotate", shape="circle", x=400, y=300, radius=30)
        runtime, store = CleanCapture(), Store(":memory:")
        runtime.execute = AsyncMock(wraps=runtime.execute)
        group = [mark, tail, mark] if tail["type"] == "done" else [mark, tail]
        model = DrawingScript(group, group)
        engine = AgentEngine(Settings(monitor="off", takeover_guard=False), runtime, store, provider=model)
        try:
            result = await engine.run_task("Draw two shapes")
            assert result["status"] == "error"
            runtime.execute.assert_not_awaited()
        finally:
            await engine.close()
            runtime.close()
            store.close()

    asyncio.run(run())


@pytest.mark.parametrize("count,budget", [(9, 30), (4, 3)])
def test_over_limit_group_does_not_draw_a_partial_prefix(count, budget):
    async def run():
        marks = [dict(type="annotate", shape="circle", x=80 + i * 80, y=300, radius=25) for i in range(count)]
        runtime, store = CleanCapture(), Store(":memory:")
        runtime.execute = AsyncMock(wraps=runtime.execute)
        model = DrawingScript(marks, marks)
        engine = AgentEngine(Settings(monitor="off", takeover_guard=False, max_steps=budget),
                             runtime, store, provider=model)
        try:
            result = await engine.run_task("Draw several circles")
            assert result["status"] == "error"
            assert model.frames[0].metadata["drawing_action_limit"] == min(8, budget)
            runtime.execute.assert_not_awaited()
        finally:
            await engine.close()
            runtime.close()
            store.close()

    asyncio.run(run())


def test_correction_during_drawing_group_discards_remaining_marks():
    async def run():
        first = dict(type="annotate", shape="circle", x=400, y=300, radius=30, fill="#0000ff")
        model = DrawingScript([first, dict(first, x=600), dict(type="done", text="Stale")],
                              dict(type="done", text="Finished"))
        runtime, store = CleanCapture(), Store(":memory:")
        runtime.execute = AsyncMock(wraps=runtime.execute)
        engine = AgentEngine(Settings(monitor="off", takeover_guard=False), runtime, store, provider=model)

        async def correct(event):
            if event["type"] == "overlay_action":
                await engine.send_message("只保留第一个圆")

        engine.broadcaster = correct
        try:
            result = await asyncio.wait_for(engine.run_task("画两个圆"), HANG_S)
            assert result["status"] == "done"
            runtime.execute.assert_awaited_once()
            assert model.frames[1].corrections
            assert not any(event["type"] == "drawing_checked" for event in result["events"])
            assert model.frames[1].screen.getpixel((600, 300)) == (16, 215, 85)
        finally:
            await engine.close()
            runtime.close()
            store.close()

    asyncio.run(run())


def test_clear_annotation_command_cancels_pending_marks_and_stays_local():
    async def run():
        mark = dict(type="annotate", shape="circle", x=200, y=200, radius=40)
        model = DrawingScript([mark, dict(mark, x=600)])
        runtime, store = CleanCapture(), Store(":memory:")
        runtime.capture = AsyncMock(wraps=runtime.capture)
        runtime.execute = AsyncMock(wraps=runtime.execute)
        engine = AgentEngine(Settings(monitor="off", takeover_guard=False), runtime, store, provider=model)

        async def clear(event):
            if event["type"] == "overlay_action":
                await engine.send_message("清除标注", source="voice")

        engine.broadcaster = clear
        try:
            result = await asyncio.wait_for(engine.run_task("画两个圆"), HANG_S)
            assert result["status"] == "stopped" and not engine.status()["drawing"]
            runtime.execute.assert_awaited_once()
            assert not runtime.overlay_snapshot()["items"]
            runtime.desktop.overlay.apply(Action(**mark))
            assert runtime.overlay_snapshot()["items"]
            assert (await engine.run_task("Clear all annotations"))["status"] == "done"
            assert not runtime.overlay_snapshot()["items"]
            runtime.capture.assert_awaited_once()
        finally:
            await engine.close()
            runtime.close()
            store.close()

    asyncio.run(run())


def test_drawing_rejects_an_inconsistent_overlay_without_desktop_fallback():
    async def run():
        runtime, store = CleanCapture(), Store(":memory:")
        runtime.desktop.overlay = OverlayEngine((320, 200))
        runtime.capture = AsyncMock(wraps=runtime.capture)
        runtime.execute = AsyncMock(wraps=runtime.execute)
        engine = AgentEngine(Settings(provider="mock", monitor="off", takeover_guard=False), runtime, store)
        try:
            result = await asyncio.wait_for(engine.run_task("Draw a sunflower"), HANG_S)
            assert result["status"] == "error"
            assert any(e["data"].get("code") == "display_unavailable" for e in result["events"])
            runtime.capture.assert_not_awaited()
            runtime.execute.assert_not_awaited()
        finally:
            await engine.close()
            store.close()
            runtime.close()

    asyncio.run(run())


class MovingForeground(CleanCapture):
    def __init__(self):
        super().__init__()
        self.foreground = (1, 111)

    def foreground_window_id(self):
        return self.foreground


class RefuseThenDraw(Provider):
    def __init__(self, runtime, mark):
        super().__init__()
        self.runtime = runtime
        self.mark = mark
        self.frames = []

    async def stream_raw(self, ctx):
        self.frames.append(ctx)
        if len(self.frames) == 1:
            self.runtime.foreground = (2, 222)
            raise ActionEnvelopeError("syntax")
        yield json.dumps({"actions": [self.mark, {"type": "done", "text": "Finished"}]})


def test_sketch_retry_reobserves_after_foreground_change():
    async def run():
        runtime = MovingForeground()
        mark = {"type": "ink", "tool": "pen", "points": [[100, 100], [200, 200]]}
        model = RefuseThenDraw(runtime, mark)
        runtime.execute = AsyncMock(wraps=runtime.execute)
        engine = AgentEngine(Settings(monitor="off", takeover_guard=False, local_fast_commands=False,
                                      step_delay_ms=0, ui_settle=False), runtime, Store(":memory:"),
                             provider=model)
        try:
            result = await asyncio.wait_for(engine.run_task("Draw a flower"), HANG_S)
            assert result["status"] == "done", [e["data"] for e in result["events"] if e["type"] == "error"]
            assert len(model.frames) == 2 and model.frames[1].drawing
            assert any(e["type"] == "reobserve" and e["data"]["reason"] == "invalid_envelope"
                       for e in result["events"])
            assert runtime.execute.await_args_list[0].args[0].to_dict() == mark
            assert runtime.foreground == (2, 222)
        finally:
            await engine.close()
            runtime.close()

    asyncio.run(run())


def test_control_marks_report_foreground_change_not_a_display_failure():
    async def run():
        runtime = MovingForeground()
        mark = {"type": "annotate", "shape": "circle", "x": 350, "y": 300, "radius": 20}
        model = RefuseThenDraw(runtime, mark)
        runtime.execute = AsyncMock(wraps=runtime.execute)
        engine = AgentEngine(Settings(monitor="off", takeover_guard=False, local_fast_commands=False,
                                      step_delay_ms=0, ui_settle=False), runtime, Store(":memory:"),
                             provider=model)
        try:
            result = await asyncio.wait_for(engine.run_task("请圈出Notes和Files图标"), HANG_S)
            assert result["status"] == "error"
            error, = [e["data"] for e in result["events"] if e["type"] == "error"]
            assert (error.get("code"), error.get("cause")) == ("control_changed", "foreground_changed")
            runtime.execute.assert_not_awaited()
        finally:
            await engine.close()
            runtime.close()

    asyncio.run(run())


def test_direct_tool_capacity_does_not_change_the_negotiated_group_size():
    meta = dict(drawing=True, read_only=True, drawing_action_limit=8)
    assert "at most 12 commands" in drawing_note(meta, tool_capacity=12)
    assert "at most 11 marks then done" in drawing_note(meta, tool_capacity=12)
    assert drawing_action_limit(meta) == 8
    assert "at most 8 commands" in drawing_note(meta)


@pytest.mark.parametrize("reason,short", [
    ("drawing_limit", False), ("invalid_step", False), ("syntax", False),
    ("truncated", True), ("untrusted_hint", True), (["syntax"], True),
])
def test_drawing_repair_never_raises_the_profile_limit_or_echoes_a_hint(reason, short):
    meta = dict(drawing=True, read_only=True, retry_envelope=True, drawing_rejection=reason,
                drawing_action_limit=5)
    assert drawing_action_limit(meta, 3) == (1 if short else 3)
    assert drawing_point_limit(meta) == (8 if short else 24)
    assert "untrusted_hint" not in drawing_note(meta)
    assert ("one short action" in drawing_note(meta)) == short
    assert drawing_action_limit(dict(meta, drawing=False)) == 1
    truncated = dict(meta, retry_truncated=True)
    assert drawing_action_limit(truncated, 3) == 3
    assert drawing_action_limit(truncated) == 5
    assert drawing_point_limit(truncated) == 24
    assert "token limit" in drawing_note(truncated) and "one short action" not in drawing_note(truncated)
    assert drawing_action_limit(dict(truncated, drawing=False)) == 1


@pytest.mark.parametrize("mark", [
    dict(type="annotate", shape="circle", x=40, y=80, radius=20.0),
    dict(type="ink", tool="pen", points=[[10, 10], [40.0, 20]]),
])
def test_single_pixel_response_rejects_decimal_geometry_with_a_bounded_hint(mark):
    from openskydive.providers.openai_compat import _decode_json_object, _decode_json_schema

    task = "Draw a small emblem"
    ctx = PlanContext(task, 1, Image.new("RGB", (800, 600)), (800, 600),
                      metadata=TaskScope().restrict(task).metadata())
    raw = json.dumps({"action": mark})
    for decode, options in [(_decode_json_object, {}), (_decode_json_object, {"tool_reply": True}),
                            (_decode_json_schema, {})]:
        with pytest.raises(ActionEnvelopeError) as failure:
            decode(raw, ctx, **options)
        assert failure.value.reason == "drawing_bounds"


@pytest.mark.parametrize("fmt", ["compact", "json_object", "json_schema", "tools"])
@pytest.mark.parametrize("fault", ["bounds", "decimal_radius"])
def test_invalid_pixel_mark_retries_the_missing_group_with_fresh_receipts(fmt, fault):
    async def run():
        calls = []

        async def reply(request):
            payload = await request.json()
            calls.append(payload)
            n = len(calls)
            # Commit a base, reject a complete response with an invalid tail, then finish.
            xs = {1: [100], 2: [200, 5000 if fault == "bounds" else 250], 3: [300, 400]}[n]
            marks = [dict(type="annotate", shape="circle", x=x, y=300, radius=20) for x in xs]
            if n == 2 and fault == "decimal_radius":
                marks[-1]["radius"] = 20.0
            lines = [f"circle {m['x']} 300 {m['radius']}" for m in marks]
            if n == 3:
                marks.append(dict(type="done", text="Finished"))
                lines.append("done Finished")
            content = "\n".join(lines) if fmt == "compact" else json.dumps({"actions": marks})
            message, finish = {"content": content}, "stop"
            if fmt == "tools":
                message = {"tool_calls": [{
                    "type": "function", "id": f"call_{n}", "index": 0,
                    "function": {"name": "draw", "arguments": json.dumps({"actions": marks})},
                }]}
                finish = "tool_calls"
            return web.json_response({"choices": [{"index": 0, "message": message, "finish_reason": finish}]})

        app = web.Application()
        app.router.add_post("/v1/chat/completions", reply)
        async with TestServer(app) as http:
            settings = Settings(
                provider="openai", base_url=str(http.make_url("/v1")), api_key="local", model="synthetic",
                monitor="off", vision_only=True, openai_tool_calling=fmt == "tools", max_steps=5,
                openai_json_format="pixel" if fmt == "tools" else fmt,
                local_fast_commands=False, step_delay_ms=0, ui_settle=False, takeover_guard=False,
            )
            runtime, store = CleanCapture(), Store(":memory:")
            runtime.execute = AsyncMock(wraps=runtime.execute)
            engine = AgentEngine(settings, runtime, store)
            try:
                result = await asyncio.wait_for(engine.run_task("Draw three rings"), HANG_S)
                assert result["status"] == "done", [e["data"] for e in result["events"] if e["type"] == "error"]
                assert len(calls) == 3
                assert [call.args[0].x for call in runtime.execute.await_args_list] == [100, 300, 400]
                compact_parse_error = fmt == "compact" and fault == "decimal_radius"
                reason = "invalid_step" if compact_parse_error else "drawing_bounds"
                assert [e["data"]["reason"] for e in result["events"] if e["type"] == "model_format"] == [reason]
                prompt = str(calls[-1]["messages"])
                hint = "integer point pairs and radius" if compact_parse_error else "out of bounds"
                assert hint in prompt and "at most 3 commands" in prompt
                assert "radius as integers without decimal points" in str(calls[0]["messages"])
                assert "Completed 1 drawing action" in prompt
                assert "circle 100 300 20" in prompt
                assert "ONLY ONE valid compact" not in prompt and "one short action" not in prompt
                assert "return only one valid JSON" not in prompt
                assert prompt.count("data:image/") == 1
            finally:
                await engine.close()
                store.close()
                runtime.close()

    asyncio.run(run())


def test_flash_drawing_uses_fast_first_turn_and_increases_the_retry_budget_offline():
    from openskydive.providers.openai_compat import OpenAICompatProvider

    config = dict(model="deepseek-flash", base_url="https://api.deepseek.com/v1", json_format="compact")
    model = OpenAICompatProvider(**config)
    task = "画一朵花。"
    ctx = PlanContext(task, 1, Image.new("RGB", (1920, 1080)), (3840, 2160),
                      metadata=TaskScope().restrict(task).metadata())
    tool_messages = OpenAICompatProvider(**config, tool_calling=True)._build_tool_messages(ctx)
    assert "only plain text" not in str(tool_messages[-1]["content"][0])
    first = model._direct_compact_payload(ctx)[0]
    assert first["max_tokens"] == 2048 and first["thinking"]["type"] == "disabled"
    assert "1920x1080" in str(first["messages"][-1]["content"][0])
    ctx.step += 1
    assert model._direct_compact_payload(ctx)[0]["max_tokens"] == 2048
    ctx.metadata.update(retry_envelope=True, retry_truncated=True)
    retry = model._direct_compact_payload(ctx)[0]
    assert retry["max_tokens"] == 3072 and retry["thinking"]["type"] == "disabled"
    capped = OpenAICompatProvider(**config, max_tokens=768)
    assert capped._direct_compact_payload(ctx)[0]["max_tokens"] == 768
    ctx.metadata.clear()
    ctx.task = "Show the current time"
    assert model._direct_compact_payload(ctx)[0]["max_tokens"] == 512


@pytest.mark.parametrize("format", ["compact", "json_object", "json_schema", "pixel", "tools"])
def test_flash_sketches_keep_only_current_image_without_thinking_even_after_corrections(format):
    from openskydive.providers.openai_compat import OpenAICompatProvider

    task = "Draw a small diagram"
    ctx = PlanContext(task, 2, Image.new("RGB", (1600, 900), "white"), (1600, 900),
                      metadata=TaskScope().restrict(task).metadata(), corrections=["Change to blue"],
                      prev_screen=Image.new("RGB", (1600, 900), "black"))

    def payload(base):
        provider = OpenAICompatProvider(base_url=base, model="deepseek-flash",
                                         json_format="pixel" if format == "tools" else format,
                                         tool_calling=format == "tools")
        if format == "tools":
            return provider._tool_payload(provider._build_tool_messages(ctx),
                                          thinking_enabled=provider._should_escalate_thinking(ctx))
        return provider._payload(ctx)

    fast = payload("https://api.deepseek.com/v1")
    assert fast["thinking"] == {"type": "disabled"} and "reasoning_effort" not in fast
    assert "Change to blue" in str(fast["messages"])
    assert str(fast["messages"]).count("data:image/jpeg") == 1
    assert "PREVIOUS observation" not in str(fast["messages"])
    assert "thinking" not in payload("https://api.deepseek.com.invalid/v1")


def test_flash_gateway_uses_fast_drawing_only_on_the_selected_official_endpoint():
    from types import SimpleNamespace
    from openskydive.gateway import DeepSeekRealtimeSimAdapter, SessionConfig, TurnRequest
    from openskydive.protocol import encode_frame_message, validate_frame_message

    async def check(base, drawing):
        adapter = DeepSeekRealtimeSimAdapter(base_url=base, model="deepseek-flash", api_key="test")
        session = await adapter.open(SessionConfig(session_id="s", task="Draw a diagram"))
        msg, _ = encode_frame_message(Image.new("RGB", (800, 600)), session_id="s", frame_seq=1,
                                      screen_size=(800, 600))
        frame = validate_frame_message(msg, expected_session_id="s")
        request = TurnRequest("s", "t", 1, 1, frame, metadata={"drawing": drawing})
        calls = []

        def post(url, **kwargs):
            calls.append(kwargs["json"])
            response = AsyncMock()
            response.__aenter__.return_value = SimpleNamespace(status=403)
            return response

        session._ensure_http = AsyncMock(return_value=SimpleNamespace(post=post))
        try:
            assert [e.kind async for e in session.infer(request)] == ["error"]
        finally:
            await session.close()
        return calls[0]

    official = "https://api.deepseek.com/v1"
    assert asyncio.run(check(official, True))["thinking"] == {"type": "disabled"}
    assert "thinking" not in asyncio.run(check(official, False))
    assert "thinking" not in asyncio.run(check("https://example.invalid/v1", True))


def test_tool_conversation_drops_images_across_view_changes():
    from openskydive.providers.openai_compat import OpenAICompatProvider

    provider = OpenAICompatProvider(model="deepseek-flash", base_url="https://api.deepseek.com/v1",
                                    tool_calling=True)
    for step, drawing in enumerate((False, True, False), start=1):
        screen = Image.new("RGB", (400, 300), "white" if drawing else "blue")
        ctx = PlanContext("Help me", step, screen, screen.size, metadata={"read_only": True, "drawing": drawing})
        messages = provider._build_tool_messages(ctx)
        assert (DRAWING_GUIDE in messages[0]["content"]) == drawing
        images = [part for msg in messages if isinstance(msg["content"], list)
                  for part in msg["content"] if part["type"] == "image_url"]
        assert len(images) == 1


@pytest.mark.parametrize("format", ["compact", "json_object", "json_schema", "pixel", "tools"])
def test_direct_drawing_retries_and_checks_the_latest_image(format):
    async def run():
        calls, pixels = [], []

        async def reply(request):
            payload = await request.json()
            calls.append(payload)
            step = len(calls)
            images = [
                part["image_url"]["url"] for msg in payload["messages"] if isinstance(msg["content"], list)
                for part in msg["content"] if part["type"] == "image_url"
            ]
            assert len(images) == 1
            with Image.open(BytesIO(base64.b64decode(images[0].split(",", 1)[1]))) as shot:
                assert shot.size == (1280, 800)
                pixels.append([shot.getpixel((300, y))[1] for y in (100, 200)])
            y = 200 if step == 4 else 100
            points = [[500, y], [100, y]] if step == 3 else [[100, y], [500, y]]
            pen = "pen7" if step == 3 else "pen"
            if format == "compact":
                content = f"{pen} color=#ff0000 width=8 " + " ".join(f"{x},{y}" for x, y in points)
                if step >= 5:
                    content = "done Finished"
            else:
                action = {"type": "ink", "tool": pen, "color": "#ff0000", "width": 8, "points": points}
                if step >= 5:
                    action = {"type": "done", "text": "Finished"}
                content = json.dumps({"action": action})
            message = {"content": content}
            reason = "stop"
            if format == "tools":
                message = {"tool_calls": [{
                    "type": "function", "id": f"call_{step}", "index": 0,
                    "function": {"name": "draw", "arguments": json.dumps({"actions": [action]})},
                }]}
                reason = "tool_calls"
            return web.json_response({"choices": [{
                "index": 0, "message": message, "finish_reason": "length" if step == 1 else reason,
            }]})

        model = web.Application()
        model.router.add_post("/v1/chat/completions", reply)
        async with TestServer(model) as http:
            settings = Settings(
                provider="openai", base_url=str(http.make_url("/v1")), api_key="local", model="synthetic",
                monitor="off", vision_only=True, openai_tool_calling=format == "tools",
                openai_json_format="pixel" if format == "tools" else format,
                local_fast_commands=False, step_delay_ms=0, ui_settle=False, takeover_guard=False, cursor_speed=0,
            )
            runtime, store = CleanCapture(), Store(":memory:")
            runtime.capture = AsyncMock(wraps=runtime.capture)
            runtime.execute = AsyncMock(wraps=runtime.execute)
            engine = AgentEngine(settings, runtime, store)
            try:
                engine._warm_frame = Image.new("RGB", runtime.size, "#1388cc")
                engine._warm_frame_at = time.monotonic()
                engine._warm_frame_window_id = engine._foreground_id()
                result = await asyncio.wait_for(engine.run_task("画一朵花。", source="voice"), HANG_S)
                assert result["status"] == "done", [e["data"] for e in result["events"] if e["type"] == "error"]
                assert runtime.capture.await_count == 5
                assert engine._warm_frame is None
                assert len(calls) == 5 and runtime.execute.await_count == 3
                if format == "tools":
                    assert calls[1]["max_tokens"] == calls[0]["max_tokens"] == 8192
                else:
                    assert calls[1]["max_tokens"] > calls[0]["max_tokens"] >= 1024
                assert DRAWING_GUIDE in calls[0]["messages"][0]["content"]
                assert "24 points" in str(calls[0]["messages"][-1])
                retry = str(calls[1]["messages"])
                assert "24 points" in retry and "token limit" in retry
                assert "one short action" not in retry and "ONLY ONE valid compact" not in retry
                assert "return only one valid JSON" not in retry
                if format == "tools":
                    for request in calls[:2]:
                        assert request["tools"][0]["function"]["name"] == "draw"
                        steps = request["tools"][0]["function"]["parameters"]["properties"]["actions"]
                        assert steps["items"]["properties"]["points"]["maxItems"] == 24
                assert "pen7 color=#ff0000 width=8 500,100 100,100" in str(calls[3]["messages"][-1])
                assert [[value < 120 for value in pair] for pair in pixels] == [
                    [False, False], [False, False], [True, False], [True, False], [True, True],
                ]
                snapshots = [e["data"] for e in result["events"] if e["type"] == "overlay_snapshot"]
                assert snapshots[0]["has_persistent"] and snapshots[-1]["has_persistent"]
                assert all(item["kept"] for item in snapshots[-1]["snapshot"]["items"])
                assert len(snapshots[-1]["snapshot"]["items"]) == 3
            finally:
                await engine.close()
                store.close()
                runtime.close()

    asyncio.run(run())


@pytest.mark.parametrize("format", ["compact", "json_object", "json_schema", "pixel", "tools"])
def test_ellipse_reaches_the_next_screenshot_as_one_native_mark(format):
    async def run():
        captures = []

        async def reply(request):
            payload = await request.json()
            prompt = payload["messages"][0]["content"]
            for keyword in ("circle", "ellipse", "rotation_degrees", "line", "arc", "polyline", "pen",
                            "box" if format == "compact" else "rect", "fill", "stroke", "width"):
                assert keyword in prompt
            assert prompt.count(DRAWING_GUIDE) == 1
            assert "current desktop plus your visible marks" in prompt
            if format == "tools":
                assert "radii rx,ry" in prompt
                assert ("ellipse receipts use opposite corners" in str(payload["messages"][-1])) == bool(captures)
            else:
                assert "(cx-rx,cy-ry)" in prompt and "(cx+rx,cy+ry)" in prompt
            assert SKETCH_GUIDE in str(payload["messages"][-1])
            assert TARGET_GUIDE not in str(payload["messages"][-1])
            for irrelevant in ("Ctrl+A", "mouse and keyboard", "512 ordered"):
                assert irrelevant not in prompt
            if format in {"json_schema", "tools"}:
                contract = json.dumps(payload["tools"] if format == "tools" else payload["response_format"])
                for disallowed in ("eraser", "selection", "bg", "canvas_id", "click", "drag"):
                    assert f'"{disallowed}"' not in contract
            images = [part["image_url"]["url"] for message in payload["messages"]
                      if isinstance(message["content"], list) for part in message["content"]
                      if part["type"] == "image_url"]
            assert len(images) == 1
            with Image.open(BytesIO(base64.b64decode(images[0].split(",", 1)[1]))) as shot:
                captures.append((shot.getpixel((300, 100))[1], shot.getpixel((400, 200))[1]))
            first = len(captures) == 1
            action = ({"type": "annotate", "shape": "ellipse", "x": 200, "y": 160, "to_x": 400,
                       "to_y": 240, "rotation_degrees": 90, "fill": "#3366ff", "stroke": "#ff0000", "width": 12}
                      if first else {"type": "done", "text": "Finished"})
            content = json.dumps({"action": action})
            if format == "compact":
                content = ("ellipse 200 160 400 240 rotation_degrees=90 fill=#3366ff stroke=#ff0000 width=12"
                           if first else "done Finished")
            message, reason = {"content": content}, "stop"
            if format == "tools":
                if first:
                    action.pop("to_x")
                    action.pop("to_y")
                    action.update(x=300, y=200, rx=100, ry=40)
                message = {"tool_calls": [{"type": "function", "id": f"call_{len(captures)}", "index": 0,
                            "function": {"name": "draw", "arguments": json.dumps({"actions": [action]})}}]}
                reason = "tool_calls"
            return web.json_response({"choices": [{"index": 0, "message": message, "finish_reason": reason}]})

        model = web.Application()
        model.router.add_post("/v1/chat/completions", reply)
        async with TestServer(model) as http:
            settings = Settings(
                provider="openai", base_url=str(http.make_url("/v1")), api_key="local", model="synthetic",
                monitor="off", vision_only=True, openai_tool_calling=format == "tools",
                openai_json_format="pixel" if format == "tools" else format,
                local_fast_commands=False, step_delay_ms=0, ui_settle=False, takeover_guard=False, cursor_speed=0,
            )
            runtime, store = CleanCapture(), Store(":memory:")
            runtime.execute = AsyncMock(wraps=runtime.execute)
            engine = AgentEngine(settings, runtime, store)
            try:
                result = await asyncio.wait_for(engine.run_task("桌面画个竖着的椭圆", source="voice"), HANG_S)
                assert result["status"] == "done"
                assert runtime.execute.await_count == 1
                assert len(captures) == 2 and min(captures[0]) > 195
                assert captures[1][0] < 130 and captures[1][1] > 195
                scenes = [e["data"]["snapshot"] for e in result["events"] if e["type"] == "overlay_snapshot"]
                item, = scenes[-1]["items"]
                assert item["shape"] == "ellipse" and item["rotation_degrees"] == 90
                assert item["fill"] == "#3366ff" and item["stroke"] == "#ff0000"
            finally:
                await engine.close()
                store.close()
                runtime.close()

    asyncio.run(run())


def test_ellipse_fill_erase_and_rotated_bounds():
    engine = OverlayEngine((320, 240))
    oval = Action(type="annotate", shape="ellipse", x=230, y=130, to_x=70, to_y=90,
                  rotation_degrees=90, drawing_id="petal", color="red")
    assert engine.apply(oval).ok
    assert not engine.dismiss_at(224, 110)
    eraser = Action(type="ink", tool="eraser", points=[[150, 110]], width=5)
    engine.apply(eraser)
    assert len(engine.snapshot()["items"]) == 1
    assert engine.apply(Action(type="fill", drawing_id="petal", color="blue")).ok
    assert engine.render_pil().getpixel((150, 110))[:3] == (0, 0, 255)
    assert engine.apply(eraser).ok
    assert not engine.snapshot()["items"]


def test_whole_pen_smooths_landmarks_and_polyline_preserves_corners():
    engine = OverlayEngine((320, 240))
    points = [[20, 160], [140, 40], [260, 160]]
    action = Action(type="ink", tool="pen", points=[p[:] for p in points])
    assert engine.apply(action).ok
    assert engine.apply(Action(type="annotate", shape="polyline", points=points)).ok
    smooth, sharp = engine.snapshot()["items"]
    assert sharp["points"] == action.points == points
    path = smooth["points"]
    assert path[0] == points[0] and path[-1] == points[-1] and points[1] in path
    assert any(x == 80 and y < 100 for x, y in path)
    assert all(20 <= x <= 260 and 40 <= y <= 160 for x, y in path)


def test_compact_shape_style_cannot_silently_turn_into_a_label():
    from openskydive.providers.openai_compat import _decode_direct_compact

    ctx = PlanContext("Draw a circle", 1, Image.new("RGB", (800, 600)), (800, 600),
                      metadata=TaskScope().restrict("Draw a circle").metadata())

    for bad in ("circle 200 200 60 [color=red]", "ellipse 20 30 80 70 [rotation_degrees=25]",
                "circle 200 200 60\nline 100 200 350 200 [width=4]"):
        with pytest.raises(ActionEnvelopeError) as error:
            _decode_direct_compact(bad, ctx)
        assert error.value.reason == "invalid_step"
    label = json.loads(_decode_direct_compact("label 200 200 [color=red]", ctx))["action"]
    assert label["text"] == "[color=red]"
    group = json.loads(_decode_direct_compact("circle 200 200 60\nline 100 200 350 200", ctx))
    assert [mark["shape"] for mark in group["actions"]] == ["circle", "line"]
    with pytest.raises(ActionEnvelopeError):
        _decode_direct_compact("circle 200 200 60\nclick 100 200", ctx)
    mark = json.loads(_decode_direct_compact("circle 200 200 60 color=red", ctx))["action"]
    assert mark["color"] == "red" and not mark.get("text")


@pytest.mark.parametrize("provider", ["anthropic", "gemini"])
def test_drawing_recovers_only_from_token_limit(provider):
    from openskydive.providers.anthropic import AnthropicProvider
    from openskydive.providers.gemini import GeminiProvider

    async def run():
        async def reply(request):
            payload = await request.json()
            assert "8 points" in str(payload)
            if provider == "anthropic":
                return web.json_response({"stop_reason": "refusal" if blocked else "max_tokens", "content": []})
            return web.json_response({"candidates": [{
                "finishReason": "MAX_TOKENS", "safetyRatings": [{"blocked": blocked}],
            }]})

        app = web.Application()
        app.router.add_post("/{path:.*}", reply)
        async with TestServer(app) as http:
            cls = AnthropicProvider if provider == "anthropic" else GeminiProvider
            model = cls(model="local", api_key="test", base_url=str(http.make_url("/")))
            scope = TaskScope().restrict("Draw a circle")
            ctx = PlanContext("Draw a circle", 2, Image.new("RGB", (800, 600)), (800, 600),
                              metadata={**scope.metadata(), "retry_envelope": True},
                              instructions=scope.instructions(""))
            try:
                for blocked in [False, True]:
                    with pytest.raises(ProviderError) as error:
                        _ = [item async for item in model.stream_raw(ctx)]
                    assert isinstance(error.value, ActionEnvelopeError) == (not blocked)
            finally:
                await model.aclose()

    asyncio.run(run())


def test_deepseek_gateway_validates_the_whole_drawing_against_the_negotiated_limit():
    from openskydive.gateway import DeepSeekRealtimeSimAdapter, SessionConfig, TurnRequest
    from openskydive.protocol import encode_frame_message, validate_frame_message

    async def run():
        marks = [dict(type="annotate", shape="circle", x=x, y=100, radius=20)
                 for x in range(100, 800, 100)]
        marks.append(dict(type="done", text="Finished"))

        async def reply(request):
            body = await request.json()
            assert "ordered screenshot-pixel marks" in str(body["messages"])
            content = json.dumps({"actions": marks})
            return web.json_response({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})

        model = web.Application()
        model.router.add_post("/v1/chat/completions", reply)
        async with TestServer(model) as http:
            adapter = DeepSeekRealtimeSimAdapter(base_url=str(http.make_url("/v1")), model="synthetic", api_key="local")
            session = await adapter.open(SessionConfig(session_id="s", mode="step", task="Draw seven rings"))
            try:
                for seq, limit in enumerate((8, 3, 8), 1):
                    if seq == 3:
                        marks[-2], marks[-1] = marks[-1], marks[-2]
                    msg, _ = encode_frame_message(Image.new("RGB", (800, 600)), session_id="s", frame_seq=seq,
                                                  screen_size=(800, 600))
                    frame = validate_frame_message(msg, expected_session_id="s")
                    turn = TurnRequest(session_id="s", turn_id=f"t{seq}", obs_seq=seq, step=seq, frame=frame,
                                       metadata=dict(drawing=True, read_only=True, drawing_action_limit=limit))
                    events = [e async for e in session.infer(turn)]
                    actions = [e.data["action"] for e in events if e.kind == "action"]
                    if seq == 1:
                        assert len(actions) == 8 and actions[-1]["type"] == "done"
                    else:
                        assert not actions and [e.kind for e in events] == ["error"]
                        if seq == 2:
                            assert ActionEnvelopeError.from_message(events[0].data["message"]).reason == "drawing_limit"
            finally:
                await session.close()

    asyncio.run(run())


@pytest.mark.parametrize("backend", ["deepseek", "sglang-compact", "sglang-json", "sglang-object", "tlive"])
def test_gateway_drawing_waits_for_final_length_event(backend):
    from openskydive.gateway import DeepSeekRealtimeSimAdapter, SGLangRealtimeAdapter, SessionConfig, TurnRequest
    from openskydive.gateway.tlive_omni import TLiveOmniAdapter
    from openskydive.protocol import encode_frame_message, validate_frame_message

    async def run():
        budgets = []
        ink = {"type": "ink", "tool": "pen", "points": [[100, 100], [200, 200]]}

        class LocalModel:
            calibrator = None

            def generate(self, **kwargs):
                budgets.append(kwargs["max_new_tokens"])
                n = budgets[-1] if len(budgets) == 1 else 12
                return {"text": "pen 100,100 200,200", "parse_ok": True, "actions": [ink], "token_ids": [1] * n}

        async def reply(request):
            payload = await request.json()
            budgets.append(payload["max_tokens"])
            content = "pen 100,100 200,200\n" if backend == "sglang-compact" else json.dumps({"action": ink})
            reason = "length" if len(budgets) == 1 else "stop"
            if backend == "sglang-object":
                return web.json_response({"choices": [{"message": {"content": content}, "finish_reason": reason}]})
            events = [
                {"choices": [{"delta": {"content": content}}]},
                {"choices": [{"delta": {}, "finish_reason": reason}]},
            ]
            text = "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"
            return web.Response(text=text, content_type="text/event-stream")

        app = web.Application()
        app.router.add_post("/v1/chat/completions", reply)
        async with TestServer(app) as http:
            url = str(http.make_url("/v1"))
            if backend == "deepseek":
                adapter = DeepSeekRealtimeSimAdapter(base_url=url, model="synthetic", api_key="local")
            elif backend == "tlive":
                adapter = TLiveOmniAdapter(model_id="local", checkpoint_dir=None, load_in_4bit=False)
                adapter._runtime = LocalModel()
            else:
                fmt = "compact" if backend == "sglang-compact" else "json"
                adapter = SGLangRealtimeAdapter(base_url=url, format=fmt, coord_space="norm1000")
            scope = TaskScope().restrict("Draw a stroke")
            session = await adapter.open(SessionConfig(
                session_id="s", mode="step", task="Draw a stroke", instructions=scope.instructions(""),
            ))
            try:
                for step in (1, 2):
                    msg, _ = encode_frame_message(Image.new("RGB", (800, 600)), session_id="s", frame_seq=step,
                                                  screen_size=(800, 600))
                    frame = validate_frame_message(msg, expected_session_id="s")
                    turn = TurnRequest(session_id="s", turn_id=f"t{step}", obs_seq=step, step=step, frame=frame,
                                       prev_frame=frame, include_prev=True,
                                       metadata={**scope.metadata(), "retry_truncated": step == 2, "retry_envelope": step == 2})
                    assert turn.prev_frame is None and not turn.include_prev
                    events = [event async for event in session.infer(turn)]
                    actions = [event.data["action"] for event in events if event.kind == "action"]
                    if step == 1:
                        assert not actions and events[-1].kind == "error", events
                        assert ActionEnvelopeError.from_message(events[-1].data["message"]).reason == "truncated"
                    else:
                        assert len(actions) == 1 and actions[0]["type"] == "ink", events
                assert budgets[1] > budgets[0] >= 256
            finally:
                await session.close()

    asyncio.run(run())


def test_drawing_reobserves_shapes_and_returns_marks_to_timed_expiry_on_stop():
    class Script(Provider):
        async def stream_raw(self, ctx):
            if ctx.step == 1:
                yield json.dumps({"action": {"type": "annotate", "shape": "circle", "x": 400, "y": 300,
                                             "radius": 40, "text": "[color=red]"}})
            elif ctx.step == 2:
                assert not ctx.metadata.get("drawing_feedback")
                circle = {"type": "annotate", "shape": "circle", "x": 400, "y": 300, "radius": 80}
                yield json.dumps({"action": circle})
            else:
                yield json.dumps({"action": {"type": "ask", "text": "Which color?"}})

    async def run():
        settings = Settings(monitor="off", step_delay_ms=0, ui_settle=False)
        runtime, store = VirtualRuntime(), Store(":memory:")
        engine = AgentEngine(settings, runtime, store, provider=Script())
        asked = asyncio.Event()

        async def observe(event):
            if event["type"] == "ask":
                asked.set()

        engine.broadcaster = observe
        try:
            engine.start_task("Draw two rings")
            await asyncio.wait_for(asked.wait(), HANG_S)
            snapshot = runtime.overlay_snapshot()
            assert snapshot["has_persistent"] and len(snapshot["items"]) == 2
            # The JSON text field is an explicit caption, separate from Compact options.
            assert snapshot["items"][0]["text"] == "[color=red]"
            await asyncio.wait_for(engine.stop("user"), HANG_S)
            assert engine.session.status == "stopped"
            assert runtime.overlay_snapshot()["expires_at_epoch"]
        finally:
            await engine.close()
            store.close()
            runtime.close()

    asyncio.run(run())


def test_mid_task_switches_drop_old_images_and_release_drawing_marks():
    class Script(Provider):
        def __init__(self):
            super().__init__()
            self.frames = []

        async def stream_raw(self, ctx):
            self.frames.append(ctx)
            action = [
                {"type": "ask", "text": "What would you like me to show?"},
                {"type": "annotate", "shape": "circle", "x": 300, "y": 220, "radius": 50, "fill": "#ff0000"},
                {"type": "ask", "text": "Anything else?"},
                {"type": "annotate", "shape": "circle", "x": 80, "y": 80, "text": "Save"},
            ][len(self.frames) - 1]
            yield json.dumps({"action": action})

    async def run():
        settings = Settings(monitor="off", temporal_context=True, vision_only=False, step_delay_ms=0,
                            local_fast_commands=False, takeover_guard=False, ui_settle=False)
        runtime, store, model = CleanCapture(), Store(":memory:"), Script()
        runtime.capture = AsyncMock(wraps=runtime.capture)
        engine = AgentEngine(settings, runtime, store, provider=model)
        replies = iter(["改成在桌面画个红色的圆", "指出保存按钮"])

        async def respond(event):
            if event["type"] == "ask":
                assert await engine.send_message(next(replies))

        engine.broadcaster = respond
        try:
            result = await asyncio.wait_for(engine.run_task("Describe the desktop"), HANG_S)
            assert result["status"] == "done"
            assert [event["data"]["drawing"] for event in result["events"]
                    if event["type"] == "observation"] == [False, True, True, False]
            before, blank, marked, after = model.frames
            assert before.screen.getpixel((0, 0)) == after.screen.getpixel((0, 0)) == (16, 215, 85)
            assert after.response_types == ("annotate", "ask") and DRAWING_GUIDE not in after.instructions
            assert runtime.capture.await_count == 4
            for ctx in (blank, marked):
                assert ctx.drawing and ctx.prev_screen is None
                assert not {"active_window", "control_hints", "virtual_state", "targets",
                            "inspect_crop_image", "last_pointer_xy"}.intersection(ctx.metadata)
            assert blank.screen.getpixel((300, 220)) == (16, 215, 85)
            assert marked.screen.getpixel((300, 220)) == (255, 0, 0)
            assert after.prev_screen is None
            assert not runtime.overlay_snapshot()["has_persistent"]
            assert engine.session.drawing_overlay is None
        finally:
            await engine.close()
            store.close()
            runtime.close()

    asyncio.run(run())


def test_drawing_exit_stops_locally_and_next_task_sees_the_desktop():
    class Script(Provider):
        async def stream_raw(self, ctx):
            if ctx.drawing:
                assert ctx.screen.getpixel((0, 0)) == (16, 215, 85)
                yield json.dumps({"action": {"type": "ask", "text": "Which shape?"}})
            else:
                assert ctx.prev_screen is None
                assert ctx.screen.getpixel((0, 0)) == (16, 215, 85)
                yield json.dumps({"action": {"type": "done", "text": "Desktop visible"}})

    async def run():
        settings = Settings(monitor="off", takeover_guard=False, temporal_context=True, local_fast_commands=False)
        runtime, store = CleanCapture(), Store(":memory:")
        runtime.capture = AsyncMock(wraps=runtime.capture)
        engine = AgentEngine(settings, runtime, store, provider=Script())
        asked = asyncio.Event()

        async def observe(event):
            if event["type"] == "ask":
                asked.set()

        engine.broadcaster = observe
        try:
            engine.start_task("进入画画模式")
            await asyncio.wait_for(asked.wait(), HANG_S)
            assert engine.status()["drawing"]
            assert await engine.send_message("退出画画模式", source="voice")
            assert engine.session.status == "stopped" and not engine.active
            assert not engine.status()["drawing"]
            runtime.capture.assert_awaited_once()
            result = await asyncio.wait_for(engine.run_task("Describe the desktop"), HANG_S)
            assert result["status"] == "done"
            assert runtime.capture.await_count == 2
        finally:
            await engine.close()
            store.close()
            runtime.close()

    asyncio.run(run())


@pytest.mark.parametrize("kind,expected", [
    ("launch", "task_scope"), ("done", "missing_drawing"),
])
def test_drawing_refuses_app_launch_and_empty_completion(kind, expected):
    class Script(Provider):
        async def stream_raw(self, ctx):
            proposal = {
                "launch": {"type": "open_app", "text": "mspaint"},
                "done": {"type": "done", "text": "finished"},
            }[kind]
            yield json.dumps({"action": proposal})

    async def run():
        settings = Settings(monitor="off", local_fast_commands=False, step_delay_ms=0, ui_settle=False, max_steps=5)
        runtime, store = VirtualRuntime(), Store(":memory:")
        runtime.execute = AsyncMock(wraps=runtime.execute)
        engine = AgentEngine(settings, runtime, store, provider=Script())
        try:
            result = await asyncio.wait_for(engine.run_task("Draw a flower"), HANG_S)
            errors = [e["data"]["code"] for e in result["events"] if e["type"] == "error"]
            assert expected in errors
            runtime.execute.assert_not_awaited()
        finally:
            await engine.close()
            store.close()
            runtime.close()

    asyncio.run(run())


def test_runtime_without_overlay_does_not_hijack_draw_task_into_overlay_mode():
    class NoOverlayRuntime(VirtualRuntime):
        def drawing_overlay(self):
            return None

    class Script(Provider):
        def __init__(self):
            super().__init__()
            self.calls = 0

        async def stream_raw(self, ctx):
            self.calls += 1
            if self.calls == 1:
                yield json.dumps({"action": {"type": "click", "x": 120, "y": 120, "label": "canvas"}})
            else:
                yield json.dumps({"action": {"type": "done", "text": "finished"}})

    async def run():
        settings = Settings(monitor="off", policy="off", local_fast_commands=False,
                            step_delay_ms=0, ui_settle=False, max_steps=5)
        runtime, store = NoOverlayRuntime(), Store(":memory:")
        runtime.execute = AsyncMock(wraps=runtime.execute)
        engine = AgentEngine(settings, runtime, store, provider=Script())
        try:
            res = await asyncio.wait_for(
                engine.run_task("Draw Mona Lisa on the left blank canvas"), HANG_S,
            )
            assert res["status"] == "done"
            assert not engine.session.scope.drawing
            assert not engine.session.scope.read_only
            assert runtime.execute.await_count >= 1

            # Explicit read-only instructions still stay read-only even without a drawing overlay.
            scope = TaskScope().restrict("Don't click, circle the Save button", allow_drawing=False)
            assert scope.read_only and not scope.drawing
        finally:
            await engine.close()
            store.close()
            runtime.close()

    asyncio.run(run())
