"""Change a finished drawing by voice, on an in-memory desktop with a loopback model."""

import asyncio
import json
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from PIL import Image

from openskydive.actions import Action
from openskydive.agent import AgentEngine
from openskydive.backends.overlay_engine import MAX_DRAWING_UNDO, OverlayEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.client.drawing_edits import DrawingEdit, drawing_names, drawing_request, parse_drawing_edits
from openskydive.config import Settings
from openskydive.drawing import MarkChange
from openskydive.providers.action_schema import draw_tool
from openskydive.providers.base import ActionEnvelopeError, PlanContext
from openskydive.providers.openai_compat import OpenAICompatProvider, _decode_draw
from openskydive.store import Store

from controller_fixture import Script, desktop as scripted_desktop
from time_limits import HANG_S

SUN = [(1, "画一个太阳")]
SUN_AND_CLOUD = [*SUN, (2, "draw a cloud")]
DONE = {"type": "done", "text": "Drawn"}
FACE = [
    dict(type="annotate", shape="circle", x=600, y=400, radius=80, fill="#ffcc00"),
    dict(type="ink", tool="pen", points=[[560, 430], [600, 450], [640, 430]], color="#663300", width=6),
    dict(type="annotate", shape="circle", x=570, y=380, radius=8, fill="#000000"),
]


def edits(text, drawings=SUN, *, recent=True, spoken=True):
    """The edits a request stands for, "model" when a model must work it out, or None for the rest of the app."""
    request = drawing_request(text, drawings, recent=recent, spoken=spoken)
    return None if request is None else request.edits or "model"


# -- what the user says ---------------------------------------------------------
@pytest.mark.parametrize("text,scale", [
    ("大一点", 1.25), ("再大点儿", 1.25), ("把太阳变大", 1.25), ("放大两倍", 2), ("大很多", 1.6), ("太小了", 1.25),
    ("缩小一点", 1 / 1.25), ("有点大", 1 / 1.25), ("小一半", 0.5), ("畫大一點", 1.25), ("稍微大一点点", 1.12),
    ("bigger", 1.25), ("Make it a bit bigger, please.", 1.25), ("make the sun much smaller", 1 / 1.6),
    ("too big", 1 / 1.25), ("twice as big", 2),
])
def test_size_requests(text, scale):
    edit, = edits(text, [(1, "画一个太阳"), (2, "draw a sun")] if "sun" in text else SUN)
    assert edit.op == "reshape" and edit.scale == pytest.approx(scale, rel=0.01)


@pytest.mark.parametrize("text,right,down", [
    ("往右一点", 1, 0), ("往左挪", -1, 0), ("上移一点", 0, -1), ("再低一点", 0, 1), ("太靠右了", -1, 0), ("往右上移动一点", 1, -1),
    ("move it right", 1, 0), ("a little to the left", -1, 0), ("higher", 0, -1), ("too low", 0, -1),
])
def test_move_requests(text, right, down):
    edit, = edits(text)
    assert edit.op == "reshape" and edit.scale == 1
    assert ((edit.right > 0) - (edit.right < 0), (edit.down > 0) - (edit.down < 0)) == (right, down)


@pytest.mark.parametrize("text,ops", [
    ("撤销", ["undo"]), ("撤回上一步", ["undo"]), ("恢复", ["redo"]), ("撤销上一笔", ["last_mark"]), ("删掉太阳", ["remove"]),
    ("全部擦掉", ["clear"]), ("好看", ["keep"]), ("大一点，再往右一点", ["reshape", "reshape"]), ("放大一点往左一点", ["reshape", "reshape"]),
    ("undo", ["undo"]), ("redo", ["redo"]), ("remove the last stroke", ["last_mark"]), ("erase everything", ["clear"]),
    ("looks great", ["keep"]), ("好的，大一点，谢谢", ["reshape"]), ("bigger and then to the right", ["reshape", "reshape"]),
])
def test_other_requests_and_sentences_with_several(text, ops):
    assert [edit.op for edit in edits(text)] == ops


def test_places_are_named_by_side():
    assert edits("移到右上角")[0].place == (1.0, 0.0)
    assert edits("放到屏幕中间")[0].place == (0.5, 0.5)
    assert edits("move it to the bottom left")[0].place == (0.0, 1.0)
    assert edits("撤销三步")[0].times == 3


@pytest.mark.parametrize("heard,meant", [
    ("打一点", "大一点"), ("网右一点", "往右一点"), ("往坐一点", "往左一点"), ("方大", "放大"), ("锁小一点", "缩小一点"), ("撤效", "撤销"),
])
def test_misheard_words_count_only_for_speech_right_after_a_drawing(heard, meant):
    assert edits(heard) == edits(meant)
    assert edits(heard, spoken=False) in {"model", None}
    assert edits(heard, recent=False) is None


@pytest.mark.parametrize("text", [
    "打开浏览器", "点击保存按钮", "把窗口放大", "音量大一点", "往下滚动", "复制这一段", "搜索太阳的照片", "把小猫的照片删掉", "发消息给小王",
    "太阳是什么颜色的？", "取消", "算了", "关闭窗口", "下一页", "帮我点确定", "点一下那个蓝色的", "按回车", "往上滑", "选中这一行",
    "把这个拖到垃圾桶", "开始录制", "打字你好",
    "open the browser", "make the window bigger", "turn the volume up", "scroll down", "delete this file", "what time is it?", "close it",
    "press enter", "please tap ok", "swipe up", "select the second one", "go to desktop",
])
def test_requests_for_applications_are_left_alone(text):
    assert edits(text) is None
    assert edits(text, [*SUN, (2, "画一只小猫")], recent=False) is None


@pytest.mark.parametrize("spoken", [False, True])
@pytest.mark.parametrize("text", [
    "把这段英文译成中文", "比较这两列数据", "提取图片里的文字", "把这段话润色一下", "改写这段文字",
    "把这句话改成英文", "比较“换成红色”和“换成蓝色”", "Render this English paragraph in Chinese",
    "Compare these two columns", "Extract the text from the image", "Polish this paragraph",
    "Make this paragraph more concise", "Give me a list of the differences", 'Discuss "make it red"',
    "Change it to English", "Make it more concise", "把这两个数加一下", "把这段话修改润色一下",
])
def test_a_recent_sketch_does_not_claim_a_new_task(text, spoken):
    assert edits(text, SUN_AND_CLOUD, spoken=spoken) is None


@pytest.mark.parametrize("text", ["大一点", "往右一点", "撤销", "恢复", "删掉", "好看", "太阳真大", "undo", "bigger", "换成红色"])
def test_later_a_request_must_name_the_drawing(text):
    assert edits(text, recent=False) is None


def test_a_drawing_can_be_named_at_any_time():
    request = drawing_request("把太阳变大", SUN_AND_CLOUD, recent=False)
    assert request.number == 1 and request.edits[0].scale == 1.25
    assert drawing_request("move the cloud to the left", SUN_AND_CLOUD, recent=False).number == 2
    # Without a name it is the one in use last, which the overlay lists last.
    assert drawing_request("大一点", SUN_AND_CLOUD, recent=True).number == 2
    assert drawing_request("把太阳换成红色", SUN_AND_CLOUD, recent=False).number == 1
    assert drawing_request("把月亮变大", SUN, recent=False) is None


def test_names_come_from_the_original_request():
    assert drawing_names("在屏幕上画一个大大的太阳") == ("太阳",)
    assert drawing_names("画一只猫和一条鱼") == ("猫", "鱼")
    assert drawing_names("Draw a cat wearing a hat") == ("cat",)


@pytest.mark.parametrize("spoken", [False, True])
@pytest.mark.parametrize("text", ["点上两只眼睛", "按比例重画一下脸", "把嘴巴往上滑一点点吧", "start over with a rounder face",
                                  "换成蓝色", "再圆一点", "线条加粗", "make the eyes blue", "a bit rounder", "remove its hat",
                                  "擦掉嘴巴", "把嘴巴换成红色", "嘴巴有点歪", "加一顶帽子", "erase the mouth", "make it red", "give it a hat"])
def test_short_visual_edits_belong_to_the_recent_drawing(text, spoken):
    assert edits(text, spoken=spoken) == "model"
    assert edits(text, recent=False, spoken=spoken) is None


def test_an_unclear_sentence_is_not_half_applied():
    assert parse_drawing_edits("大一点，然后唱首歌") == ()
    assert parse_drawing_edits("") == ()
    assert parse_drawing_edits("好的") == (DrawingEdit("keep"),)


# -- the overlay ----------------------------------------------------------------
def painted(*drawings):
    overlay = OverlayEngine((1000, 800))
    for name, items in drawings:
        paint(overlay, name, items)
    return overlay


def paint(overlay, name, items):
    overlay.begin_drawing(name=name)
    for item in items:
        overlay.apply(Action("annotate", **item))
    overlay.finish_drawing(None)


def places(overlay):
    return [(item["x"], item["y"]) for item in overlay.snapshot()["items"]]


def marks(snapshot):
    """Undo restores the same marks but invalidates gestures that began before the undo."""
    return [{k: v for k, v in item.items() if k != "group_id"} for item in snapshot["items"]]


def disk(x, y, radius=40, **kw):
    return dict(shape="circle", x=x, y=y, radius=radius, fill="#ff0000", **kw)


def test_every_change_is_one_step_and_can_be_redone():
    overlay = painted(("sun", [disk(300, 300), disk(400, 300)]))
    before = marks(overlay.snapshot())
    number = overlay.drawings()[-1][0]
    assert overlay.change_drawing(number, (MarkChange(scale=1.5, dx=50),))
    changed = marks(overlay.snapshot())
    assert changed != before
    assert overlay.undo_drawing() and marks(overlay.snapshot()) == before
    assert overlay.redo_drawing() and marks(overlay.snapshot()) == changed
    assert not overlay.redo_drawing()
    # A new change ends the way forward.
    overlay.undo_drawing()
    overlay.change_drawing(number, (MarkChange(dx=-50),))
    assert not overlay.redo_drawing()


def test_the_first_drawing_can_be_undone_and_history_is_bounded():
    overlay = painted(("sun", [disk(500, 400)]))
    number = overlay.drawings()[-1][0]
    for i in range(MAX_DRAWING_UNDO + 5):
        assert overlay.change_drawing(number, (MarkChange(dx=20 if i % 2 else -20),))
    assert sum(overlay.undo_drawing() for _ in range(100)) == MAX_DRAWING_UNDO
    overlay = painted(("sun", [disk(500, 400)]))
    assert overlay.undo_drawing() and not overlay.drawings() and not overlay.snapshot()["items"]


def test_a_drawing_never_leaves_the_screen_or_vanishes():
    overlay = painted(("sun", [disk(500, 400)]))
    number = overlay.drawings()[-1][0]
    for _ in range(30):
        overlay.change_drawing(number, (MarkChange(scale=1.6, dx=200, dy=-200),))
    left, top, right, bottom = overlay.drawing_box(overlay.drawing_marks(number)[0])
    assert left >= -1 and top >= -1 and right <= 1001 and bottom <= 801
    for _ in range(30):
        overlay.change_drawing(number, (MarkChange(scale=0.5),))
    left, top, right, bottom = overlay.drawing_box(overlay.drawing_marks(number)[0])
    assert right - left >= 20


def test_only_the_named_drawing_changes_and_clear_can_be_undone():
    overlay = painted(("sun", [disk(200, 200)]), ("cloud", [disk(700, 600)]))
    overlay.change_drawing(1, (MarkChange(dx=100),))
    assert places(overlay) == [(300, 200), (700, 600)]
    # The one that was changed is in use now.
    assert [number for number, _ in overlay.drawings()] == [2, 1]
    overlay.clear()
    assert not overlay.snapshot()["items"]
    assert overlay.undo_drawing() and len(places(overlay)) == 2


def test_snapshots_do_not_carry_local_numbers():
    assert "drawing" not in painted(("sun", [disk(200, 200)])).snapshot()["items"][0]


def test_pointer_group_tracks_a_finished_drawing_and_rejects_stale_gestures():
    overlay = painted(("sun", [disk(200, 200), disk(300, 200)]), ("cloud", [disk(700, 600)]))
    overlay.apply(Action("annotate", **disk(100, 100)))
    first, second, cloud, hint = overlay.snapshot()["items"]
    group = first["group_id"]
    assert group == second["group_id"] != cloud["group_id"] and "group_id" not in hint
    assert not overlay.edit_group(first["id"], remove=True)
    assert overlay.edit_group(group, dx=-180, dy=350)
    assert places(overlay) == [(40, 550), (140, 550), (700, 600), (100, 100)]
    assert overlay.drawings()[-1][1] == "sun"
    assert not overlay.edit_group(group, remove=True)
    assert overlay.undo_drawing() and places(overlay)[:2] == [(200, 200), (300, 200)]
    assert not overlay.edit_group(group, dx=5)
    current = overlay.snapshot()["items"][0]["group_id"]
    assert overlay.change_drawing(1, (MarkChange(scale=1.5),))
    assert not overlay.edit_group(current, remove=True)
    current = overlay.snapshot()["items"][0]["group_id"]
    overlay.apply(Action("fill", drawing_id=first["id"], color="blue"))
    assert not overlay.edit_group(current, dx=20)


def test_standalone_text_moves_and_closes_separately_from_the_art_and_other_text():
    overlay = OverlayEngine((1000, 800))
    overlay.begin_drawing(name="sun")
    for action in (
        Action("annotate", **disk(200, 200, text="attached caption")),
        Action("annotate", shape="text", x=280, y=160, text="first"),
        Action("annotate", **disk(200, 300)),
        Action("annotate", shape="label", x=280, y=260, text="second"),
        Action("ink", tool="text1", x=280, y=360, text="third"),
    ):
        assert overlay.apply(action).ok
    overlay.finish_drawing(None)
    paint(overlay, "cloud", [disk(700, 600)])

    def groups():
        return [item["group_id"] for item in overlay.snapshot()["items"]]

    art, first, attached, second, third, cloud = groups()
    assert art == attached and len({art, first, second, third, cloud}) == 5
    assert overlay.edit_group(first, dx=10, dy=5)
    assert places(overlay) == [(200, 200), (290, 165), (200, 300), (280, 260), (280, 360), (700, 600)]
    assert not overlay.edit_group(first, remove=True)
    assert not overlay.edit_group(art, dx=50)
    assert overlay.edit_group(groups()[0], dx=25)
    moved = [(225, 200), (290, 165), (225, 300), (280, 260), (280, 360), (700, 600)]
    assert places(overlay) == moved
    assert overlay.edit_group(groups()[3], remove=True)
    assert places(overlay) == moved[:3] + moved[4:]
    assert overlay.drawings()[-1][1] == "sun"
    assert overlay.undo_drawing() and places(overlay) == moved
    assert overlay.edit_group(groups()[0], remove=True)
    assert places(overlay) == [moved[1], *moved[3:]]
    assert overlay.edit_group(groups()[2], remove=True)
    assert places(overlay) == [moved[1], moved[3], moved[5]]


def test_a_follow_up_resumes_the_drawing_moved_with_the_mouse():
    overlay = painted(("sun", [disk(200, 200)]), ("cloud", [disk(700, 600)]))
    sun, cloud = overlay.snapshot()["items"]
    assert overlay.edit_group(sun["group_id"], dx=50)
    before = overlay.snapshot()["items"][0]["group_id"]
    overlay.begin_drawing(resume=True, join=True)
    assert overlay.drawing_ids() == (sun["id"],)
    assert not overlay.edit_group(cloud["group_id"], remove=True)
    overlay.apply(Action("annotate", **disk(250, 250)))
    assert "group_id" not in overlay.snapshot()["items"][-1]
    overlay.finish_drawing(None)
    assert not overlay.edit_group(before, remove=True)
    current = overlay.snapshot()["items"][-1]["group_id"]
    assert overlay.edit_group(current, remove=True)
    assert overlay.snapshot()["items"] == [cloud]
    assert overlay.undo_drawing() and places(overlay) == [(250, 200), (700, 600), (250, 250)]


# -- the direct model format ----------------------------------------------------
def edit_context(count=3):
    return PlanContext("擦掉嘴巴", 1, Image.new("RGB", (1000, 500)), (2000, 1000), draw_capacity=40, metadata={
        "drawing": True, "read_only": True, "drawing_targets": False, "drawing_edit": [f"{i}. circle" for i in range(1, count + 1)]})


def decode(data, ctx=None):
    ctx = ctx or edit_context()
    return json.loads(_decode_draw(json.dumps(data), ctx))["actions"], ctx.mark_changes


def test_the_tool_offers_changes_only_for_a_finished_drawing():
    size = (1000, 500)
    plain = draw_tool(size, point_limit=24, action_limit=8)["function"]["parameters"]
    assert set(plain["properties"]) == {"actions"} and plain["required"] == ["actions"]
    edit = draw_tool(size, point_limit=24, action_limit=8, marks=3)["function"]["parameters"]
    assert set(edit["properties"]) == {"remove", "change", "actions"} and "required" not in edit
    assert edit["properties"]["remove"]["items"]["maximum"] == 3
    with pytest.raises(ActionEnvelopeError):
        decode({"remove": [1], "actions": []}, PlanContext("Draw", 1, Image.new("RGB", (1000, 500)), (2000, 1000), draw_capacity=40,
                                                          metadata={"drawing": True, "read_only": True, "drawing_targets": False}))


def test_one_reply_holds_the_whole_change_in_screen_pixels():
    actions, changes = decode({"remove": [2, 2], "change": [{"marks": [1], "color": "#ff0000", "dx": 10, "dy": -5, "scale": 1.5}]})
    assert [a["type"] for a in actions] == ["done"]
    assert changes == (MarkChange((1,), color="#ff0000", scale=1.5, dx=20, dy=-10), MarkChange((2,), remove=True))
    # Some models fill every field.
    assert decode({"remove": [], "change": [{"marks": [1], "dx": 10}], "actions": []})[1] == (MarkChange((1,), dx=20),)
    actions, changes = decode({"remove": [2], "actions": FACE[2:]})
    assert [a["type"] for a in actions] == ["annotate", "done"] and len(changes) == 1
    actions, changes = decode({"actions": [{"type": "ask", "text": "Which one?"}]})
    assert [a["type"] for a in actions] == ["ask"] and not changes


@pytest.mark.parametrize("data", [
    {}, {"actions": []}, {"actions": [DONE]}, {"remove": []}, {"remove": [0]}, {"remove": [4]}, {"remove": ["1"]}, {"remove": [True]},
    {"remove": 1}, {"change": [{"marks": [1]}]}, {"change": [{"color": "#ff0000"}]}, {"change": [{"marks": [1], "color": "url(x)"}]},
    {"change": [{"marks": [1], "scale": 0}]}, {"change": [{"marks": [1], "scale": 99}]}, {"change": [{"marks": [1], "dx": 5000}]},
    {"change": [{"marks": [1], "dx": float("nan")}]}, {"change": [{"marks": [1], "width": -1}]}, {"change": [{"marks": [1], "text": "x"}]},
    {"change": [{"marks": [9], "dx": 5}]}, {"change": {"marks": [1], "dx": 5}}, {"remove": [1], "note": "x"},
    {"remove": [1], "actions": [{"type": "ask", "text": "Really?"}]}, {"remove": [1], "actions": [dict(type="click", x=5, y=5)]},
])
def test_invalid_changes_are_rejected_as_a_whole(data):
    ctx = edit_context()
    with pytest.raises(Exception) as failure:
        decode(data, ctx)
    assert type(failure.value).__module__.startswith("openskydive")
    assert ctx.mark_changes == ()


def test_only_the_tool_format_can_change_marks():
    config = dict(model="synthetic", base_url="http://127.0.0.1:9/v1")
    assert OpenAICompatProvider(**config, tool_calling=True).edits_drawings
    assert not OpenAICompatProvider(**config, tool_calling=False).edits_drawings


# -- the whole path -------------------------------------------------------------
@asynccontextmanager
async def desktop(*replies, tools=True, runtime=None, **settings):
    requests, waiting = [], asyncio.Event()

    async def respond(request):
        requests.append(await request.json())
        reply = replies[len(requests) - 1]
        if reply is None:
            waiting.set()
            await asyncio.Event().wait()
        call = {"type": "function", "id": "call", "function": {
            "name": "draw", "arguments": json.dumps(reply if isinstance(reply, dict) else {"actions": reply})}}
        return web.json_response({"choices": [{"message": {"tool_calls": [call]}, "finish_reason": "tool_calls"}]})

    app = web.Application()
    app.router.add_post("/v1/chat/completions", respond)
    async with TestServer(app) as http:
        config = dict(
            provider="openai", base_url=str(http.make_url("/v1")), api_key="local-credential", model="synthetic",
            openai_tool_calling=tools, monitor="off", vision_only=True, local_fast_commands=False, step_delay_ms=0,
            ui_settle=False, takeover_guard=False, annotate_ttl_ms=60_000,
        )
        runtime, store = runtime or VirtualRuntime(), Store(":memory:")

        async def capture():
            return Image.new("RGB", runtime.size, "white")

        runtime.capture = capture
        engine = AgentEngine(Settings(**{**config, **settings}), runtime, store)

        async def say(text, source="voice"):
            return await asyncio.wait_for(engine.run_task(text, source=source), HANG_S)

        def shown():
            return marks(runtime.overlay_snapshot())

        try:
            yield SimpleNamespace(engine=engine, runtime=runtime, requests=requests, waiting=waiting, say=say, shown=shown)
        finally:
            await engine.close()
            runtime.close()
            store.close()


def said(outcome):
    return [e["data"].get("text") for e in outcome["events"] if e["type"] == "done"]


def codes(outcome):
    return [e["data"].get("code") for e in outcome["events"] if e["type"] == "error"]


def run(scenario):
    asyncio.run(asyncio.wait_for(scenario(), HANG_S * 2))


def test_spoken_changes_need_no_model_and_stay_with_the_drawing():
    async def scenario():
        async with desktop([*FACE, DONE]) as test:
            assert (await test.say("画一个太阳"))["status"] == "done"
            first = test.shown()
            assert len(first) == 3 and test.engine.status()["drawing_focus_ms"] > 50_000
            for text in ("大一点", "往右一点", "打一点", "撤销上一笔"):
                outcome = await test.say(text)
                assert outcome["status"] == "done", text
                assert outcome["events"][-1]["data"].get("reason") == "drawing_changed" or "undo" in said(outcome)[0]
            assert len(test.shown()) == 2
            for _ in range(4):
                await test.say("撤销")
            assert test.shown() == first
            assert "undo" in said(await test.say("清除"))[0] and not test.shown()
            await test.say("撤销")
            assert test.shown() == first
            assert len(test.requests) == 1
    run(scenario)


def test_a_pointer_edit_refreshes_voice_undo_but_cannot_interrupt_an_active_task():
    async def scenario():
        async with desktop([*FACE, DONE], None) as test:
            await test.say("画一个太阳")
            first = test.shown()
            test.engine._drawing_focus_until = 0
            group = test.runtime.overlay_snapshot()["items"][0]["group_id"]
            assert test.engine.edit_drawing(group, remove=True) > 50_000 and not test.shown()
            await test.say("撤销")
            assert test.shown() == first and len(test.requests) == 1
            group = test.runtime.overlay_snapshot()["items"][0]["group_id"]
            task = asyncio.create_task(test.say("擦掉嘴巴"))
            await asyncio.wait_for(test.waiting.wait(), HANG_S)
            assert not test.engine.edit_drawing(group, remove=True) and test.shown() == first
            await test.engine.stop()
            assert (await task)["status"] == "stopped"
    run(scenario)


def test_short_requests_belong_to_the_application_after_a_while_or_another_task():
    async def scenario():
        async with desktop([*FACE, DONE]) as test:
            await test.say("画一个太阳")
            drawing = test.shown()
            test.engine._drawing_focus_until = 0
            assert test.engine._drawing_request("撤销", "voice") is None
            assert test.engine._drawing_request("把太阳变大", "voice").edits
            await test.say("把太阳变大")
            assert test.shown() != drawing and test.engine.status()["drawing_focus_ms"] > 0
            assert test.engine._drawing_request("打开浏览器", "voice") is None
            test.engine.start_task("打开浏览器", source="voice")
            assert test.engine.status()["drawing_focus_ms"] == 0
            await test.engine.stop()
    run(scenario)


@pytest.mark.parametrize("transport", ["direct", "gateway"])
@pytest.mark.parametrize("source,text", [
    ("voice", "把这段英文译成中文"), ("text", "比较这两列数据"),
    ("voice", "Extract the text from the image"), ("text", "Polish this paragraph"),
])
def test_an_unrelated_question_can_receive_an_answer_after_a_drawing(transport, source, text):
    async def scenario():
        plan = Script([{"type": "done", "text": "A response to the new task."}])
        async with scripted_desktop(transport, plan, vision_only=True) as (engine, runtime):
            paint(runtime.drawing_overlay(), "画一个太阳", [disk(200, 200)])
            group = runtime.overlay_snapshot()["items"][0]["group_id"]
            assert engine.edit_drawing(group, dx=10) > 0
            before = runtime.overlay_snapshot()["items"]
            result = await engine.run_task(text, source=source)
            assert result["status"] == "done" and any(e["data"].get("answer") for e in result["events"])
            assert len(plan.requests) == 1 and not plan.requests[0].drawing
            assert not engine.status()["drawing_focus_ms"] and runtime.overlay_snapshot()["items"] == before
            runtime.execute.assert_not_awaited()
    run(scenario)


def test_the_model_changes_only_what_it_was_asked_to():
    async def scenario():
        async with desktop([*FACE, DONE], {"remove": [2]}, {"change": [{"marks": [1], "fill": "#ff0000"}]},
                           {"remove": [1], "actions": [dict(FACE[0], radius=120)]}) as test:
            await test.say("画一个太阳")
            first = test.shown()
            outcome = await test.say("擦掉嘴巴")
            assert outcome["status"] == "done", codes(outcome)
            assert test.shown() == [first[0], first[2]]
            prompt = str(test.requests[1]["messages"])
            assert "画一个太阳" in prompt and "2. curve" in prompt and "3. circle" in prompt
            assert set(test.requests[1]["tools"][0]["function"]["parameters"]["properties"]) == {"remove", "change", "actions"}
            await test.say("换成红色")
            assert test.shown()[0]["fill"].lower().startswith("#ff0000") and test.shown()[1] == first[2]
            # A redrawn part stays below what was painted over it.
            await test.say("脸画得再圆一些")
            assert len(test.shown()) == 2 and test.shown()[1] == first[2] and test.shown()[0]["radius"] > first[0]["radius"]
            for _ in range(3):
                await test.say("撤销")
            assert test.shown() == first and len(test.requests) == 4
    run(scenario)


@pytest.mark.parametrize("bad", [{"remove": [7]}, {"remove": [2], "actions": [dict(FACE[0], x=99_000)]}])
def test_a_rejected_change_leaves_the_drawing_as_it_was(bad):
    async def scenario():
        async with desktop([*FACE, DONE], bad, bad) as test:
            await test.say("画一个太阳")
            first = test.shown()
            outcome = await test.say("擦掉嘴巴")
            assert outcome["status"] == "error" and len(test.requests) == 3
            assert test.shown() == first
            await test.say("大一点")
            await test.say("撤销")
            assert test.shown() == first
    run(scenario)


def test_stop_during_a_change_keeps_the_original():
    async def scenario():
        async with desktop([*FACE, DONE], None) as test:
            await test.say("画一个太阳")
            first = test.shown()
            task = asyncio.create_task(test.say("擦掉嘴巴"))
            await asyncio.wait_for(test.waiting.wait(), HANG_S)
            await test.engine.stop()
            assert (await task)["status"] == "stopped"
            assert test.shown() == first
    run(scenario)


def test_a_correction_after_the_marks_changed_starts_from_the_original():
    async def scenario():
        async with desktop([*FACE, DONE], {"remove": [1, 2], "actions": FACE[:1]}, {"remove": [3]}) as test:
            await test.say("画一个太阳")
            first = test.shown()
            apply = test.engine._apply_mark_changes

            async def interrupted(session, ctx):
                await apply(session, ctx)
                assert len(test.shown()) < len(first)
                test.engine._apply_mark_changes = apply
                assert await test.engine.send_message("不对，擦掉眼睛")
                return "replan"

            test.engine._apply_mark_changes = interrupted
            outcome = await test.say("擦掉嘴巴")
            assert outcome["status"] == "done", codes(outcome)
            assert test.shown() == first[:2]
            # The second attempt still sees all three marks.
            assert "3. circle" in str(test.requests[2]["messages"]) and "擦掉眼睛" in str(test.requests[2]["messages"])
            await test.say("撤销")
            assert test.shown() == first
    run(scenario)


def test_switching_to_another_task_during_a_change_lets_go_of_the_drawing():
    async def scenario():
        async with desktop([*FACE, DONE], None, None) as test:
            await test.say("画一个太阳")
            first = test.shown()
            task = asyncio.create_task(test.say("擦掉嘴巴"))
            await asyncio.wait_for(test.waiting.wait(), HANG_S)
            test.waiting.clear()
            assert await test.engine.send_message("不画了，看看屏幕上有什么")
            await asyncio.wait_for(test.waiting.wait(), HANG_S)
            status = test.engine.status()
            assert not status["sketch"] and status["drawing_focus_ms"] == 0
            assert test.shown() == first
            await test.engine.stop()
            assert (await task)["status"] == "stopped"
            assert test.shown() == first
    run(scenario)


def test_a_connection_without_the_tool_says_so_and_can_still_add():
    async def scenario():
        async with desktop(tools=False) as test:
            overlay = test.runtime.drawing_overlay()
            paint(overlay, "画一个太阳", [disk(300, 300)])
            first = test.shown()
            outcome = await test.say("擦掉太阳的嘴巴")
            assert outcome["status"] == "error" and codes(outcome) == ["drawing_edit_unsupported"]
            assert test.shown() == first and not test.requests
            assert (await test.say("把太阳变大"))["status"] == "done"
    run(scenario)


def test_the_next_change_can_be_sent_as_soon_as_the_last_one_ends():
    async def scenario():
        async with desktop([*FACE, DONE]) as test:
            await test.say("画一个太阳")
            left = test.shown()[0]["x"]
            for _ in range(3):
                test.engine.start_task("往右一点", source="voice")
                while test.engine.state != "idle":
                    await asyncio.sleep(0)
                # A client that has just seen the idle state sends the next change at once.
                await test.engine.settle()
                assert not test.engine.active
            assert test.shown()[0]["x"] > left
    run(scenario)


@pytest.mark.parametrize("request_text,reply,paused", [("画一个太阳", [*FACE, DONE], False), ("open the mail", None, True)])
def test_moving_the_mouse_does_not_hold_up_a_free_drawing(request_text, reply, paused):
    class Desktop(VirtualRuntime):
        mode = "real"
        moves = 0

        def cursor_pos(self):
            self.moves += 40
            return self.moves, 0

    async def scenario():
        async with desktop(reply, runtime=Desktop(), takeover_guard=True) as test:
            task = asyncio.create_task(test.say(request_text))
            while not task.done() and test.engine.state != "paused":
                await asyncio.sleep(0.01)
            assert (test.engine.state == "paused") == paused
            await test.engine.stop()
            assert (await task)["status"] == ("stopped" if paused else "done")
            assert len(test.shown()) == (0 if paused else 3)
    run(scenario)
