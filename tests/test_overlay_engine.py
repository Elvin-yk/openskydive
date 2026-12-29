"""Tests for the renderer-agnostic overlay + ink/canvas scene engine."""

from __future__ import annotations

import time

import pytest
from PIL import Image

from openskydive.actions import Action
from openskydive.backends.overlay_engine import OverlayEngine, OverlayError, OverlayResult

W, H = 320, 240


def _engine(**kwargs) -> OverlayEngine:
    return OverlayEngine((W, H), **kwargs)


def _alpha_pixels(img: Image.Image) -> int:
    if img.mode == "RGBA":
        hist = img.getchannel("A").histogram()
        return sum(hist[1:])
    hist = img.convert("RGB").histogram()
    return W * H - (hist[0] if len(hist) == 256 else 0)


def _is_red(px) -> bool:
    return px[0] > 180 and px[1] < 90 and px[2] < 90 and (len(px) == 3 or px[3] > 180)


def _is_blue(px) -> bool:
    return px[2] > 180 and px[0] < 90 and px[1] < 130 and (len(px) == 3 or px[3] > 180)


def _is_yellow(px) -> bool:
    return px[0] > 200 and px[1] > 200 and px[2] < 90 and (len(px) == 3 or px[3] > 180)


def _is_green(px) -> bool:
    return px[1] > 150 and px[0] < 90 and px[2] < 120 and (len(px) == 3 or px[3] > 180)


# ---------------------------------------------------------------------------
# Basic API + annotate shapes
# ---------------------------------------------------------------------------


def test_initial_state_and_handles_action():
    e = _engine()
    assert e.active_canvas == "default"
    for action_type in (
        "annotate",
        "ink",
        "ink_move",
        "ink_down",
        "ink_up",
        "stroke",
        "hold",
        "append",
        "fill",
        "canvas",
        "canvas_list",
        "clear",
        "release",
        "stop",
        "hangup",
    ):
        assert e.handles_action(action_type) is True
    for action_type in ("click", "drag", "key", "wait", "done", "noop"):
        assert e.handles_action(action_type) is False

    canvases = e.canvas_list()
    assert len(canvases) == 1
    assert canvases[0]["id"] == "default"
    assert canvases[0]["title"] == "Default"

    snap = e.snapshot()
    assert snap["screen"] == [W, H]
    assert snap["active_canvas"] == "default"
    assert snap["items"] == []
    assert snap["canvases"][0]["id"] == "default"

    listed = e.apply(Action(type="canvas_list"))
    assert isinstance(listed, OverlayResult)
    assert listed.ok is True
    assert [c["id"] for c in listed.data] == ["default"]

    # Input image starts fully transparent.
    img = e.render_pil()
    assert img.mode == "RGBA"
    assert img.size == (W, H)
    assert _alpha_pixels(img) == 0


ANNOTATE_CASES = [
    ("circle", dict(x=80, y=80, radius=30, color="red")),
    ("arrow", dict(x=30, y=30, to_x=150, to_y=90, color="red")),
    ("rect", dict(x=40, y=40, to_x=140, to_y=100, color="blue")),
    ("highlight", dict(x=40, y=40, to_x=140, to_y=80, color="#fbbf24")),
    ("text", dict(x=20, y=20, text="Hello", color="white", size=20)),
    ("line", dict(x=20, y=120, to_x=200, to_y=120, color="lime")),
    ("ellipse", dict(x=60, y=40, to_x=170, to_y=90, rotation_degrees=35, color="blue", fill="red")),
    ("arc", dict(x=100, y=100, radius=40, start_degrees=0, end_degrees=180, color="red")),
    ("polyline", dict(points=[[20, 20], [80, 60], [160, 30]], color="red", fill="yellow")),
    ("label", dict(x=30, y=30, text="Label", color="white")),
    ("platter", dict(x=50, y=50, to_x=200, to_y=120, tint="#ff0000", color="blue")),
]


@pytest.mark.parametrize("shape,kwargs", ANNOTATE_CASES)
def test_every_annotate_shape_applies_and_renders(shape, kwargs):
    e = _engine()
    res = e.apply(Action(type="annotate", shape=shape, **kwargs))
    assert res.ok
    snap = e.snapshot()
    assert len(snap["items"]) == 1
    item = snap["items"][0]
    assert item["kind"] == "annotation"
    assert item["shape"] == shape
    assert item["canvas_id"] == "default"
    assert item["id"]
    assert item["created_at"] is not None
    assert item["expires_at"] is not None
    img = e.render_pil()
    assert img.mode == "RGBA"
    assert _alpha_pixels(img) > 0


def test_circle_radius_line_endpoints_text_and_platter_pixels():
    e = _engine()
    e.apply(Action(type="annotate", shape="circle", x=80, y=80, radius=30, color="red"))
    item = e.snapshot()["items"][0]
    assert item["radius"] == 30
    assert item["color"] == "#ff0000"
    img = e.render_pil()
    assert _is_red(img.getpixel((110, 80)))
    assert _is_red(img.getpixel((80, 50)))
    # The circle is an outline (no fill), so its center is untouched.
    assert img.getpixel((80, 80))[3] == 0
    assert img.getpixel((10, 10))[3] == 0

    e2 = _engine()
    e2.apply(Action(type="annotate", shape="line", x=20, y=120, to_x=200, to_y=120, color="red"))
    img2 = e2.render_pil()
    assert _is_red(img2.getpixel((20, 120)))
    assert _is_red(img2.getpixel((200, 120)))
    assert _is_red(img2.getpixel((100, 120)))

    e3 = _engine()
    res = e3.apply(Action(type="annotate", shape="text", text="Hi", color="white", size=24))
    assert res.ok
    item3 = e3.snapshot()["items"][0]
    assert item3["x"] is None and item3["y"] is None
    img3 = e3.render_pil()
    # Text without coordinates is centered and visible.
    assert _alpha_pixels(img3) > 10
    assert img3.getpixel((W // 2, H // 2))[3] > 0 or _alpha_pixels(img3) > 10
    # Explicit coordinates anchor top-left.
    e3.clear()
    e3.apply(Action(type="annotate", shape="text", x=10, y=10, text="Hi", color="white", size=24))
    img4 = e3.render_pil()
    assert _alpha_pixels(img4) > 0
    assert img4.getpixel((250, 200))[3] == 0

    e5 = _engine()
    res = e5.apply(Action(type="annotate", shape="platter", x=50, y=50, to_x=200, to_y=120, fill="yellow", color="blue"))
    assert res.ok
    item5 = e5.snapshot()["items"][0]
    assert item5["shape"] == "platter"
    assert item5["fill"] == "#ffff00"
    assert item5["color"] == "#0000ff"
    img5 = e5.render_pil()
    assert _is_yellow(img5.getpixel((120, 80)))


def test_annotate_validation_errors():
    e = _engine()
    with pytest.raises(OverlayError):
        e.apply(Action(type="annotate", shape="arrow", x=10, y=10, to_x=50))
    with pytest.raises(OverlayError):
        e.apply(Action(type="annotate", shape="circle", x=10, y=10, radius=5, to_x=50, to_y=50))
    with pytest.raises(OverlayError):
        e.apply(Action(type="annotate", shape="label", x=10, y=10))
    with pytest.raises(OverlayError):
        e.apply(Action(type="annotate", shape="polyline", points=[[10, 10]]))
    with pytest.raises(OverlayError):
        e.apply(Action(type="annotate", shape="unknown", x=10, y=10))
    with pytest.raises(OverlayError):
        e.apply(Action(type="annotate", shape="text", text=""))
    with pytest.raises(OverlayError):
        e.apply(Action(type="annotate", shape="rect", x=10, y=10, color="not-a-real-color"))
    with pytest.raises(OverlayError):
        e.apply(Action(type="annotate", shape="circle", x=10, y=10, radius=-5))
    assert e.snapshot()["items"] == []


# ---------------------------------------------------------------------------
# Paint-style flow
# ---------------------------------------------------------------------------


def test_paint_style_flow_pen_circle_selection_fill():
    e = _engine()
    # 1. Atomic red pen line.
    e.apply(Action(type="ink", tool="pen", points=[[20, 20], [200, 20]], color="#ff0000", width=6))
    img = e.render_pil()
    assert _is_red(img.getpixel((100, 20)))
    snap = e.snapshot()
    assert snap["items"][0]["kind"] == "ink"
    assert snap["items"][0]["color"] == "#ff0000"
    assert snap["items"][0]["points"] == [[20, 20], [200, 20]]

    # 2. Blue annotate circle.
    e.apply(Action(type="annotate", shape="circle", x=100, y=100, radius=25, color="blue"))
    snap = e.snapshot()
    circle_item = [it for it in snap["items"] if it["kind"] == "annotation"][0]
    assert circle_item["color"] == "#0000ff"
    img = e.render_pil()
    assert _is_blue(img.getpixel((125, 100)))
    assert _is_red(img.getpixel((100, 20)))

    # 3. Selection polygon + yellow fill -> interior yellow.
    e.apply(
        Action(
            type="ink",
            tool="selection",
            op="select",
            points=[[40, 140], [120, 140], [120, 200], [40, 200]],
        )
    )
    snap = e.snapshot()
    sel_items = [it for it in snap["items"] if it["kind"] == "selection"]
    assert len(sel_items) == 1
    assert sel_items[0]["closed"] is True
    assert e.active_selection == [[40, 140], [120, 140], [120, 200], [40, 200]]

    fill_res = e.apply(Action(type="fill", color="yellow"))
    assert fill_res.ok
    snap = e.snapshot()
    fill_items = [it for it in snap["items"] if it["kind"] == "fill"]
    assert len(fill_items) == 1
    assert fill_items[0]["fill"] == "#ffff00"
    assert fill_items[0]["color"] == "#ffff00"
    img = e.render_pil()
    assert _is_yellow(img.getpixel((80, 170)))

    # 4. Snapshot item colors are canonical SVG-like hex strings.
    colors = {it.get("color") for it in snap["items"]}
    assert "#ff0000" in colors
    assert "#0000ff" in colors
    assert "#ffff00" in colors


# ---------------------------------------------------------------------------
# Low-level stateful ink
# ---------------------------------------------------------------------------


def test_low_level_pen_stroke_flow_and_state_errors():
    e = _engine()
    # stroke configures defaults but does not draw.
    res = e.apply(Action(type="stroke", tool="pen", color="red", width=8))
    assert res.ok
    assert e.snapshot()["items"] == []
    assert _alpha_pixels(e.render_pil()) == 0

    # append requires an active down tool.
    with pytest.raises(OverlayError):
        e.apply(Action(type="append", points=[[40, 30]]))

    e.apply(Action(type="ink_down", x=20, y=30))
    assert e.tool_down is True
    assert e.active_tool == "pen"
    assert len(e.current_points) == 1

    # A second ink_down must not implicitly lift the first.
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink_down", x=90, y=90))
    assert e.tool_down is True

    e.apply(Action(type="append", points=[[60, 30], [100, 30]]))
    e.apply(Action(type="ink_move", x=140, y=30))
    up = e.apply(Action(type="ink_up", x=180, y=30, speed=500))
    assert up.ok
    assert e.tool_down is False
    assert e.current_points == []

    snap = e.snapshot()
    assert len(snap["items"]) == 1
    item = snap["items"][0]
    assert item["kind"] == "ink"
    assert item["tool"] == "pen"
    assert item["color"] == "#ff0000"
    assert item["width"] == 8.0
    assert item["speed"] == 500
    assert item["points"] == [[20, 30], [60, 30], [100, 30], [140, 30], [180, 30]]
    img = e.render_pil()
    assert _is_red(img.getpixel((100, 30)))
    assert _is_red(img.getpixel((150, 30)))

    # ink_up when idle is an idempotent no-op (with or without x/y).
    idle = e.apply(Action(type="ink_up"))
    assert idle.ok
    idle2 = e.apply(Action(type="ink_up", x=5, y=5))
    assert idle2.ok
    assert len(e.snapshot()["items"]) == 1


def test_low_level_hold_append_move_and_release_lift():
    e = _engine()
    # hold without a down tool is accepted (anchor dwell).
    hold_idle = e.apply(Action(type="hold", duration_ms=120, x=40, y=40))
    assert hold_idle.ok
    assert e.last_hold_ms == 120

    e.apply(Action(type="stroke", tool="pen", color="green", width=4))
    e.apply(Action(type="ink_move", x=10, y=50))
    assert e.snapshot()["items"] == []

    e.apply(Action(type="ink_down", x=20, y=50))
    e.apply(Action(type="append", points=[[40, 50], [60, 50]], speed=300))
    assert e._stroke is not None and e._stroke["speed"] == 300
    h = e.apply(Action(type="hold", duration_ms=250, x=80, y=50, speed=450))
    assert h.ok
    assert e.last_hold_ms == 250
    assert len(e.current_points) == 4
    e.apply(Action(type="ink_up"))
    snap = e.snapshot()
    assert len(snap["items"]) == 1
    item = snap["items"][0]
    assert item["kind"] == "ink"
    assert item["color"] == "#008000"
    assert item["speed"] == 450
    assert item["points"] == [[20, 50], [40, 50], [60, 50], [80, 50]]

    # move while up only moves the anchor and does not extend a stroke.
    e.apply(Action(type="ink_move", x=200, y=200))
    assert e.current_points == []
    assert len(e.snapshot()["items"]) == 1

    # release lifts and commits the partial stroke safely.
    e.apply(Action(type="ink_down", x=20, y=90, tool="pen"))
    e.apply(Action(type="ink_move", x=50, y=90))
    rel = e.apply(Action(type="release"))
    assert rel.ok
    assert e.tool_down is False
    snap = e.snapshot()
    assert len(snap["items"]) == 2
    assert snap["items"][-1]["points"] == [[20, 90], [50, 90]]

    # stop / hangup also lift safely.
    e.apply(Action(type="ink_down", x=20, y=110, tool="pen"))
    stopped = e.apply(Action(type="stop"))
    assert stopped.ok and e.tool_down is False
    assert len(e.snapshot()["items"]) == 3
    e.apply(Action(type="ink_down", x=20, y=120, tool="pen"))
    hung = e.apply(Action(type="hangup"))
    assert hung.ok and e.tool_down is False
    assert len(e.snapshot()["items"]) == 4

    # lift() public method commits partial stroke.
    e.apply(Action(type="ink_down", x=30, y=130, tool="pen"))
    e.apply(Action(type="ink_move", x=60, y=130))
    e.lift()
    assert e.tool_down is False
    assert len(e.snapshot()["items"]) == 5


def test_low_level_stroke_and_down_tool_restrictions():
    e = _engine()
    with pytest.raises(OverlayError):
        e.apply(Action(type="stroke"))
    with pytest.raises(OverlayError):
        e.apply(Action(type="stroke", tool="text1"))
    with pytest.raises(OverlayError):
        e.apply(Action(type="stroke", tool="bogus"))
    with pytest.raises(OverlayError):
        e.apply(Action(type="stroke", width=0))

    with pytest.raises(OverlayError):
        e.apply(Action(type="ink_down", x=10, y=10, tool="selection", color="red"))
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink_down", x=10, y=10, tool="selection", width=4))
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink_down", x=10, y=10, tool="selection", speed=100))
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink_down", x=10, y=10, tool="eraser", color="red"))
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink_down", x=10, y=10, tool="bg", speed=100))
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink_down", x=10, y=10, tool="text1"))
    assert e.tool_down is False

    # stroke tool=selection via ink_down works without color/width/speed.
    res = e.apply(Action(type="ink_down", x=20, y=20, tool="selection"))
    assert res.ok
    e.apply(Action(type="ink_up"))
    assert e.tool_down is False

    # hold validation.
    with pytest.raises(OverlayError):
        e.apply(Action(type="hold", duration_ms=0))
    with pytest.raises(OverlayError):
        e.apply(Action(type="hold", duration_ms=100, x=10))
    with pytest.raises(OverlayError):
        e.apply(Action(type="hold", duration_ms=100, speed=200))


def test_fill_by_id_and_selection_clipboard_copy_cut_paste():
    e = _engine()
    # fill without a selection or id errors.
    with pytest.raises(OverlayError):
        e.apply(Action(type="fill", color="yellow"))

    # fill by id on a closed polyline annotation.
    square = [[40, 120], [100, 120], [100, 180], [40, 180]]
    e.apply(Action(type="annotate", shape="polyline", points=square, color="red", drawing_id="p1"))
    res = e.apply(Action(type="fill", color="yellow", drawing_id="p1"))
    assert res.ok
    item = e.snapshot()["items"][0]
    assert item["id"] == "p1"
    assert item["fill"] == "#ffff00"
    img = e.render_pil()
    assert _is_yellow(img.getpixel((70, 150)))
    # fill by id does not alter active selection.
    assert e.active_selection is None

    with pytest.raises(OverlayError):
        e.apply(Action(type="fill", color="blue", drawing_id="missing"))
    e.apply(Action(type="annotate", shape="line", x=1, y=1, to_x=20, to_y=20, drawing_id="ln"))
    with pytest.raises(OverlayError):
        e.apply(Action(type="fill", color="blue", drawing_id="ln"))

    # Low-level selection gesture: down/append/up closes polygon.
    e.apply(Action(type="stroke", tool="selection"))
    e.apply(Action(type="ink_down", x=150, y=40))
    e.apply(Action(type="append", points=[[220, 40], [220, 100]]))
    up = e.apply(Action(type="ink_up", x=150, y=100))
    assert up.ok
    snap = e.snapshot()
    sel = [it for it in snap["items"] if it["kind"] == "selection"][-1]
    assert sel["closed"] is True
    assert sel["points"] == [[150, 40], [220, 40], [220, 100], [150, 100]]
    assert sel["active"] is True
    assert e.active_selection == [[150, 40], [220, 40], [220, 100], [150, 100]]
    assert len(e.active_selection) == 4

    # fill active selection keeps selection active and creates filled polygon.
    fill_res = e.apply(Action(type="fill", color="yellow"))
    assert fill_res.ok
    assert e.active_selection == [[150, 40], [220, 40], [220, 100], [150, 100]]
    snap = e.snapshot()
    fill_item = [it for it in snap["items"] if it["kind"] == "fill"][-1]
    assert fill_item["fill"] == "#ffff00"
    assert fill_item["points"] == [[150, 40], [220, 40], [220, 100], [150, 100]]
    assert _is_yellow(e.render_pil().getpixel((180, 70)))

    # copy stores clipboard and keeps selection.
    copy_res = e.apply(Action(type="ink", tool="selection", op="copy"))
    assert copy_res.ok
    assert e.clipboard == [[150, 40], [220, 40], [220, 100], [150, 100]]
    assert e.active_selection is not None

    # cut stores clipboard and removes the active selection outline only.
    before_ids = {it["id"] for it in e.snapshot()["items"]}
    cut_res = e.apply(Action(type="ink", tool="selection", op="cut"))
    assert cut_res.ok
    assert e.clipboard == [[150, 40], [220, 40], [220, 100], [150, 100]]
    assert e.active_selection is None
    after_ids = {it["id"] for it in e.snapshot()["items"]}
    assert sel["id"] not in after_ids
    assert before_ids - {sel["id"]} == after_ids

    # paste at x,y shifts bounding-box top-left to (x,y) and activates it.
    paste_res = e.apply(Action(type="ink", tool="selection", op="paste", x=230, y=130))
    assert paste_res.ok
    pasted = e.snapshot()["items"][-1]
    assert pasted["kind"] == "fill"
    assert pasted["op"] == "paste"
    assert pasted["points"] == [[230, 130], [300, 130], [300, 190], [230, 190]]
    assert e.active_selection == pasted["points"]
    pasted_img = e.render_pil()
    pasted_px = pasted_img.getpixel((250, 150))
    assert pasted_px[3] > 0
    assert pasted_px[0] > 200 and pasted_px[1] > 150 and pasted_px[2] < 100


def test_selection_paste_without_clipboard_and_atomic_selection_copy():
    e = _engine()
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink", tool="selection", op="paste"))
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink", tool="selection", op="copy"))
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink", tool="selection", op="cut"))

    # Atomic selection select then copy/paste without optional position.
    poly = [[10, 10], [80, 10], [80, 60], [10, 60]]
    res = e.apply(Action(type="ink", tool="selection", op="select", points=poly))
    assert res.ok
    e.apply(Action(type="ink", tool="selection", op="copy"))
    assert e.clipboard == poly
    paste = e.apply(Action(type="ink", tool="selection", op="paste"))
    assert paste.ok
    last = e.snapshot()["items"][-1]
    assert last["op"] == "paste"
    assert last["points"] == poly
    assert e.active_selection == poly


# ---------------------------------------------------------------------------
# Eraser
# ---------------------------------------------------------------------------


def test_eraser_removes_strokes_and_annotations_visibly():
    e = _engine()
    e.apply(Action(type="ink", tool="pen", points=[[20, 50], [250, 50]], color="#ff0000", width=6, drawing_id="s1"))
    e.apply(Action(type="annotate", shape="circle", x=100, y=150, radius=25, color="red", drawing_id="c1"))
    img = e.render_pil()
    assert _is_red(img.getpixel((100, 50)))
    assert _is_red(img.getpixel((125, 150)))

    # Erase the line at x=100; circle at y=150 is far away.
    res = e.apply(Action(type="ink", tool="eraser", points=[[100, 50]], width=20))
    assert res.ok
    assert "s1" in res.data["erased"]
    snap = e.snapshot()
    ids = {it["id"] for it in snap["items"]}
    assert "s1" not in ids
    assert "c1" in ids
    img = e.render_pil()
    assert not _is_red(img.getpixel((100, 50)))
    assert img.getpixel((100, 50))[3] == 0
    assert _is_red(img.getpixel((125, 150)))

    # Eraser rejects color.
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink", tool="eraser", color="red", points=[[10, 10]]))

    # Low-level eraser: stroke tool=eraser, down/move/up removes circle.
    e.apply(Action(type="stroke", tool="eraser", width=80))
    e.apply(Action(type="ink_down", x=125, y=150))
    e.apply(Action(type="ink_move", x=125, y=150))
    up = e.apply(Action(type="ink_up"))
    assert up.ok
    assert e.snapshot()["items"] == []
    img = e.render_pil()
    assert _alpha_pixels(img) == 0


# ---------------------------------------------------------------------------
# bg + text1
# ---------------------------------------------------------------------------


def test_bg_on_move_down_up_off_and_text1():
    e = _engine()
    # bg move/down require an active bg overlay.
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink", tool="bg", op="move", x=10, y=10))
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink", tool="bg", op="down"))
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink", tool="bg", op="on", color="bad-color"))

    on = e.apply(Action(type="ink", tool="bg", op="on", color="#ff0000"))
    assert on.ok
    assert e.bg_state["active"] is True
    snap = e.snapshot()
    tint = [it for it in snap["items"] if it["kind"] == "bg" and it["mode"] == "tint"][0]
    assert tint["color"] == "#ff0000"
    assert tint["expires_at"] is None
    img = e.render_pil()
    px = img.getpixel((5, 5))
    assert px[3] > 0
    assert px[0] > 0

    mv = e.apply(Action(type="ink", tool="bg", op="move", x=100, y=100, speed=500))
    assert mv.ok
    assert e._anchor == [100, 100]

    with pytest.raises(OverlayError):
        e.apply(Action(type="ink", tool="bg", op="down", speed=100))

    down = e.apply(Action(type="ink", tool="bg", op="down", color="blue", width=6))
    assert down.ok
    assert e.tool_down is True
    assert e.active_tool == "bg"
    assert e.current_points == [[100, 100]]

    # A second down while bg marker is down fails closed.
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink", tool="bg", op="down"))

    e.apply(Action(type="ink", tool="bg", op="move", x=160, y=100))
    up = e.apply(Action(type="ink", tool="bg", op="up"))
    assert up.ok
    assert e.tool_down is False
    snap = e.snapshot()
    marker = [it for it in snap["items"] if it["kind"] == "bg" and it["mode"] == "marker"][0]
    assert marker["points"] == [[100, 100], [160, 100]]
    assert marker["color"] == "#0000ff"
    assert marker["width"] == 6.0
    img = e.render_pil()
    assert _is_blue(img.getpixel((130, 100)))

    # lift form behaves like up when idle.
    assert e.apply(Action(type="ink", tool="bg", op="lift")).ok

    off = e.apply(Action(type="ink", tool="bg", op="off"))
    assert off.ok
    assert e.bg_state["active"] is False
    snap = e.snapshot()
    assert [it for it in snap["items"] if it.get("mode") == "tint"] == []
    assert any(it["id"] == marker["id"] for it in snap["items"])
    img = e.render_pil()
    assert img.getpixel((5, 5))[3] == 0
    # off is idempotent.
    assert e.apply(Action(type="ink", tool="bg", op="off")).ok

    # Low-level ink_down tool=bg creates a marker item.
    e.apply(Action(type="ink", tool="bg", op="on", color="#ff0000"))
    low_down = e.apply(Action(type="ink_down", x=40, y=180, tool="bg", color="lime", width=5))
    assert low_down.ok
    e.apply(Action(type="append", points=[[100, 180]]))
    low_up = e.apply(Action(type="ink_up"))
    assert low_up.ok
    markers = [it for it in e.snapshot()["items"] if it["kind"] == "bg" and it["mode"] == "marker"]
    assert len(markers) == 2
    assert markers[-1]["points"] == [[40, 180], [100, 180]]
    assert markers[-1]["color"] == "#00ff00"
    assert _is_green(e.render_pil().getpixel((70, 180)))

    # text1 atomic overlay.
    t = e.apply(Action(type="ink", tool="text1", x=20, y=30, text="Hi", color="white", size=24))
    assert t.ok
    text_items = [it for it in e.snapshot()["items"] if it["kind"] == "text"]
    assert len(text_items) == 1
    assert text_items[0]["text"] == "Hi"
    assert text_items[0]["color"] == "#ffffff"
    img = e.render_pil()
    assert _alpha_pixels(img) > 0
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink", tool="text1", x=20, y=30, text=""))


# ---------------------------------------------------------------------------
# Canvases
# ---------------------------------------------------------------------------


def test_canvas_create_select_clear_close_and_isolation():
    e = _engine()
    create = e.apply(Action(type="canvas", op="create", drawing_id="c1", title="Work"))
    assert create.ok
    assert e.active_canvas == "default"  # create does not switch active
    assert create.data["title"] == "Work"

    auto = e.apply(Action(type="canvas", op="create"))
    assert auto.ok
    assert auto.data["id"] == "c2"  # c1 taken by explicit id

    canvases = e.canvas_list()
    assert [c["id"] for c in canvases] == ["default", "c1", "c2"]
    assert canvases[1]["title"] == "Work"
    assert canvases[2]["title"] == "c2"

    # Duplicate id and bad metadata fail closed.
    with pytest.raises(OverlayError):
        e.apply(Action(type="canvas", op="create", drawing_id="c1"))
    with pytest.raises(OverlayError):
        e.apply(Action(type="canvas", op="create", title="x" * 201))
    with pytest.raises(OverlayError):
        e.apply(Action(type="canvas", op="create", drawing_id="bad id"))
    with pytest.raises(OverlayError):
        e.apply(Action(type="canvas", op="select", drawing_id="nope"))
    with pytest.raises(OverlayError):
        e.apply(Action(type="canvas", op="select"))
    with pytest.raises(OverlayError):
        e.apply(Action(type="canvas", op="create", drawing_id="ok1", title=""))
    with pytest.raises(OverlayError):
        e.apply(Action(type="canvas", op="select", drawing_id="default", title="nope"))

    # Annotation isolation per canvas.
    e.apply(Action(type="annotate", shape="circle", x=60, y=60, radius=20, color="red", drawing_id="def-circle"))
    assert e.apply(Action(type="canvas", op="select", drawing_id="c1")).ok
    assert e.active_canvas == "c1"
    e.apply(Action(type="annotate", shape="circle", x=200, y=120, radius=20, color="blue", drawing_id="work-circle"))
    snap_c1 = e.snapshot()
    assert snap_c1["active_canvas"] == "c1"
    assert [it["id"] for it in snap_c1["items"]] == ["work-circle"]
    img_c1 = e.render_pil()
    assert _is_blue(img_c1.getpixel((220, 120)))
    assert img_c1.getpixel((80, 60))[3] == 0

    assert e.apply(Action(type="canvas", op="select", drawing_id="default")).ok
    snap_def = e.snapshot()
    assert [it["id"] for it in snap_def["items"]] == ["def-circle"]
    img_def = e.render_pil()
    assert _is_red(img_def.getpixel((80, 60)))
    assert img_def.getpixel((220, 120))[3] == 0

    # clear action clears only the active canvas.
    e.apply(Action(type="canvas", op="select", drawing_id="c1"))
    clear_res = e.apply(Action(type="clear"))
    assert clear_res.ok
    assert clear_res.data["count"] == 1
    assert e.snapshot()["items"] == []
    e.apply(Action(type="canvas", op="select", drawing_id="default"))
    assert [it["id"] for it in e.snapshot()["items"]] == ["def-circle"]

    # canvas clear by explicit id clears that canvas without switching active.
    e.apply(Action(type="canvas", op="select", drawing_id="c1"))
    e.apply(Action(type="annotate", shape="rect", x=10, y=10, to_x=50, to_y=50, color="red", drawing_id="r1"))
    e.apply(Action(type="canvas", op="clear", drawing_id="default"))
    assert e.active_canvas == "c1"
    assert [it["id"] for it in e.snapshot()["items"]] == ["r1"]
    e.apply(Action(type="canvas", op="select", drawing_id="default"))
    assert e.snapshot()["items"] == []

    # close removes canvas and its items; closing active selects another.
    e.apply(Action(type="canvas", op="select", drawing_id="c1"))
    close_res = e.apply(Action(type="canvas", op="close", drawing_id="c1"))
    assert close_res.ok
    assert "c1" not in [c["id"] for c in e.canvas_list()]
    assert e.active_canvas == "default"
    assert e.snapshot()["items"] == []
    with pytest.raises(OverlayError):
        e.apply(Action(type="canvas", op="close", drawing_id="c1"))

    # Closing the last remaining canvas is rejected.
    e2 = _engine()
    with pytest.raises(OverlayError):
        e2.apply(Action(type="canvas", op="close", drawing_id="default"))
    assert e2.active_canvas == "default"

    # Closing the active default canvas when another exists selects the other.
    e2.apply(Action(type="canvas", op="create", drawing_id="other", title="Other"))
    close_default = e2.apply(Action(type="canvas", op="close", drawing_id="default"))
    assert close_default.ok
    assert e2.active_canvas == "other"
    assert [c["id"] for c in e2.canvas_list()] == ["other"]


def test_canvas_limit_32_and_clear_method_only_active():
    e = _engine()
    for i in range(31):
        res = e.apply(Action(type="canvas", op="create", drawing_id=f"c{i}"))
        assert res.ok
    assert len(e.canvas_list()) == 32
    with pytest.raises(OverlayError):
        e.apply(Action(type="canvas", op="create", drawing_id="one-too-many"))
    assert len(e.canvas_list()) == 32

    # clear() method clears only the active canvas.
    e.apply(Action(type="canvas", op="select", drawing_id="c0"))
    e.apply(Action(type="annotate", shape="circle", x=50, y=50, radius=15, color="red"))
    e.apply(Action(type="canvas", op="select", drawing_id="c1"))
    e.apply(Action(type="annotate", shape="circle", x=90, y=90, radius=15, color="blue"))
    e.clear()
    assert e.snapshot()["items"] == []
    e.apply(Action(type="canvas", op="select", drawing_id="c0"))
    assert len(e.snapshot()["items"]) == 1
    # clearing a nonexistent canvas raises.
    with pytest.raises(OverlayError):
        e.clear("missing")


# ---------------------------------------------------------------------------
# TTL expiry
# ---------------------------------------------------------------------------


def test_ttl_expiry_via_injected_now_and_snapshot_purge():
    e = _engine()
    e.apply(Action(type="annotate", shape="circle", x=50, y=50, radius=10, color="red", ttl_ms=1000), now=100.0)
    item = e.snapshot(now=100.0)["items"][0]
    assert item["created_at"] == 100.0
    assert item["expires_at"] == 101.0
    assert len(e.snapshot(now=100.999)["items"]) == 1
    assert _alpha_pixels(e.render_pil(now=100.999)) > 0
    # expires_at <= now -> purged.
    assert e.snapshot(now=101.0)["items"] == []
    assert _alpha_pixels(e.render_pil(now=101.0)) == 0

    # render_pil also purges; later snapshot stays empty.
    e.apply(Action(type="annotate", shape="circle", x=50, y=50, radius=10, color="red", ttl_ms=500), now=200.0)
    assert len(e.snapshot(now=200.0)["items"]) == 1
    assert _alpha_pixels(e.render_pil(now=200.5)) == 0
    assert e.snapshot(now=200.5)["items"] == []


def test_ttl_precedence_action_ttl_over_param_and_default():
    # action.ttl_ms wins over the apply(ttl_ms=...) override.
    e = _engine(default_ttl_ms=4000)
    e.apply(
        Action(type="annotate", shape="circle", x=10, y=10, radius=5, drawing_id="a", ttl_ms=2000),
        now=0.0,
        ttl_ms=500,
    )
    assert e.snapshot(now=0.0)["items"][0]["expires_at"] == 2.0

    # action.ttl_ms == 0 falls back to the apply ttl_ms override.
    e.apply(
        Action(type="annotate", shape="circle", x=20, y=10, radius=5, drawing_id="b", ttl_ms=0),
        now=0.0,
        ttl_ms=500,
    )
    by_id = {it["id"]: it for it in e.snapshot(now=0.0)["items"]}
    assert by_id["b"]["expires_at"] == 0.5

    # no action ttl -> apply ttl_ms override.
    e.apply(Action(type="annotate", shape="circle", x=30, y=10, radius=5, drawing_id="c"), now=0.0, ttl_ms=750)
    by_id = {it["id"]: it for it in e.snapshot(now=0.0)["items"]}
    assert by_id["c"]["expires_at"] == 0.75

    # no action ttl and no override -> default_ttl_ms.
    e.apply(Action(type="annotate", shape="circle", x=40, y=10, radius=5, drawing_id="d"), now=0.0)
    by_id = {it["id"]: it for it in e.snapshot(now=0.0)["items"]}
    assert by_id["d"]["expires_at"] == 4.0
    # action ttl_ms priority applies to atomic ink too.
    e.apply(Action(type="ink", tool="pen", points=[[1, 1]], drawing_id="p", ttl_ms=1234), now=0.0, ttl_ms=9999)
    by_id = {it["id"]: it for it in e.snapshot(now=0.0)["items"]}
    assert by_id["p"]["expires_at"] == 1.234


def test_low_level_ink_ttl_and_canvas_list_purges_expired():
    e = _engine()
    e.apply(Action(type="ink_down", x=10, y=10, tool="pen"), now=50.0, ttl_ms=500)
    e.apply(Action(type="ink_up", x=60, y=10), now=50.05)
    item = e.snapshot(now=50.1)["items"][0]
    assert item["created_at"] == 50.0
    assert item["expires_at"] == 50.5
    assert len(e.snapshot(now=50.499)["items"]) == 1
    assert e.snapshot(now=50.5)["items"] == []

    # canvas_list() purges expired items using the real monotonic clock.
    now = time.monotonic()
    e2 = _engine()
    e2.apply(Action(type="annotate", shape="circle", x=20, y=20, radius=5, color="red"), now=now - 10.0, ttl_ms=1)
    assert e2.canvas_list()[0]["item_count"] == 0
    assert e2.snapshot()["items"] == []


# ---------------------------------------------------------------------------
# render_pil background compositing
# ---------------------------------------------------------------------------


def test_render_pil_background_composite_returns_rgb_and_does_not_mutate_input():
    e = _engine()
    e.apply(Action(type="annotate", shape="line", x=20, y=120, to_x=300, to_y=120, color="red"))
    bg = Image.new("RGB", (W, H), (10, 20, 30))
    # Add a distinctive pixel to also verify the input is untouched.
    bg.putpixel((0, 0), (1, 2, 3))
    before = bg.tobytes()

    out = e.render_pil(background=bg)
    assert out.mode == "RGB"
    assert out.size == (W, H)
    assert bg.tobytes() == before
    assert bg.getpixel((0, 0)) == (1, 2, 3)
    assert out.getpixel((0, 0)) == (1, 2, 3)
    assert out.getpixel((100, 10)) == (10, 20, 30)
    line_px = out.getpixel((100, 120))
    assert _is_red(line_px)
    assert line_px != (10, 20, 30)

    # Overlay-only mode stays transparent and does not modify the background.
    overlay = e.render_pil()
    assert overlay.mode == "RGBA"
    assert overlay.getpixel((100, 10))[3] == 0
    assert _is_red(overlay.getpixel((100, 120)))
    assert bg.tobytes() == before

    # Mismatched background dimensions fail closed.
    with pytest.raises(OverlayError):
        e.render_pil(background=Image.new("RGB", (10, 10), (0, 0, 0)))


# ---------------------------------------------------------------------------
# Colors, updates, dismissal, misc validation
# ---------------------------------------------------------------------------


def test_color_canonicalization_and_id_replacement_and_dismiss():
    e = _engine()
    e.apply(Action(type="annotate", shape="circle", x=50, y=50, radius=10, color="red", drawing_id="same"))
    e.apply(Action(type="annotate", shape="circle", x=80, y=80, radius=10, color="#11223344", drawing_id="same"))
    items = e.snapshot()["items"]
    assert len(items) == 1
    assert items[0]["id"] == "same"
    assert items[0]["x"] == 80
    assert items[0]["color"] == "#11223344"

    e.apply(Action(type="ink", tool="pen", points=[[10, 10]], color="transparent", drawing_id="t"))
    t_item = [it for it in e.snapshot()["items"] if it["id"] == "t"][0]
    assert t_item["color"] == "#00000000"

    # Default pen palette by tool index.
    e.apply(Action(type="ink", tool="pen2", points=[[5, 5]]))
    assert [it for it in e.snapshot()["items"] if it.get("tool") == "pen2"][0]["color"] == "#ef4444"
    e.apply(Action(type="ink", tool="pen", points=[[5, 5]]))
    assert [it for it in e.snapshot()["items"] if it.get("tool") == "pen" and it["id"].startswith("ink")][-1]["color"] == "#fbbf24"

    # dismiss_id / dismiss_at (user dismissal, no permission required).
    assert e.dismiss_id("same") is True
    assert e.dismiss_id("same") is False
    e.apply(Action(type="annotate", shape="rect", x=20, y=20, to_x=100, to_y=80, color="red", drawing_id="r"))
    assert e.dismiss_at(50, 50) is True
    assert [it["id"] for it in e.snapshot()["items"]].count("r") == 0


def test_misc_invalid_actions_and_close():
    e = _engine()
    with pytest.raises(OverlayError):
        e.apply(Action(type="click", x=10, y=10))
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink", tool="pen"))
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink", tool="unknown", points=[[1, 1]]))
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink", tool="pen", points=[[1, 1]], color="bogus"))
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink", tool="pen", points=[[1, 1]] * 513))
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink_down", x=1, y=1, canvas_id="missing"))
    with pytest.raises(OverlayError):
        e.apply(Action(type="annotate", shape="circle", x=1, y=1, canvas_id="missing"))
    with pytest.raises(OverlayError):
        e.apply(Action(type="append", points=[]))
    with pytest.raises(OverlayError):
        e.apply(Action(type="hold", duration_ms=10, x=5))
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink_move", x=5, y=5, speed=0))
    with pytest.raises(OverlayError):
        e.apply(Action(type="ink_up", x=5, speed=100))

    # close is idempotent and lifts active tools safely; later mutation is rejected.
    e.apply(Action(type="ink_down", x=10, y=10, tool="pen"))
    e.apply(Action(type="ink_move", x=30, y=10))
    e.close()
    assert e.tool_down is False
    assert len(e.snapshot()["items"]) == 1
    e.close()
    with pytest.raises(OverlayError):
        e.apply(Action(type="canvas_list"))
    with pytest.raises(OverlayError):
        e.clear()


# ---------------------------------------------------------------------------
# Default frosted-glass / rough-brush rendering style
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("style", ["glass_brush", "classic"])
def test_pen_lifts_only_on_open_solid_freehand_curves(style):
    e = _engine(render_style=style)
    e.begin_drawing()
    for y, color in [(50, "#c23131"), (120, "#c2313160"), (190, "#c2313100")]:
        assert e.apply(Action(type="ink", tool="pen", color=color, width=20,
                              points=[[40, y], [120, y], [260, y]])).ok
    image = e.render_pil()
    assert image.getpixel((135, 58)) == image.getpixel((260, 50)) == (194, 49, 49, 255)
    assert (image.getpixel((260, 58))[3] < 255) == (style == "glass_brush")
    assert image.getpixel((135, 120)) == image.getpixel((260, 128)) == (194, 49, 49, 96)
    assert image.getpixel((135, 108))[3] == 0
    assert image.crop((0, 150, W, H)).getbbox() is None
    frame = e.drawing_frame(Image.new("RGB", (W, H), "white"))
    assert frame.getpixel((135, 120)) == (232, 177, 177)
    assert frame.getpixel((135, 190)) == (255, 255, 255)


@pytest.mark.parametrize("shape,geometry", [
    ("line", {"x": 30, "y": 40, "to_x": 220, "to_y": 100}),
    ("arrow", {"x": 30, "y": 40, "to_x": 220, "to_y": 100}),
    ("circle", {"x": 100, "y": 100, "radius": 64}),
    ("arc", {"x": 100, "y": 100, "radius": 64, "start_degrees": 0, "end_degrees": 160}),
    ("ellipse", {"x": 20, "y": 30, "to_x": 210, "to_y": 100, "rotation_degrees": 60}),
    ("rect", {"x": 20, "y": 30, "to_x": 210, "to_y": 100}),
    ("polyline", {"points": [[20, 30], [60, 80], [210, 60]]}),
])
def test_translucent_outlines_have_no_opaque_backing(shape, geometry):
    e = _engine()
    assert e.apply(Action(type="annotate", shape=shape, color="#1484c060", width=5, **geometry)).ok
    assert e.render_pil().getchannel("A").getextrema() == (0, 96)


def test_glass_brush_is_default_deterministic_and_keeps_core_pixels():
    e = _engine()
    assert e.render_style == "glass_brush"
    e.apply(Action(type="ink", tool="pen3", points=[[30, 40], [120, 60], [200, 120]],
                   color="#3b82f6", width=10))
    e.apply(Action(type="annotate", shape="rect", x=60, y=120, to_x=200, to_y=200,
                   color="#22c55e", fill="#22c55e55", width=4))
    glass = e.render_pil()
    assert glass.mode == "RGBA"
    # Deterministic: repeated renders are byte-identical (no random flicker).
    assert glass.tobytes() == e.render_pil().tobytes()
    # The saturated core stroke is still drawn on top of the decoration.
    core = glass.getpixel((75, 50))
    assert core[2] > 200 and core[3] > 200

    classic = OverlayEngine((W, H), render_style="classic")
    assert classic.render_style == "classic"
    classic.apply(Action(type="ink", tool="pen3", points=[[30, 40], [120, 60], [200, 120]],
                         color="#3b82f6", width=10))
    classic.apply(Action(type="annotate", shape="rect", x=60, y=120, to_x=200, to_y=200,
                         color="#22c55e", fill="#22c55e55", width=4))
    plain = classic.render_pil()
    glass_alpha = sum(glass.getchannel("A").histogram()[1:])
    plain_alpha = sum(plain.getchannel("A").histogram()[1:])
    # Frost halo, bristles and grain cover significantly more pixels than flat strokes.
    assert glass_alpha > plain_alpha * 1.25
    with pytest.raises(OverlayError):
        OverlayEngine((W, H), render_style="neon")


@pytest.mark.parametrize("mark", [
    dict(type="annotate", shape="line", x=30, y=40, to_x=220, to_y=100),
    dict(type="annotate", shape="arrow", x=30, y=40, to_x=220, to_y=100),
    dict(type="annotate", shape="circle", x=100, y=100, radius=64),
    dict(type="annotate", shape="arc", x=100, y=100, radius=64, start_degrees=0, end_degrees=160),
    dict(type="annotate", shape="ellipse", x=20, y=30, to_x=210, to_y=100),
    dict(type="annotate", shape="rect", x=20, y=30, to_x=210, to_y=100),
    dict(type="annotate", shape="polyline", points=[[20, 30], [60, 80], [210, 60]]),
    dict(type="ink", tool="pen", points=[[20, 30], [60, 80], [210, 60]]),
], ids=lambda mark: mark.get("shape", "pen"))
def test_a_sketch_shows_only_the_requested_paint(mark):
    def colors(sketching):
        e = _engine()
        e.sketching = sketching
        e.begin_drawing()
        assert e.apply(Action(color="#c23131", width=6, **mark)).ok
        assert e.snapshot()["items"][0].get("sketch", False) is sketching
        shared = {rgb for _, rgb in e.drawing_frame(Image.new("RGB", (W, H), "white")).getcolors(W * H)}
        return {rgba[:3] for _, rgba in e.render_pil().getcolors(W * H) if rgba[3]}, shared

    paint = (194, 49, 49)
    assert colors(True) == ({paint}, {paint, (255, 255, 255)})
    assert all(len(found) > 2 for found in colors(False))


def test_glass_brush_env_rollback(monkeypatch):
    monkeypatch.setenv("OPENSKYDIVE_OVERLAY_STYLE", "classic")
    assert _engine().render_style == "classic"
    monkeypatch.setenv("OPENSKYDIVE_OVERLAY_STYLE", "glass_brush")
    assert _engine().render_style == "glass_brush"
