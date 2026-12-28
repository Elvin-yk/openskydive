"""Verify the projected scene against full redraws using generated desktop pixels."""

from unittest.mock import Mock

import pytest
from PIL import Image, ImageChops, ImageDraw

from openskydive.actions import Action, rescale_action_to_screen
from openskydive.backends.overlay_engine import OverlayEngine
from openskydive.compact_v2 import encode_action_compact_v2, parse_compact_commands_v2
from openskydive.protocol.actions_v3 import action_pixel_to_v3, action_v3_to_pixel
from openskydive.protocol.vision_v1 import encode_frame_message
from openskydive.providers.base import prepare_screen_jpeg


SIZE = (640, 360)
MARKS = [
    Action(type="annotate", shape="ellipse", x=255, y=45, to_x=335, to_y=310,
           fill="#3b82f64d", stroke="#22c55e", width=5, rotation_degrees=38),
    Action(type="ink", tool="pen", points=[[36, 128], [220, 120], [300, 220], [420, 252]], width=8),
    Action(type="annotate", shape="circle", x=282, y=170, radius=35, fill="#ef444480"),
    Action(type="annotate", shape="line", x=272, y=60, to_x=610, to_y=40, color="blue"),
]


def shared_capture(ref):
    bg = ref.copy()
    bg.info["_client_overlay_visible"] = True
    return bg


@pytest.mark.parametrize("style", ["classic", "glass_brush"])
def test_highlighter_blends_once_per_mark_across_shared_and_private_frames(style):
    engine = OverlayEngine(SIZE, render_style=style)
    engine.begin_drawing()
    reference = Image.new("RGB", SIZE, "white")
    wash = Action(type="ink", tool="pen", color="#1484c060", width=24,
                  points=[[0, 80], [135, 80], [180, 80], [220, 80], [410, 80]])
    assert engine.apply(wash).ok
    for index in range(2):
        expected = engine.render_pil(background=reference)
        private = engine.drawing_frame(reference)
        # The shared grab can already contain the latest paint.
        shared = engine.drawing_frame(shared_capture(private), reference=reference)
        # The full renderer composites the transparent scene before white.
        # Sequential RGB blending can differ by one rounding unit at a crossing.
        assert max(high for _, high in ImageChops.difference(private, expected).getextrema()) <= 1
        for image in (private, shared, engine.drawing_frame(shared_capture(shared), reference=reference)):
            assert ImageChops.difference(image, private).getbbox() is None
            assert image.getpixel((0, 80)) == image.getpixel((135, 80)) == (167, 209, 231)
            assert image.getpixel((180, 80)) == ((167, 209, 231) if not index else (112, 180, 216))
        if index == 0:
            assert engine.apply(Action(type="ink", tool="pen", color="#1484c060", width=24,
                                       points=[[180, 10], [180, 80], [180, 160]])).ok


@pytest.mark.parametrize("style", ["classic", "glass_brush"])
def test_shared_incremental_projection_preserves_full_redraw_and_only_repaints_new_marks(style):
    overlay = OverlayEngine(SIZE, render_style=style)
    overlay.begin_drawing()
    ref = Image.new("RGB", SIZE, "white")
    overlay._draw_item = Mock(wraps=overlay._draw_item)
    for index, action in enumerate(MARKS, start=1):
        assert overlay.apply(action).ok
        fresh = shared_capture(ref)
        fresh.putpixel((2, 3), (0, 0, index))
        # Only the ink is held. The space between strokes must still be live.
        fresh.putpixel((190, 174), (13, index, 15))
        scratch = fresh.copy()
        scratch.info.clear()
        expected = overlay.drawing_frame(scratch)
        overlay._draw_item.reset_mock()
        actual = overlay.drawing_frame(fresh, reference=ref)
        assert ImageChops.difference(actual, expected).getbbox() is None
        assert overlay._draw_item.call_count <= 2
        assert actual.info == fresh.info
        # Simulate stale scanout as well as a caller modifying its own copy.
        actual.putpixel((282, 170), (0, 0, 0))
        overlay._draw_item.reset_mock()
        seen = overlay.drawing_frame(fresh, reference=ref)
        assert ImageChops.difference(seen, expected).getbbox() is None
        overlay._draw_item.assert_not_called()

    assert overlay.dismiss_id(overlay.drawing_ids()[1])
    assert ImageChops.difference(
        overlay.drawing_frame(shared_capture(ref), reference=ref), overlay.drawing_frame(ref)
    ).getbbox() is None
    overlay.finish_drawing(4000)
    assert overlay._drawing_patch is None


@pytest.mark.parametrize("size", [(1920, 1080), (3840, 2160)])
@pytest.mark.parametrize("source", ["pixels", "norm1000"])
@pytest.mark.parametrize("style", ["classic", "glass_brush"])
def test_shared_wheels_reach_both_encoders_once_even_during_partial_paint(size, source, style):
    """A screen grab may contain either wheel, parts of both, both or neither."""
    model_size = (1920, 1080)
    wheels = [
        Action(type="annotate", shape="circle", x=x, y=650, radius=195, width=9,
               stroke="#184aaa", fill="#88ccff55") for x in (560, 1360)
    ]
    if source == "pixels":
        native = [rescale_action_to_screen(mark, model_size, size) for mark in wheels]

        def encode(image):
            return prepare_screen_jpeg(image, max_width=1920, subsampling=0)
    else:
        commands = "\n".join(encode_action_compact_v2(action_pixel_to_v3(mark, *model_size)) for mark in wheels)
        native = [action_v3_to_pixel(a.to_dict(), *size) for a in parse_compact_commands_v2(commands, 1001, 1001)]

        def encode(image):
            return encode_frame_message(image, session_id="fixture", frame_seq=1, screen_size=size,
                                        max_width=1280, preserve_color=True)[1]

    ref = Image.new("RGB", size, "#e3ebfa")
    draw = ImageDraw.Draw(ref)
    w, h = size
    for y in range(20, h, 64):
        draw.line((0, y, w - 1, y), fill="#b4bac4")
    overlay = OverlayEngine(size, render_style=style)
    overlay.begin_drawing()
    try:
        for mark in native:
            assert overlay.apply(mark).ok
        full = overlay.drawing_frame(ref)
        # A live desktop update outside the translucent wheels must also survive.
        full.paste("#f133aa", (10, 10, 160, 65))
        encoded = encode(full)
        for painted in [None, (0, 0, w // 2, h), (w // 2, 0, w, h), (0, h // 2, w, h * 2 // 3), (0, 0, w, h)]:
            grab = shared_capture(ref)
            if painted:
                grab.paste(full.crop(painted), painted)
            grab.paste("#f133aa", (10, 10, 160, 65))
            actual = overlay.drawing_frame(grab, reference=ref)
            assert not ImageChops.difference(actual, full).getbbox(), painted
            assert encode(actual) == encoded, painted
    finally:
        overlay.close()


def test_a_moving_mask_or_new_reference_cannot_reveal_cached_pixels():
    overlay = OverlayEngine(SIZE, render_style="classic")
    overlay.begin_drawing()
    assert overlay.apply(MARKS[2]).ok
    first = Image.new("RGB", SIZE, "red")
    overlay.drawing_frame(shared_capture(first), reference=first)
    for ref, mask in [(first, (250, 150, 300, 180)), (first, (2, 8, 60, 50)),
                      (Image.new("RGB", SIZE, "blue"), (3, 8, 60, 50))]:
        fresh = shared_capture(ref)
        fresh.info["_client_masks"] = (mask,)
        fresh.paste((40, 40, 40), mask)
        actual = overlay.drawing_frame(fresh, reference=ref)
        expected = overlay.drawing_frame(fresh)
        assert ImageChops.difference(actual, expected).getbbox() is None
    overlay.clear()
    assert overlay.drawing_frame(first, reference=first) is first
    assert overlay._drawing_patch is None


def test_projection_cannot_retain_a_patch_after_the_drawing_ends_mid_render(monkeypatch):
    overlay = OverlayEngine(SIZE)
    overlay.begin_drawing()
    assert overlay.apply(MARKS[0]).ok
    ref = Image.new("RGB", SIZE, "white")
    draw = overlay._draw_item

    def finish_while_drawing(item, brush):
        if overlay.drawing_active:
            overlay.finish_drawing(4000)
        draw(item, brush)

    monkeypatch.setattr(overlay, "_draw_item", finish_while_drawing)
    overlay.drawing_frame(shared_capture(ref), reference=ref)
    assert not overlay.drawing_active and overlay._drawing_patch is None
