"""Verify the projected scene against full redraws using generated desktop pixels."""

from unittest.mock import Mock

import pytest
from PIL import Image, ImageChops

from openskydive.actions import Action
from openskydive.backends.overlay_engine import OverlayEngine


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
