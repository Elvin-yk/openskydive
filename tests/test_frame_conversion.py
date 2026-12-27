"""Synthetic frame tests. Never initialize a desktop or open a capture device."""

import sys
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image, ImageDraw, JpegImagePlugin

from openskydive.backends import real
from openskydive.protocol import vision_v1


def decode_fake_shot(monkeypatch, shot):
    monkeypatch.setitem(sys.modules, "mss", SimpleNamespace())
    monkeypatch.setattr(real.ImageGrab, "grab", lambda: pytest.fail("unexpected desktop capture"))
    capture = SimpleNamespace(monitors=[{}], grab=lambda monitor: shot)
    runtime = real.RealRuntime.__new__(real.RealRuntime)
    runtime._thread_local = SimpleNamespace(mss=capture)
    return runtime._capture_windows()


def test_bgrx_decode_ignores_alpha_and_preserves_row_order(monkeypatch):
    shot = SimpleNamespace(
        size=(2, 2),
        bgra=bytes([3, 2, 1, 0, 6, 5, 4, 255, 9, 8, 7, 128, 12, 11, 10, 77]),
    )
    frame = decode_fake_shot(monkeypatch, shot)
    assert (frame.mode, frame.size) == ("RGB", (2, 2))
    assert frame.tobytes() == bytes(range(1, 13))


def test_rgb_only_shot(monkeypatch):
    shot = SimpleNamespace(size=(2, 1), rgb=bytes([1, 2, 3, 4, 5, 6]))
    assert decode_fake_shot(monkeypatch, shot).tobytes() == shot.rgb


def test_fine_colored_strokes_retain_chroma_within_the_gateway_byte_limit(monkeypatch):
    image = Image.new("RGB", (320, 160), "#eaeef7")
    pen = ImageDraw.Draw(image)
    for i in range(8):
        pen.line((10, i * 15, 300, i * 15), fill="#ff3030", width=1)

    def encode(color):
        return vision_v1.encode_frame_message(image, screen_size=image.size, frame_seq=1,
                                              session_id="test", preserve_color=color)

    ordinary, compact = encode(False)
    drawing, full = encode(True)
    with Image.open(BytesIO(compact)) as default, Image.open(BytesIO(full)) as detailed:
        assert JpegImagePlugin.get_sampling(default) == 2
        assert JpegImagePlugin.get_sampling(detailed) == 0
        assert default.size == detailed.size == image.size
        assert detailed.getpixel((130, 45))[1] < default.getpixel((130, 45))[1]
    assert drawing.keys() == ordinary.keys() and drawing["quality"] == ordinary["quality"]
    assert len(full) > len(compact)
    monkeypatch.setattr(vision_v1, "DEFAULT_MAX_FRAME_BYTES", len(compact))
    assert encode(True)[1] == compact
