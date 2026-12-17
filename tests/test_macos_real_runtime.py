"""OS-agnostic unit tests for macOS RealRuntime capture, scroll, CJK type, open_app, and hotkeys."""

from __future__ import annotations

import ctypes
import sys
import threading
import types

from PIL import Image

from openskydive.actions import Action
from openskydive.backends import real


def _make_mac_runtime(size=(1440, 900)):
    rt = real.RealRuntime.__new__(real.RealRuntime)
    rt._size = size
    rt._thread_local = threading.local()
    return rt


def test_mac_capture_uses_fast_mss_and_scales_retina(monkeypatch):
    # Simulate a 2x Retina 2880x1800 BGRA grab -> scaled to 1440x900 logical points
    w, h = 2880, 1800
    buf = bytes([40, 80, 120, 255]) * (w * h)

    class FakeShot:
        size = (w, h)
        bgra = buf
        rgb = b""

    class FakeMss:
        monitors = [{"width": w, "height": h}, {"width": w, "height": h}]

        def grab(self, mon):
            return FakeShot()

    fake_mod = types.SimpleNamespace(mss=lambda: FakeMss())
    monkeypatch.setitem(sys.modules, "mss", fake_mod)
    monkeypatch.delenv("OPENSKYDIVE_CAPTURE_BACKEND", raising=False)

    rt = _make_mac_runtime((1440, 900))
    img = rt._capture_mac()
    assert isinstance(img, Image.Image)
    assert img.size == (1440, 900)
    # BGRX(40, 80, 120) -> RGB(120, 80, 40)
    assert img.getpixel((10, 10)) == (120, 80, 40)


def test_mac_open_app_handles_url_prefix_and_browser_alias(monkeypatch):
    calls = []
    rt = _make_mac_runtime()
    monkeypatch.setattr(real.time, "sleep", lambda _: None)

    def fake_run(cmd, timeout=10):
        calls.append(cmd)
        if cmd == ["open", "-a", "Google Chrome"] and len(calls) == 3:
            raise RuntimeError("Chrome missing")

    monkeypatch.setattr(rt, "_run", fake_run)

    res1 = rt._execute_mac(Action(type="open_app", text="url:https://www.bilibili.com"), speed=0)
    assert res1.ok
    assert calls[0] == ["open", "https://www.bilibili.com"]

    res2 = rt._execute_mac(Action(type="open_app", text="browser"), speed=0)
    assert res2.ok
    assert calls[1] == ["open", "-a", "Google Chrome"]

    res3 = rt._execute_mac(Action(type="open_app", text="browser"), speed=0)
    assert res3.ok
    assert calls[2] == ["open", "-a", "Google Chrome"]
    assert calls[3] == ["open", "-a", "Safari"]


def test_mac_press_chord_translates_cross_platform_browser_hotkeys(monkeypatch):
    scripts = []
    rt = _make_mac_runtime()
    monkeypatch.setattr(rt, "_run", lambda cmd, timeout=10: scripts.append(cmd[-1]))

    rt._press_chord_mac("alt+f4")
    rt._press_chord_mac("ctrl+shift+w")
    rt._press_chord_mac("enter")

    assert scripts[0] == 'tell application "System Events" to keystroke "q" using {command down}'
    assert scripts[1] == 'tell application "System Events" to keystroke "w" using {command down, shift down}'
    assert scripts[2] == 'tell application "System Events" to key code 36'


def test_mac_type_uses_keystroke_for_ascii_and_pbcopy_cmd_v_for_cjk(monkeypatch):
    osascript_cmds = []
    pbcopy_inputs = []
    rt = _make_mac_runtime()
    monkeypatch.setattr(real.time, "sleep", lambda _: None)
    monkeypatch.setattr(rt, "_run", lambda cmd, timeout=10: osascript_cmds.append(cmd))
    monkeypatch.setattr(real.subprocess, "check_output", lambda cmd, **kw: b"old-clip")

    def fake_subproc_run(cmd, **kw):
        if cmd == ["pbcopy"]:
            pbcopy_inputs.append(kw.get("input"))
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(real.subprocess, "run", fake_subproc_run)

    assert rt._execute_mac(Action(type="type", text="hello 123"), speed=0).ok
    assert osascript_cmds[-1] == ["osascript", "-e", 'tell application "System Events" to keystroke "hello 123"']
    assert pbcopy_inputs == []

    assert rt._execute_mac(Action(type="type", text="哔哩哔哩热搜"), speed=0).ok
    assert pbcopy_inputs == ["哔哩哔哩热搜".encode("utf-8"), b"old-clip"]
    assert osascript_cmds[-1] == [
        "osascript",
        "-e",
        'tell application "System Events" to keystroke "v" using {command down}',
    ]


def test_mac_scroll_uses_coregraphics_and_falls_back_to_arrows_not_invalid_scroll_verb(monkeypatch):
    posted = []
    released = []

    class FakeFn:
        def __init__(self, impl):
            self.impl = impl
            self.argtypes = None
            self.restype = None

        def __call__(self, *args):
            return self.impl(*args)

    fake_cg = types.SimpleNamespace(
        CGEventCreateScrollWheelEvent2=FakeFn(lambda src, units, cnt, w1, w2, w3: (units, cnt, w1)),
        CGEventPost=FakeFn(lambda tap, ev: posted.append((tap, ev))),
    )
    fake_cf = types.SimpleNamespace(CFRelease=FakeFn(lambda ev: released.append(ev)))

    def fake_cdll(path):
        if "CoreGraphics" in path:
            return fake_cg
        return fake_cf

    monkeypatch.setattr(ctypes, "CDLL", fake_cdll)
    monkeypatch.setattr(real.time, "sleep", lambda _: None)
    monkeypatch.setattr(real.shutil, "which", lambda name: None)

    rt = _make_mac_runtime()
    res_down = rt._execute_mac(Action(type="scroll", amount=2), speed=0)
    assert res_down.ok
    assert posted == [(0, (1, 1, -3)), (0, (1, 1, -3))]
    assert len(released) == 2

    posted.clear()
    res_up = rt._execute_mac(Action(type="scroll", amount=-1), speed=0)
    assert res_up.ok
    assert posted == [(0, (1, 1, 3))]

    # Now force CoreGraphics failure and ensure fallback uses valid arrow key code (never broken `scroll d N`)
    fallback_cmds = []
    monkeypatch.setattr(ctypes, "CDLL", lambda path: (_ for _ in ()).throw(OSError("not macOS")))
    monkeypatch.setattr(rt, "_run", lambda cmd, timeout=10: fallback_cmds.append(cmd[-1]))
    res_fb = rt._execute_mac(Action(type="scroll", amount=3), speed=0)
    assert res_fb.ok
    assert "key code 125" in fallback_cmds[0]
    assert "to scroll " not in fallback_cmds[0]
