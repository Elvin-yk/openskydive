"""Linux X11 RealRuntime and zero-stale-action takeover/interrupt tests.

Covers the standalone linux-real-runtime.patch improvements on top of upstream 7ee4711:
- Fast X11 mss capture + fixed scrot invocation (no '-t jpg', non-existent output path) + import fallback
- Linux cursor_pos() (libX11 XQueryPointer + xdotool fallback)
- Linux active_window metadata and runtime_capabilities()
- Linux CJK Unicode typing (e.g. '天空42') via clipboard paste + terminal shift+v handling
- Linux global double-Esc watcher and human_keyboard_active() keymap detection
- AgentEngine takeover guard discarding stale actions on mouse/keyboard takeover or Escx2
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from openskydive.actions import Action
from openskydive.agent import AgentEngine
from openskydive.backends import factory as backend_factory
from openskydive.backends import real
from openskydive.backends.base import ActionResult
from openskydive.backends.virtual import VirtualRuntime
from openskydive.config import Settings
from openskydive.providers.base import PlanContext, Provider
from openskydive.store import Store


def _make_linux_runtime(monkeypatch) -> real.RealRuntime:
    monkeypatch.setattr(real, "IS_WIN", False)
    monkeypatch.setattr(real, "IS_MAC", False)
    rt = real.RealRuntime.__new__(real.RealRuntime)
    rt._thread_local = threading.local()
    rt._overlay = None
    rt._overlay_lock = threading.Lock()
    rt._size = (1280, 800)
    rt._esc_stop = None
    rt._x11_lock = threading.Lock()
    rt._x11 = None
    rt._x11_dpy = None
    rt._x11_esc_keycode = 9
    rt._injecting_input = threading.Event()
    return rt


def test_linux_capture_prefers_mss_then_import_and_fixed_scrot(monkeypatch):
    monkeypatch.setenv("DISPLAY", ":99")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    rt = _make_linux_runtime(monkeypatch)

    # 1) mss fast path is preferred on X11 when DISPLAY is set.
    fake_shot = SimpleNamespace(size=(64, 48), rgb=bytes([20, 40, 60]) * (64 * 48))

    class FakeMSS:
        monitors = [{"left": 0, "top": 0, "width": 64, "height": 48}, {"left": 0, "top": 0, "width": 64, "height": 48}]

        def grab(self, mon):
            return fake_shot

    monkeypatch.setitem(sys.modules, "mss", SimpleNamespace(mss=lambda: FakeMSS()))
    img = rt._capture_linux()
    assert img.size == (64, 48)
    assert img.getpixel((0, 0)) == (20, 40, 60)

    # 2) When mss fails and scrot is the available CLI tool, scrot is invoked WITHOUT '-t jpg'
    #    and writes to a path that does NOT already exist on disk (Ubuntu 24.04 scrot 1.10 compatibility).
    rt._thread_local = threading.local()

    class BrokenMSS:
        monitors = [{}]

        def grab(self, mon):
            raise RuntimeError("XGetImage failed")

    monkeypatch.setitem(sys.modules, "mss", SimpleNamespace(mss=lambda: BrokenMSS()))
    monkeypatch.setattr(real.shutil, "which", lambda name: "/usr/bin/scrot" if name == "scrot" else None)

    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        seen_cmds.append(list(cmd))
        out_path = cmd[-1]
        assert "-t" not in cmd, f"scrot must not be called with '-t jpg': {cmd}"
        assert not os.path.exists(out_path), "scrot output path must not pre-exist for scrot 1.10"
        Image.new("RGB", (32, 24), (100, 110, 120)).save(out_path, format="JPEG")
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(real.subprocess, "run", fake_run)
    img2 = rt._capture_linux()
    assert img2.size == (32, 24)
    assert seen_cmds and seen_cmds[0][0] == "/usr/bin/scrot"

    # 3) When ImageMagick 'import' is available and mss fails, import works via stdout pipe.
    monkeypatch.setattr(real.shutil, "which", lambda name: "/usr/bin/import" if name == "import" else None)
    buf = BytesIO()
    Image.new("RGB", (40, 30), (5, 15, 25)).save(buf, format="JPEG")
    monkeypatch.setattr(real.subprocess, "check_output", lambda cmd, **kw: buf.getvalue())
    img3 = rt._capture_linux()
    assert img3.size == (40, 30)


def test_linux_cursor_pos_x11_and_xdotool_fallback(monkeypatch):
    monkeypatch.setenv("DISPLAY", ":99")
    rt = _make_linux_runtime(monkeypatch)

    # 1) Native X11 XQueryPointer path
    monkeypatch.setattr(rt, "_x11_query_pointer", lambda: (412, 288))
    assert rt.cursor_pos() == (412, 288)

    # 2) Fallback to xdotool getmouselocation --shell when libX11 query fails
    monkeypatch.setattr(rt, "_x11_query_pointer", lambda: None)
    monkeypatch.setattr(real.shutil, "which", lambda name: "/usr/bin/xdotool" if name == "xdotool" else None)
    monkeypatch.setattr(
        real.subprocess,
        "check_output",
        lambda cmd, **kw: "X=640\nY=400\nSCREEN=0\nWINDOW=12345\n",
    )
    assert rt.cursor_pos() == (640, 400)


def test_linux_metadata_active_window_and_capabilities(monkeypatch):
    monkeypatch.setenv("DISPLAY", ":99")
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    rt = _make_linux_runtime(monkeypatch)
    monkeypatch.setattr(real.shutil, "which", lambda name: "/usr/bin/xdotool" if name == "xdotool" else None)
    monkeypatch.setattr(real.subprocess, "check_output", lambda cmd, **kw: "Ubuntu Notes - Editor\n")

    meta = rt.metadata()
    assert meta["mode"] == "real"
    assert meta["active_window"] == "Ubuntu Notes - Editor"

    # Capabilities report mss when DISPLAY is set even without scrot/grim.
    monkeypatch.setattr(backend_factory.sys, "platform", "linux")
    monkeypatch.setattr(
        backend_factory.shutil,
        "which",
        lambda name: "/usr/bin/" + name if name in {"xdotool", "xclip"} else None,
    )
    caps = backend_factory.runtime_capabilities("real")["real_desktop"]
    assert caps["available"] is True
    assert "mss" in str(caps["capture"])
    assert caps["input"] == "xdotool"


def test_linux_type_ascii_and_cjk_clipboard_paste(monkeypatch):
    monkeypatch.setenv("DISPLAY", ":99")
    rt = _make_linux_runtime(monkeypatch)
    calls: list[tuple[list[str], bytes | None, Any, Any]] = []

    def fake_which(name: str) -> str | None:
        if name in {"xdotool", "xclip"}:
            return f"/usr/bin/{name}"
        return None

    def fake_run(cmd, **kwargs):
        calls.append((list(cmd), kwargs.get("input"), kwargs.get("stdout"), kwargs.get("stderr")))
        return subprocess.CompletedProcess(cmd, 0, b"", b"")

    monkeypatch.setattr(real.shutil, "which", fake_which)
    monkeypatch.setattr(real.subprocess, "run", fake_run)
    monkeypatch.setattr(rt, "_active_window_linux", lambda: "Notes - GTK")

    # 1) Pure ASCII uses xdotool type directly.
    res_ascii = rt._execute_linux(Action(type="type", text="hello 42"), speed=0)
    assert res_ascii.ok
    assert any(c[0][0] == "/usr/bin/xdotool" and "type" in c[0] and "hello 42" in c[0] for c in calls)

    # 2) Non-ASCII CJK ('天空42') uses xclip (with DEVNULL stdio so it never hangs) + ctrl+v.
    calls.clear()
    res_cjk = rt._execute_linux(Action(type="type", text="天空42"), speed=0)
    assert res_cjk.ok
    xclip_calls = [c for c in calls if c[0][0] == "/usr/bin/xclip"]
    assert len(xclip_calls) == 1
    assert xclip_calls[0][1] == "天空42".encode("utf-8")
    assert xclip_calls[0][2] == subprocess.DEVNULL and xclip_calls[0][3] == subprocess.DEVNULL
    assert any(c[0][0] == "/usr/bin/xdotool" and "ctrl+v" in c[0] for c in calls)

    # 3) Terminal window uses ctrl+shift+v for CJK clipboard paste.
    calls.clear()
    monkeypatch.setattr(rt, "_active_window_linux", lambda: "boden@host: GNOME Terminal")
    res_term = rt._execute_linux(Action(type="type", text="天空42"), speed=0)
    assert res_term.ok
    assert any(c[0][0] == "/usr/bin/xdotool" and "ctrl+shift+v" in c[0] for c in calls)

    # 4) Expanded key chord aliases on Linux (super/meta/pageup/f5).
    calls.clear()
    res_key = rt._execute_linux(Action(type="key", keys="super+shift+f5"), speed=0)
    assert res_key.ok
    assert any("Super_L+Shift_L+F5" in c[0] for c in calls)


def test_linux_double_esc_watcher_and_keyboard_activity(monkeypatch):
    monkeypatch.setenv("DISPLAY", ":99")
    rt = _make_linux_runtime(monkeypatch)

    # Keymap helper: bit 9 is Esc, bit 38 is 'a'.
    def keymap_with(*keycodes: int) -> bytes:
        buf = bytearray(32)
        for kc in keycodes:
            buf[kc >> 3] |= 1 << (kc & 7)
        return bytes(buf)

    # human_keyboard_active ignores Esc-only, detects other keys, ignores while injecting.
    monkeypatch.setattr(rt, "_x11_query_keymap", lambda: keymap_with(9))
    assert rt.human_keyboard_active() is False

    monkeypatch.setattr(rt, "_x11_query_keymap", lambda: keymap_with(38))
    assert rt.human_keyboard_active() is True

    rt._injecting_input.set()
    assert rt.human_keyboard_active() is False
    rt._injecting_input.clear()

    # Global double-Esc watcher fires callback on two Esc presses within 1s.
    states = iter([False, True, False, True, False, False, False])
    triggered = threading.Event()

    def fake_esc_reader():
        try:
            return next(states)
        except StopIteration:
            return False

    monkeypatch.setattr(rt, "_make_linux_esc_poller", lambda: (fake_esc_reader, lambda: None))
    stopper = rt.start_esc_watcher(triggered.set)
    try:
        assert triggered.wait(timeout=2.0), "Linux double-Esc watcher did not fire callback"
    finally:
        stopper()


def test_takeover_discards_stale_actions_on_mouse_keyboard_and_esc(tmp_path: Path):
    # Scenario A: Human moves mouse while model is streaming turn 1 -> stale click(10,10) MUST NOT execute.
    class DelayedTurnProvider(Provider):
        name = "delayed"
        streaming = True

        def __init__(self):
            super().__init__()
            self.turn = 0

        async def stream_raw(self, ctx: PlanContext):
            self.turn += 1
            if self.turn == 1:
                await asyncio.sleep(0.18)
                yield json.dumps({"action": {"type": "click", "x": 10, "y": 10, "label": "STALE_CLICK"}})
            else:
                yield json.dumps({"action": {"type": "done", "text": "replanned cleanly"}})

    class MouseTakeoverRuntime(VirtualRuntime):
        mode = "real"

        def __init__(self):
            super().__init__()
            self.calls = 0
            self.executed_actions: list[dict[str, Any]] = []

        def cursor_pos(self):
            self.calls += 1
            # First call baseline=(0,0); second call onward human moved to (200,200) and stayed settled.
            return (0, 0) if self.calls == 1 else (200, 200)

        async def execute(self, action: Action, **kwargs) -> ActionResult:
            self.executed_actions.append(action.to_dict())
            return ActionResult(True, "ok")

    async def run_mouse_takeover():
        rt = MouseTakeoverRuntime()
        store = Store(tmp_path / "mouse.db")
        settings = Settings(provider="mock", takeover_guard=True, step_delay_ms=0, cursor_speed=0)
        provider = DelayedTurnProvider()
        engine = AgentEngine(settings, rt, store, provider=provider)
        try:
            result = await asyncio.wait_for(engine.run_task("test mouse takeover"), timeout=5.0)
        finally:
            await engine.close()
            store.close()
        assert result["status"] == "done"
        assert provider.turn == 2
        assert all(a.get("label") != "STALE_CLICK" for a in rt.executed_actions), (
            f"Stale click leaked after mouse takeover: {rt.executed_actions}"
        )

    asyncio.run(run_mouse_takeover())

    # Scenario B: Human presses keyboard between actions in a 2-action batch -> 2nd stale action MUST NOT execute.
    class BatchProvider(Provider):
        name = "batch"
        streaming = True

        def __init__(self):
            super().__init__()
            self.turn = 0

        async def stream_raw(self, ctx: PlanContext):
            self.turn += 1
            if self.turn == 1:
                yield json.dumps(
                    {
                        "actions": [
                            {"type": "click", "x": 10, "y": 10, "label": "FIRST_OK"},
                            {"type": "click", "x": 90, "y": 90, "label": "STALE_SECOND"},
                        ]
                    }
                )
            else:
                yield json.dumps({"action": {"type": "done", "text": "replanned after keyboard"}})

    class KeyboardMidBatchRuntime(VirtualRuntime):
        mode = "real"

        def __init__(self):
            super().__init__()
            self.executed_actions: list[dict[str, Any]] = []
            self._key_checks_after_first = 0

        def cursor_pos(self):
            return (10, 10)

        def human_keyboard_active(self) -> bool:
            if not self.executed_actions:
                return False
            self._key_checks_after_first += 1
            # Report key pressed briefly right after first action, then released.
            return self._key_checks_after_first <= 2

        async def execute(self, action: Action, **kwargs) -> ActionResult:
            self.executed_actions.append(action.to_dict())
            return ActionResult(True, "ok")

    async def run_keyboard_mid_batch():
        rt = KeyboardMidBatchRuntime()
        store = Store(tmp_path / "kbd.db")
        settings = Settings(provider="mock", takeover_guard=True, step_delay_ms=0, cursor_speed=0)
        provider = BatchProvider()
        engine = AgentEngine(settings, rt, store, provider=provider)
        try:
            result = await asyncio.wait_for(engine.run_task("test keyboard mid-batch"), timeout=5.0)
        finally:
            await engine.close()
            store.close()
        assert result["status"] == "done"
        assert provider.turn == 2
        labels = [a.get("label") for a in rt.executed_actions]
        assert labels == ["FIRST_OK"], f"Expected only FIRST_OK before replan, got {labels}"

    asyncio.run(run_keyboard_mid_batch())


def test_takeover_during_wait_aborts_subsequent_batch_click(tmp_path: Path):
    """Regression for [wait, click] batch where human moves mouse during wait."""

    class WaitThenClickProvider(Provider):
        name = "wait-click"
        streaming = True

        def __init__(self):
            super().__init__()
            self.turn = 0

        async def stream_raw(self, ctx: PlanContext):
            self.turn += 1
            if self.turn == 1:
                yield json.dumps(
                    {
                        "actions": [
                            {"type": "wait", "duration_ms": 260},
                            {"type": "click", "x": 203, "y": 359, "label": "STALE_AFTER_WAIT"},
                        ]
                    }
                )
            else:
                yield json.dumps({"action": {"type": "done", "text": "replanned after wait takeover"}})

    class WaitMoveRuntime(VirtualRuntime):
        mode = "real"

        def __init__(self):
            super().__init__()
            self.pos = (40, 50)
            self.moved = False
            self.dispatched: list[str] = []

        def cursor_pos(self):
            return self.pos

        async def sleep_interruptible(self, ms: int, is_cancelled) -> bool:
            if not self.moved:
                self.moved = True

                def _move():
                    self.pos = (200, 205)

                asyncio.get_running_loop().call_later(0.06, _move)
            return await super().sleep_interruptible(ms, is_cancelled)

        async def execute(self, action: Action, **kwargs) -> ActionResult:
            self.dispatched.append(action.type)
            return ActionResult(True, "ok")

    async def scenario():
        rt = WaitMoveRuntime()
        store = Store(tmp_path / "wait_takeover.db")
        settings = Settings(provider="mock", takeover_guard=True, step_delay_ms=0, cursor_speed=0)
        provider = WaitThenClickProvider()
        engine = AgentEngine(settings, rt, store, provider=provider)
        try:
            result = await asyncio.wait_for(engine.run_task("wait then click"), timeout=5.0)
        finally:
            await engine.close()
            store.close()
        assert result["status"] == "done"
        assert provider.turn == 2
        assert rt.dispatched == [], f"Stale click after wait leaked: {rt.dispatched}"

    asyncio.run(scenario())


def test_assistant_own_click_with_step_delay_does_not_false_trigger_takeover(tmp_path: Path):
    """Regression: [click, click] with default step_delay_ms=120 must NOT false-trigger takeover."""

    class TwoClicksProvider(Provider):
        name = "two-clicks"
        streaming = True

        def __init__(self):
            super().__init__()
            self.turn = 0

        async def stream_raw(self, ctx: PlanContext):
            self.turn += 1
            if self.turn == 1:
                yield json.dumps(
                    {
                        "actions": [
                            {"type": "click", "x": 203, "y": 359, "label": "field1"},
                            {"type": "click", "x": 170, "y": 435, "label": "field2"},
                        ]
                    }
                )
            else:
                yield json.dumps({"action": {"type": "done", "text": "both clicked"}})

    class SelfMoveRuntime(VirtualRuntime):
        mode = "real"

        def __init__(self):
            super().__init__()
            self.pos = (40, 50)
            self.clicks: list[tuple[int, int]] = []

        def cursor_pos(self):
            return self.pos

        async def execute(self, action: Action, **kwargs) -> ActionResult:
            if action.type == "click":
                self.pos = (int(action.x or 0), int(action.y or 0))
                self.clicks.append(self.pos)
            return ActionResult(True, "ok")

    async def scenario():
        rt = SelfMoveRuntime()
        store = Store(tmp_path / "selfmove.db")
        reasons: list[str] = []

        async def on_ev(ev: dict[str, Any]) -> None:
            if ev["type"] == "state" and ev["data"].get("reason"):
                reasons.append(str(ev["data"]["reason"]))

        settings = Settings(provider="mock", takeover_guard=True, step_delay_ms=120, cursor_speed=0)
        engine = AgentEngine(settings, rt, store, broadcaster=on_ev, provider=TwoClicksProvider())
        try:
            result = await asyncio.wait_for(engine.run_task("click both"), timeout=5.0)
        finally:
            await engine.close()
            store.close()
        assert result["status"] == "done"
        assert rt.clicks == [(203, 359), (170, 435)]
        assert "mouse_takeover" not in reasons

    asyncio.run(scenario())
