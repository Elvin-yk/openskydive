"""Overlay snapshot transport and Electron/Tk overlay coordination tests."""

from __future__ import annotations

import asyncio

import pytest

from openskydive.actions import Action
from openskydive.backends import overlay as overlay_mod
from openskydive.backends.overlay import ScreenOverlay
from openskydive.backends.overlay_engine import OverlayEngine
from openskydive.backends.virtual import VirtualRuntime
from openskydive.protocol.actions_v3 import action_v3_to_pixel, validate_v3_action
from openskydive.protocol.actions_v3 import pixel_to_norm1000

from time_limits import HANG_S


def test_sanitize_overlay_snapshot_translates_monotonic_to_epoch():
    from openskydive.backends.base import sanitize_overlay_snapshot

    # Use the same monotonic clock throughout, independent of runner uptime.
    now, epoch = 100.0, 1_700_000_000.0
    engine = OverlayEngine((640, 480))
    engine.apply(
        Action(type="annotate", shape="circle", x=100, y=100, radius=30, color="red"),
        now=now - 1, ttl_ms=4000,
    )
    raw = engine.snapshot(now=now)
    assert raw["items"][0]["expires_at"] == now + 3
    out = sanitize_overlay_snapshot(raw, now_monotonic=now, now_epoch=epoch)
    assert out is not None
    assert out["screen"] == [640, 480]
    assert out["generated_at_epoch"] == epoch
    assert out["has_persistent"] is False
    assert out["expires_at_epoch"] == epoch + 3
    for item in out["items"]:
        assert "expires_at" not in item and "created_at" not in item
        assert item["expires_at_epoch"] == epoch + 3

    delayed = sanitize_overlay_snapshot(raw, now_monotonic=now + 5, now_epoch=epoch + 5)
    assert delayed["expires_at_epoch"] == epoch + 5

    # Persistent bg tint makes the scene non-auto-expiring.
    engine.apply(Action(type="ink", tool="bg", op="on", color="yellow"), now=now)
    out2 = sanitize_overlay_snapshot(engine.snapshot(now=now), now_monotonic=now, now_epoch=epoch)
    assert out2 is not None
    assert out2["has_persistent"] is True
    assert out2["expires_at_epoch"] is None
    assert any(item["kind"] == "bg" and item["expires_at_epoch"] is None for item in out2["items"])


def test_virtual_snapshot_and_agent_overlay_snapshot_event():
    from openskydive.agent import AgentEngine
    from openskydive.config import Settings
    from openskydive.providers.base import Provider
    from openskydive.store import Store
    import json

    class Script(Provider):
        def __init__(self):
            super().__init__()
            self.n = 0

        async def stream_raw(self, ctx):
            self.n += 1
            if self.n == 1:
                yield json.dumps({"actions": [
                    {"type": "annotate", "shape": "line", "x": 100, "y": 100, "to_x": 500, "to_y": 100,
                     "stroke": "red", "width": 6},
                    {"type": "annotate", "shape": "circle", "x": 700, "y": 400, "radius": 60,
                     "color": "blue"},
                    {"type": "done", "text": "drawn"},
                ]})
            else:
                yield json.dumps({"action": {"type": "done", "text": "ok"}})

    async def run():
        rt = VirtualRuntime()
        store = Store(":memory:")
        cfg = Settings(local_fast_commands=False, cursor_speed=0, step_delay_ms=0,
                       monitor="off", grounding_anchor=False, ui_settle=False)
        engine = AgentEngine(cfg, rt, store, provider=Script())
        events: list[dict] = []

        async def capture(ev):
            events.append(ev)

        engine.broadcaster = capture
        try:
            res = await asyncio.wait_for(engine.run_task("Show two guide marks"), HANG_S)
        finally:
            await engine.close()
            store.close()
            rt.close()
        assert res["status"] == "done"
        snaps = [e["data"] for e in events if e["type"] == "overlay_snapshot"]
        assert snaps, "agent must emit the authoritative overlay scene"
        renders = [(e["type"], e["data"]["step"]) for e in events
                   if e["type"] in {"overlay_action", "overlay_snapshot"}]
        assert renders[:2] == [("overlay_snapshot", 1), ("overlay_action", 1)]
        assert snaps[-1]["snapshot"]["screen"] == [1280, 800]
        assert len(snaps[-1]["snapshot"]["items"]) == 2
        assert snaps[-1]["expires_at_epoch"] is not None
        anns = [e["data"] for e in events if e["type"] == "annotation"]
        assert anns and all(a.get("snapshot_managed") is True for a in anns)
        # Pixel actions actually rendered into the virtual capture.
        rt2 = VirtualRuntime()
        for raw in [
            {"type": "annotate", "shape": "line", "x": pixel_to_norm1000(100, 1280),
             "y": pixel_to_norm1000(100, 800), "to_x": pixel_to_norm1000(500, 1280),
             "to_y": pixel_to_norm1000(100, 800), "stroke": "red", "width": 6},
        ]:
            await rt2.execute(action_v3_to_pixel(validate_v3_action(raw), 1280, 800))
        snap = rt2.overlay_snapshot()
        assert snap is not None and snap["items"]
        assert "expires_at_epoch" in snap["items"][0]
        rt2.close()

    asyncio.run(run())


def test_screen_overlay_defers_to_electron_shell_without_tk_window(monkeypatch):
    monkeypatch.setenv("OPENSKYDIVE_SHELL_PID", "12345")
    monkeypatch.delenv("OPENSKYDIVE_TK_OVERLAY", raising=False)
    ov = ScreenOverlay(320, 240)
    try:
        assert ov.display_suppressed is True
        assert ov.available is True
        assert ov.displayed is False
        assert ov._thread is None
        res = ov.apply(Action(type="annotate", shape="line", x=10, y=10, to_x=100, to_y=10, color="red"))
        assert res.ok
        snap = ov.snapshot()
        assert len(snap["items"]) == 1
        assert snap["items"][0]["kind"] == "annotation"
    finally:
        ov.close()
    assert ov.available is False


def test_screen_overlay_explicit_tk_disable(monkeypatch):
    monkeypatch.delenv("OPENSKYDIVE_SHELL_PID", raising=False)
    monkeypatch.setenv("OPENSKYDIVE_TK_OVERLAY", "0")
    ov = ScreenOverlay(320, 240)
    try:
        assert ov.display_suppressed is True and ov.displayed is False
        assert ov.apply(Action(type="clear")).ok
    finally:
        ov.close()


def test_agent_auto_overlay_emits_move_trail_for_action_sequences():
    from openskydive.agent import AgentEngine
    from openskydive.config import Settings
    from openskydive.providers.base import Provider
    from openskydive.store import Store
    import json

    class Script(Provider):
        def __init__(self):
            super().__init__()
            self.n = 0

        async def stream_raw(self, ctx):
            self.n += 1
            if self.n == 1:
                yield json.dumps({"action": {"type": "move", "x": 300, "y": 200}})
            elif self.n == 2:
                yield json.dumps({"action": {"type": "move", "dx": 20, "dy": 10}})
            else:
                yield json.dumps({"action": {"type": "done", "text": "ok"}})

    async def run():
        rt = VirtualRuntime()
        store = Store(":memory:")
        cfg = Settings(local_fast_commands=False, cursor_speed=0, step_delay_ms=0,
                       monitor="off", grounding_anchor=False, ui_settle=False)
        engine = AgentEngine(cfg, rt, store, provider=Script())
        events: list[dict] = []

        async def capture(ev):
            events.append(ev)

        engine.broadcaster = capture
        try:
            res = await asyncio.wait_for(engine.run_task("move the cursor"), HANG_S)
        finally:
            await engine.close()
            store.close()
            rt.close()
        assert res["status"] == "done"
        moves = [e["data"] for e in events
                 if e["type"] == "auto_overlay" and e["data"].get("action_type") == "move"]
        assert len(moves) == 2
        first, second = moves
        assert first["screen"] == [1280, 800]
        assert [first["x"], first["y"]] == [300, 200]
        assert first["norm"]["x"] > 0 and first["norm"]["y"] > 0
        # Virtual cursor started at the centre; the second (relative) move
        # resolves both the from and to points for the on-screen trail.
        assert [second["from_x"], second["from_y"]] == [300, 200]
        assert [second["x"], second["y"]] == [320, 210]

    asyncio.run(run())


def test_tk_overlay_draws_layered_glass_brush(monkeypatch):
    from openskydive.backends.overlay import ScreenOverlay, _mix_hex

    assert _mix_hex("#ff0000", t=0.5) != "#ff0000"
    # The constructor starts Tk immediately unless suppression is set first.
    monkeypatch.setenv("OPENSKYDIVE_TK_OVERLAY", "0")
    ov = ScreenOverlay(320, 240)
    try:
        assert ov.display_suppressed and ov._thread is None
        assert ov.apply(Action(type="ink", tool="pen", points=[[20, 20], [200, 40]], color="#3b82f6", width=8)).ok
        assert ov.apply(Action(type="annotate", shape="circle", x=120, y=120, radius=30, color="#ef4444", width=6)).ok

        calls: list[dict] = []

        class FakeCanvas:
            def delete(self, *_args):
                calls.append({"op": "delete"})

            def create_line(self, *args, **kwargs):
                calls.append({"op": "line", "coords": args, **kwargs})

            def create_oval(self, *args, **kwargs):
                calls.append({"op": "oval", "coords": args, **kwargs})

            def create_rectangle(self, *args, **kwargs):
                calls.append({"op": "rect", "coords": args, **kwargs})

            def create_polygon(self, *args, **kwargs):
                calls.append({"op": "polygon", "coords": args, **kwargs})

        canvas = FakeCanvas()
        ov._draw_snapshot(canvas, ov.snapshot())
        lines = [c for c in calls if c["op"] == "line"]
        # Frost diffusion + tinted body + core + dry-brush/specular dashes.
        assert len(lines) >= 5
        widths = sorted({int(c.get("width", 0)) for c in lines})
        assert 8 in widths and widths[-1] > 8
        assert any(c.get("dash") for c in lines)
        ovals = [c for c in calls if c["op"] == "oval"]
        assert len(ovals) >= 3

        calls.clear()
        snap = ov.snapshot()
        ov._draw_snapshot(canvas, {**snap, "items": [{**item, "sketch": True} for item in snap["items"]]})
        # A sketch shows only the requested paint.
        assert [(c["op"], c.get("fill") or c.get("outline")) for c in calls[1:]] == [("line", "#3b82f6"), ("oval", "#ef4444")]
    finally:
        ov.close()
