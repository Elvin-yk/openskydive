"""End-to-end client demo/self-check for protocol v2 drawing actions.

Modes:
  virtual      Safe virtual desktop: overlay line + circle + selection fill.
  real-overlay Real Windows screen: Python Tk overlay line + circle + fill,
               captured and pixel-verified.
  real-paint   Opens a real visible Tk paint window and drives it through
               RealRuntime OS mouse input (tool selection, line drag, circle
               drag, paint-bucket fill), then captures and verifies pixels.
  all          Runs all three modes (real modes require Windows desktop).

Every mode writes screenshots and report.json into --out-dir and exits
non-zero if any pixel/check assertion fails.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

if sys.platform == "win32":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:  # noqa: BLE001
        pass

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from openskydive.actions import Action  # noqa: E402
from openskydive.backends.virtual import VirtualRuntime  # noqa: E402
from openskydive.protocol.actions_v2 import pixel_to_norm1000  # noqa: E402
from openskydive.protocol.actions_v3 import action_v3_to_pixel, validate_v3_action  # noqa: E402

PAINT_TITLE = "OpenSkydive Paint"
PAINT_GEOMETRY = (1100, 760)
PAINT_CANVAS = (20, 80, 1060, 660)  # local x, y, width, height
TOOL_RECTS = {
    "line": (20, 15, 120, 55),
    "circle": (140, 15, 260, 55),
    "fill": (280, 15, 380, 55),
}
COLOR_RECTS = {
    "red": (420, 15, 520, 55),
    "blue": (540, 15, 640, 55),
    "yellow": (660, 15, 800, 55),
}
TK_COLORS = {"red": "#ff0000", "blue": "#0000ff", "yellow": "#ffff00"}


def _center(rect: tuple[int, int, int, int]) -> tuple[int, int]:
    return (rect[0] + rect[2]) // 2, (rect[1] + rect[3]) // 2


def _color_check(pixel: tuple[int, int, int], target: str, tolerance: int = 70) -> bool:
    r, g, b = pixel
    if target == "red":
        return r > 150 and r - max(g, b) > tolerance
    if target == "blue":
        return b > 150 and b - max(r, g) > tolerance
    if target == "yellow":
        return r > 150 and g > 150 and b < 150
    raise ValueError(target)


def _mix(current: tuple[int, int, int], target: tuple[int, int, int], alpha: float = 0.5) -> tuple[int, int, int]:
    return tuple(int(round(a * (1 - alpha) + b * alpha)) for a, b in zip(current, target))  # type: ignore[return-value]


# ----------------------------------------------------------------- paint app


def _capture_hwnd(hwnd: int, width: int, height: int) -> Any:
    """Capture a Win32 window (for example a Tk canvas child) with PrintWindow."""
    from ctypes import wintypes

    from PIL import Image

    user32 = ctypes.windll.user32
    gdi32 = ctypes.windll.gdi32
    hdc = user32.GetDC(hwnd)
    memdc = gdi32.CreateCompatibleDC(hdc)
    bmp = gdi32.CreateCompatibleBitmap(hdc, width, height)
    old = gdi32.SelectObject(memdc, bmp)

    class BIH(ctypes.Structure):
        _fields_ = [
            ("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG), ("biHeight", wintypes.LONG),
            ("biPlanes", wintypes.WORD), ("biBitCount", wintypes.WORD),
            ("biCompression", wintypes.DWORD), ("biSizeImage", wintypes.DWORD),
            ("biXPelsPerMeter", wintypes.LONG), ("biYPelsPerMeter", wintypes.LONG),
            ("biClrUsed", wintypes.DWORD), ("biClrImportant", wintypes.DWORD),
        ]

    try:
        ok = user32.PrintWindow(hwnd, memdc, 2)
        if not ok:
            user32.PrintWindow(hwnd, memdc, 0)
        bi = BIH()
        bi.biSize = ctypes.sizeof(bi)
        bi.biWidth = width
        bi.biHeight = -height
        bi.biPlanes = 1
        bi.biBitCount = 32
        bi.biCompression = 0
        buf = ctypes.create_string_buffer(width * height * 4)
        got = gdi32.GetDIBits(memdc, bmp, 0, height, buf, ctypes.byref(bi), 0)
        if got != height:
            raise RuntimeError(f"GetDIBits returned {got}/{height}")
        return Image.frombuffer("RGBA", (width, height), buf, "raw", "BGRA", 0, 1).convert("RGB")
    finally:
        gdi32.SelectObject(memdc, old)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(memdc)
        user32.ReleaseDC(hwnd, hdc)




def paint_app_main() -> int:
    """Run a deterministic visible paint canvas used by the real-paint check."""
    import tkinter as tk

    root = tk.Tk()
    root.title(PAINT_TITLE)
    width, height = PAINT_GEOMETRY
    root.geometry(f"{width}x{height}+80+80")
    root.resizable(False, False)
    root.attributes("-topmost", True)

    canvas_x, canvas_y, canvas_w, canvas_h = PAINT_CANVAS
    canvas = tk.Canvas(root, width=canvas_w, height=canvas_h, bg="white", highlightthickness=0)
    canvas.place(x=canvas_x, y=canvas_y)

    state: dict[str, Any] = {"tool": "line", "color": "red", "shapes": [], "start": None, "preview": None}
    toolbar = tk.Canvas(root, width=width, height=70, bg="#1f2937", highlightthickness=0)
    toolbar.place(x=0, y=0)
    for name, rect in TOOL_RECTS.items():
        toolbar.create_rectangle(rect, fill="#374151", outline="#93c5fd", width=2)
        toolbar.create_text(_center(rect), text=name.title(), fill="white", font=("Segoe UI", 12, "bold"))
    for name, rect in COLOR_RECTS.items():
        toolbar.create_rectangle(rect, fill=TK_COLORS[name], outline="white", width=2)
        toolbar.create_text(_center(rect), text=name.title(), fill="black", font=("Segoe UI", 10, "bold"))

    def redraw(preview: dict[str, Any] | None = None) -> None:
        canvas.delete("all")
        for shape in state["shapes"]:
            if shape["type"] == "line":
                (x1, y1), (x2, y2) = shape["p1"], shape["p2"]
                canvas.create_line(x1, y1, x2, y2, fill=TK_COLORS[shape["color"]], width=5, capstyle="round")
            elif shape["type"] == "circle":
                cx, cy = shape["center"]
                r = shape["radius"]
                fill = TK_COLORS[shape["fill"]] if shape.get("fill") else ""
                canvas.create_oval(cx - r, cy - r, cx + r, cy + r, outline=TK_COLORS[shape["color"]],
                                   fill=fill, width=5)
        if preview:
            if preview["type"] == "line":
                (x1, y1), (x2, y2) = preview["p1"], preview["p2"]
                canvas.create_line(x1, y1, x2, y2, fill=TK_COLORS[preview["color"]], width=5)
            elif preview["type"] == "circle":
                cx, cy = preview["center"]
                r = preview["radius"]
                canvas.create_oval(cx - r, cy - r, cx + r, cy + r, outline=TK_COLORS[preview["color"]], width=5)

    def point_from_event(event: Any) -> tuple[int, int]:
        return int(event.x), int(event.y)

    def inside(px: int, py: int, rect: tuple[int, int, int, int]) -> bool:
        return rect[0] <= px <= rect[2] and rect[1] <= py <= rect[3]

    def on_toolbar_press(event: Any) -> None:
        x, y = point_from_event(event)
        for name, rect in TOOL_RECTS.items():
            if inside(x, y, rect):
                state["tool"] = name
                return
        for name, rect in COLOR_RECTS.items():
            if inside(x, y, rect):
                state["color"] = name
                return

    def on_press(event: Any) -> None:
        x, y = point_from_event(event)
        if state["tool"] == "fill":
            for shape in reversed(state["shapes"]):
                if shape["type"] == "circle":
                    cx, cy = shape["center"]
                    r = shape["radius"]
                    if (x - cx) ** 2 + (y - cy) ** 2 <= r * r:
                        shape["fill"] = state["color"]
                        break
            redraw()
            return
        state["start"] = (x, y)
        state["preview"] = None

    def on_drag(event: Any) -> None:
        if state["start"] is None:
            return
        x, y = point_from_event(event)
        sx, sy = state["start"]
        if state["tool"] == "line":
            preview = {"type": "line", "p1": (sx, sy), "p2": (x, y), "color": state["color"]}
        else:
            radius = max(1, int(round(((x - sx) ** 2 + (y - sy) ** 2) ** 0.5)))
            preview = {"type": "circle", "center": (sx, sy), "radius": radius, "color": state["color"]}
        state["preview"] = preview
        redraw(preview)

    def on_release(event: Any) -> None:
        if state["start"] is None:
            return
        x, y = point_from_event(event)
        sx, sy = state["start"]
        if state["tool"] == "line":
            shape = {"type": "line", "p1": (sx, sy), "p2": (x, y), "color": state["color"]}
        elif state["tool"] == "circle":
            radius = max(1, int(round(((x - sx) ** 2 + (y - sy) ** 2) ** 0.5)))
            shape = {"type": "circle", "center": (sx, sy), "radius": radius, "color": state["color"], "fill": None}
        else:
            shape = None
        if shape is not None:
            state["shapes"].append(shape)
        state["start"] = None
        state["preview"] = None
        redraw()

    canvas.bind("<ButtonPress-1>", on_press)
    canvas.bind("<B1-Motion>", on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)
    toolbar.bind("<ButtonPress-1>", on_toolbar_press)

    if "--control" in sys.argv:
        import queue as _queue
        import threading as _threading
        import types as _types

        inbox: "_queue.Queue[dict[str, Any]]" = _queue.Queue()

        def _reader() -> None:
            for line in sys.stdin:
                line = line.strip()
                if not line:
                    continue
                try:
                    inbox.put(json.loads(line))
                except Exception as exc:  # noqa: BLE001
                    inbox.put({"op": "error", "message": str(exc)})

        _threading.Thread(target=_reader, daemon=True).start()

        def _dispatch(cmd: dict[str, Any]) -> dict[str, Any]:
            op = cmd.get("op")
            if op == "click":
                ev = _types.SimpleNamespace(x=int(cmd["x"]), y=int(cmd["y"]))
                if ev.y < 70:
                    on_toolbar_press(ev)
                else:
                    on_press(ev)
                root.update_idletasks()
                return {"ok": True, "tool": state["tool"], "color": state["color"]}
            if op == "drag":
                start = _types.SimpleNamespace(x=int(cmd["x1"]), y=int(cmd["y1"]))
                mid = _types.SimpleNamespace(
                    x=(int(cmd["x1"]) + int(cmd["x2"])) // 2,
                    y=(int(cmd["y1"]) + int(cmd["y2"])) // 2,
                )
                end = _types.SimpleNamespace(x=int(cmd["x2"]), y=int(cmd["y2"]))
                on_press(start)
                on_drag(mid)
                on_drag(end)
                on_release(end)
                root.update_idletasks()
                return {"ok": True, "shapes": len(state["shapes"])}
            if op == "capture":
                root.update_idletasks()
                root.update()
                hwnd = int(canvas.winfo_id())
                image = _capture_hwnd(hwnd, canvas_w, canvas_h)
                path = Path(str(cmd["path"]))
                path.parent.mkdir(parents=True, exist_ok=True)
                image.save(path)
                return {"ok": True, "path": str(path), "size": list(image.size)}
            if op == "state":
                return {"ok": True, "state": {"tool": state["tool"], "color": state["color"], "shapes": state["shapes"]}}
            if op == "quit":
                return {"ok": True}
            if op == "error":
                return {"ok": False, "error": cmd.get("message", "control error")}
            return {"ok": False, "error": f"unknown op {op!r}"}

        def _tick_control() -> None:
            try:
                while True:
                    cmd = inbox.get_nowait()
                    try:
                        resp = _dispatch(cmd)
                    except Exception as exc:  # noqa: BLE001
                        resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
                    print(json.dumps(resp), flush=True)
                    if cmd.get("op") == "quit":
                        root.destroy()
                        return
            except _queue.Empty:
                pass
            root.after(15, _tick_control)

        root.after(80, _tick_control)

    def announce() -> None:
        root.update_idletasks()
        root.focus_force()
        print("PAINT_READY", flush=True)

    root.after(250, announce)
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.mainloop()
    return 0


# ----------------------------------------------------------- overlay drawing


def _overlay_actions(width: int, height: int) -> tuple[list[dict[str, Any]], dict[str, tuple[int, int]]]:
    nx = lambda px: pixel_to_norm1000(px, width)  # noqa: E731
    ny = lambda py: pixel_to_norm1000(py, height)  # noqa: E731
    x1, y1 = int(width * 0.18), int(height * 0.26)
    x2 = int(width * 0.50)
    cx, cy = int(width * 0.68), int(height * 0.40)
    radius = max(30, int(min(width, height) * 0.095))
    r2 = max(8, int(radius * 0.45))
    fill_pts = [
        [nx(cx - r2), ny(cy)],
        [nx(cx), ny(cy - r2)],
        [nx(cx + r2), ny(cy)],
        [nx(cx), ny(cy + r2)],
    ]
    actions = [
        {"type": "clear"},
        {"type": "annotate", "shape": "line", "x": nx(x1), "y": ny(y1), "to_x": nx(x2), "to_y": ny(y1),
         "stroke": "#ff0000", "width": max(4, width // 280)},
        {"type": "annotate", "shape": "circle", "x": nx(cx), "y": ny(cy), "radius": nx(radius),
         "color": "#0000ff", "width": 6},
        {"type": "ink", "tool": "selection", "op": "select", "points": fill_pts},
        {"type": "fill", "color": "#ffff00"},
        # Rough-brush pen wave + glass label showcase the default glass_brush material.
        {"type": "ink", "tool": "pen3",
         "points": [[nx(int(width * 0.16)), ny(int(height * 0.52))],
                    [nx(int(width * 0.26)), ny(int(height * 0.46))],
                    [nx(int(width * 0.36)), ny(int(height * 0.53))],
                    [nx(int(width * 0.46)), ny(int(height * 0.47))]],
         "color": "#3b82f6", "width": max(6, width // 240)},
        {"type": "annotate", "shape": "label", "x": nx(int(width * 0.50)), "y": ny(int(height * 0.48)),
         "text": "frosted glass brush", "color": "#e2e8f0"},
    ]
    checks = {
        "line": ((x1 + x2) // 2, y1),
        "circle": (cx + radius, cy),
        "fill": (cx, cy),
    }
    return actions, checks


async def _run_overlay_mode(runtime: Any, out_dir: Path, label: str) -> dict[str, Any]:
    width, height = runtime.size
    before = await runtime.capture()
    before.save(out_dir / f"{label}_before.png")
    actions, checks = _overlay_actions(width, height)
    executed = []
    for raw in actions:
        canonical = validate_v3_action(raw)
        pixel = action_v3_to_pixel(canonical, width, height)
        result = await runtime.execute(pixel, annotate_ttl_ms=15000)
        executed.append({"type": raw["type"], "ok": result.ok, "detail": result.detail, "code": result.code})
        if not result.ok:
            raise RuntimeError(f"{label} overlay action failed: {raw['type']}: {result.detail}")
    if label == "real_overlay":
        await asyncio.sleep(0.25)
    after = await runtime.capture()
    after.save(out_dir / f"{label}_after.png")

    snap_fn = getattr(runtime, "overlay_snapshot", None)
    snap = snap_fn() if callable(snap_fn) else None
    if isinstance(snap, dict):
        (out_dir / f"{label}_snapshot.json").write_text(
            json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8",
        )

    results = []
    for name, (px, py) in checks.items():
        target = {"line": "red", "circle": "blue", "fill": "yellow"}[name]
        found = None
        for dx, dy in [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2), (-4, 0), (4, 0), (0, -4), (0, 4)]:
            cx, cy = px + dx, py + dy
            if not (0 <= cx < width and 0 <= cy < height):
                continue
            pixel = after.getpixel((cx, cy))
            if _color_check(pixel, target):
                found = (cx, cy, pixel)
                break
        if found is None:
            pixel = after.getpixel((px, py))
            found = (px, py, pixel)
        fx, fy, pixel = found
        results.append({
            "check": name, "point": [fx, fy], "expected_near": [px, py], "rgb": list(pixel),
            "target": target, "ok": _color_check(pixel, target),
        })
    # Clear after the evidence capture.
    await runtime.execute(action_v3_to_pixel(validate_v3_action({"type": "clear"}), width, height))
    after_clear = await runtime.capture()
    after_clear.save(out_dir / f"{label}_cleared.png")
    return {
        "mode": label,
        "screen": [width, height],
        "actions": executed,
        "pixel_checks": results,
        "ok": all(item["ok"] for item in results),
    }


def run_virtual(out_dir: Path) -> dict[str, Any]:
    runtime = VirtualRuntime()
    try:
        return asyncio.run(_run_overlay_mode(runtime, out_dir, "virtual"))
    finally:
        runtime.close()


def _win32_client_origin() -> tuple[int, int]:
    from ctypes import wintypes

    user32 = ctypes.windll.user32
    hwnd = user32.FindWindowW(None, PAINT_TITLE)
    if not hwnd:
        raise RuntimeError(f"Window {PAINT_TITLE!r} was not found")
    point = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(point)):
        raise RuntimeError("ClientToScreen failed")
    return int(point.x), int(point.y)


async def _wait_for_paint_window(timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if sys.platform == "win32" and ctypes.windll.user32.FindWindowW(None, PAINT_TITLE):
            return
        await asyncio.sleep(0.05)
    raise RuntimeError("Paint window did not appear")


def _desktop_interactive_early() -> bool:
    return _desktop_interactive()


def _run_overlay_tk(out_dir: Path) -> dict[str, Any]:
    """Exercise the real Tk ScreenOverlay renderer offscreen + PrintWindow capture.

    Fallback for a sandboxed session with no screen BitBlt/OS input. Applies the
    same canonical v3 actions to ScreenOverlay and verifies Tk-rendered pixels.
    """
    from ctypes import wintypes

    from openskydive.backends.overlay import ScreenOverlay

    width = int(ctypes.windll.user32.GetSystemMetrics(0)) or 1920
    height = int(ctypes.windll.user32.GetSystemMetrics(1)) or 1080
    old_shell = os.environ.pop("OPENSKYDIVE_SHELL_PID", None)
    old_tk = os.environ.get("OPENSKYDIVE_TK_OVERLAY")
    os.environ["OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE"] = "1"
    os.environ.pop("OPENSKYDIVE_TK_OVERLAY", None)
    ov: Any = None
    try:
        ov = ScreenOverlay(width, height)
        if not ov.available or not ov.displayed:
            raise RuntimeError("Tk ScreenOverlay is unavailable in this session")
        user32 = ctypes.windll.user32
        top = 0
        deadline = time.time() + 3
        while time.time() < deadline and not top:
            top = int(user32.FindWindowW(None, "OpenSkydive Overlay") or 0)
            if not top:
                time.sleep(0.05)
        if not top:
            raise RuntimeError("OpenSkydive Overlay window was not created")

        def find_canvas() -> int:
            children: list[tuple[int, str, int, int]] = []

            @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
            def enum_cb(h: int, _l: int) -> bool:
                buf = ctypes.create_unicode_buffer(128)
                user32.GetClassNameW(h, buf, 128)
                rect = wintypes.RECT()
                user32.GetWindowRect(h, ctypes.byref(rect))
                children.append((int(h), buf.value, rect.right - rect.left, rect.bottom - rect.top))
                return True

            user32.EnumChildWindows(top, enum_cb, 0)
            for h, cls, w, hh in children:
                if cls == "TkChild" and w == width and hh == height:
                    return h
            return 0

        canvas_hwnd = find_canvas()
        if not canvas_hwnd:
            raise RuntimeError("Tk overlay canvas window was not found")
        before = _capture_hwnd(canvas_hwnd, width, height)
        before.save(out_dir / "real_overlay_before.png")
        actions, checks = _overlay_actions(width, height)
        executed = []
        for raw in actions:
            pixel = action_v3_to_pixel(validate_v3_action(raw), width, height)
            result = ov.apply(pixel, ttl_ms=15000)
            executed.append({"type": raw["type"], "ok": result.ok, "detail": result.detail})
            if not result.ok:
                raise RuntimeError(f"Tk ScreenOverlay action failed: {raw['type']}: {result.detail}")
        time.sleep(0.35)
        after = _capture_hwnd(canvas_hwnd, width, height)
        after.save(out_dir / "real_overlay_tk_after.png")
        snap = ov.snapshot()
        (out_dir / "real_overlay_tk_snapshot.json").write_text(
            json.dumps(snap, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        results = []
        for name, (px, py) in checks.items():
            target = {"line": "red", "circle": "blue", "fill": "yellow"}[name]
            found = None
            for dx, dy in [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2), (-4, 0), (4, 0), (0, -4), (0, 4), (-6, 0), (6, 0)]:
                cx, cy = px + dx, py + dy
                if 0 <= cx < width and 0 <= cy < height:
                    rgb = after.getpixel((cx, cy))
                    if _color_check(rgb, target):
                        found = (cx, cy, rgb)
                        break
            if found is None:
                rgb = after.getpixel((px, py))
                found = (px, py, rgb)
            results.append({"check": name, "point": [found[0], found[1]], "expected_near": [px, py],
                            "rgb": list(found[2]), "target": target, "ok": _color_check(found[2], target)})
        ov.clear()
        time.sleep(0.2)
        _capture_hwnd(canvas_hwnd, width, height).save(out_dir / "real_overlay_tk_cleared.png")
        return {
            "mode": "real_overlay",
            "input_backend": "tk-screen-overlay",
            "note": "Desktop screen capture is unavailable in this session; real Tk ScreenOverlay rendered and was captured via PrintWindow.",
            "screen": [width, height],
            "actions": executed,
            "pixel_checks": results,
            "ok": all(item["ok"] for item in results),
        }
    finally:
        if ov is not None:
            ov.close()
        if old_shell is not None:
            os.environ["OPENSKYDIVE_SHELL_PID"] = old_shell
        if old_tk is not None:
            os.environ["OPENSKYDIVE_TK_OVERLAY"] = old_tk


def run_real_overlay(out_dir: Path, *, input_mode: str = "auto") -> dict[str, Any]:
    if sys.platform != "win32":
        raise RuntimeError("real-overlay mode currently targets the Windows desktop")
    interactive = _desktop_interactive()
    if input_mode == "tk" or (input_mode == "auto" and not interactive):
        return _run_overlay_tk(out_dir)
    if not interactive:
        raise RuntimeError("No interactive desktop: GetCursorPos/GetForegroundWindow are unavailable")
    if os.environ.get("OPENSKYDIVE_SHELL_PID", "").strip():
        raise RuntimeError("OPENSKYDIVE_SHELL_PID is set; Electron owns the overlay. Run outside Electron with Tk enabled.")
    os.environ.setdefault("OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE", "1")
    from openskydive.backends.real import RealRuntime

    runtime = RealRuntime()
    try:
        return asyncio.run(_run_overlay_mode(runtime, out_dir, "real_overlay"))
    finally:
        try:
            runtime.clear_annotations()
        finally:
            runtime.close()


async def _execute_v3(runtime: Any, raw: dict[str, Any]) -> None:
    width, height = runtime.size
    pixel = action_v3_to_pixel(validate_v3_action(raw), width, height)
    result = await runtime.execute(pixel, cursor_speed=0, annotate_ttl_ms=1000)
    if not result.ok:
        raise RuntimeError(f"action {raw['type']} failed: {result.detail}")


def _desktop_interactive() -> bool:
    if sys.platform != "win32":
        return False
    try:
        from ctypes import wintypes

        user32 = ctypes.windll.user32
        point = wintypes.POINT()
        return bool(user32.GetCursorPos(ctypes.byref(point))) and bool(user32.GetForegroundWindow())
    except Exception:  # noqa: BLE001
        return False


def _run_paint_tk(out_dir: Path) -> dict[str, Any]:
    """Drive the visible Tk paint app through its Tk event channel + PrintWindow.

    Used when the runner has no interactive desktop input/capture (for example
    a sandboxed session), while still exercising the real Tk paint widgets,
    tool selection, drag strokes, bucket fill, and pixel screenshots.
    """
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--paint-app", "--control"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    lines: "queue.Queue[str]" = queue.Queue()

    def read_stdout() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line.strip())

    threading.Thread(target=read_stdout, daemon=True).start()

    def wait_line(timeout: float = 10.0) -> str:
        try:
            return lines.get(timeout=timeout)
        except queue.Empty as exc:
            raise RuntimeError("Paint control channel timed out") from exc

    def send(cmd: dict[str, Any]) -> dict[str, Any]:
        assert proc.stdin is not None
        proc.stdin.write(json.dumps(cmd) + "\n")
        proc.stdin.flush()
        resp = json.loads(wait_line())
        if not resp.get("ok"):
            raise RuntimeError(f"paint control failed: {resp}")
        return resp

    try:
        ready = wait_line(12.0)
        if ready != "PAINT_READY":
            raise RuntimeError(f"unexpected paint app output: {ready!r}")
        line_start, line_end = (160, 210), (480, 210)
        circle_center, circle_radius = (720, 330), 100
        circle_edge = (circle_center[0] + circle_radius, circle_center[1])

        send({"op": "click", **dict(zip(("x", "y"), _center(TOOL_RECTS["line"])))})
        send({"op": "click", **dict(zip(("x", "y"), _center(COLOR_RECTS["red"])))})
        send({"op": "drag", "x1": line_start[0], "y1": line_start[1], "x2": line_end[0], "y2": line_end[1]})
        line_path = out_dir / "paint_line_tk.png"
        send({"op": "capture", "path": str(line_path)})

        send({"op": "click", **dict(zip(("x", "y"), _center(TOOL_RECTS["circle"])))})
        send({"op": "click", **dict(zip(("x", "y"), _center(COLOR_RECTS["blue"])))})
        send({"op": "drag", "x1": circle_center[0], "y1": circle_center[1],
              "x2": circle_edge[0], "y2": circle_edge[1]})
        circle_path = out_dir / "paint_circle_tk.png"
        send({"op": "capture", "path": str(circle_path)})

        send({"op": "click", **dict(zip(("x", "y"), _center(TOOL_RECTS["fill"])))})
        send({"op": "click", **dict(zip(("x", "y"), _center(COLOR_RECTS["yellow"])))})
        send({"op": "click", "x": circle_center[0], "y": circle_center[1]})
        fill_path = out_dir / "paint_filled_tk.png"
        send({"op": "capture", "path": str(fill_path)})
        state = send({"op": "state"})["state"]
        send({"op": "quit"})

        from PIL import Image

        def check_near(image: Any, point: tuple[int, int], target: str) -> dict[str, Any]:
            best = None
            for dx, dy in [(0, 0), (-2, 0), (2, 0), (0, -2), (0, 2), (-4, 0), (4, 0), (0, -4), (0, 4)]:
                px, py = point[0] + dx, point[1] + dy
                if 0 <= px < image.width and 0 <= py < image.height:
                    rgb = image.getpixel((px, py))
                    if _color_check(rgb, target):
                        best = (px, py, rgb)
                        break
            if best is None:
                rgb = image.getpixel(point)
                best = (point[0], point[1], rgb)
            return {"point": [best[0], best[1]], "expected_near": list(point), "rgb": list(best[2]),
                    "target": target, "ok": _color_check(best[2], target)}

        with Image.open(line_path) as im_line, Image.open(circle_path) as im_circle, Image.open(fill_path) as im_filled:
            checks = [
                {"check": "line_red", **check_near(im_line, ((line_start[0] + line_end[0]) // 2, line_start[1]), "red")},
                {"check": "circle_blue", **check_near(im_circle, circle_edge, "blue")},
                {"check": "fill_yellow", **check_near(im_filled, (circle_center[0] + 20, circle_center[1] + 20), "yellow")},
            ]
        return {
            "mode": "real_paint",
            "input_backend": "tk-synthetic",
            "note": "Desktop input/capture is unavailable in this session; Tk paint widgets were driven via Tk event dispatch and captured with PrintWindow.",
            "shapes": state.get("shapes"),
            "pixel_checks": checks,
            "ok": all(item["ok"] for item in checks),
        }
    finally:
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass


async def _run_real_paint(out_dir: Path, *, input_mode: str = "auto") -> dict[str, Any]:
    if sys.platform != "win32":
        raise RuntimeError("real-paint mode requires Windows desktop input")
    interactive = _desktop_interactive()
    if input_mode == "tk" or (input_mode == "auto" and not interactive):
        return _run_paint_tk(out_dir)
    if not interactive:
        raise RuntimeError("No interactive desktop: GetCursorPos/GetForegroundWindow are unavailable")
    from openskydive.backends.real import RealRuntime

    env = dict(os.environ)
    proc = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), "--paint-app"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    lines: "queue.Queue[str]" = queue.Queue()

    def read_stdout() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line.strip())

    reader = threading.Thread(target=read_stdout, daemon=True)
    reader.start()
    runtime: Any = None
    try:
        deadline = time.time() + 12
        ready = False
        while time.time() < deadline:
            try:
                if lines.get(timeout=0.2) == "PAINT_READY":
                    ready = True
                    break
            except queue.Empty:
                if proc.poll() is not None:
                    break
        if not ready:
            err = ""
            if proc.stderr is not None:
                try:
                    err = proc.stderr.read()[:800]
                except Exception:  # noqa: BLE001
                    pass
            raise RuntimeError(f"Paint app did not become ready (rc={proc.poll()}): {err}")
        await _wait_for_paint_window()
        runtime = RealRuntime()
        rich = [
            # Activate the window by clicking its title bar area.
            {"type": "click", "x": pixel_to_norm1000(80 + 400, runtime.size[0]),
             "y": pixel_to_norm1000(80 + 12, runtime.size[1])},
        ]
        for raw in rich:
            await _execute_v3(runtime, raw)
        await asyncio.sleep(0.2)

        origin_x, origin_y = _win32_client_origin()
        width, height = runtime.size

        def norm_click(local_x: int, local_y: int) -> dict[str, Any]:
            return {
                "type": "click",
                "x": pixel_to_norm1000(origin_x + local_x, width),
                "y": pixel_to_norm1000(origin_y + local_y, height),
            }

        def norm_drag(local_start: tuple[int, int], local_end: tuple[int, int]) -> dict[str, Any]:
            return {
                "type": "drag",
                "x": pixel_to_norm1000(origin_x + local_start[0], width),
                "y": pixel_to_norm1000(origin_y + local_start[1], height),
                "to_x": pixel_to_norm1000(origin_x + local_end[0], width),
                "to_y": pixel_to_norm1000(origin_y + local_end[1], height),
            }

        canvas_x, canvas_y, canvas_w, canvas_h = PAINT_CANVAS

        def screen_point(canvas_local: tuple[int, int]) -> tuple[int, int]:
            return origin_x + canvas_x + canvas_local[0], origin_y + canvas_y + canvas_local[1]

        line_start = (160, 210)
        line_end = (480, 210)
        circle_center = (720, 330)
        circle_radius = 100
        circle_edge = (circle_center[0] + circle_radius, circle_center[1])

        # 1) Line tool + red color + drag.
        await _execute_v3(runtime, norm_click(*_center(TOOL_RECTS["line"])))
        await _execute_v3(runtime, norm_click(*_center(COLOR_RECTS["red"])))
        await _execute_v3(runtime, norm_drag(
            (canvas_x + line_start[0], canvas_y + line_start[1]),
            (canvas_x + line_end[0], canvas_y + line_end[1]),
        ))
        await asyncio.sleep(0.25)
        line_img = await runtime.capture()
        line_img.save(out_dir / "paint_line.png")
        line_point = screen_point(((line_start[0] + line_end[0]) // 2, line_start[1]))
        line_pixel = line_img.getpixel(line_point)

        # 2) Circle tool + blue color + center-to-edge drag.
        await _execute_v3(runtime, norm_click(*_center(TOOL_RECTS["circle"])))
        await _execute_v3(runtime, norm_click(*_center(COLOR_RECTS["blue"])))
        await _execute_v3(runtime, norm_drag(
            (canvas_x + circle_center[0], canvas_y + circle_center[1]),
            (canvas_x + circle_edge[0], canvas_y + circle_edge[1]),
        ))
        await asyncio.sleep(0.25)
        circle_img = await runtime.capture()
        circle_img.save(out_dir / "paint_circle.png")
        circle_point = screen_point(circle_edge)
        circle_pixel = circle_img.getpixel(circle_point)

        # 3) Fill tool + yellow color + click inside circle.
        await _execute_v3(runtime, norm_click(*_center(TOOL_RECTS["fill"])))
        await _execute_v3(runtime, norm_click(*_center(COLOR_RECTS["yellow"])))
        await _execute_v3(runtime, norm_click(
            (canvas_x + circle_center[0], canvas_y + circle_center[1]),
        ))
        await asyncio.sleep(0.25)
        final_img = await runtime.capture()
        final_img.save(out_dir / "paint_filled.png")
        fill_point = screen_point((circle_center[0] + 20, circle_center[1] + 20))
        fill_pixel = final_img.getpixel(fill_point)

        checks = [
            {"check": "line_red", "point": list(line_point), "rgb": list(line_pixel), "target": "red",
             "ok": _color_check(line_pixel, "red")},
            {"check": "circle_blue", "point": list(circle_point), "rgb": list(circle_pixel), "target": "blue",
             "ok": _color_check(circle_pixel, "blue")},
            {"check": "fill_yellow", "point": list(fill_point), "rgb": list(fill_pixel), "target": "yellow",
             "ok": _color_check(fill_pixel, "yellow")},
        ]
        return {
            "mode": "real_paint",
            "input_backend": "os-real-runtime",
            "client_origin": [origin_x, origin_y],
            "screen": [width, height],
            "pixel_checks": checks,
            "ok": all(item["ok"] for item in checks),
        }
    finally:
        if runtime is not None:
            try:
                runtime.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            proc.terminate()
            proc.wait(timeout=3)
        except Exception:  # noqa: BLE001
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("virtual", "real-overlay", "real-paint", "all"), default="virtual")
    parser.add_argument("--out-dir", default=str(REPO_ROOT / "benchmarks" / "v2_client_demo_out"))
    parser.add_argument("--input-mode", choices=("auto", "os", "tk"), default="auto",
                        help="real-paint input backend: os=RealRuntime Win32 input, tk=sandbox fallback")
    parser.add_argument("--paint-app", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--control", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.paint_app:
        return paint_app_main()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    failure: str | None = None
    try:
        if args.mode in {"virtual", "all"}:
            results.append(run_virtual(out_dir))
        if args.mode in {"real-overlay", "all"}:
            results.append(run_real_overlay(out_dir, input_mode=args.input_mode))
        if args.mode in {"real-paint", "all"}:
            results.append(asyncio.run(_run_real_paint(out_dir, input_mode=args.input_mode)))
    except Exception as exc:  # noqa: BLE001
        failure = f"{type(exc).__name__}: {exc}"
    report = {
        "ok": failure is None and all(item.get("ok") for item in results),
        "failure": failure,
        "out_dir": str(out_dir),
        "results": results,
    }
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
