"""Always-on-top annotation overlay (Tkinter, cross-platform best effort).

On Windows the overlay is a layered, click-through topmost window with a
transparent colour key. On other platforms it falls back to a semi-transparent
Tk window. The drawing scene and state machine live in
:mod:`openskydive.backends.overlay_engine`; this module only renders the active
canvas scene into a Tk canvas.
"""

from __future__ import annotations

import ctypes
import os
import queue
import sys
import threading
import time
from typing import Any

from ..actions import Action
from .overlay_engine import ACCENT, OverlayEngine, OverlayError, OverlayResult


def _tk_color(value: Any, default: str = ACCENT) -> str:
    text = str(value or default).strip()
    if text.startswith("#"):
        h = text[1:]
        if len(h) in (6, 8) and all(c in "0123456789abcdefABCDEF" for c in h):
            return "#" + h[:6].lower()
        return default
    named = {
        "red": "#ff0000", "green": "#008000", "blue": "#0000ff", "yellow": "#ffff00",
        "orange": "#ffa500", "purple": "#800080", "white": "#ffffff", "black": "#000000",
        "gray": "#808080", "grey": "#808080", "cyan": "#00ffff", "magenta": "#ff00ff",
    }
    return named.get(text.lower(), default)


def _tk_width(value: Any, default: float = 3.0) -> int:
    try:
        return max(1, int(round(float(value if value is not None else default))))
    except (TypeError, ValueError):
        return max(1, int(round(default)))


class ScreenOverlay:
    def __init__(self, width: int, height: int) -> None:
        self.width = int(width)
        self.height = int(height)
        self.available = False
        self.displayed = False
        self.engine = OverlayEngine((self.width, self.height))
        # When the daemon is launched by the Electron shell, the Electron overlay
        # window renders the scene from ``overlay_snapshot`` events. Keep the
        # stateful engine in Python but do not open a second Tk overlay window.
        shell_owned = bool(os.environ.get("OPENSKYDIVE_SHELL_PID", "").strip())
        tk_disabled = os.environ.get("OPENSKYDIVE_TK_OVERLAY", "1").strip() == "0"
        self.display_suppressed = shell_owned or tk_disabled
        self._queue: "queue.Queue[tuple[str, Any]]" = queue.Queue()
        self._ready = threading.Event()
        self._thread: threading.Thread | None = None
        if self.display_suppressed:
            self.available = True
            self._ready.set()
            return
        self._thread = threading.Thread(target=self._run, name="openskydive-overlay", daemon=True)
        self._thread.start()
        self._ready.wait(1.2)
        self.displayed = self.available

    # ----------------------------------------------------------------- public
    def apply(self, action: Action, ttl_ms: int = 4000) -> OverlayResult:
        """Apply an overlay/ink/canvas action to the shared scene."""
        return self.engine.apply(action, ttl_ms=ttl_ms)

    def show(self, annotation: dict[str, Any], ttl_ms: int = 4000) -> None:
        """Backward-compatible annotation helper for legacy callers/tests."""
        if not self.available:
            return
        data = dict(annotation)
        kwargs: dict[str, Any] = {"type": str(data.get("type") or "annotate")}
        mapping = {
            "shape": "shape", "x": "x", "y": "y", "to_x": "to_x", "to_y": "to_y",
            "radius": "radius", "start_degrees": "start_degrees", "end_degrees": "end_degrees",
            "points": "points", "text": "text", "style": "style", "font": "font", "size": "size",
            "color": "color", "fill": "fill", "stroke": "stroke", "width": "width",
            "emphasized": "emphasized", "tint": "tint", "canvas_id": "canvas_id",
            "ttl_ms": "ttl_ms", "tool": "tool", "op": "op", "duration_ms": "duration_ms",
            "tool_id": "tool",
        }
        for key, dest in mapping.items():
            if data.get(key) is not None:
                kwargs[dest] = data[key]
        if data.get("id") is not None:
            kwargs["drawing_id"] = str(data["id"])
        if data.get("label") is not None and kwargs.get("text") is None:
            kwargs["text"] = data["label"]
        try:
            self.engine.apply(Action(**kwargs), ttl_ms=ttl_ms)
        except (OverlayError, TypeError, ValueError):
            pass
        if self.displayed:
            self._queue.put(("pulse", None))

    def clear(self) -> None:
        try:
            self.engine.clear()
        except OverlayError:
            pass
        if self.displayed:
            self._queue.put(("pulse", None))

    def snapshot(self) -> dict:
        """Return the current active-canvas scene snapshot."""
        return self.engine.snapshot()

    def close(self) -> None:
        self.available = False
        self.displayed = False
        try:
            self.engine.close()
        except Exception:  # noqa: BLE001
            pass
        if self._thread is not None and self._thread.is_alive():
            self._queue.put(("quit", None))
            self._thread.join(timeout=0.8)

    # ----------------------------------------------------------------- thread
    def _run(self) -> None:
        try:
            import tkinter as tk
        except Exception:  # noqa: BLE001
            self._ready.set()
            return
        try:
            root = tk.Tk()
            root.title("OpenSkydive Overlay")
            root.overrideredirect(True)
            root.attributes("-topmost", True)
            root.geometry(f"{self.width}x{self.height}+0+0")
            bg = "#010102"
            root.configure(bg=bg)
            if sys.platform == "win32":
                root.attributes("-transparentcolor", bg)
            else:
                try:
                    root.attributes("-transparent", True)
                    root.attributes("-alpha", 0.85)
                except Exception:  # noqa: BLE001
                    pass
            canvas = tk.Canvas(root, width=self.width, height=self.height, bg=bg, highlightthickness=0, bd=0)
            canvas.pack(fill="both", expand=True)
            root.update_idletasks()
            if sys.platform == "win32":
                self._make_click_through(root)
            self._root = root
            self._canvas = canvas
            self.available = True
            self._ready.set()

            def tick() -> None:
                try:
                    while True:
                        cmd, _payload = self._queue.get_nowait()
                        if cmd == "quit":
                            root.quit()
                            return
                except queue.Empty:
                    pass
                try:
                    snap = self.engine.snapshot()
                    self._draw_snapshot(canvas, snap)
                except Exception:  # noqa: BLE001
                    pass
                try:
                    root.attributes("-topmost", True)
                except Exception:  # noqa: BLE001
                    pass
                root.after(40, tick)

            root.after(40, tick)
            root.mainloop()
        except Exception:  # noqa: BLE001
            self.available = False
            self._ready.set()
        finally:
            self.available = False
            self._ready.set()

    def _draw_snapshot(self, canvas, snap: dict[str, Any]) -> None:
        canvas.delete("all")
        for item in snap.get("items") or []:
            kind = item.get("kind")
            if kind == "annotation":
                self._draw_annotation(canvas, item)
            elif kind == "ink":
                self._draw_polyline(canvas, item.get("points") or [], _tk_color(item.get("color")),
                                    _tk_width(item.get("width"), 4))
            elif kind == "selection":
                pts = item.get("points") or []
                if len(pts) >= 3:
                    fill = _tk_color(item.get("fill"), "") if item.get("fill") else ""
                    canvas.create_polygon(*self._flat(pts), outline=_tk_color(item.get("color"), "#38bdf8"),
                                          fill=fill, width=_tk_width(item.get("width"), 2), dash=(6, 4))
            elif kind == "fill":
                pts = item.get("points") or []
                if len(pts) >= 3:
                    canvas.create_polygon(*self._flat(pts), fill=_tk_color(item.get("fill") or item.get("color")),
                                          outline="")
            elif kind == "text":
                self._draw_text(canvas, item.get("x", 0), item.get("y", 0), item.get("text") or "",
                                _tk_color(item.get("color")), _tk_width(item.get("size"), 16))
            elif kind == "bg":
                if item.get("mode") == "tint" or item.get("op") == "on":
                    canvas.create_rectangle(0, 0, self.width, self.height,
                                            fill=_tk_color(item.get("color")), stipple="gray50", outline="")
                else:
                    self._draw_polyline(canvas, item.get("points") or [], _tk_color(item.get("color")),
                                        _tk_width(item.get("width"), 8))

    @staticmethod
    def _flat(points) -> list[float]:
        out: list[float] = []
        for pt in points:
            out.extend([float(pt[0]), float(pt[1])])
        return out

    def _draw_polyline(self, canvas, points, color: str, width: int, *, closed: bool = False) -> None:
        if not points:
            return
        pts = self._flat(points)
        if len(points) == 1:
            r = max(2, width // 2)
            x, y = float(points[0][0]), float(points[0][1])
            canvas.create_oval(x - r, y - r, x + r, y + r, fill=color, outline=color)
            return
        if closed:
            pts = pts + pts[:2]
        canvas.create_line(*pts, fill=color, width=width, capstyle="round", joinstyle="round")

    def _draw_text(self, canvas, x, y, text: str, color: str, size: int) -> None:
        try:
            canvas.create_text(float(x), float(y), text=str(text), anchor="nw", fill=color,
                               font=("Segoe UI", max(8, int(size)), "bold"))
        except Exception:  # noqa: BLE001
            pass

    def _draw_annotation(self, canvas, item: dict[str, Any]) -> None:
        shape = item.get("shape") or "circle"
        x = float(item.get("x") or 0.0)
        y = float(item.get("y") or 0.0)
        tx = item.get("to_x")
        ty = item.get("to_y")
        color = _tk_color(item.get("color") or item.get("stroke"))
        fill = _tk_color(item.get("fill"), "") if item.get("fill") else ""
        width = _tk_width(item.get("width"), 5)
        text = item.get("text")
        if shape == "circle":
            r = float(item.get("radius") or 68.0)
            canvas.create_oval(x - r, y - r, x + r, y + r, outline=color, fill=fill, width=width)
        elif shape in {"rect", "highlight"}:
            x2 = float(tx) if tx is not None else x + 160.0
            y2 = float(ty) if ty is not None else y + 80.0
            canvas.create_rectangle(min(x, x2), min(y, y2), max(x, x2), max(y, y2),
                                    outline=color, fill=fill, width=width)
        elif shape in {"arrow", "line"}:
            if tx is None or ty is None:
                tx, ty = x + 120.0, y + 60.0
            canvas.create_line(x, y, float(tx), float(ty), fill=color, width=width)
            if shape == "arrow":
                import math

                ang = math.atan2(float(ty) - y, float(tx) - x)
                for delta in (2.6, -2.6):
                    canvas.create_line(float(tx), float(ty), float(tx) + 16 * math.cos(ang + delta),
                                       float(ty) + 16 * math.sin(ang + delta), fill=color, width=width)
        elif shape == "arc":
            r = float(item.get("radius") or 40.0)
            start = float(item.get("start_degrees") or 0.0)
            end = float(item.get("end_degrees") or 90.0)
            try:
                canvas.create_arc(x - r, y - r, x + r, y + r, start=-end, extent=-(end - start),
                                  style="arc", outline=color, width=width)
            except Exception:  # noqa: BLE001
                pass
        elif shape == "polyline":
            self._draw_polyline(canvas, item.get("points") or [], color, width)
        elif shape == "platter":
            if tx is None or ty is None:
                tx, ty = x + 160.0, y + 80.0
            canvas.create_rectangle(min(x, float(tx)), min(y, float(ty)), max(x, float(tx)), max(y, float(ty)),
                                    fill=_tk_color(item.get("tint") or item.get("fill") or "#fbbf24"),
                                    outline=color, width=max(1, width - 2))
        elif shape == "label":
            if text:
                self._draw_text(canvas, x, y, text, color, _tk_width(item.get("size"), 16))
        elif shape == "text":
            if text:
                self._draw_text(canvas, x, y, text, color, _tk_width(item.get("size"), 18))
        if text and shape not in {"text", "label"}:
            self._draw_text(canvas, x, max(4.0, y - 30.0), str(text), color, 13)

    @staticmethod
    def _make_click_through(root) -> None:
        try:
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            raw_hwnd = int(root.winfo_id())
            get_ancestor = user32.GetAncestor
            get_ancestor.argtypes = [wintypes.HWND, wintypes.UINT]
            get_ancestor.restype = wintypes.HWND
            hwnd = get_ancestor(wintypes.HWND(raw_hwnd), 2) or raw_hwnd
            GWL_EXSTYLE = -20
            WS_EX_LAYERED = 0x00080000
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_NOACTIVATE = 0x08000000
            WS_EX_TOOLWINDOW = 0x00000080
            get_long = user32.GetWindowLongW
            get_long.argtypes = [wintypes.HWND, ctypes.c_int]
            get_long.restype = wintypes.LONG
            set_long = user32.SetWindowLongW
            set_long.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.LONG]
            set_long.restype = wintypes.LONG
            ex = get_long(hwnd, GWL_EXSTYLE)
            set_long(hwnd, GWL_EXSTYLE, ex | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW)
            # Match the Electron overlay without changing click-through or focus behavior.
            if os.environ.get("OPENSKYDIVE_OVERLAY_ALLOW_CAPTURE") == "1":
                return
            WDA_EXCLUDEFROMCAPTURE = 0x00000011
            set_affinity = getattr(user32, "SetWindowDisplayAffinity", None)
            if set_affinity is not None:
                set_affinity.argtypes = [wintypes.HWND, wintypes.DWORD]
                set_affinity.restype = wintypes.BOOL
                set_affinity(hwnd, WDA_EXCLUDEFROMCAPTURE)
        except Exception:  # noqa: BLE001
            pass

    def _noop(self) -> None:
        pass
