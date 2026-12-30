"""On-demand primary display capture for the Windows shell's local daemon.

The native objects live on one thread in a disposable child. Only an accepted
frame can leave the shared buffer. No screenshots are requested while idle.
"""

from __future__ import annotations

import ctypes
import logging
import multiprocessing
import sys
import threading
from contextlib import ExitStack
from typing import Any

from PIL import Image

from .windows_display import DisplayUnavailable, Layout, current_layout, enable_dpi_awareness

logger = logging.getLogger(__name__)
_WGC_BUILD = 26100
_TIMEOUT = 8.0


class ExclusionUnavailable(Exception):
    """The OS has no per-monitor WGC exclusion interface."""


class CaptureUnavailable(DisplayUnavailable):
    code = "capture_unavailable"
    message = "Windows could not verify a clean desktop image. Unlock the desktop and try again."

    def __init__(self, *, hresult: int | None = None) -> None:
        super().__init__()
        self.hresult = hresult


class CaptureFailed(CaptureUnavailable):
    """The capture backend failed to start or run; the desktop need not be locked."""

    code = "capture_failed"
    message = ("Windows screen capture failed, so this frame was withheld. Try again; "
               "if it still fails, restart OpenSkydive and check the Python environment.")


class WindowsCapture:
    """Serialize shared memory access across observations, previews and rechecks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._closed = False
        self._process: Any = None
        self._key: tuple[Layout, int] | None = None
        self._pipe: Any = None
        self._pixels: Any = None
        self.backend: str | None = None

    def _open(self, layout: Layout, pid: int) -> None:
        self._stop()
        ctx = multiprocessing.get_context("spawn")
        width, height = layout.size
        self._pixels = ctx.RawArray("B", width * height * 4)
        self._pipe, peer = ctx.Pipe()
        try:
            process = ctx.Process(target=_worker, args=(peer, layout, pid, self._pixels),
                                  name="OpenSkydiveCapture", daemon=True)
            process.start()
            self._process = process
            self._key = layout, pid
        finally:
            peer.close()

    def grab(self, layout: Layout, pid: int, handles: tuple[int, ...]) -> Image.Image | None:
        with self._lock:
            if self._closed or not 0 < pid <= 0xFFFFFFFF:
                raise CaptureFailed()
            try:
                if self._key != (layout, pid):
                    self._open(layout, pid)
                self._pipe.send(handles)
                if not self._pipe.poll(_TIMEOUT):
                    raise TimeoutError
                result = self._pipe.recv_bytes(256)
                if result == b"changed":
                    return None
                if result == b"layout":
                    raise DisplayUnavailable()
                if result.startswith(b"failed/"):
                    diagnostic = result.decode("ascii", "replace")
                    logger.warning("Windows capture diagnostic: %s", diagnostic)
                    # Only the desktop guard proves a locked or secure desktop.
                    # Backend setup and capture failures need a different hint.
                    if diagnostic in ("failed/desktop", "failed/desktop/CaptureUnavailable"):
                        raise CaptureUnavailable()
                    raise CaptureFailed()
                if result not in (b"magnification", b"wgc"):
                    logger.warning("Windows capture diagnostic: unexpected/%s",
                                   result[:40].decode("ascii", "replace"))
                    raise CaptureFailed()
                if self.backend is None:
                    self.backend = result.decode("ascii")
                    build = sys.getwindowsversion().build if sys.platform == "win32" else None
                    logger.info("Windows capture build=%s backend=%s shell_excluded=true", build, self.backend)
                # BGRX conversion allocates independent RGB storage before the next request.
                return Image.frombuffer("RGB", layout.size, self._pixels, "raw", "BGRX", 0, 1)
            except DisplayUnavailable:
                self._stop()
                raise
            except Exception as exc:
                logger.warning("Windows isolated capture stopped (%s)", type(exc).__name__)
                self._stop()
                raise CaptureFailed() from None
            finally:
                self._clear()

    def _clear(self) -> None:
        if self._pixels is not None:
            ctypes.memset(ctypes.addressof(self._pixels), 0, len(self._pixels))

    def _stop(self) -> None:
        self._key = self.backend = None
        if self._pipe is not None:
            self._pipe.close()
            self._pipe = None
        if self._process is not None:
            self._process.join(0.5)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(1)
            self._process.close()
            self._process = None
        self._clear()
        self._pixels = None

    def close(self) -> None:
        with self._lock:
            self._closed = True
            self._stop()


def _select(build: int, layout: Layout, stack: ExitStack):
    if build >= _WGC_BUILD:
        try:
            from .windows_wgc import MonitorCapture
        except (ImportError, OSError, AttributeError) as exc:
            # WGC needs comtypes and WinRT COM. A missing or broken dependency
            # must fall back to the verified Magnification exclusion path.
            logger.warning("Windows Graphics Capture unavailable (%s); using Magnification",
                           type(exc).__name__)
        else:
            try:
                return stack.enter_context(MonitorCapture(layout))
            except ExclusionUnavailable:
                # Servicing and feature rollout can leave a recent build without the interface.
                pass
    from .windows_magnification import Magnifier

    return stack.enter_context(Magnifier((0, 0, *layout.size)))


def _worker(pipe, layout: Layout, pid: int, pixels) -> None:
    from .windows_magnification import DesktopGuard

    enable_dpi_awareness()
    with pipe, ExitStack() as stack:
        stage = b"desktop"
        try:
            guard = DesktopGuard(stack, pid)
            backend = None
            while True:
                if not pipe.poll(0.2):
                    guard.pump()
                    continue
                handles = pipe.recv()
                stage = b"desktop"
                guard.check()
                if current_layout() != layout:
                    raise DisplayUnavailable()
                if backend is None:
                    stage = b"setup"
                    backend = _select(sys.getwindowsversion().build, layout, stack)
                stage = backend.name
                epoch = guard.pump()
                if not guard.visible(handles):
                    pipe.send_bytes(b"changed")
                    continue
                backend.capture(handles, epoch, pixels)
                stage = b"desktop"
                guard.check()
                if current_layout() != layout:
                    raise DisplayUnavailable()
                stable = guard.visible(handles) and guard.pump() == epoch
                pipe.send_bytes(backend.name if stable else b"changed")
        except (EOFError, BrokenPipeError):
            return
        except Exception as exc:
            # Fixed stages, numeric HRESULTs and exception class names cross the process boundary.
            status = b"failed/" + stage
            if isinstance(exc, CaptureUnavailable) and exc.hresult is not None:
                status += b"/%08X" % (exc.hresult & 0xFFFFFFFF)
            elif isinstance(exc, DisplayUnavailable) and not isinstance(exc, CaptureUnavailable):
                status = b"layout"
            else:
                token = type(exc).__name__.encode("ascii", "ignore")[:32] or b"error"
                status += b"/" + token
            try:
                pipe.send_bytes(status)
            except OSError:
                pass
