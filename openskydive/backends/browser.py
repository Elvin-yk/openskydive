"""Screenshot-based control of an isolated browser, shared by all model providers.

This runtime observes a live JPEG stream and accepts normal desktop actions.
No DOM, accessibility tree, cookies or page scripts are passed to the planner.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import io
import shutil
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable
from urllib.parse import urlsplit

from PIL import Image

from .base import ActionResult, Runtime
from .browser_forms import FormChecks, FormTarget
from ..actions import Action
from ..protocol.actions_v3 import CANONICAL_ACTION_TYPES


def origin(url: str) -> tuple[str, str, int]:
    """Reject ambiguous destinations, credentials and non-web protocols."""
    if any(c.isspace() or ord(c) < 32 or c == "\\" for c in url):
        raise ValueError("Enter a valid HTTP(S) URL without whitespace")
    parts = urlsplit(url)
    host = parts.hostname
    if (parts.scheme not in {"http", "https"} or not host or parts.username is not None
            or parts.password is not None or "%" in host):
        raise ValueError("Enter an HTTP(S) URL without credentials")
    return parts.scheme, host.encode("idna").decode("ascii"), (
        parts.port if parts.port is not None else 443 if parts.scheme == "https" else 80
    )


def viewport(value: str) -> tuple[int, int]:
    try:
        w, h = map(int, value.lower().split("x"))
    except ValueError as exc:
        raise ValueError("Use WIDTHxHEIGHT, for example 1280x800") from exc
    if not (320 <= w <= 2560 and 320 <= h <= 1600):
        raise ValueError("Browser size must be 320–2560 wide by 320–1600 high")
    return w, h


_KEYS = {
    k.lower(): k for k in (
        "ArrowLeft", "ArrowUp", "ArrowRight", "ArrowDown", "Enter", "Escape", "Tab",
        "Backspace", "Delete", "Home", "End", "PageUp", "PageDown", "Space", "Shift", "Control",
    )
}
_KEYS.update(left="ArrowLeft", up="ArrowUp", right="ArrowRight", down="ArrowDown",
             ctrl="Control", esc="Escape")
_KEYS["return"] = "Enter"


def browser_key(keys: str) -> str:
    """Limit keyboard shortcuts to in-page navigation and editing."""
    parts = keys.strip().lower().split("+")
    result = []
    for part in parts:
        name = _KEYS.get(part.strip())
        if not name and len(part) == 1 and part.isascii() and part.isalnum():
            name = part
        if not name:
            raise ValueError("Unsupported browser key")
        result.append(name)
    if (len(result) > 3 or result[-1] in {"Shift", "Control"}
            or any(k not in {"Shift", "Control"} for k in result[:-1])
            or len(set(result)) != len(result)):
        raise ValueError("Unsupported browser shortcut")
    if "Control" in result and result[-1] not in {
        "a", "z", "y", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "End", "Home",
    }:
        raise ValueError("This shortcut is outside the isolated page")
    return "+".join(result)


@dataclass(frozen=True)
class VideoFrame:
    seq: int
    received: float
    jpeg: bytes
    source: str


class LatestFrame:
    """One slot shared by inference and preview, with independent reader cursors."""

    def __init__(self) -> None:
        self.current: VideoFrame | None = None
        self.count = 0
        self._new = asyncio.Event()

    def put(self, data: bytes, source: str = "stream") -> VideoFrame:
        self.count += 1
        self.current = VideoFrame(self.count, time.perf_counter(), data, source)
        self._new.set()
        return self.current

    async def next(self, after: int, timeout: float) -> VideoFrame:
        deadline = time.perf_counter() + timeout
        while self.current is None or self.current.seq <= after:
            self._new.clear()
            await asyncio.wait_for(self._new.wait(), max(0.0, deadline - time.perf_counter()))
        return self.current


class PageChanged(RuntimeError):
    def __init__(self) -> None:
        super().__init__("The browser page changed. Inspect the new page before continuing.")


class _PageInterrupted(RuntimeError):
    """A command was withdrawn or its page changed between input events."""


class BrowserRuntime(Runtime):
    """A temporary page, confined to the explicitly selected web origin."""

    mode = "browser"
    supports_dispatch_guard = True
    SUPPORTED_ACTIONS = frozenset({
        "click", "double_click", "right_click", "middle_click", "move", "drag",
        "mouse_down", "mouse_up", "release", "scroll", "type", "key", "key_down",
        "key_up", "wait", "inspect", "review", "confirm", "confirm_cancel", "stop",
        "hangup", "task_activate", "task_dismiss", "task_finish", "ask", "done", "noop",
    })

    def __init__(self, url: str, size: tuple[int, int] = (1280, 800), *, form_checks: bool = False) -> None:
        self._origin = origin(url)
        self.form_checks = FormChecks(self) if form_checks is True else None
        self._cursor = (0, 0)
        self._held_mouse: list[str] = []
        self._held_keys: list[str] = []
        self._task_states: dict[int, dict[str, Any]] = {}
        self._url = url
        self._size = viewport(f"{size[0]}x{size[1]}")
        self.frames = LatestFrame()
        self._driver: Any = None
        self._browser: Any = None
        self._page: Any = None
        self._session: Any = None
        self._acks: set[asyncio.Task] = set()
        self._snapshot_lock = asyncio.Lock()
        self._input_lock = asyncio.Lock()
        self._navigation_id = 0
        self._needs_still = False
        self._decoded: tuple[int, Image.Image] | None = None
        self.stream_frames = self.stills = 0
        self.browser_name = ""
        self.last_feedback_ms: float | None = None
        self._departed = False

    @property
    def size(self) -> tuple[int, int]:
        return self._size

    def display_layout(self) -> tuple[tuple[int, int], int]:
        """Local observation binding. A reload can preserve the URL and every pixel."""
        return self.size, self._navigation_id

    async def start(self) -> BrowserRuntime:
        if self._page is not None or self._departed:
            raise RuntimeError("Start a new browser session")
        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise RuntimeError('For the browser runtime install pip install ".[browser]"') from exc
        try:
            self._driver = await async_playwright().start()
            await self._open()
            return self
        except BaseException:
            await self.aclose()
            raise

    async def _open(self) -> None:
        names = ("msedge", "chrome") if sys.platform == "win32" else ("chrome", "msedge")
        options = [dict(channel=name) for name in names]
        if sys.platform.startswith("linux"):
            for name in ("chromium", "chromium-browser"):
                if local := shutil.which(name):
                    options.append(dict(executable_path=local))
        options.append({})
        for opt in options:
            try:
                self._browser = await self._driver.chromium.launch(
                    headless=True, chromium_sandbox=True, **opt,
                )
                self.browser_name = opt.get("channel", "chromium")
                break
            except Exception:
                continue
        if self._browser is None:
            raise RuntimeError("Cannot launch a sandboxed Edge, Chrome or Chromium browser")
        w, h = self.size
        self._page = page = await self._browser.new_page(
            viewport={"width": w, "height": h}, color_scheme="light", device_scale_factor=1,
            accept_downloads=False,
        )
        page.on("framenavigated", self._navigation)
        page.on("popup", self._dismiss_popup)
        await page.goto(self._url, wait_until="domcontentloaded", timeout=45000)
        self._check()
        self._session = await page.context.new_cdp_session(page)
        self._session.on("Page.screencastFrame", self._frame)
        await self._session.send("Page.startScreencast", {
            "format": "jpeg", "quality": 90, "maxWidth": w, "maxHeight": h, "everyNthFrame": 1,
        })
        await self.capture()
        # Give the first paint a chance to replace the blank loading frame.
        with contextlib.suppress(asyncio.TimeoutError):
            await self.frames.next(self.frames.count, .15)

    async def _dismiss_popup(self, popup: Any) -> None:
        with contextlib.suppress(Exception):
            await popup.close()

    def _navigation(self, frame: Any) -> None:
        if self._page is not None and frame == self._page.main_frame:
            self._navigation_id += 1
            # Keep reader sequence numbers monotonic. A queued screencast event
            # can still belong to the previous document.
            self.frames.current = None
            self._decoded = None
            self._needs_still = True
            try:
                if origin(frame.url) == self._origin:
                    return
            except ValueError:
                pass
            self._departed = True

    def _check(self) -> None:
        if self._page is None or self._page.is_closed():
            raise RuntimeError("The isolated browser is closed")
        if not self._departed:
            try:
                if origin(self._page.url) == self._origin:
                    return
            except ValueError:
                pass
            self._departed = True
        raise RuntimeError("Page changed origin. Start a new session at the intended destination.")

    def _frame(self, event: dict) -> None:
        if self._session is None:
            return
        task = asyncio.create_task(self._ack(event["sessionId"]))
        self._acks.add(task)
        task.add_done_callback(self._acks.discard)
        if not self._departed and not self._needs_still:
            self.stream_frames += 1
            self.frames.put(base64.b64decode(event["data"]))

    async def _ack(self, session_id: int) -> None:
        with contextlib.suppress(Exception):
            await self._session.send("Page.screencastFrameAck", {"sessionId": session_id})

    async def _refresh(self, after: int) -> VideoFrame:
        async with self._snapshot_lock:
            self._check()
            if self.frames.current and self.frames.count > after:
                return self.frames.current
            page = self._page
            navigation = self._navigation_id
            try:
                data = await page.screenshot(type="jpeg", quality=90, timeout=5000)
            except Exception:
                if page is not self._page or navigation != self._navigation_id:
                    raise PageChanged() from None
                raise
            self._check()
            if page is not self._page or navigation != self._navigation_id:
                raise PageChanged()
            self._needs_still = False
            self.stills += 1
            if self.frames.current and self.frames.count > after:
                return self.frames.current
            return self.frames.put(data, "snapshot")

    async def capture_target(self) -> Image.Image:
        # A recent screencast may still predate a form or navigation change.
        # A concurrent newer frame can satisfy the refresh without a still.
        await self._refresh(self.frames.count)
        return await self.capture()

    async def capture(self) -> Image.Image:
        self._check()
        frame = self.frames.current
        if frame is None or time.perf_counter() - frame.received > .5:
            frame = await self._refresh(self.frames.count)
        if self._decoded is None or frame.seq != self._decoded[0]:
            with Image.open(io.BytesIO(frame.jpeg)) as image:
                if image.size != self.size:
                    raise RuntimeError("Browser viewport changed during capture")
                self._decoded = frame.seq, image.convert("RGB")
        self._check()
        return self._decoded[1].copy()

    def metadata(self) -> dict:
        frame = self.frames.current
        return {
            "mode": self.mode, "browser": self.browser_name, "frame_seq": self.frames.count,
            "stream_frames": self.stream_frames, "snapshots": self.stills,
            "frame_source": frame.source if frame else "", "feedback_ms": self.last_feedback_ms,
        }

    def _point(self, x: int | None, y: int | None) -> tuple[int, int]:
        if x is None or y is None or not (0 <= x < self.size[0] and 0 <= y < self.size[1]):
            raise ValueError("Point outside browser viewport")
        return x, y

    async def _move_pointer(self, x: int, y: int, *, speed: float | None = None,
                            check: Callable[[], None] | None = None) -> None:
        page = self._page
        start = self._cursor
        self._cursor = (x, y)
        if speed:
            dist = ((x - start[0]) ** 2 + (y - start[1]) ** 2) ** 0.5
            duration = min(1.0, max(0.01, dist / float(max(1.0, speed))))
            steps = max(2, min(30, int(duration / 0.015)))
            await page.mouse.move(x, y, steps=steps)
            await self._delay(duration, check)
        else:
            await page.mouse.move(x, y)

    @staticmethod
    async def _delay(seconds: float, check: Callable[[], None] | None) -> None:
        deadline = time.monotonic() + seconds
        while True:
            if check:
                check()
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return
            await asyncio.sleep(min(.016, remaining))

    async def _control_action(self, action: Action) -> ActionResult | None:
        t = action.type
        if t == "inspect":
            return ActionResult(True, "Fresh inspection requested.")
        if t in {"confirm", "review"}:
            return ActionResult(False, f"{t} requires client-side approval; it cannot approve itself.",
                                code="confirmation_required")
        if t == "confirm_cancel":
            return ActionResult(True, "Cancelled any pending confirmation.")
        if t in {"stop", "hangup"}:
            await self._release_holds()
            return ActionResult(True, f"{t} requested.")
        if t in {"task_activate", "task_dismiss", "task_finish"}:
            tid = int(action.task_id or 0)
            if tid <= 0:
                return ActionResult(False, "task_id must be positive.", code="invalid_action")
            if t == "task_activate":
                self._task_states.setdefault(tid, {})["state"] = "active"
            elif t == "task_dismiss":
                self._task_states[tid] = {"state": "dismissed"}
            else:
                self._task_states.setdefault(tid, {})["state"] = "finished"
                if action.text is not None:
                    self._task_states[tid]["summary"] = action.text
            return ActionResult(True, f"{t.replace('_', ' ')} {tid}.")
        if t == "release":
            await self._release_holds()
            return ActionResult(True, "Released held inputs.")
        return None

    async def _release_holds(self, *, keys: list[str] | None = None,
                             buttons: list[str] | None = None) -> None:
        keys = self._held_keys.copy() if keys is None else keys
        buttons = self._held_mouse.copy() if buttons is None else buttons
        failed = None
        for mouse, targets, held in ((True, buttons, self._held_mouse), (False, keys, self._held_keys)):
            for token in reversed(targets):
                if token not in held:
                    continue
                self._check()
                try:
                    if mouse:
                        await self._page.mouse.up(button=token)
                    else:
                        await self._page.keyboard.up(token)
                except Exception as exc:
                    failed = failed or exc
                else:
                    held.remove(token)
        if failed is not None:
            raise failed

    def held_inputs(self) -> tuple[tuple[str, ...], bool]:
        return tuple(self._held_keys), bool(self._held_mouse)

    async def release_inputs(self) -> None:
        async with self._input_lock:
            await self._release_holds()

    async def _press_keys(self, action: Action, check: Callable[[], None]) -> None:
        combo = browser_key(action.keys or "")
        tokens = combo.split("+")
        modifiers = [k for k in self._held_keys if k in {"Control", "Shift"} and k not in tokens]
        browser_key("+".join([*modifiers, *tokens]))
        if action.type == "key" and not action.hold_ms and not self._held_keys:
            await self._page.keyboard.press(combo)
            return
        pressed = []
        keep = False
        try:
            for token in tokens:
                if token in self._held_keys:
                    continue
                check()
                # Once the RPC starts a cancelled caller may not get a receipt.
                self._held_keys.append(token)
                pressed.append(token)
                await self._page.keyboard.down(token)
            if action.type == "key_down":
                check()
                keep = True
            elif action.hold_ms:
                await self._delay(min(30.0, action.hold_ms / 1000.0), check)
        finally:
            if not keep:
                await self._release_holds(keys=pressed, buttons=[])

    async def _checked_input(self, action: Action, target: FormTarget, check: Callable[[], None]) -> None:
        async def validate():
            check()
            if (self._held_keys or self._held_mouse or not self.form_checks
                    or not await self.form_checks.ready(target, action)):
                raise _PageInterrupted("Form target changed. Check the page before trying again.")
            check()

        await validate()
        if action.single_left_click:
            await self._move_pointer(*self._point(action.x, action.y))
            await validate()
            # Do not issue another move after the post-hover check.
            self._held_mouse.append("left")
            try:
                await self._page.mouse.down(button="left")
            finally:
                await self._release_holds(keys=[], buttons=["left"])
        else:
            await self._page.keyboard.insert_text(action.text)

    async def execute(self, action: Action, *, cursor_speed: int = 0, annotate_ttl_ms: int = 4000,
                      dispatch_guard: Callable[[], bool] | None = None,
                      form_target: FormTarget | None = None) -> ActionResult:
        self._check()
        page = self._page
        navigation = self._navigation_id

        def check() -> None:
            if (page is not self._page or navigation != self._navigation_id
                    or (dispatch_guard is not None and not dispatch_guard())):
                raise _PageInterrupted("Page or task changed during input.")
            self._check()

        started = time.perf_counter()
        async with self._input_lock:
            try:
                check()
                if form_target is not None:
                    await self._checked_input(action, form_target, check)
                    result = None
                else:
                    result = await self._dispatch(action, check)
            except _PageInterrupted as exc:
                return ActionResult(False, str(exc), cancelled=True)
        if result is not None:
            return result
        # Feedback can take longer than a gesture. Never delay cleanup behind it.
        after = self.frames.count
        try:
            frame = await self.frames.next(after, .14)
        except asyncio.TimeoutError:
            frame = await self._refresh(after)
        self._check()
        self.last_feedback_ms = round((frame.received - started) * 1000, 2)
        return ActionResult(True, f"Sent {action.type} to the page. Observed frame {frame.seq}.")

    async def _dispatch(self, action: Action, check: Callable[[], None]) -> ActionResult | None:
        page = self._page
        t = action.type
        try:
            if t == "wait":
                if action.until_monotonic is not None:
                    remaining = float(action.until_monotonic) - time.monotonic()
                    if remaining > 0:
                        await asyncio.sleep(remaining)
                    return ActionResult(True, f"Waited until monotonic {action.until_monotonic:.3f}.")
                await asyncio.sleep(max(0, int(action.duration_ms or 0)) / 1000.0)
                return ActionResult(True, f"Waited {int(action.duration_ms or 0)} ms.")
            controlled = await self._control_action(action)
            if controlled is not None:
                return controlled
            if t in {"key", "key_down"}:
                await self._press_keys(action, check)
            elif t == "key_up":
                keys = browser_key(action.keys).split("+") if action.keys else None
                await self._release_holds(keys=keys, buttons=[])
            elif t == "type":
                text = action.text or ""
                if action.mode == "keystrokes":
                    delay = max(0.0, float(action.interval_ms or 0)) / 1000.0
                    for ch in text:
                        check()
                        await page.keyboard.insert_text(ch)
                        if delay:
                            await self._delay(delay, check)
                else:
                    await page.keyboard.insert_text(text)
            elif t in {"click", "double_click", "right_click", "middle_click"}:
                point = self._point(action.x, action.y)
                self._cursor = point
                if t == "click":
                    button = action.button or "left"
                    count = int(action.click_count or 1)
                elif t == "right_click":
                    button, count = "right", 1
                elif t == "middle_click":
                    button, count = "middle", 1
                else:
                    button, count = "left", 2
                await page.mouse.click(*point, button=button, click_count=count)
            elif t in {"mouse_down", "mouse_up"}:
                button = action.button or "left"
                if t == "mouse_down":
                    if button in self._held_mouse:
                        raise ValueError("Mouse button is already held.")
                    if action.x is not None or action.y is not None:
                        point = self._point(action.x, action.y)
                        await self._move_pointer(*point)
                    check()
                    self._held_mouse.append(button)
                    try:
                        await page.mouse.down(button=button)
                        check()
                    except (Exception, asyncio.CancelledError):
                        await self._release_holds(keys=[], buttons=[button])
                        raise
                else:
                    await self._release_holds(keys=[], buttons=[button])
            elif t == "scroll":
                fingers = action.fingers if action.fingers is not None else 2
                if fingers not in (1, 2):
                    return ActionResult(False, f"Unsupported {fingers}-finger scroll gesture on this backend.",
                                        code="unsupported_action")
                if action.x is not None or action.y is not None:
                    point = self._point(action.x, action.y)
                    await self._move_pointer(*point)
                    check()
                if action.dx is not None or action.dy is not None:
                    if action.amount is not None or action.axis is not None or action.fingers is not None:
                        return ActionResult(False, "Pixel scroll cannot mix notch fields.", code="invalid_action")
                    await page.mouse.wheel(int(action.dx or 0), int(action.dy or 0))
                else:
                    amount = max(-20, min(20, action.amount or 0)) * 100
                    if (action.axis or "vertical") == "horizontal":
                        await page.mouse.wheel(amount, 0)
                    else:
                        await page.mouse.wheel(0, amount)
            elif t == "move":
                if action.x is not None and action.y is not None:
                    point = self._point(action.x, action.y)
                elif action.dx is not None and action.dy is not None:
                    x = self._cursor[0] + int(action.dx)
                    y = self._cursor[1] + int(action.dy)
                    point = self._point(x, y)
                else:
                    return ActionResult(False, "Missing move coordinates.")
                await self._move_pointer(*point, speed=action.speed, check=check)
            elif t == "drag":
                start = self._point(action.x, action.y)
                end = self._point(action.to_x, action.to_y)
                button = action.button or "left"
                if button in self._held_mouse:
                    raise ValueError("Mouse button is already held.")
                points = [self._point(*pt) for pt in action.path or ()]
                if points and points[0] == start:
                    points.pop(0)
                if not points or points[-1] != end:
                    points.append(end)
                await self._move_pointer(*start)
                check()
                self._held_mouse.append(button)
                try:
                    await page.mouse.down(button=button)
                    for pt in points:
                        check()
                        await page.mouse.move(*pt, steps=6)
                        self._cursor = pt
                finally:
                    await self._release_holds(keys=[], buttons=[button])
            elif t == "annotate":
                self._point(action.x, action.y)
                return ActionResult(True, "Marked in the console only")
            elif t in {"ask", "done", "noop"}:
                return ActionResult(True, f"Recorded {t}.")
            else:
                return ActionResult(False, "Action unavailable in the isolated browser.", code="unsupported_action")
        except ValueError as exc:
            return ActionResult(False, str(exc))

        return None

    async def aclose(self) -> None:
        with contextlib.suppress(Exception):
            await self.release_inputs()
        if self._session is not None:
            with contextlib.suppress(Exception):
                await self._session.send("Page.stopScreencast")
            self._session = None
        if self._acks:
            await asyncio.gather(*tuple(self._acks), return_exceptions=True)
        if self._browser is not None:
            with contextlib.suppress(Exception):
                await self._browser.close()
            self._browser = None
        if self._driver is not None:
            with contextlib.suppress(Exception):
                await self._driver.stop()
            self._driver = None
        self._page = None
        self._navigation_id += 1
        self._held_mouse.clear()
        self._held_keys.clear()
        self._decoded = None
        self.frames = LatestFrame()
