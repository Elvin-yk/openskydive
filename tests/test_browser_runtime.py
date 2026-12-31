"""Run without a browser, network, OS input or Playwright installed."""

import asyncio
import base64
from types import SimpleNamespace

import pytest
from PIL import Image

from openskydive import cli
from openskydive.actions import Action
from openskydive.backends.base import close_runtime, encode_jpeg
from openskydive.backends.browser import BrowserRuntime, LatestFrame, PageChanged, browser_key, origin, viewport
from openskydive.config import Settings


def test_url_and_viewport():
    assert origin("HTTPS://Example.com/a?q=search#top") == ("https", "example.com", 443)
    assert origin("http://[::1]:8080/") == ("http", "::1", 8080)
    assert viewport("1024X768") == (1024, 768)
    for bad in ["", "1024", "x900", "100x100", "99999x888", "900x800x100"]:
        with pytest.raises(ValueError):
            viewport(bad)


@pytest.mark.parametrize("url", [
    "file:///a", "http:///a", "data:text/plain,hi", "ftp://example.org/",
    "http://a@b", "https://localhost:99999", "http://a\\b", "https://a b",
])
def test_browser_rejects_non_web_or_ambiguous_urls(url):
    with pytest.raises(ValueError):
        BrowserRuntime(url)


def test_keys_are_confined_to_the_page():
    assert browser_key("left") == browser_key("ArrowLeft") == "ArrowLeft"
    assert browser_key("CTRL+Shift+end") == "Control+Shift+End"
    assert browser_key("tab") == "Tab"
    for keys in ("Shift", "ctrl+v", "Alt+F4", "Meta+X", "a+b", "ctrl+ctrl+a", ""):
        with pytest.raises(ValueError):
            browser_key(keys)


def test_browser_is_explicit_and_cannot_fall_back_to_real_desktop():
    parser = cli.build_parser()
    settings = Settings()
    args = parser.parse_args(["run", "scroll", "--browser", "https://example.org/",
                              "--viewport", "800x600", "--gateway-url", "127.0.0.1:9999",
                              "--realtime", "--max-steps", "13"])
    cli._client_overrides(args, settings)
    assert settings.gateway_url == "ws://127.0.0.1:9999/gateway/v1/ws"
    assert settings.max_steps == 13 and settings.realtime and settings.temporal_context
    args.demo = True
    cli._client_overrides(args, settings)
    assert not settings.gateway_url
    with pytest.raises(ValueError, match="virtual"):
        asyncio.run(cli._runtime_for(args, settings, "real"))


def test_stream_readers_get_the_latest_frame_only():
    async def exercise():
        bus = LatestFrame()
        readers = [asyncio.create_task(bus.next(0, 1)) for _ in range(2)]
        await asyncio.sleep(0)
        for i in range(10):
            bus.put(bytes([i]))
        results = await asyncio.gather(*readers)
        assert all(f.seq == 10 and f.jpeg == bytes([9]) for f in results)
        with pytest.raises(asyncio.TimeoutError):
            await bus.next(10, .002)
    asyncio.run(exercise())


def test_target_check_refreshes_even_a_recent_frame_and_rechecks_the_origin():
    async def exercise():
        rt = BrowserRuntime("https://example.org/", (400, 500))
        calls = []

        async def screenshot(**options):
            calls.append(options)
            if len(calls) == 2:
                rt._page.url = "https://other.example.org"
            return encode_jpeg(Image.new("RGB", rt.size, "white"))

        rt._page = SimpleNamespace(is_closed=lambda: False, url="https://example.org/app", screenshot=screenshot)
        rt.frames.put(encode_jpeg(Image.new("RGB", rt.size, "black")))
        assert (await rt.capture()).getpixel((100, 100)) == (0, 0, 0)
        assert (await rt.capture_target()).getpixel((100, 100)) == (255, 255, 255)
        assert len(calls) == rt.stills == 1
        with pytest.raises(RuntimeError, match="origin"):
            await rt.capture_target()
        assert rt.stills == 1
        await close_runtime(rt)

    asyncio.run(exercise())


@pytest.mark.parametrize("failed", [False, True])
def test_same_url_navigation_discards_a_crossed_snapshot_and_queued_stream(failed):
    from unittest.mock import AsyncMock

    async def scenario():
        rt, page, _ = input_page()
        rt.frames = LatestFrame()
        rt._session = SimpleNamespace(send=AsyncMock())
        previous = encode_jpeg(Image.new("RGB", rt.size, "black"))
        fresh = encode_jpeg(Image.new("RGB", rt.size, "white"))
        old = rt.frames.put(previous)
        token = rt.display_layout()
        assert (await rt.capture()).getpixel((1, 1)) == (0, 0, 0)

        async def reload(**options):
            rt._navigation(page)
            if failed:
                raise RuntimeError("browser error with a private URL")
            return previous

        page.screenshot = reload
        with pytest.raises(PageChanged, match="browser page changed"):
            await rt.capture_target()
        assert rt.display_layout() != token
        assert rt.frames.current is rt._decoded is None
        rt._frame({"sessionId": 7, "data": base64.b64encode(previous)})
        await asyncio.sleep(0)
        rt._session.send.assert_awaited_once_with("Page.screencastFrameAck", {"sessionId": 7})
        assert rt.frames.current is None and rt.stills == rt.stream_frames == 0
        page.screenshot = AsyncMock(return_value=fresh)
        assert (await rt.capture()).getpixel((1, 1)) == (255, 255, 255)
        assert rt.frames.count == old.seq + 1 and rt.stills == 1
        rt._frame({"sessionId": 8, "data": base64.b64encode(fresh)})
        assert rt.frames.count == old.seq + 2 and rt.stream_frames == 1
        await close_runtime(rt)

    asyncio.run(scenario())


def test_actions_wait_for_fresh_pixels_and_never_control_the_host():
    async def exercise():
        rt = BrowserRuntime("https://example.org/", (400, 500))
        sent = []
        first = encode_jpeg(Image.new("RGB", rt.size, "black"))
        second = encode_jpeg(Image.new("RGB", rt.size, "white"))

        async def press(key):
            sent.append(key)
            asyncio.get_running_loop().call_soon(rt.frames.put, second)

        rt._page = SimpleNamespace(
            is_closed=lambda: False, url="https://example.org/app", keyboard=SimpleNamespace(press=press),
        )
        rt.frames.put(first)
        a = await rt.capture()
        a.putpixel((0, 0), (255, 0, 0))
        assert (await rt.capture()).getpixel((0, 0)) == (0, 0, 0)
        assert not (await rt.execute(Action(type="open_app", text="Calculator"))).ok
        assert not (await rt.execute(Action(type="click", x=400, y=2))).ok
        assert (await rt.execute(Action(type="key", keys="Enter"))).ok
        assert rt.metadata()["frame_seq"] == 2
        assert (await rt.capture()).getpixel((0, 0)) == (255, 255, 255)
        rt._page.url = "https://other.example.org"
        with pytest.raises(RuntimeError, match="origin"):
            await rt.capture()
        with pytest.raises(RuntimeError, match="origin"):
            await rt.execute(Action(type="key", keys="Down"))
        assert sent == ["Enter"]
        await close_runtime(rt)
        assert rt._page is None and rt.frames.current is None
    asyncio.run(exercise())


def input_page():
    from unittest.mock import AsyncMock

    rt = BrowserRuntime("https://example.org/", (400, 500))
    calls = []
    page = SimpleNamespace(is_closed=lambda: False, url="https://example.org/form", main_frame=None)
    page.main_frame = page

    def record(method):
        async def send(*args, **kwargs):
            calls.append((method, *args, *kwargs.values()))
        return send

    page.keyboard = SimpleNamespace(**{s: record(s) for s in ("down", "up", "insert_text", "press")})
    page.mouse = SimpleNamespace(**{s: record(s) for s in ("down", "up", "wheel", "move", "click")})
    rt._page = page
    rt.frames.next = AsyncMock(return_value=rt.frames.put(b"frame"))
    return rt, page, calls


@pytest.mark.parametrize("action,limit,expected", [
    (Action("type", text="abc", mode="keystrokes"), 1, ["insert_text"]),
    (Action("type", text="abc", mode="keystrokes", interval_ms=5000), 1, ["insert_text"]),
    (Action("key", keys="ctrl+a", hold_ms=5000), 1, ["down", "up"]),
    (Action("key", keys="ctrl+a", hold_ms=5000), 2, ["down", "down", "up", "up"]),
    (Action("key_down", keys="ctrl+a"), 1, ["down", "up"]),
    (Action("drag", x=0, y=0, to_x=75, to_y=50), 1, ["move"]),
    (Action("drag", x=0, y=0, to_x=75, to_y=50), 2, ["move", "down", "up"]),
    (Action("drag", x=0, y=0, to_x=75, to_y=50, path=[[0, 0], [20, 40], [75, 50]]),
     3, ["move", "down", "move", "up"]),
    (Action("scroll", x=10, y=10, amount=2), 1, ["move"]),
    (Action("mouse_down", x=50, y=60), 1, ["move"]),
    (Action("mouse_down", x=50, y=60), 2, ["move", "down", "up"]),
    (Action("click", x=50, y=60), 0, []),
])
def test_withdrawal_stops_page_input_between_calls(action, limit, expected):
    async def scenario():
        rt, page, calls = input_page()
        result = await asyncio.wait_for(rt.execute(action, dispatch_guard=lambda: len(calls) < limit), 1)
        assert result.cancelled and not result.ok
        assert [c[0] for c in calls] == expected
        assert not rt._held_keys and not rt._held_mouse
        await rt.aclose()
    asyncio.run(scenario())


@pytest.mark.parametrize("url", ["https://example.org/other", "https://other.example.org/", "about:blank"])
def test_navigation_during_type_never_writes_the_next_character(url):
    async def scenario():
        rt, page, calls = input_page()

        async def insert(ch):
            calls.append(ch)
            page.url = url
            rt._navigation(page)

        page.keyboard.insert_text = insert
        result = await rt.execute(Action("type", text="abc", mode="keystrokes"))
        assert result.cancelled and not result.ok
        assert calls == ["a"]
        await rt.aclose()
    asyncio.run(scenario())


@pytest.mark.parametrize("fail", ["left", "a", "Control"])
def test_browser_release_failure_keeps_only_the_failed_hold_for_cleanup(fail):
    async def scenario():
        rt, page, calls = input_page()
        assert (await rt.execute(Action("key_down", keys="ctrl+a"))).ok
        assert (await rt.execute(Action("mouse_down", button="left"))).ok
        assert rt.held_inputs() == (("Control", "a"), True)
        sent = []

        async def release(button):
            sent.append(button)
            if button == fail and sent.count(button) == 1:
                raise OSError("rejected")

        page.keyboard.up = page.mouse.up = release
        with pytest.raises(OSError):
            await rt.release_inputs()
        assert sorted(sent) == ["Control", "a", "left"]
        await rt.release_inputs()
        await rt.aclose()
        assert len(sent) == 4 and sent[-1] == fail
    asyncio.run(scenario())


def test_disallowed_origin_never_receives_a_release_during_close():
    async def scenario():
        rt, page, calls = input_page()
        assert (await rt.execute(Action("key_down", keys="shift+a"))).ok
        page.url = "https://other.example.org/"
        rt._navigation(page)
        with pytest.raises(RuntimeError, match="origin"):
            await rt.release_inputs()
        await rt.aclose()
        assert [c[0] for c in calls] == ["down", "down"]
        assert not rt._held_keys
    asyncio.run(scenario())


def test_keyboard_allowlist_covers_held_modifiers_and_release_is_idempotent():
    async def scenario():
        rt, page, calls = input_page()
        assert (await rt.execute(Action("key_down", keys="ctrl+a"))).ok
        assert not (await rt.execute(Action("key", keys="v"))).ok
        assert not (await rt.execute(Action("key_down", keys="c"))).ok
        await rt.release_inputs()
        assert (await rt.execute(Action("key_up", keys="ctrl+a"))).ok
        assert (await rt.execute(Action("mouse_up", button="left"))).ok
        assert calls == [("down", "Control"), ("down", "a"), ("up", "a"), ("up", "Control")]
        await rt.aclose()
    asyncio.run(scenario())


def test_drag_does_not_repeat_the_last_segment():
    async def scenario():
        rt, page, calls = input_page()
        assert (await rt.execute(Action("drag", x=50, y=10, to_x=60, to_y=30))).ok
        assert [c[:3] for c in calls if c[0] == "move"] == [("move", 50, 10), ("move", 60, 30)]
        assert not rt._held_mouse
        await rt.aclose()
    asyncio.run(scenario())


def test_form_permission_is_explicit_per_browser_launch_and_incompatible_with_vision_only(monkeypatch):
    async def start(runtime):
        return runtime

    monkeypatch.setattr(BrowserRuntime, "start", start)
    parser = cli.build_parser()
    url = ["--browser", "https://example.org/"]
    opted = ["--browser-form-checks"]

    def runtime(argv):
        args = parser.parse_args(["run", "Check the updates box", *argv])
        settings = Settings(provider="openai", gateway_url="", base_url="http://localhost:1")
        cli._client_overrides(args, settings)
        return asyncio.run(cli._runtime_for(args, settings, "browser"))

    assert runtime(url).form_checks is None
    assert runtime([*url, *opted]).form_checks is None
    for args in [opted, [*url, *opted, "--vision-only"],
                 [*url, *opted, "--gateway-url", "localhost:1", "--profile", "continuous"],
                 [*url, *opted, "--gateway-url", "localhost:1", "--realtime"]]:
        with pytest.raises(ValueError, match="browser-form-checks"):
            runtime(args)


def test_execute_takes_compositor_snapshot_after_paint_despite_stale_screencast():
    from unittest.mock import AsyncMock

    async def scenario():
        rt = BrowserRuntime("https://example.org/", (400, 500))
        stale = encode_jpeg(Image.new("RGB", rt.size, "black"))
        fresh = encode_jpeg(Image.new("RGB", rt.size, "white"))
        rt._session = SimpleNamespace(send=AsyncMock())
        order: list[str] = []

        async def click(*args, **kwargs):
            order.append("click")
            # Simulate an animated page continuously pushing pre-click screencast frames.
            rt._frame({"sessionId": 1, "data": base64.b64encode(stale).decode()})

        async def evaluate(_expr):
            order.append("raf")
            rt._frame({"sessionId": 2, "data": base64.b64encode(stale).decode()})

        async def screenshot(**_kwargs):
            order.append("screenshot")
            return fresh

        rt._page = SimpleNamespace(
            is_closed=lambda: False,
            url="https://example.org/grid",
            mouse=SimpleNamespace(click=click),
            evaluate=evaluate,
            screenshot=screenshot,
        )
        rt.frames.put(stale)
        result = await rt.execute(Action(type="click", x=100, y=100))
        assert result.ok
        assert order == ["click", "raf", "screenshot"]
        assert (await rt.capture()).getpixel((10, 10)) == (255, 255, 255)
        await close_runtime(rt)

    asyncio.run(scenario())
