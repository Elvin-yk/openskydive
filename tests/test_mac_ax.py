"""macOS control matching on a fake accessibility tree. Nothing here reads another application."""

import asyncio
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from aiohttp.test_utils import TestClient, TestServer

from controller_fixture import DONE, Script, desktop
from time_limits import HOLD_S
from openskydive.actions import Action
from openskydive.backends import mac_ax, mac_native, real
from openskydive.backends.base import ActionResult
from openskydive.backends.mac_native import Foreground, Window
from openskydive.backends.virtual import VirtualRuntime
from openskydive.backends.windows_uia import WindowsControls
from openskydive.config import Settings
from openskydive.server import create_app
from openskydive.store import Store

SIZE = (1440, 900)
EDITOR = Window(77, 42, 0, (100, 100, 700, 500), "Notes")
IDENTITY = (EDITOR.id, EDITOR.pid)


class Item:
    """One fake element. Identity is the Python object, as CFEqual is for the system."""

    def __init__(self, role, title="", box=None, *children, **fields):
        self.role, self.title, self.box, self.children = role, title, box, list(children)
        self.fields, self.parent = fields, None
        for child in children:
            child.parent = self

    def node(self):
        return mac_ax.Node(self.role, self.fields.get("subrole", ""), self.title, self.fields.get("description", ""),
                           self.fields.get("enabled", True), self.box)


class Tree:
    """Stands in for mac_ax.Elements and records the text fields whose value was requested."""

    def __init__(self, root):
        self.root, self.asked, self.delay, self.silent = root, [], 0.0, set()

    def window(self, pid):
        assert pid == EDITOR.pid
        return self.root

    def read(self, item):
        time.sleep(self.delay)
        return None if item in self.silent else item.node()

    def children(self, item, role):
        return item.children[:mac_ax._MAX_CHILDREN], len(item.children) < mac_ax._MAX_CHILDREN

    def parent(self, item):
        return item.parent

    def state(self, item):
        self.asked.append(item.role)
        return item.fields.get("state")

    def at(self, pid, x, y):
        assert pid == EDITOR.pid

        def deepest(item):
            for child in reversed(item.children):
                if (found := deepest(child)) is not None:
                    return found
            l, t, r, b = item.box
            return item if l <= x < r and t <= y < b else None
        return deepest(self.root)


class Screen(SimpleNamespace):
    def observe(self):
        return asyncio.run(self.controls.observe(IDENTITY, SIZE))

    def named(self, name):
        return next(item for item in self.observe().items if item.name == name)


@pytest.fixture
def screen():
    text = Item("AXStaticText", "", (130, 125, 170, 145))
    save = Item("AXButton", "Save", (120, 120, 200, 150), text)
    remind = Item("AXCheckBox", "Remind me", (120, 160, 260, 180), state=0)
    tab = Item("AXRadioButton", "General", (120, 190, 200, 210), state=1)
    tabs = Item("AXTabGroup", "", (110, 185, 690, 480), tab)
    window = Item("AXWindow", "Notes", EDITOR.box, save, remind, tabs)
    state = Screen(tree=Tree(window), window=window, save=save, remind=remind, tab=tab,
                   windows=[EDITOR], front=IDENTITY, trusted=True)
    state.controls = mac_ax.MacControls(lambda: state.front, lambda: state.windows, lambda: state.trusted,
                                        elements=state.tree)
    yield state
    state.controls.close()


def add(screen, *items):
    for item in items:
        item.parent = screen.window
        screen.window.children.append(item)


def test_known_roles_use_the_shared_names(screen):
    add(screen, Item("AXLink", "", (300, 120, 380, 140), description="Help"),
        Item("AXPopUpButton", "Font", (300, 150, 380, 170)),
        Item("AXTextField", "Title", (300, 180, 380, 200)),
        Item("AXTextField", "Password", (300, 210, 380, 230), subrole="AXSecureTextField"),
        Item("AXButton", "", (300, 240, 380, 260)),
        Item("AXButton", "Send", (300, 270, 380, 290), enabled=False),
        Item("AXStaticText", "Confidential", (300, 300, 380, 320)))
    result = screen.observe()
    assert result.status == "ready" == screen.controls.status and screen.controls.count == len(result.items)
    assert [(c.role, c.name, c.enabled, c.state) for c in result.items] == [
        ("Button", "Save", True, None), ("CheckBox", "Remind me", True, 0), ("TabItem", "General", True, 1),
        ("Hyperlink", "Help", True, None), ("ComboBox", "Font", True, None), ("Edit", "Title", True, None),
        ("Button", "Send", False, None)]
    assert set(screen.tree.asked) == {"AXCheckBox", "AXRadioButton"}  # Never the value of a field.


def test_scrolled_covered_and_offscreen_controls_are_left_out(screen):
    add(screen, Item("AXScrollArea", "", (300, 120, 500, 200),
                     Item("AXGroup", "", (300, -400, 500, 900),
                          Item("AXButton", "Shown", (310, 130, 390, 150)),
                          Item("AXButton", "Below", (310, 300, 390, 320)),
                          Item("AXButton", "Cut off", (310, 190, 390, 210)))),
        Item("AXButton", "Outside", (1400, 120, 1500, 150)))
    screen.windows = [Window(78, EDITOR.pid, 101, (110, 155, 270, 183)), EDITOR]  # An open menu.
    assert [c.name for c in screen.observe().items] == ["Save", "General", "Shown"]


@pytest.mark.parametrize("prepare,status,count", [
    (lambda s: setattr(s, "trusted", False), "denied", 0),
    (lambda s: setattr(s, "front", (78, 42)), "changed", 0),
    (lambda s: setattr(s.tree, "root", None), "empty", 0),
    (lambda s: s.window.children.clear(), "empty", 0),
    (lambda s: s.tree.silent.add(s.remind), "partial", 2),
    (lambda s: add(s, *(Item("AXButton", f"B{i}", (300, 120, 380, 140)) for i in range(400))), "partial", 256),
])
def test_an_incomplete_observation_says_so(screen, prepare, status, count):
    prepare(screen)
    result = screen.observe()
    assert (result.status, len(result.items)) == (status, count)
    assert not asyncio.run(screen.controls.model_hints(result))


def test_an_application_without_a_window_has_no_controls(screen):
    for window in (None, (-42, 42)):
        assert asyncio.run(screen.controls.observe(window, SIZE)).status == "no_window"


def test_a_slow_application_yields_a_partial_result_in_time(screen, monkeypatch):
    monkeypatch.setattr(mac_ax, "_READ_BUDGET", 0.05)
    screen.tree.delay = 0.03
    started = time.monotonic()
    result = screen.observe()
    assert result.status == "partial" and len(result.items) < 3 and time.monotonic() - started < 0.5


def test_a_withdrawn_read_releases_the_reader(screen):
    release = threading.Event()

    async def run():
        assert await screen.controls._call(lambda client, valid: release.wait(HOLD_S), 0.02) is None
        assert screen.controls.status == "timeout"
        assert await screen.controls._call(lambda client, valid: 1, 1) is None  # Still busy.
        release.set()
        for _ in range(100):
            if (value := await screen.controls._call(lambda client, valid: 1, 1)) is not None:
                return value
            await asyncio.sleep(0.01)
    assert asyncio.run(run()) == 1
    screen.controls.close()
    assert asyncio.run(screen.controls._call(lambda client, valid: 1, 1)) is None


def test_a_click_binds_the_control_under_the_point(screen):
    result = screen.observe()
    action, target = result.bind(Action("click", x=125, y=125))
    assert target.name == "Save" and (action.x, action.y) == target.center
    assert result.bind(Action("click", x=600, y=130))[1] is None
    assert asyncio.run(screen.controls.verify(result, target, point=(125, 125)))


@pytest.mark.parametrize("change,exact,changed", [
    (lambda s: None, True, False),
    (lambda s: s.save.fields.update(enabled=False), False, True),
    (lambda s: setattr(s.save, "box", (400, 120, 480, 150)), False, True),
    (lambda s: s.windows.insert(0, Window(9, 5, 0, (0, 0, 800, 800))), False, True),
    (lambda s: add(s, Item("AXButton", "Delete", (120, 120, 200, 150))), False, True),
    # These fail the exact comparison but are no evidence of a different target.
    (lambda s: setattr(s.save, "title", "Saved"), False, False),
    (lambda s: setattr(s.save, "box", (120, 118, 204, 150)), False, False),
    (lambda s: add(s, Item("AXButton", "", (120, 120, 200, 150))), False, False),
    (lambda s: add(s, Item("AXButton", "Save", (120, 120, 200, 150))), False, False),
    (lambda s: s.tree.silent.add(s.save), False, False),
])
def test_the_recheck_needs_evidence_to_refuse_a_click(screen, change, exact, changed):
    result, point = screen.observe(), (160, 135)
    target = result.at(*point)
    change(screen)
    assert asyncio.run(screen.controls.verify(result, target)) is exact
    assert screen.controls.target_changed(result, target, point) is changed


def test_a_control_already_on_top_of_the_match_is_no_change(screen):
    # The smallest control matches, while the system reports the one drawn last.
    add(screen, Item("AXButton", "Card", (110, 110, 300, 158)))
    result = screen.observe()
    target = result.at(160, 135)
    assert target.name == "Save" and not screen.controls.target_changed(result, target, (160, 135))


def test_targets_of_an_earlier_snapshot_never_match_again(screen):
    result = screen.observe()
    target = result.at(160, 135)
    again = screen.observe()
    assert again.at(160, 135).runtime_id != target.runtime_id
    assert not asyncio.run(screen.controls.verify(result, target))
    assert not screen.controls.target_changed(result, target, (160, 135))


def test_hints_hold_only_filtered_reachable_controls(screen):
    add(screen, Item("AXTextField", "Search", (300, 120, 380, 140)),
        Item("AXButton", "me@example.com", (300, 150, 380, 170)),
        Item("AXButton", "Send", (300, 180, 380, 200), enabled=False),
        Item("AXButton", "Hidden", (400, 120, 480, 140)), Item("AXGroup", "", (390, 110, 490, 150)))
    screen.tree.at = lambda pid, x, y, at=screen.tree.at: screen.window if x > 390 else at(pid, x, y)
    result = screen.observe()
    rows = asyncio.run(screen.controls.model_hints(result))
    assert [row[:2] for row in rows] == [["Button", "Save"], ["CheckBox", "Remind me"], ["TabItem", "General"]]
    assert rows[0][2:] == [round(160 * 1000 / 1439), round(135 * 1000 / 899)]
    screen.front = (78, 42)
    assert not asyncio.run(screen.controls.model_hints(result))


def test_native_activation_and_editor_reads_stay_unavailable(screen):
    result = screen.observe()
    target = result.at(160, 135)
    outcome = asyncio.run(screen.controls.activate(result, target, lambda: True))
    assert not outcome.ok and outcome.cancelled
    assert asyncio.run(screen.controls.editor_focus(IDENTITY, assisted=True)) is None
    assert asyncio.run(screen.controls.read_effect(result, target)) == "unknown"


# ---------------------------------------------------------------- runtime and controller
def test_the_runtime_pins_window_and_process_together(monkeypatch):
    front = SimpleNamespace(value=Foreground(42, 77, "Notes"))
    monkeypatch.setattr(real, "IS_WIN", False)
    monkeypatch.setattr(real, "IS_MAC", True)
    monkeypatch.setattr(real, "mac_size", lambda: SIZE)
    monkeypatch.setattr(mac_native, "foreground", lambda: front.value)
    runtime = real.RealRuntime()
    try:
        assert isinstance(runtime.controls, mac_ax.MacControls) and runtime.controls.status == "idle"
        assert runtime.controls.foreground() == (77, 42) and runtime.foreground_window_id() == 77
        front.value = Foreground(42)
        assert runtime.controls.foreground() == (-42, 42) and runtime.foreground_window_id() == -42
        front.value = Foreground(0)
        assert runtime.controls.foreground() is None and runtime.foreground_window_id() is None
    finally:
        runtime.close()


def controller(provider, screen, *, moved=(), anchor=False, **settings):
    """Run one direct task. *moved* gives the answer of each recheck."""
    answers, rechecks = iter(moved), []

    async def run():
        async with desktop("direct", provider, takeover_guard=False, **settings) as (engine, runtime):
            engine.settings.grounding_anchor = anchor
            runtime.mode, runtime.controls = "real", screen.controls
            runtime.metadata = lambda: {"mode": "real", "active_window": "Notes"}
            screen.controls.top_window = lambda x, y: EDITOR.id

            async def execute(action, *, target_guard=None, **_):
                rechecks.append(action.type)
                if target_guard is not None and not target_guard():
                    return ActionResult(False, "The target changed during pointer movement.", cancelled=True)
                return ActionResult(True, "Clicked.")
            runtime.execute = execute
            if moved:
                screen.controls.target_changed = lambda *_: next(answers)
            result = await engine.run_task("Press the button")
            return result, rechecks
    return asyncio.run(run())


def click(x, y, label="Save"):
    # The scripted model answers in the 1280 by 720 pixels of the virtual desktop.
    return {"type": "click", "x": x, "y": y, "label": label}


def reasons(result, kind):
    return [e["data"].get("reason") or e["data"].get("cause") for e in result["events"] if e["type"] == kind]


def test_a_changed_target_is_looked_at_again_once(screen):
    model = Script([click(160, 135)], [click(160, 135)], [DONE])
    result, sent = controller(model, screen, moved=(True, False), anchor=True)
    assert "control_retry" in reasons(result, "reobserve") and sent == ["click", "click"]
    assert [e["data"]["ok"] for e in result["events"] if e["type"] == "action"][:2] == [False, True]

    model = Script([click(160, 135)], [click(160, 135)], [DONE])
    result, sent = controller(model, screen, moved=(True, True), anchor=True)
    assert "control_mismatch" in reasons(result, "error") and len(sent) == 2 and len(model.requests) == 2


@pytest.mark.parametrize("settings,read,shared", [
    ({"vision_only": True, "anchor": True, "share_controls": True}, False, False),
    ({}, False, False),
    ({"anchor": True}, True, False),
    ({"share_controls": True}, True, True),
])
def test_controls_reach_the_model_only_with_consent_and_never_in_vision_only_mode(screen, settings, read, shared):
    asked = []
    screen.tree.window = lambda pid, root=screen.window: asked.append(pid) or root
    model = Script([DONE])
    controller(model, screen, **settings)
    assert bool(asked) is read
    metadata = model.requests[0].metadata
    assert [row[:2] for row in metadata.get("control_hints", [])] == ([
        ["Button", "Save"], ["CheckBox", "Remind me"], ["TabItem", "General"]] if shared else [])
    assert not {"elements", "controls", "ui_elements"} & set(metadata)


@pytest.mark.parametrize("mac", [True, False])
def test_an_approved_text_returns_the_keyboard_to_the_pinned_window(screen, mac):
    """On Windows the identity is a pair too, and its focus handling stays as it was."""
    restored = []
    controls = screen.controls if mac else WindowsControls(lambda: IDENTITY, lambda x, y: EDITOR.id)

    async def run():
        model = Script([{"type": "type", "text": "hello"}], [DONE])
        async with desktop("direct", model, takeover_guard=False, policy="strict") as (engine, runtime):
            runtime.mode, runtime.controls = "real", controls
            runtime.metadata = lambda: {"mode": "real", "active_window": "Notes"}
            runtime.restore_window_focus = restored.append

            async def approve(event):
                if event["type"] == "confirm_request":
                    assert engine.resolve_confirmation(True, event["data"]["request_id"])
            engine.broadcaster = approve
            await engine.run_task("Type hello")
            assert runtime.execute.await_count == 1
    asyncio.run(run())
    assert restored == ([EDITOR.id] if mac else [])


def test_settings_offer_sharing_but_no_native_activation(screen, tmp_path):
    async def run():
        runtime = VirtualRuntime()
        runtime.controls = screen.controls
        app = create_app(Settings(), runtime=runtime, store=Store(tmp_path / "s.db"), persist_settings=False)
        async with TestClient(TestServer(app)) as client:
            return (await (await client.get("/api/settings")).json())["windows_uia"]
    assert asyncio.run(run()) == {"status": "idle", "count": 0, "native_activation": False}


def test_the_first_press_waits_for_the_recheck_and_later_presses_do_not(monkeypatch):
    runtime = real.RealRuntime.__new__(real.RealRuntime)
    order = []
    monkeypatch.setattr(real, "mac_size", lambda: SIZE)
    runtime._size, runtime._check_input = SIZE, lambda: None
    runtime._glide_mac = lambda *_: order.append("move")
    runtime._refuse_obscured_mac = lambda action: None
    runtime._press_button_mac = lambda *_: order.append("press")
    runtime._release_unix = lambda *_, **__: order.append("lift")
    answers = [True]
    guard = lambda: order.append("look") or answers[0]
    result = runtime._execute_mac(Action("double_click", x=5, y=6), 0, target_guard=guard)
    assert result.ok and order == ["move", "look", "press", "lift", "press", "lift"]
    order.clear()
    answers[0] = False
    result = runtime._execute_mac(Action("click", x=5, y=6), 0, target_guard=guard)
    assert not result.ok and result.cancelled and order == ["move", "look"]


# ---------------------------------------------------------------- the real client
def test_tests_cannot_open_another_application():
    with pytest.raises(RuntimeError):
        mac_ax.Elements().application(1)


@pytest.mark.skipif(sys.platform != "darwin", reason="needs AppKit")
def test_the_system_client_reads_an_application_owned_window():
    """AppKit needs the main thread, so use a separate process. Its window is never shown."""
    done = subprocess.run([sys.executable, "-m", "benchmarks.macos_ax_controls"], capture_output=True, text=True,
                          timeout=60, cwd=Path(__file__).parents[1])
    assert done.returncode == 0, done.stdout + done.stderr
    if done.stdout.startswith("SKIPPED"):
        pytest.skip(done.stdout.strip())
