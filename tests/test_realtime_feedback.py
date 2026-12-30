"""Offline regression cases for visual-only Tide feedback."""

import json

from PIL import Image, ImageDraw
import pytest

from benchmarks.realtime_actions import ActionCall, POLL_MS, action_tools
from benchmarks.realtime_attention import tool_observations
from benchmarks.realtime_feedback import Feedback, _returned_to_layout, _similar
from benchmarks.realtime_memory import ClickHistory
from benchmarks.realtime_panels import _components, icon_detail, icon_groups, panel_key
from openskydive.providers.base import PlanContext, ProviderError


SIZE = (640, 360)


def episode(goal="Update this item.", keys=None):
    policy = Feedback(keys)
    ctx = PlanContext(goal, 0, None, SIZE, metadata={"vision_only": True})

    def step(screen, kind=None, *, ok=True, x=50, y=60):
        if kind:
            ctx.history.append({
                "step": ctx.step, "ok": ok, "action": {"type": kind, "x": x, "y": y}, "detail": "private receipt",
            })
        ctx.step += 1
        ctx.screen = screen
        assert policy.prepare(ctx, 120, ctx.step - 1, 61 - ctx.step) == ""
        return policy.hint
    return step, policy, ctx


def view(color="black"):
    return Image.new("RGB", SIZE, color)


def test_new_revision_never_advises_against_an_empty_history():
    step, policy, ctx = episode()
    step(view())
    ctx.corrections.append("Use a different window.")
    step(view(), "click")
    policy.progress.redirect(ctx, "loop", start=policy.start)
    assert not policy.progress.avoided
    assert "Do not replay" not in policy.progress.prompt(ctx.step)
    assert len(ctx.history) == 1


def _request(policy, ctx):
    messages = [{"role": "system", "content": "policy"}, {"role": "user", "content": [
        {"type": "text", "text": ctx.task}, {"type": "image_url", "image_url": {"url": "current"}},
    ]}]
    return policy.for_request(policy.build(ctx, messages, None))[-1]["content"]


@pytest.mark.parametrize("amount", [-50, -1, 1, 50])
def test_wheel_distance_is_advice_only(amount):
    policy = Feedback(None)
    tools = policy.tools(SIZE, {"scroll"}, "Inspect this view.")
    row = next(t["function"] for t in tools if t["function"]["name"] == "scroll")
    original = next(t["function"] for t in action_tools(SIZE, {"scroll"}) if t["function"]["name"] == "scroll")
    assert "notch" in row["description"] and "pixels" in row["description"]
    assert row["parameters"] == original["parameters"]
    args = {"x": 210, "y": 113, "amount": amount}
    call = ActionCall(SIZE, tools, page_keys=True)
    call.feed([{"function": {"name": "scroll", "arguments": json.dumps(args)}}])
    result = call.finish()
    assert result["steps"] == [{"type": "scroll", **args}]
    assert json.loads(call.history_arguments(result)) == args


def test_capture_intervals_are_recent_and_reset_on_correction():
    _, policy, ctx = episode()
    for i, stamp in enumerate((120, 90, 70, 69, 67, 64, 60, 55), 1):
        ctx.screen = view()
        ctx.step = i
        assert not policy.prepare(ctx, stamp, i-1, 61-i)
        parts = _request(policy, ctx)
        assert ("intervals between observations" in repr(parts)) == (i >= 3)
    assert "Last 5 intervals between observations had a median of 3.00 s" in repr(parts)
    assert not policy._cadence(ctx.screen.copy())
    ctx.corrections.append("Keep this view open instead.")
    ctx.screen = view()
    ctx.step += 1
    assert not policy.prepare(ctx, 54, 8, 52)
    assert "intervals between observations" not in repr(_request(policy, ctx))
    assert len(policy.frames) == 1


@pytest.mark.parametrize("stamp", [None, 0, -1, 1, 3, float("inf"), float("nan")])
def test_uncertain_intervals_do_not_produce_a_timing_estimate(stamp):
    _, policy, ctx = episode()
    for i, remaining in enumerate((3, stamp, 1), 1):
        ctx.step = i
        ctx.screen = view()
        policy.prepare(ctx, remaining, i-1, 61-i)
    assert not policy._cadence(ctx.screen)


def _clock_panel(starts, *, chevrons=True):
    image = view("#171819")
    for x in starts:
        for dx in (0, 9):
            image.paste("#979f9f", (x+dx, 332, x+dx+4, 344))
        if chevrons:
            for y in range(12):
                a = x - 56 + min(y, 11-y)
                for dx in (0, 8):
                    image.paste("#979f9f", (a+dx, 332+y, a+dx+4, 333+y))
    return image


@pytest.mark.parametrize("keys", [None, [], ["p"]])
@pytest.mark.parametrize("task", ["Pause the song.", "Explain the keyboard-only feature."])
def test_icons_do_not_remove_controls_or_select_a_different_policy(keys, task):
    step, policy, ctx = episode(task, keys)
    step(_clock_panel([420]))
    tools = policy.tools(SIZE, {"click", "key", "type"}, task)
    names = {t["function"]["name"] for t in tools}
    assert ("type_text" in names) == (keys is None)
    assert ("press_key" in names) == (keys != [])
    assert "left_click" in names
    assert policy.think and policy.watching
    call = ActionCall(SIZE, tools, page_keys=True)
    call.feed([{"function": {"name": "left_click", "arguments": '{"x":425,"y":338}'}}])
    assert call.finish()["steps"][0] == {"type": "click", "x": 425, "y": 338}
    step(_clock_panel([420]), "wait")
    assert not policy.think and ctx.history[-1]["ok"]


@pytest.mark.parametrize("thinking", [True, False])
def test_switching_effort_preserves_all_calls_and_restarts_after_missing_reasoning(thinking):
    def block(value):
        return {"type": "text", "text": value}

    old_image = {"type": "image_url", "image_url": {"url": "old"}}
    messages = [{"role": "system", "content": "policy"}]
    for i in range(4):
        assistant = {"role": "assistant", "tool_calls": [{"id": str(i)}]}
        if i != 1:
            assistant["reasoning_content"] = "retained"
        messages.extend([
            {"role": "user", "content": [block(str(i)), old_image]},
            assistant,
            {"role": "tool", "tool_call_id": str(i), "content": "actual receipt"},
        ])
    messages.append({"role": "user", "content": [block("latest"), block("goal"),
                                                {"type": "image_url", "image_url": {"url": "current"}}]})
    snapshot = json.dumps(messages)
    wire = tool_observations(messages, prior=False, thinking=thinking)
    assert "".join(m["role"][0] for m in wire) == "suatatuatat"
    assert [m["tool_call_id"] for m in wire if m["role"] == "tool"] == ["0", "1", "2", "3"]
    assert repr(wire).count("goal") == 1 and "old" not in repr(wire)
    assert "current" in repr(wire[-1]) and repr(wire).count("retained") == 3
    assert json.dumps(messages) == snapshot
    assert "goal" in repr(wire[1])
    assert "goal" not in repr(wire[2:])
    assert all(m.get("reasoning_content") for m in wire[7::2])


def test_mode_transitions_do_not_rewrite_closed_turns_or_lose_the_previous_image():
    from itertools import product

    def block(text):
        return {"type": "text", "text": text}

    def shot(i):
        return {"type": "image_url", "image_url": {"url": f"screen-{i}"}}

    for schedule in product((True, False), repeat=6):
        messages = [{"role": "system", "content": "policy"}]
        previous = []
        for i, enabled in enumerate(schedule):
            label = block(f"Observation {i}")
            frame = {"role": "user", "content": [label, block("GOAL"), shot(i)]}
            wire = tool_observations(messages + [frame], prior=True, thinking=enabled)
            assert wire[:len(previous)] == previous
            assert wire[1]["content"][0] == block("GOAL") and repr(wire).count("GOAL") == 1
            assert [m["tool_call_id"] for m in wire if m["role"] == "tool"] == list(map(str, range(i)))
            images = [part for m in wire if isinstance(m.get("content"), list)
                      for part in m["content"] if part["type"] == "image_url"]
            assert images == [shot(n) for n in range(max(0, i-1), i+1)]
            if enabled:
                start = max(j for j, m in enumerate(wire) if m["role"] == "user")
                assert all(m.get("reasoning_content") for m in wire[start+1:] if m["role"] == "assistant")
            # Compare stable text and receipts before the two trailing images.
            cut = next(j for j, m in enumerate(wire) if "image_url" in repr(m))
            previous = wire[:cut]
            assistant = {"role": "assistant", "tool_calls": [{"id": str(i)}]}
            if enabled:
                assistant["reasoning_content"] = "retained"
            messages.extend([{"role": "user", "content": [label, shot(i)]}, assistant,
                             {"role": "tool", "content": "OK", "tool_call_id": str(i)}])


def browser_view(notice=False):
    screen = view("navy")
    screen.paste("#d3e3fd", (0, 10, 640, 38))
    screen.paste("white", (0, 38, 640, 71))
    screen.paste("#edf2fa", (50, 43, 590, 66))
    screen.paste("#e1e3e1", (0, 71, 640, 72))
    if notice:
        screen.paste("white", (0, 72, 640, 109))
        screen.paste("black", (130, 87, 510, 95))
        screen.paste("#e1e3e1", (0, 109, 640, 110))
    return screen


@pytest.mark.parametrize("notice,start", [(False, 72), (True, 110)])
def test_browser_chrome_is_hidden_without_shifting_page_or_mutating_capture(notice, start):
    policy = Feedback(None)
    original = browser_view(notice)
    image = policy.page_frame(original)
    assert policy.page_top == start
    assert image.size == original.size
    assert image.getpixel((10, 20)) != original.getpixel((10, 20))
    assert image.crop((0, 0, 640, start)).getcolors() == [(640*start, (34, 34, 34))]
    assert image.getpixel((0, start)) == original.getpixel((0, start)) == (0, 0, 128)
    assert Feedback([]).page_frame(original).tobytes() == image.tobytes()
    unknown = view("white")
    assert policy.page_frame(unknown) is unknown and policy.page_top == 0


@pytest.mark.parametrize("notice", [True, False])
@pytest.mark.parametrize("offset", [0, 100, 260, 500])
def test_partial_occlusion_retains_an_observed_toolbar_only(notice, offset):
    policy = Feedback(None)
    original = browser_view(notice)
    policy.page_frame(original)
    top = policy.page_top
    covered = original.copy()
    covered.paste("orange", (offset, 55, offset+140, 210))
    cold = Feedback([])
    assert cold.page_frame(covered) is covered and cold.page_top == 0
    for _ in range(4):
        result = policy.page_frame(covered)
        assert policy.page_top == top
        assert result.crop((0, 0, 640, top)).getcolors() == [(640*top, (34, 34, 34))]
        assert result.crop((0, top, 640, 360)).tobytes() == covered.crop((0, top, 640, 360)).tobytes()
    # A new geometry cannot inherit a previous boundary, even with the same header.
    resized = covered.crop((0, 0, 640, 359))
    assert policy.page_frame(resized) is resized
    assert policy.page_frame(covered) is covered
    assert not policy.page_top


@pytest.mark.parametrize("offset", [0, 210, 500])
def test_partial_notice_occlusion_does_not_shorten_a_matching_boundary(offset):
    original = browser_view(True)
    occluded = original.copy()
    occluded.paste("purple", (offset, 95, offset+135, 139))
    cold = Feedback([])
    cold.page_frame(occluded)
    assert cold.page_top == 72
    policy = Feedback(None)
    policy.page_frame(original)
    policy.page_frame(occluded)
    assert policy.page_top == 110
    tools = policy.tools(SIZE, {"click"}, "Try the visible options.")
    call = ActionCall(SIZE, tools, page_keys=True)
    call.feed([{"function": {"name": "left_click", "arguments": '{"x":150,"y":90}'}}])
    with pytest.raises(ProviderError):
        call.finish()
    policy.page_frame(browser_view(False))
    assert policy.page_top == 72


def test_approximate_toolbar_match_never_becomes_a_new_reference():
    policy = Feedback([])
    original = browser_view(True)
    policy.page_frame(original)
    occluded = original.copy()
    occluded.paste("teal", (0, 60, 160, 130))
    assert policy.page_frame(occluded) is not occluded
    occluded.paste("purple", (160, 60, 320, 130))
    assert policy.page_frame(occluded) is occluded
    assert not policy.page_top
    assert policy.page_frame(original) is not original and policy.page_top == 110
    assert policy.page_frame(browser_view()) is not None and policy.page_top == 72


@pytest.mark.parametrize("name,arguments", [
    ("left_click", {}), ("move", {}), ("right_click", {}), ("scroll", {"amount": 1}),
    ("double_click", {}), ("drag", {"to_x": 50, "to_y": 250}),
])
def test_page_guard_checks_pointer_start_and_drag_end(name, arguments):
    policy = Feedback(None)
    policy.page_frame(browser_view())
    tools = policy.tools(SIZE, {"click", name}, "")

    def process(**fields):
        params = dict({"x": 0, "y": policy.page_top}, **arguments)
        params.update(fields)
        call = ActionCall(SIZE, tools)
        call.feed([{"function": {"name": name, "arguments": json.dumps(params)}}])
        return call.finish()["steps"][0]

    assert process()["y"] == 72
    with pytest.raises(ProviderError):
        process(y=71)
    if name == "drag":
        with pytest.raises(ProviderError):
            process(to_y=0)


def test_panel_identity_uses_full_detail_and_excludes_background_changes():
    initial = view("white")
    current = view("#818181")
    current.paste("white", (190, 115, 450, 245))
    current.paste("black", (218, 153, 250, 159))
    current.paste("white", (0, 0, 640, 40))

    def thumbnail(screen):
        return screen.resize((192, 108), Image.Resampling.BOX)

    thumb = thumbnail(current)
    before = thumbnail(initial)
    key = panel_key(before, thumb, current)
    assert key and panel_key(thumb, thumb, current) is None
    assert not panel_key(before, thumbnail(view()), view())
    current.paste("black", (566, 320, 574, 324))
    assert panel_key(before, thumbnail(current), current) == key
    # Keep the locator identical. Even a small change in the original
    # lettering must invalidate the match.
    current.putpixel((230, 157), (255, 255, 255))
    assert panel_key(before, thumb, current) != key


def test_small_focus_change_recovers_a_detail_without_establishing_identity():
    before = Image.new("RGB", (192, 108), "white")
    after = before.copy()
    after.paste("navy", (12, 14, 34, 17))
    assert _returned_to_layout(before, after) and not _similar(before, after)
    after.paste("black", (58, 40, 161, 73))
    assert not _returned_to_layout(before, after)


@pytest.mark.parametrize("keys,allowed", [
    ("Control+F", False), ("Ctrl+Shift+A", False), ("f3", False), ("ctrl+r", False),
    ("Alt+Left", False), ("ctrl+tab", False), ("ctrl+0", False), ("ctrl+p", False),
    ("ctrl+a", True), ("escape", True), ("shift+tab", True), ("ctrl+right", True), ("u", True),
])
def test_page_shortcuts_only_apply_to_the_restricted_tool(keys, allowed):
    def parse(restrict):
        call = ActionCall(SIZE, action_tools(SIZE, {"key"}), page_keys=restrict)
        call.feed([{"function": {"name": "press_key", "arguments": json.dumps({"keys": keys})}}])
        return call.finish()

    ordinary = parse(False)
    if allowed:
        assert parse(True) == ordinary
    else:
        with pytest.raises(ProviderError):
            parse(True)


@pytest.mark.parametrize("name,params", [
    ("left_click", {"x": 24, "y": 45}), ("press_key", {"keys": "a"}),
    ("type_text", {"text": "sample"}), ("wait", {}),
    ("ask", {"text": "Which one?"}), ("done", {"text": "Done."}),
])
def test_feedback_tools_only_accept_action_parameters(name, params):
    tools = Feedback(None).tools(SIZE, {"click", "key", "hold_key", "type", "drag", "move",
                                        "scroll", "double_click", "right_click"}, "Inspect this.")
    assert all("seen" not in t["function"]["parameters"]["properties"] for t in tools)
    for fields in (params, dict(params, seen="Visible label")):
        call = ActionCall(SIZE, tools, page_keys=True)
        call.feed([{"function": {"name": name, "arguments": json.dumps(fields)}}])
        if "seen" in fields:
            with pytest.raises(ProviderError):
                call.finish()
            assert call.validation_stage == ("wait_fields" if name == "wait" else "fields")
        else:
            result = call.finish()
            assert json.loads(call.history_arguments(result)) == params
            if name == "wait":
                assert result["steps"] == [{"type": "wait", "duration_ms": POLL_MS}]


def test_unlisted_page_keys_do_not_suggest_a_forbidden_browser_shortcut():
    tools = Feedback(None).tools(SIZE, {"key"}, "Edit a value.")
    press = next(t["function"] for t in tools if t["function"]["name"] == "press_key")
    assert "ctrl+s" not in json.dumps(press).lower()
    assert "enum" not in press["parameters"]["properties"]["keys"]
    description = press["parameters"]["properties"]["keys"]["description"]
    for key in ("enter", "esc", "tab", "space", "backspace", "delete", "left", "right",
                "up", "down", "home", "end", "pageup", "pagedown", "shift+tab"):
        assert key in description
        example = ActionCall(SIZE, tools, page_keys=True)
        example.feed([{"function": {"name": "press_key", "arguments": json.dumps({"keys": key})}}])
        assert example.finish()["steps"] == [{"type": "key", "keys": key}]
    call = ActionCall(SIZE, tools, page_keys=True)
    call.feed([{"function": {"name": "press_key", "arguments": '{"keys":"ctrl+s"}'}}])
    with pytest.raises(ProviderError):
        call.finish()
    assert call.validation_stage == "page_key"


def test_restricted_key_list_only_advertises_valid_page_keys():
    policy = Feedback(["Ctrl+F", "shift", "Ctrl+Shift+A", "+", "\x01", "\u200b", "CTRL+A", "Left", "a", "Escape"])
    tools = policy.tools(SIZE, {"key"}, "Use the visible options.")
    keys = next(t["function"]["parameters"]["properties"]["keys"]["enum"]
                for t in tools if t["function"]["name"] == "press_key")
    assert keys == ["ctrl+a", "left", "a", "esc"]
    for key in keys:
        call = ActionCall(SIZE, tools, page_keys=True)
        call.feed([{"function": {"name": "press_key", "arguments": json.dumps({"keys": key})}}])
        assert call.finish()["steps"] == [{"type": "key", "keys": key}]
    empty = Feedback(["Shift", "Control+F"])
    tools = empty.tools(SIZE, {"key", "hold_key", "type", "click"}, "Any goal.")
    assert {t["function"]["name"] for t in tools} == {"left_click", "wait", "done", "ask"}


def test_activity_does_not_follow_periodic_motion():
    step, policy, _ = episode()
    for n in range(5):
        screen = view()
        screen.paste("white" if n % 2 else "black", (0, 0, 320, 240))
        if n == 4:
            screen.paste("white", (480, 280, 560, 320))
        msg = step(screen, "wait" if n else None)
        if n < 4:
            assert not msg
    assert "(480,280) to (560,320)" in msg
    assert not step(view("red"), "wait")
    assert policy.reference is None


def test_stale_receipts_and_unchanged_clicks():
    step, _, _ = episode()
    step(view())
    assert "Almost no visible change" in step(view(), "click")
    assert not step(view())
    assert not step(view(), "click", ok=False)
    assert "near the hover" in step(view(), "move")


@pytest.mark.parametrize("fault", ["missing", "bool", "wrong", "gap", "size", "multiple", "failed", "new",
                                   "no_action", "bad_action"])
@pytest.mark.parametrize("kind", ["click", "wait"])
def test_all_effects_require_one_matching_delivery(fault, kind):
    step, policy, ctx = episode()
    step(view())
    receipt = {"step": 1, "ok": True, "action": {"type": kind, "x": 6, "y": 9}}
    if fault == "missing":
        del receipt["step"]
    if fault == "no_action":
        del receipt["action"]
    if fault == "bad_action":
        receipt["action"] = "click"
    if fault in ("bool", "wrong"):
        receipt["step"] = True if fault == "bool" else 7
    if fault == "gap":
        ctx.step += 1
    if fault == "multiple":
        ctx.history.append(receipt)
    if fault == "failed":
        receipt["ok"] = False
    if fault == "new":
        ctx.corrections.append("Use the second shape.")
    ctx.history.append(receipt)
    screen = view()
    screen.paste("white", (200, 80, 250, 92))
    step(screen.resize((540, 360)) if fault == "size" else screen)
    assert policy.linked == (fault == "failed")
    assert policy.think and policy.last_action is None
    assert not policy.click_history.entries and not policy.before_input
    assert not policy.last_click and not policy.refocus and not policy.region and not policy.hint


@pytest.mark.parametrize("change", ["rejected", "missed", "refocus", "continuous", "mismatch", "empty"])
@pytest.mark.parametrize("image_limit", [0, 1, 2])
def test_unpaired_frames_start_a_persistent_user_turn_even_if_tool_ids_repeat(change, image_limit):
    step, policy, ctx = episode("Move the circle.")
    policy.image_limit = image_limit

    def render(previous=None, name="left_click", reasoning="retained"):
        messages = [{"role": "system", "content": "policy"}]
        if previous:
            messages.extend([previous, {"role": "assistant", "reasoning_content": reasoning,
                                        "tool_calls": [{"id": "reused", "function": {"name": name}}]},
                             {"role": "tool", "tool_call_id": "reused", "content": "delivered"}])
        messages.append({"role": "user", "content": [
            {"type": "text", "text": ctx.task},
            {"type": "image_url", "image_url": {"url": f"view-{ctx.step}"}},
        ]})
        built = policy.build(ctx, messages, "reused" if previous else None)
        wire = policy.for_request(built)
        assert repr(wire).count(ctx.task) == 1
        assert len(policy.turns) == sum(m["role"] == "tool" for m in wire)
        return built[-1], "".join(m["role"][0] for m in wire)

    step(view())
    initial, _ = render()
    step(view(), "click")
    previous, roles = render(initial)
    assert roles == "suat" and render(initial)[1] == roles
    if change == "rejected":
        ctx.metadata["retry_envelope"] = True
        step(view())
        previous = None
    else:
        if change == "missed":
            ctx.step += 1
        step(view(), "click", x=50 if change == "refocus" else 180)
    current, roles = render(previous, name="wait" if change == "mismatch" else "left_click",
                            reasoning="" if change == "empty" else "retained")
    expected = {"missed": "suatu", "rejected": "suatu", "refocus": "suatatu", "continuous": "suatat",
                "mismatch": "suatu", "empty": "suatatu"}
    assert roles == expected[change]
    ctx.metadata.clear()
    step(view(), "click", x=290)
    assert render(current, reasoning="" if change == "empty" else "retained")[1] == (
        roles + ("atu" if change == "empty" else "at")
    )
    ctx.corrections.append("Preserve all shapes.")
    step(view())
    assert render()[1] == "su" and not policy.separate_after


def test_hover_advice_is_local_even_on_a_moving_screen():
    step, _, _ = episode()
    step(view())
    remote = view()
    remote.paste("white", (320, 0, 640, 360))
    assert "near the hover" in step(remote, "move")
    local = remote.copy()
    local.paste("white", (0, 0, 120, 120))
    assert not step(local, "move")
    assert not step(local.copy(), "move", ok=False)
    assert not step(local.copy(), "move", x=-1)


@pytest.mark.parametrize("offset,ok,expected", [(0, True, True), (10, True, True),
                                                 (32, True, False), (0, False, False)])
def test_two_local_clicks_that_restore_the_view_preserve_complete_receipts(offset, ok, expected):
    step, policy, ctx = episode()
    step(view())
    menu = view()
    menu.paste("white", (50, 60, 150, 120))
    step(menu, "click")
    hint = step(view(), "click", ok=ok, x=50+offset)
    assert policy.refocus is expected
    assert ("toggle a menu" in hint) == expected
    policy.turns.append(({"role": "user", "content": []}, {"role": "assistant"}, {"role": "tool"}))
    messages = [{"role": "system", "content": "policy"}, {"role": "user", "content": [
        {"type": "text", "text": "task"}, {"type": "image_url", "image_url": {"url": "current"}},
    ]}]
    assert len(policy.build(ctx, messages, None)) == 5
    assert len(policy.turns) == 1
    step(view())
    assert not policy.refocus
    ctx.corrections.append("Use a different location.")
    step(view())
    assert not policy.last_click


def test_a_new_warning_is_remembered_temporarily_and_only_after_input():
    step, policy, ctx = episode()
    screen = view("white")
    screen.paste("#bb2244", (60, 250, 510, 258))
    step(view("white"))
    step(screen, "click", ok=False)
    assert not policy.issue
    step(view("white"))
    step(screen.copy(), "key")
    assert policy.issue and policy.issue_age == 0
    assert policy.issue.width < ctx.screen.width
    assert not policy.evidence and not policy.progress.statuses
    for age in range(1, 4):
        step(view("white"), "click")
        assert policy.issue and policy.issue_age == age
    step(view("white"))
    assert not policy.issue
    step(screen.copy(), "click")
    assert policy.issue
    ctx.corrections.append("Change the other record.")
    step(screen.copy())
    assert not policy.issue
    step(view("red"), "click")
    assert not policy.issue


def test_quick_poll_is_advertised_and_validated_only_when_applicable():
    def parse(tools, args):
        call = ActionCall(SIZE, tools)
        call.feed([{"function": {"name": "wait", "arguments": json.dumps(args)}}])
        return call.finish()["steps"][0]

    step, policy, ctx = episode("Act as soon as the light turns green.")
    step(view())
    assert policy.think and policy.request_timeout == 15
    tools = policy.tools(SIZE, {"click"}, ctx.task)
    wait = next(t["function"] for t in tools if t["function"]["name"] == "wait")
    assert str(POLL_MS) in wait["description"]
    assert wait["parameters"] == {"type": "object", "properties": {}, "required": [], "additionalProperties": False}
    assert parse(tools, {}) == {"type": "wait", "duration_ms": POLL_MS}
    with pytest.raises(ProviderError):
        parse(tools, {"duration_ms": 1000})
    step(view(), "wait")
    assert not policy.think and policy.request_timeout == 5
    ctx.task = "Update the document."
    step(view())
    assert tools == policy.tools(SIZE, {"click"}, ctx.task)
    normal = action_tools(SIZE, {"click"})
    assert parse(normal, {"duration_ms": 1000})["duration_ms"] == 1000
    with pytest.raises(ProviderError):
        parse(normal, {})


@pytest.mark.parametrize("name,fields,stage", [
    ("left_", {"x": 1, "y": 2}, "envelope"),
    ("wait", {"duration_ms": 20}, "wait_fields"),
    *(("scroll", {"x": 4, "y": 7, "amount": value}, "scroll_amount")
      for value in (-5000, -120, -51, 0, 51, 120, 4999, 5000, 5001, True, 1.5, "5")),
    ("left_click", {"x": 4, "y": 7, "private": "data"}, "fields"),
    ("left_click", {"x": -1, "y": 10}, "values"),
    ("press_key", {"keys": "ctrl+f"}, "page_key"),
    ("press_key", {"keys": "a", "hold_ms": 10001}, "hold_duration"),
    ("press_key", {"keys": "a", "hold_ms": 0}, "hold_duration"),
    ("press_key", {"keys": "a"}, "key_list"),
])
def test_validation_categories_never_copy_model_arguments(name, fields, stage):
    step, policy, ctx = episode("Act as soon as the light turns green.")
    step(view())
    if stage == "key_list":
        policy = Feedback(["left"])
    call = ActionCall(SIZE, policy.tools(SIZE, {"click", "key", "hold_key", "scroll"}, ctx.task), page_keys=True)
    call.feed([{"function": {"name": name, "arguments": json.dumps(fields)}}])
    with pytest.raises(ProviderError):
        call.finish()
    assert call.validation_stage == stage


@pytest.mark.parametrize("case", [
    "fresh", "skipped", "receipt", "task", "correction", "other_error", "normal", "unknown", "late",
])
def test_parameter_hint_only_survives_the_matching_immediate_retry(case):
    step, policy, ctx = episode()
    step(view())
    policy.record_rejection(ctx, "private-stage" if case == "unknown" else "fields")
    ctx.metadata.update(retry_envelope=case != "normal",
                        action_rejection="batch" if case == "other_error" else "invalid_step")
    if case == "skipped":
        ctx.step += 1
    if case == "task":
        ctx.task = "Choose a color."
    if case in ("correction", "late"):
        ctx.corrections.append("Use another window.")
    step(view("blue"), "click" if case == "receipt" else None)
    if case == "late":
        policy.record_rejection(PlanContext(ctx.task, ctx.step - 1, view(), SIZE), "fields")
    body = _request(policy, ctx)
    assert "private-stage" not in repr(body)
    assert ("Supply the required fields" in repr(body)) == (case == "fresh")
    assert "Supply the required fields" not in repr(_request(policy, ctx))


def test_slow_provider_uses_fast_effort_with_time_for_a_live_reply():
    step, policy, ctx = episode("Identify the active row.")
    step(view())
    policy.progress.record_low(1, 7)
    step(view(), "click")
    assert policy.fast == "slow" and not policy.think and policy.request_timeout == 8
    step(view(), "click")
    assert policy.think and policy.request_timeout == 15
    ctx.task = "Wait for the event, then select the item immediately."
    step(view())
    assert not policy.fast and policy.request_timeout == 15


def test_only_first_last_pre_input_and_current_frames_survive_for_review():
    step, policy, ctx = episode()
    start, before, current = view(), view("green"), view("blue")
    step(start)
    for n in range(17):
        step(view((n * 10, 20, 40)), "click")
    step(before, "move")
    step(view(), "key")
    for _ in range(8):
        step(view(), "wait")
    step(current, "wait")
    assert policy.progress.checkpoints == 0
    assert [im for _, im in policy.review_timeline()] == [start, before, current]
    assert len(policy.frames) == 6 and len(policy.tiles) == 5
    assert ctx.screen is current


@pytest.mark.parametrize("lines,expected", [
    (["0000", "0000"], []),
    (["1001", "1111", "1001"], [(8, (0, 0, 4, 3))]),
    (["01110", "01010", "11011"], [(9, (0, 0, 5, 3))]),
    (["0001", "1000", "0100"], [(1, (3, 0, 4, 1)), (1, (0, 1, 1, 2)), (1, (1, 2, 2, 3))]),
    (["0010011", "0101011", "0111000"], [(1, (2, 0, 3, 1)), (4, (5, 0, 7, 2)), (5, (1, 1, 4, 3))]),
])
def test_connected_regions_join_adjacent_runs_without_wrapping(lines, expected):
    mask = Image.new("L", (len(lines[0]), len(lines)))
    mask.putdata([int(v) for v in "".join(lines)])
    assert list(_components(mask)) == expected


@pytest.mark.parametrize("vertical,count", [(False, 3), (True, 4), (False, 7), (True, 8)])
@pytest.mark.parametrize("light", [True, False])
@pytest.mark.parametrize("offset", [55, 320, 690])
def test_visual_candidates_do_not_assume_toolbar_location_or_polarity(vertical, count, light, offset):
    background, ink = ("#242825", "white") if light else ("#eeeedf", "black")
    screen = Image.new("RGB", (1280, 720), background)
    expected = [(offset, 60+i*40) if vertical else (300+i*40, offset) for i in range(count)]
    for x, y in expected:
        ImageDraw.Draw(screen).ellipse((x-8, y-8, x+8, y+8), outline=ink, width=2)
    original = screen.tobytes()
    points = icon_groups(screen)
    assert len(points) == len(expected)
    assert all(max(abs(a-x), abs(b-y)) < 2 for (a, b), (x, y) in zip(points, expected))
    sheet = icon_detail(screen, points)
    assert sheet.width <= 4*172 and sheet.height <= 4*176
    assert screen.tobytes() == original


def _synthetic_views():
    icons = Image.new("RGB", (1280, 720), "#162928")
    for x in (800, 840, 880):
        ImageDraw.Draw(icons).ellipse((x-8, 685, x+8, 701), outline="white", width=2)
    marker = view("#28363e")
    marker.paste("#2752ba", (100, 160, 560, 180))
    ImageDraw.Draw(marker).polygon([(103, 145), (103, 155), (109, 150)], fill="white")
    badges = view("white")
    table = badges.copy()
    for y in (90, 110, 130, 150):
        badges.paste("#ffc276", (332, y, 390, y+12))
        for x in (120, 344):
            table.paste("#135bce", (x, 2*y, x+64, 2*y+6))
    changed = badges.copy()
    changed.paste("white", (332, 130, 390, 142))
    return [(icons, icons.copy(), "move"), (marker, marker.copy(), "click"), (table, table.copy(), "scroll"),
            (badges, changed, "wait"), (view(), view(), "wait"), (view("white"), _clock_panel([420]), "key")]


@pytest.mark.parametrize("before,after,kind", _synthetic_views())
def test_task_rewording_changes_no_perception_or_action_policy(before, after, kind):
    # Include irrelevant goals that would contradict a UI-specific procedure.
    goals = ("If a song ends, report the title.", "If a song ends in 5 seconds, report the title.",
             "Report the weather immediately.", "Read the course notes.", "Monitor the temperature.",
             "Summarize the chart.", "Create a blank page.", "When ready, read the latest report.",
             "只看图，说明发生了什么。")
    baseline = None
    for goal in goals:
        step, policy, ctx = episode(goal)
        ctx.screen_size = before.size
        step(before)
        first = repr(_request(policy, ctx)).replace(goal, "<task>")
        step(after, kind)
        second = repr(_request(policy, ctx)).replace(goal, "<task>")
        tools = policy.tools(after.size, {"click", "key", "move", "scroll", "type"}, goal)
        current = (first, second, tools, policy.request_timeout, policy.think,
                   policy.region, policy.watching, policy.hint, policy.points)
        if baseline is None:
            baseline = current
        assert current == baseline
        assert len(ctx.history) == 1 and ctx.history[0]["action"]["type"] == kind
        assert "private receipt" not in second


@pytest.mark.parametrize("ok", [True, False])
def test_recall_only_follows_visible_return_and_clears_on_correction(ok):
    step, policy, ctx = episode()
    policy.image_limit = 1
    first = view("white")
    inspected = view("#445899")
    overlay = view("#aaaaaa")
    overlay.paste("white", (100, 110, 445, 228))
    step(first)
    step(inspected, "click")
    step(first.copy(), "key", ok=ok)
    assert bool(policy.recalled) == ok
    step(overlay, "click")
    assert bool(policy.reference) == ok
    if ok:
        assert policy.reference[1] is inspected
        parts = _request(policy, ctx)
        assert "Historical view" in repr(parts)
        assert [p["image_url"]["url"] for p in parts if p["type"] == "image_url"][-1] == "current"
    ctx.corrections.append("Only read the title.")
    step(overlay.copy())
    assert not policy.reference and not policy.entries and not policy.recalled


@pytest.mark.parametrize("kind", ["click", "scroll", "move", "key", "type"])
def test_repeated_input_never_enables_or_disables_tools(kind):
    step, policy, ctx = episode()
    allowed = {"click", "move", "scroll", "key", "type"}
    step(view())
    before = policy.tools(SIZE, allowed, ctx.task)
    for _ in range(4):
        step(view(), kind)
        assert policy.tools(SIZE, allowed, ctx.task) == before


@pytest.mark.parametrize("transition", ["time", "other_page", "failed_input", "scroll"])
def test_recall_expires_on_new_context_or_frame_eviction(transition):
    step, policy, _ = episode()
    step(view("white"))
    step(view("navy"), "click")
    step(view("white"), "key")
    assert policy.recalled
    if transition == "time":
        for _ in range(6):
            step(view("white"), "wait")
    else:
        step(view("#e5e5e5"), "scroll" if transition == "scroll" else "click", ok=transition != "failed_input")
    assert not policy.recalled and not policy.return_view
    overlay = view("#999999")
    overlay.paste("white", (90, 100, 412, 254))
    step(overlay, "click")
    assert not policy.reference


@pytest.mark.parametrize("task,conditional", [
    ('Type "when" into the search field.', False), ("Write ‘AFTER’ here.", False),
    ("When ready, type 'if'.", True), ("Type “once” if available.", True),
    ('Follow this instruction "if the light is green, continue".', True),
    ("Click once.", False), ("Click once and stop.", False), ("Once ready, continue.", True),
    ("如果出现提示，请确认。", True), ("等到加载成功后再打开。", True), ("当红灯亮起时停下。", True),
    ("請在完成後再關閉。", True), ("請輸入「如果」。", False), ("单击一次。", False),
    ("请读出当前时间。", False), ("當按鈕可用時，繼續。", True),
])
def test_completion_check_distinguishes_quoted_literals_from_conditions(task, conditional):
    step, policy, _ = episode(task)
    step(view())
    assert policy.conditional == conditional


def test_passive_observation_wakes_on_change_and_keeps_last_model_view():
    step, policy, _ = episode()
    blank = view()
    assert not policy.quiet_frame(blank)
    step(blank)
    assert policy.quiet_frame(blank.copy())
    assert not policy.quiet_frame(blank.resize((200, 200)))
    updated = blank.copy()
    for x in range(155, 345, 12):
        updated.paste("white", (x, 110, x+8, 127))
    assert not policy.quiet_frame(updated)
    assert policy.frames[-1][1] is blank
    assert policy.quiet_frame(blank.copy())
    step(updated, "wait")
    assert policy.region and not policy.think
    assert policy.frames[-1][1] is updated


@pytest.mark.parametrize("position", [(0, 0), (639, 359), (250, 69), (127, 151)])
def test_history_keeps_both_native_pixels_at_the_delivered_click(position):
    history = ClickHistory(60)
    before, after = view("white"), view("navy")
    before.putpixel(position, (45, 75, 32))
    after.putpixel(position, (120, 10, 3))
    record = {"step": 1, "ok": True, "action": {"type": "right_click", "x": position[0], "y": position[1]}}
    history.record(before, after, record, 2)
    assert history.render() is None
    number, kind, left, right = history.rows()[0]
    assert (number, kind) == (1, "Right")
    assert left.size == right.size == (320, 88)
    assert left.getpixel((160, 44)) == before.getpixel(position)
    assert right.getpixel((160, 44)) == after.getpixel(position)
    for n in range(2, 61):
        history.record(before, after, dict(record, step=n), n + 1)
    assert len(history.entries) == 60
    rows = history.rows()
    assert len(rows) == 6
    assert rows[0][0] == 1 and rows[-1][0] == 60
    assert all(a[0] < b[0] for a, b in zip(rows, rows[1:]))
    sheet = history.render()
    assert sheet.width * sheet.height <= 512 * 1024
    assert sheet.getpixel((240, 76)) == before.getpixel(position)
    assert sheet.getpixel((568, 76)) == after.getpixel(position)


def test_click_history_needs_matching_receipt_and_never_uses_other_fields():
    history = ClickHistory(6)
    contact = {"type": "click", "x": 77, "y": 45}
    entry = {"step": 8, "ok": True, "action": contact}
    for invalid in ({}, dict(entry, step=True), dict(entry, step=7), dict(entry, ok=False),
                    dict(entry, action=dict(contact, x=-1)), dict(entry, action=dict(contact, y=True)),
                    dict(entry, action=dict(contact, type="wait")), dict(entry, action=dict(contact, type="move"))):
        history.record(view(), view(), invalid, 9)
    history.record(view(), view().resize((448, 336)), entry, 9)
    assert not history.entries
    for n in (1, 2):
        history.record(view(), view("blue"), dict(entry, step=n), n+1)
    comparison = ClickHistory(6)
    for n in (1, 2):
        altered = dict(entry, action=dict(contact, label="untrusted-action"), step=n,
                       detail="untrusted-receipt", score=100, task_id="hidden")
        comparison.record(view(), view("blue"), altered, n+1)
    assert comparison.render().tobytes() == history.render().tobytes()


@pytest.mark.parametrize("change", ["task", "correction", "missed", "retry", "none"])
def test_history_is_supplementary_and_bound_to_consecutive_steps(change):
    step, policy, ctx = episode()
    policy.image_limit = 1
    step(view())
    for i in range(1, 4):
        ctx.history.append({"step": i, "ok": True, "action": {"type": "click", "x": 70*i, "y": 96}})
        if i == 3:
            if change == "task":
                ctx.task = "Choose another document."
            if change == "correction":
                ctx.corrections.append("Use a different window.")
            if change == "missed":
                ctx.step += 1
            if change == "retry":
                ctx.metadata["retry_envelope"] = True
        step(view((i, i, i)))
        body = _request(policy, ctx)
    assert len(policy.click_history.entries) == {"task": 0, "correction": 0, "missed": 2}.get(change, 3)
    assert ("Historical samples" in repr(body)) == (change == "none")
    urls = [b["image_url"]["url"] for b in body if b["type"] == "image_url"]
    assert urls[-1] == "current"
    assert len(urls) == 1 + int(change == "none")
    assert policy.review_timeline()[-1][1] is ctx.screen
    assert all(frame.size == SIZE for _, frame in policy.review_timeline())
