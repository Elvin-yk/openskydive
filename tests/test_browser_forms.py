"""Test local form evidence on an isolated, disposable origin."""

import asyncio
import os

import pytest

from benchmarks.windows_apps.browser import browser_fixture
from openskydive.actions import Action
from openskydive.backends.browser_forms import FormChecks, FormRequest

headless = pytest.mark.skipif(os.getenv("OPENSKYDIVE_TEST_BROWSER") != "1", reason="Opt-in isolated Chromium")


@headless
def test_checks_pin_one_control_and_never_return_page_values_or_inject_text():
    async def scenario():
        async with browser_fixture() as surface:
            page = surface._page
            checks = FormChecks(surface)
            value = 'Two  spaces "quotes" and 中文'
            request = FormRequest("Display name", value)
            first = await checks.inspect(request)
            assert first and first.empty and not first.focused and not first.matched
            field = page.locator("#name")
            await field.focus()
            focused = await checks.inspect(request, target=first.target)
            assert focused and focused.focused and focused.empty
            assert await field.input_value() == ""
            await field.fill(value)
            result = await checks.inspect(request, target=first.target, after=True)
            assert result and result.matched and result.focused and not result.empty
            assert value not in repr(result) and "Display name" not in repr(result)
            await field.fill(value.replace("  ", " "))
            assert not (await checks.inspect(request, target=first.target, after=True)).matched
            await field.evaluate("el => el.replaceWith(el.cloneNode(true))")
            assert await checks.inspect(request, target=first.target) is None
            second = await checks.inspect(request)
            assert second and second.target != first.target
            await page.reload()
            assert await checks.inspect(request, target=second.target) is None
            assert await checks.inspect(request)

    asyncio.run(scenario())


@headless
def test_only_a_unique_visible_label_and_unobscured_checkbox_can_match():
    async def scenario():
        async with browser_fixture() as surface:
            page = surface._page
            checks = FormChecks(surface)
            target = FormRequest("Release alerts", True)
            box = page.locator("#alerts")
            rect = await box.bounding_box()
            point = (int(rect["x"] + 4), int(rect["y"] + 4))
            sample = await checks.inspect(target, point=point)
            assert sample and not sample.matched
            assert await checks.inspect(target, point=(3, 3)) is None
            assert await checks.inspect(FormRequest("Alerts", True)) is None
            assert await checks.inspect(FormRequest("Release alerts", "Y")) is None
            await box.check()
            assert (await checks.inspect(target, target=sample.target, after=True)).matched
            await box.evaluate("el => { el.indeterminate = true; }")
            assert await checks.inspect(target) is None
            await box.evaluate("el => { el.indeterminate = false; el.disabled = true; }")
            assert await checks.inspect(target) is None
            await box.evaluate("el => { el.disabled = false; el.parentNode.after(el.parentNode.cloneNode(true)); }")
            assert await checks.inspect(target) is None
            await page.reload()
            await page.evaluate("""() => {
                const cover = document.createElement('div');
                cover.style = 'position:fixed;inset:0;background:transparent';
                document.body.append(cover);
            }""")
            assert await checks.inspect(target, point=point) is None

    asyncio.run(scenario())


@headless
def test_exclude_sensitive_hidden_disabled_or_conflicting_fields_and_lost_context():
    async def scenario():
        async with browser_fixture() as surface:
            checks = FormChecks(surface)
            request = FormRequest("Display name", "example")
            field = surface._page.locator("#name")
            for name, value in [
                ("type", "password"), ("role", "link"), ("autocomplete", "one-time-code"),
                ("style", "opacity:0"), ("hidden", "true"), ("aria-label", "Another control"),
                ("aria-labelledby", "weekly"), ("readonly", "true"), ("disabled", "true"),
            ]:
                await field.evaluate("(el, pair) => el.setAttribute(...pair)", [name, value])
                assert await checks.inspect(request) is None, name
                await field.evaluate("(el, name) => el.removeAttribute(name)", name)
            assert await checks.inspect(request)
            await surface._page.close()
            assert await checks.inspect(request) is None

    asyncio.run(scenario())


async def _point(surface, selector):
    box = await surface._page.locator(selector).bounding_box()
    return Action(type="click", x=int(box["x"] + box["width"] / 2), y=int(box["y"] + box["height"] / 2))


@headless
def test_checked_browser_click_then_one_exact_paste_and_no_repeated_dispatch():
    async def scenario():
        async with browser_fixture(form_checks=True) as surface:
            controls = surface.form_checks
            request = FormRequest("Display name", "Sky  Team")
            target = (await controls.inspect(request)).target
            click = await _point(surface, "#name")
            paste = Action(type="type", text=request.desired)
            assert not (await surface.execute(paste, form_target=target)).ok
            assert (await surface.execute(click, form_target=target)).ok
            assert await controls.result(target, click) == "focused"
            for other in (Action(type="type", text="Sky Team"), Action(type="key", keys="enter"),
                          Action(type="type", mode="keystrokes", text=request.desired),
                          await _point(surface, "#weekly")):
                assert not (await surface.execute(other, form_target=target)).ok
            assert (await surface.execute(paste, form_target=target)).ok
            assert await controls.result(target, paste) == "matched"
            assert not (await surface.execute(paste, form_target=target)).ok
            state = await surface.read()
            assert state.text == request.desired and state.checked == ("weekly",) and not state.submitted
            await surface._page.locator("#name").fill("Sky Team")
            assert await controls.result(target, paste) == "mismatch"
            await surface._page.locator("#alerts").focus()
            assert await controls.result(target, paste) == "unknown"

    asyncio.run(scenario())


@headless
@pytest.mark.parametrize("change", ["hover", "stop", "done", "none"])
def test_checked_click_validates_again_after_motion_and_closes_held_input(change):
    async def scenario():
        async with browser_fixture(form_checks=True) as surface:
            controls = surface.form_checks
            request = FormRequest("Release alerts", True)
            target = (await controls.inspect(request)).target
            click = await _point(surface, "#alerts")
            if change == "hover":
                await surface._page.locator("#alerts").evaluate("""el => {
                    el.addEventListener("mouseover", () => el.replaceWith(el.cloneNode(true)), {once:true});
                }""")
            if change == "done":
                await surface._page.locator("#alerts").check()
            before = await surface.read()
            initial = surface._cursor
            result = await surface.execute(click, form_target=target,
                                           dispatch_guard=lambda: change != "stop" or surface._cursor == initial)
            assert surface.held_inputs() == ((), False)
            if change == "none":
                assert result.ok and await controls.result(target, click) == "matched"
                assert not (await surface.execute(click, form_target=target)).ok
                assert "alerts" in (await surface.read()).checked
            else:
                assert not result.ok and result.cancelled and await surface.read() == before

    asyncio.run(scenario())
