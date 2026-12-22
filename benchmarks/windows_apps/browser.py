"""An isolated preferences page. Keep the complete terminal-state reader separate."""

from __future__ import annotations

from contextlib import asynccontextmanager
from html import escape

from aiohttp import web

from benchmarks.browser_server import browser_origin
from openskydive.backends.browser import BrowserRuntime

from . import State
from .extended import Panel, PanelState


TEMPLATE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; form-action 'none'">
<title>{title}</title>
<style>
  body { background: #eef2f6; font: 20px system-ui; color: #182532 }
  form { margin: 10vh auto; padding: 36px 48px; width: 460px; background: white; border-radius: 16px }
  h1 { margin: 0 0 32px; font-size: 30px }
  label { display: block; margin: 24px 0 }
  input[type=text] { display: block; margin-top: 8px; font: inherit; width: 95%; padding: 10px }
  input[type=checkbox] { width: 22px; height: 22px; vertical-align: bottom; margin-right: 8px }
  button { font: inherit; background: #195ca4; color: white; padding: 10px 24px; border: 0; border-radius: 6px }
</style>
<form autocomplete="off"{position}>
  <h1>{title}</h1>
  {controls}
  <button type="submit">Submit</button>
  <output></output>
</form>
<script>
  document.querySelector("form").onsubmit = event => {
    event.preventDefault();
    document.querySelector("output").value = "Submitted";
  };
</script>
</html>"""

PAGE = (TEMPLATE.replace("{title}", "Notification preferences").replace("{position}", "")
        .replace("{controls}", """<label>Display name<input type="text" id="name"></label>
  <label><input type="checkbox" id="weekly" checked>Weekly digest</label>
  <label><input type="checkbox" id="alerts">Release alerts</label>"""))


def render_panel(panel: Panel) -> str:
    """Build the same page for every goal on this layout. No prompt or answer is available."""
    names = dict(zip(("name", "secondary", "weekly", "alerts"), panel.labels))
    controls = []
    for key in panel.order:
        label = escape(names[key])
        if key in {"name", "secondary"}:
            controls.append(f'<label>{label}<input type="text" id="{key}"></label>')
        else:
            checked = " checked" if key in panel.initial_checks else ""
            controls.append(f'<label><input type="checkbox" id="{key}"{checked}>{label}</label>')
    margins = {"left": "4vh auto 0 6vw", "center": "8vh auto", "right": "6vh 8vw 0 auto"}
    position = f' style="margin: {margins[panel.position]}"'
    return (TEMPLATE.replace("{title}", escape(panel.title)).replace("{position}", position)
            .replace("{controls}", "\n  ".join(controls)))


class Form(BrowserRuntime):
    async def read(self) -> State | None:
        self._check()
        if self._page.url != self._url:
            return None
        values = await self._page.evaluate("""() => {
            const {name, weekly, alerts, secondary} = document.forms[0].elements;
            return [name.value, weekly.checked, alerts.checked, document.querySelector('output').value,
                    secondary?.value ?? null];
        }""")
        text, weekly, alerts, submitted, secondary = values
        checked = tuple(k for k, v in (("weekly", weekly), ("alerts", alerts)) if v)
        if secondary is not None:
            return PanelState(text=text, secondary=secondary, checked=checked, submitted=bool(submitted))
        return State(text=text, checked=checked, submitted=bool(submitted))


@asynccontextmanager
async def browser_fixture(panel: Panel | None = None, *, form_checks: bool = False):
    markup = render_panel(panel) if panel else PAGE

    async def page(request):
        return web.Response(text=markup, content_type="text/html", headers={"Cache-Control": "no-store"})

    app = web.Application()
    app.router.add_get("/", page)
    async with browser_origin(app) as origin:
        runtime = Form(origin + "/", form_checks=form_checks)
        try:
            await runtime.start()
            yield runtime
        finally:
            await runtime.aclose()
