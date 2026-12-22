"""An isolated preferences page. Only the verifier reads the DOM."""

from __future__ import annotations

from contextlib import asynccontextmanager

from aiohttp import web
from aiohttp.test_utils import TestServer

from openskydive.backends.browser import BrowserRuntime

from . import State


PAGE = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; form-action 'none'">
<title>Notification preferences</title>
<style>
  body { background: #eef2f6; font: 20px system-ui; color: #182532 }
  form { margin: 10vh auto; padding: 36px 48px; width: 460px; background: white; border-radius: 16px }
  h1 { margin: 0 0 32px; font-size: 30px }
  label { display: block; margin: 24px 0 }
  input[type=text] { display: block; margin-top: 8px; font: inherit; width: 95%; padding: 10px }
  input[type=checkbox] { width: 22px; height: 22px; vertical-align: bottom; margin-right: 8px }
  button { font: inherit; background: #195ca4; color: white; padding: 10px 24px; border: 0; border-radius: 6px }
</style>
<form autocomplete="off">
  <h1>Notification preferences</h1>
  <label>Display name<input type="text" id="name"></label>
  <label><input type="checkbox" id="weekly" checked>Weekly digest</label>
  <label><input type="checkbox" id="alerts">Release alerts</label>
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


class Form(BrowserRuntime):
    async def read(self) -> State | None:
        self._check()
        if self._page.url != self._url:
            return None
        values = await self._page.evaluate("""() => {
            const {name, weekly, alerts} = document.forms[0].elements;
            return [name.value, weekly.checked, alerts.checked, document.querySelector('output').value];
        }""")
        text, weekly, alerts, submitted = values
        return State(text=text, checked=tuple(k for k, v in (("weekly", weekly), ("alerts", alerts)) if v),
                     submitted=bool(submitted))


@asynccontextmanager
async def browser_fixture():
    async def page(request):
        return web.Response(text=PAGE, content_type="text/html", headers={"Cache-Control": "no-store"})

    app = web.Application()
    app.router.add_get("/", page)
    async with TestServer(app) as server:
        runtime = Form(str(server.make_url("/")))
        try:
            await runtime.start()
            yield runtime
        finally:
            await runtime.aclose()
