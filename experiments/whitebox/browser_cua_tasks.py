"""Zero-Oracle, pure-pixel real headless Chromium CUA benchmark suite.

Starts a local aiohttp server serving 4 real interactive HTML/CSS/JS web apps.
The agent ONLY receives rendered JPEG screenshots (via Playwright BrowserRuntime)
and executes raw pixel clicks / keystrokes — NEVER DOM, HTML, or JS state.
Ground-truth success is verified strictly post-hoc by reading ``window.__cuaState``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any

from aiohttp import web


@dataclass(frozen=True)
class BrowserTaskSpec:
    task_id: str
    path: str
    instruction: str
    target_description: str
    viewport: tuple[int, int]
    max_steps: int
    requires_precision: bool = False


TASKS: list[BrowserTaskSpec] = [
    BrowserTaskSpec(
        task_id="click_submit",
        path="/task/click_submit",
        instruction="Click the green Publish button to publish the release.",
        target_description="the green Publish button",
        viewport=(960, 540),
        max_steps=4,
    ),
    BrowserTaskSpec(
        task_id="two_step_modal",
        path="/task/two_step_modal",
        instruction="Open the Settings dialog and click Confirm Save inside the modal.",
        target_description="Open Settings button first, then Confirm Save button inside the modal",
        viewport=(960, 540),
        max_steps=6,
    ),
    BrowserTaskSpec(
        task_id="dynamic_track_5",
        path="/task/dynamic_track_5",
        instruction="Click the red TARGET button each time it moves until the counter reaches 5.",
        target_description="the red TARGET button",
        viewport=(960, 540),
        max_steps=10,
    ),
    BrowserTaskSpec(
        task_id="dense_toolbar",
        path="/task/dense_toolbar",
        instruction="Click the small orange Export CSV icon button in the dense toolbar.",
        target_description="the small orange CSV button in the top toolbar",
        viewport=(1280, 800),
        max_steps=5,
        requires_precision=True,
    ),
    BrowserTaskSpec(
        task_id="delayed_button_wait",
        path="/task/delayed_button_wait",
        instruction="Wait until the green Continue button appears after loading finishes, then click it.",
        target_description="the green Continue button",
        viewport=(960, 540),
        max_steps=10,
    ),
]


HTML_CLICK_SUBMIT = """<!doctype html>
<html>
<head><meta charset="utf-8"><style>
  body { margin:0; font-family: Arial, sans-serif; background:#f1f5f9; color:#0f172a; }
  .bar { background:#0f172a; color:#f8fafc; padding:12px 20px; font-size:16px; font-weight:700; }
  .card { width:760px; margin:36px auto; background:#fff; border:1px solid #cbd5e1; border-radius:12px; padding:28px; }
  h2 { margin:0 0 12px 0; }
  p { color:#475569; margin:0 0 28px 0; }
  .row { display:flex; gap:18px; justify-content:flex-end; }
  button { padding:12px 24px; border-radius:8px; font-size:15px; font-weight:700; cursor:pointer; border:1px solid #94a3b8; background:#e2e8f0; color:#1e293b; }
  #publish { background:#16a34a; border-color:#15803d; color:#fff; }
  #status { margin-top:20px; font-weight:700; color:#15803d; min-height:24px; }
</style></head>
<body>
  <div class="bar">Release Dashboard</div>
  <div class="card">
    <h2>Release v2.4.0 Ready</h2>
    <p>All unit tests passed. Review the release notes and publish when ready.</p>
    <div class="row">
      <button id="cancel" onclick="window.__cuaState.wrong++">Cancel</button>
      <button id="draft" onclick="window.__cuaState.wrong++">Save Draft</button>
      <button id="publish" onclick="onPublish()">Publish</button>
    </div>
    <div id="status"></div>
  </div>
  <script>
    window.__cuaState = { done: false, wrong: 0, clicks: [] };
    function onPublish() {
      window.__cuaState.done = true;
      document.getElementById('status').textContent = 'PUBLISHED SUCCESSFULLY';
      document.getElementById('publish').style.background = '#0284c7';
      document.getElementById('publish').textContent = 'Published';
    }
    document.addEventListener('click', (e) => {
      window.__cuaState.clicks.push([e.clientX, e.clientY]);
    });
  </script>
</body></html>
"""

HTML_TWO_STEP_MODAL = """<!doctype html>
<html>
<head><meta charset="utf-8"><style>
  body { margin:0; font-family: Arial, sans-serif; background:#eef2f7; color:#0f172a; }
  .bar { background:#1e293b; color:#fff; padding:12px 20px; font-weight:700; display:flex; justify-content:space-between; align-items:center; }
  .btn { padding:10px 20px; border-radius:8px; font-size:14px; font-weight:700; border:none; cursor:pointer; }
  #open-settings { background:#2563eb; color:#fff; }
  .content { padding:40px; }
  .overlay { display:none; position:fixed; inset:0; background:rgba(15,23,42,0.55); align-items:center; justify-content:center; }
  .overlay.show { display:flex; }
  .modal { width:440px; background:#fff; border-radius:12px; padding:24px; box-shadow:0 20px 50px rgba(0,0,0,0.3); }
  .modal-actions { display:flex; gap:14px; justify-content:flex-end; margin-top:24px; }
  #confirm-save { background:#16a34a; color:#fff; }
  #close-modal { background:#e2e8f0; color:#334155; }
  #banner { margin-top:24px; font-size:18px; font-weight:700; color:#15803d; }
</style></head>
<body>
  <div class="bar">
    <span>Workspace Console</span>
    <button id="open-settings" class="btn" onclick="openSettings()">Open Settings</button>
  </div>
  <div class="content">
    <h2>System Configuration</h2>
    <p>Click "Open Settings" at the top right, then confirm changes in the modal.</p>
    <div id="banner"></div>
  </div>
  <div id="overlay" class="overlay">
    <div class="modal">
      <h3>Settings Dialog</h3>
      <p>Apply updated runtime parameters?</p>
      <div class="modal-actions">
        <button id="close-modal" class="btn" onclick="closeModal()">Cancel</button>
        <button id="confirm-save" class="btn" onclick="confirmSave()">Confirm Save</button>
      </div>
    </div>
  </div>
  <script>
    window.__cuaState = { opened: false, done: false, clicks: [] };
    function openSettings() {
      window.__cuaState.opened = true;
      document.getElementById('overlay').classList.add('show');
    }
    function closeModal() {
      document.getElementById('overlay').classList.remove('show');
    }
    function confirmSave() {
      window.__cuaState.done = true;
      document.getElementById('overlay').classList.remove('show');
      document.getElementById('banner').textContent = 'SETTINGS SAVED';
    }
    document.addEventListener('click', (e) => {
      window.__cuaState.clicks.push([e.clientX, e.clientY]);
    });
  </script>
</body></html>
"""

HTML_DYNAMIC_TRACK = """<!doctype html>
<html>
<head><meta charset="utf-8"><style>
  body { margin:0; font-family: Arial, sans-serif; background:#f8fafc; overflow:hidden; }
  .bar { background:#0f172a; color:#fff; padding:10px 18px; font-weight:700; display:flex; justify-content:space-between; }
  #arena { position:relative; width:960px; height:496px; }
  #target { position:absolute; width:116px; height:48px; border-radius:10px; border:2px solid #991b1b;
            background:#dc2626; color:#fff; font-weight:800; font-size:16px; cursor:pointer; }
  #done-msg { display:none; position:absolute; top:200px; left:320px; font-size:28px; font-weight:800; color:#16a34a; }
</style></head>
<body>
  <div class="bar">
    <span>Dynamic Visual Tracking Benchmark</span>
    <span id="counter">Hits: 0 / 5</span>
  </div>
  <div id="arena">
    <button id="target" onclick="hitTarget()">TARGET</button>
    <div id="done-msg">ALL 5 TARGETS HIT</div>
  </div>
  <script>
    const COORDS = [[110, 80], [720, 90], [690, 360], [150, 350], [420, 210]];
    window.__cuaState = { hits: 0, done: false, clicks: [], target_pos: COORDS[0] };
    function place(idx) {
      const btn = document.getElementById('target');
      if (idx >= COORDS.length) {
        btn.style.display = 'none';
        document.getElementById('done-msg').style.display = 'block';
        window.__cuaState.done = true;
        return;
      }
      btn.style.left = COORDS[idx][0] + 'px';
      btn.style.top = COORDS[idx][1] + 'px';
      window.__cuaState.target_pos = COORDS[idx];
    }
    function hitTarget() {
      window.__cuaState.hits += 1;
      document.getElementById('counter').textContent = 'Hits: ' + window.__cuaState.hits + ' / 5';
      place(window.__cuaState.hits);
    }
    place(0);
    document.addEventListener('click', (e) => {
      window.__cuaState.clicks.push([e.clientX, e.clientY]);
    });
  </script>
</body></html>
"""

HTML_DENSE_TOOLBAR = """<!doctype html>
<html>
<head><meta charset="utf-8"><style>
  body { margin:0; font-family: Arial, sans-serif; background:#ffffff; color:#0f172a; }
  .toolbar { display:flex; flex-wrap:nowrap; gap:4px; padding:6px 10px; background:#e2e8f0; border-bottom:1px solid #94a3b8; align-items:center; }
  .tb { padding:3px 7px; font-size:11px; font-weight:700; border:1px solid #94a3b8; border-radius:4px; background:#f8fafc; color:#334155; cursor:pointer; height:24px; }
  #export-csv { background:#ea580c; border-color:#c2410c; color:#ffffff; }
  table { width:100%; border-collapse:collapse; font-size:12px; }
  th, td { border:1px solid #cbd5e1; padding:6px 10px; text-align:left; }
  th { background:#f1f5f9; }
  #status { padding:10px 14px; font-weight:700; color:#15803d; }
</style></head>
<body>
  <div class="toolbar" id="tb-row"></div>
  <div id="status">Ready — dense spreadsheet toolbar (1280x800).</div>
  <table>
    <thead><tr><th>Run ID</th><th>Model</th><th>KV Mode</th><th>Latency (ms)</th><th>Status</th></tr></thead>
    <tbody>
      <tr><td>R-01</td><td>Qwen3.5-4B</td><td>stateless</td><td>198.4</td><td>ok</td></tr>
      <tr><td>R-02</td><td>Qwen3.5-4B</td><td>hybrid_kv</td><td>46.2</td><td>ok</td></tr>
      <tr><td>R-03</td><td>Qwen3.5-9B</td><td>hybrid_kv</td><td>68.5</td><td>ok</td></tr>
    </tbody>
  </table>
  <script>
    const labels = [
      'New','Open','Save','Undo','Redo','Cut','Copy','Paste','Bold','Italic','SortA','SortZ',
      'Filter','Chart','Pivot','Split','Freeze','SQL','JSON','CSV','PDF','Print','Share','Help'
    ];
    const row = document.getElementById('tb-row');
    window.__cuaState = { done: false, wrong: 0, clicks: [], target_bbox: null };
    labels.forEach((lbl) => {
      const b = document.createElement('button');
      b.className = 'tb';
      b.textContent = lbl;
      if (lbl === 'CSV') {
        b.id = 'export-csv';
        b.onclick = () => {
          window.__cuaState.done = true;
          document.getElementById('status').textContent = 'EXPORTED CSV OK';
        };
      } else {
        b.onclick = () => { window.__cuaState.wrong += 1; };
      }
      row.appendChild(b);
    });
    const rect = document.getElementById('export-csv').getBoundingClientRect();
    window.__cuaState.target_bbox = [Math.round(rect.left), Math.round(rect.top), Math.round(rect.right), Math.round(rect.bottom)];
    document.addEventListener('click', (e) => {
      window.__cuaState.clicks.push([e.clientX, e.clientY]);
    });
  </script>
</body></html>
"""

HTML_DELAYED_WAIT = """<!doctype html>
<html>
<head><meta charset="utf-8"><style>
  body { margin:0; font-family: Arial, sans-serif; background:#f8fafc; color:#0f172a; }
  .bar { background:#1e293b; color:#fff; padding:12px 20px; font-weight:700; }
  .box { width:620px; margin:80px auto; background:#fff; border:1px solid #cbd5e1; border-radius:12px; padding:32px; text-align:center; }
  #loading { font-size:20px; font-weight:700; color:#64748b; }
  #continue { display:none; padding:14px 32px; font-size:17px; font-weight:800; border:none; border-radius:10px;
              background:#16a34a; color:#fff; cursor:pointer; margin-top:16px; }
  #status { margin-top:18px; font-weight:700; color:#15803d; font-size:18px; }
</style></head>
<body>
  <div class="bar">Async Workflow Gate</div>
  <div class="box">
    <div id="loading">Loading workspace... Please wait.</div>
    <button id="continue" onclick="onContinue()">Continue</button>
    <div id="status"></div>
  </div>
  <script>
    window.__cuaState = { ready: false, done: false, early_clicks: 0, clicks: [] };
    setTimeout(() => {
      window.__cuaState.ready = true;
      document.getElementById('loading').textContent = 'Workspace Ready!';
      document.getElementById('continue').style.display = 'inline-block';
    }, 900);
    function onContinue() {
      window.__cuaState.done = true;
      document.getElementById('status').textContent = 'CONTINUED SUCCESSFULLY';
    }
    document.addEventListener('click', (e) => {
      window.__cuaState.clicks.push([e.clientX, e.clientY]);
      if (!window.__cuaState.ready) window.__cuaState.early_clicks += 1;
    });
  </script>
</body></html>
"""

PAGE_MAP = {
    "/task/click_submit": HTML_CLICK_SUBMIT,
    "/task/two_step_modal": HTML_TWO_STEP_MODAL,
    "/task/dynamic_track_5": HTML_DYNAMIC_TRACK,
    "/task/dense_toolbar": HTML_DENSE_TOOLBAR,
    "/task/delayed_button_wait": HTML_DELAYED_WAIT,
}


class LocalCuaTaskServer:
    """Runs the local deterministic web apps on an ephemeral loopback port."""

    def __init__(self) -> None:
        self._runner: web.AppRunner | None = None
        self.base_url: str = ""

    async def start(self) -> str:
        app = web.Application()
        for path, html in PAGE_MAP.items():
            async def _handler(_req: web.Request, body: str = html) -> web.Response:
                return web.Response(text=body, content_type="text/html")

            app.router.add_get(path, _handler)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        sockets = site._server.sockets  # type: ignore[attr-defined]
        port = sockets[0].getsockname()[1]
        self.base_url = f"http://127.0.0.1:{port}"
        return self.base_url

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
