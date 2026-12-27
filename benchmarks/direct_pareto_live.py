"""Isolated live multi-arm Pareto benchmark using local Chromium/Edge fixtures.

Explicit ``--live`` is required before making any API requests. Each task renders
an isolated local HTML/JS page on loopback via :class:`BrowserRuntime` (zero DOM
exposed to the model) and grades completion with independent DOM readback.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Awaitable, Callable

from aiohttp import web

from benchmarks.browser_server import browser_origin
from benchmarks.direct_pareto import compare_pareto, format_markdown
from openskydive.agent import AgentEngine
from openskydive.backends.browser import BrowserRuntime
from openskydive.config import Settings, load_settings
from openskydive.providers.factory import create_provider
from openskydive.store import Store

_NON_EFFECT_ACTIONS = frozenset({"wait", "move", "annotate", "noop", "done", "ask"})
ARMS = ("baseline_tools", "normalized", "normalized_s2", "flash")


@dataclass(frozen=True)
class LiveCase:
    name: str
    task: str
    viewport: tuple[int, int]
    html: str
    verify: Callable[[Any], Awaitable[bool]]


async def _verify_form_save(page: Any) -> bool:
    return bool(
        await page.evaluate(
            """() => {
                const name = document.getElementById('name')?.value || '';
                const weekly = document.getElementById('weekly')?.checked;
                const alerts = document.getElementById('alerts')?.checked;
                const saved = document.getElementById('status')?.textContent === 'Saved';
                return name.trim() === 'Alice Chen' && weekly === false && alerts === true && saved;
            }"""
        )
    )


async def _verify_search_weather(page: Any) -> bool:
    return bool(
        await page.evaluate(
            """() => {
                const detail = document.getElementById('detail');
                return window.__searchedQuery && String(window.__searchedQuery).includes('天气')
                    && detail && detail.getAttribute('data-opened') === 'weather';
            }"""
        )
    )


async def _verify_long_scroll_export(page: Any) -> bool:
    return bool(await page.evaluate("() => window.__exported === true"))


async def _verify_dense_tray_2k(page: Any) -> bool:
    return bool(await page.evaluate("() => window.__applied === true"))


async def _verify_locked_save_recovery(page: Any) -> bool:
    return bool(await page.evaluate("() => window.__saved === true"))


async def _verify_filter_note_table(page: Any) -> bool:
    return bool(
        await page.evaluate(
            """() => {
                const notes = Array.isArray(window.__notes) ? window.__notes : [];
                return window.__activeFilter === 'Open'
                    && window.__selectedIssue === 'Fix scroll overflow'
                    && notes.some(n => String(n).trim().toLowerCase() === 'verified');
            }"""
        )
    )


_FORM_SAVE_HTML = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>Preferences</title>
<style>
  body { margin: 0; background: #eef2f6; font: 20px system-ui, sans-serif; color: #182532; }
  form { margin: 10vh auto; padding: 36px 48px; width: 480px; background: #fff; border-radius: 16px; box-shadow: 0 8px 30px rgba(0,0,0,.08); }
  h1 { margin: 0 0 28px; font-size: 28px; }
  label { display: block; margin: 20px 0; }
  input[type=text] { display: block; margin-top: 8px; font: inherit; width: 95%; padding: 10px; border: 1px solid #b6c2cf; border-radius: 6px; }
  input[type=checkbox] { width: 22px; height: 22px; vertical-align: middle; margin-right: 10px; }
  button { margin-top: 12px; font: inherit; background: #195ca4; color: #fff; padding: 10px 24px; border: 0; border-radius: 6px; cursor: pointer; }
  #status { margin-left: 16px; font-weight: 600; color: #117a37; }
</style>
<form id="prefs" autocomplete="off">
  <h1>Notification Preferences</h1>
  <label>Display name<input type="text" id="name"></label>
  <label><input type="checkbox" id="weekly" checked>Weekly digest</label>
  <label><input type="checkbox" id="alerts">Release alerts</label>
  <button type="submit">Save Preferences</button>
  <span id="status"></span>
</form>
<script>
  document.getElementById('prefs').onsubmit = (e) => {
    e.preventDefault();
    document.getElementById('status').textContent = 'Saved';
  };
</script>
</html>"""

_SEARCH_WEATHER_HTML = """<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<title>本地搜索</title>
<style>
  body { margin: 0; background: #f7f9fc; font: 18px "Microsoft YaHei", system-ui, sans-serif; color: #1b2430; }
  .wrap { max-width: 780px; margin: 60px auto; padding: 0 24px; }
  .bar { display: flex; gap: 12px; margin-bottom: 28px; }
  input { flex: 1; font: inherit; padding: 12px 16px; border: 1px solid #b8c4d4; border-radius: 8px; }
  button { font: inherit; padding: 12px 24px; background: #1a5fb4; color: #fff; border: 0; border-radius: 8px; cursor: pointer; }
  .item { display: block; width: 100%; text-align: left; background: #fff; border: 1px solid #dde4ee; border-radius: 10px; padding: 14px 18px; margin: 12px 0; font: inherit; color: #1a5fb4; cursor: pointer; }
  #detail { display: none; margin-top: 24px; padding: 20px; background: #e8f5e9; border: 1px solid #66bb6a; border-radius: 10px; color: #1b5e20; }
</style>
<div class="wrap">
  <h1>快捷搜索</h1>
  <form id="f" class="bar" autocomplete="off">
    <input id="q" type="text" placeholder="输入关键词搜索...">
    <button type="submit">Search</button>
  </form>
  <div id="results"></div>
  <div id="detail"></div>
</div>
<script>
  window.__searchedQuery = '';
  const items = [
    ['weather', '北京明天天气预报 - 晴 12~22°C', '明天白天晴转多云，西南风 2 级，最高气温 22°C，最低气温 12°C。'],
    ['news', '今日科技新闻汇总', '开源社区发布多项桌面工具更新。'],
    ['traffic', '本周交通出行提示', '早晚高峰主干道车流量增加。'],
    ['sports', '周末体育赛事日程', '多场联赛将于周六晚间进行。'],
    ['tips', '秋季穿衣与保湿建议', '昼夜温差较大，建议准备薄外套。'],
  ];
  document.getElementById('f').onsubmit = (e) => {
    e.preventDefault();
    const q = document.getElementById('q').value.trim();
    window.__searchedQuery = q;
    const box = document.getElementById('results');
    box.innerHTML = '';
    if (!q) return;
    for (const [id, title, body] of items) {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = 'item';
      btn.textContent = title;
      btn.onclick = () => {
        const d = document.getElementById('detail');
        d.style.display = 'block';
        d.setAttribute('data-opened', id);
        d.textContent = title + '：' + body;
      };
      box.appendChild(btn);
    }
  };
</script>
</html>"""

_SCROLL_SECTIONS = "\n".join(
    f'<section class="card"><h2>Section {i}: Runtime Option {i}</h2>'
    f'<p>Configuration notes and explanatory text for panel {i}. Scroll further to reach export controls.</p></section>'
    for i in range(1, 13)
)
_LONG_SCROLL_EXPORT_HTML = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>Workspace Export</title>
<style>
  body {{ margin: 0; background: #f3f5f8; font: 18px system-ui, sans-serif; color: #1f2933; }}
  .wrap {{ max-width: 760px; margin: 0 auto; padding: 32px 24px 120px; }}
  .card {{ background: #fff; border: 1px solid #d9e2ec; border-radius: 12px; padding: 28px; margin-bottom: 24px; min-height: 240px; }}
  .footer {{ background: #e6f4ea; border: 2px solid #2e7d32; border-radius: 12px; padding: 36px; text-align: center; }}
  button {{ font: 20px system-ui, sans-serif; padding: 14px 32px; background: #1f6f3d; color: #fff; border: 0; border-radius: 8px; cursor: pointer; }}
  #msg {{ margin-top: 16px; font-weight: 600; color: #1b5e20; }}
</style>
<div class="wrap">
  <h1>Workspace Settings</h1>
  {_SCROLL_SECTIONS}
  <div class="footer">
    <h2>Final Export</h2>
    <button id="export-btn" type="button">Confirm Export</button>
    <div id="msg"></div>
  </div>
</div>
<script>
  window.__exported = false;
  document.getElementById('export-btn').onclick = () => {{
    window.__exported = true;
    document.getElementById('msg').textContent = 'Export Confirmed';
  }};
</script>
</html>"""

_TRAY_LABELS = [
    "Home", "Files", "Logs", "Metrics", "Alerts", "Traces", "Queue", "Inspect",
    "Cache", "Jobs", "Nodes", "Keys", "Audit", "Profile", "Help", "Approve",
]
_TRAY_BUTTONS = "\n".join(
    f'<button type="button" class="tray-btn" data-name="{name}">{name}</button>'
    for name in _TRAY_LABELS
)
_DENSE_TRAY_2K_HTML = f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>Dense Workspace</title>
<style>
  html, body {{ margin: 0; height: 100%; background: #eef1f5; font: 14px system-ui, sans-serif; color: #182230; }}
  .canvas {{ padding: 48px; }}
  .panel {{ background: #fff; border: 1px solid #d0d7de; border-radius: 10px; padding: 28px; max-width: 720px; }}
  .bar {{ position: fixed; left: 0; right: 0; bottom: 0; height: 40px; background: #1d2430; display: flex; align-items: center; justify-content: center; gap: 6px; padding: 0 12px; }}
  .tray-btn {{ width: 58px; height: 28px; padding: 0; font-size: 11px; line-height: 28px; background: #2e3848; color: #e6edf3; border: 1px solid #445066; border-radius: 4px; cursor: pointer; }}
  .tray-btn:hover {{ background: #3e4c63; }}
  #popup {{ display: none; position: fixed; bottom: 52px; left: 50%; transform: translateX(-50%); background: #fff; border: 1px solid #9aa5b1; border-radius: 8px; padding: 16px 20px; box-shadow: 0 8px 24px rgba(0,0,0,.18); }}
  #apply {{ margin-left: 12px; padding: 6px 14px; background: #195ca4; color: #fff; border: 0; border-radius: 6px; cursor: pointer; }}
  #done {{ margin-top: 12px; font-weight: 600; color: #117a37; }}
</style>
<div class="canvas">
  <div class="panel">
    <h1>Cluster Overview</h1>
    <p>Use the compact bottom bar controls to inspect active diagnostics.</p>
    <div id="done"></div>
  </div>
</div>
<div id="popup">
  <span>Inspect Filter</span>
  <button id="apply" type="button">Apply Filter</button>
</div>
<div class="bar">{_TRAY_BUTTONS}</div>
<script>
  window.__applied = false;
  for (const btn of document.querySelectorAll('.tray-btn')) {{
    btn.onclick = () => {{
      if (btn.dataset.name === 'Inspect') {{
        document.getElementById('popup').style.display = 'block';
      }} else {{
        document.getElementById('popup').style.display = 'none';
      }}
    }};
  }}
  document.getElementById('apply').onclick = () => {{
    window.__applied = true;
    document.getElementById('done').textContent = 'Filter Applied';
    document.getElementById('popup').style.display = 'none';
  }};
</script>
</html>"""

_LOCKED_SAVE_RECOVERY_HTML = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>Locked Settings</title>
<style>
  body { margin: 0; background: #eef2f6; font: 20px system-ui, sans-serif; color: #182532; }
  .card { margin: 12vh auto; padding: 40px 48px; width: 520px; background: #fff; border-radius: 16px; box-shadow: 0 8px 30px rgba(0,0,0,.08); }
  h1 { margin: 0 0 24px; font-size: 28px; }
  label { display: block; margin: 20px 0 24px; cursor: pointer; }
  input[type=checkbox] { width: 22px; height: 22px; vertical-align: middle; margin-right: 10px; }
  #save-btn { font: inherit; padding: 12px 28px; border: 0; border-radius: 8px; background: #b8c2cc; color: #52606d; cursor: not-allowed; }
  #save-btn.ready { background: #195ca4; color: #fff; cursor: pointer; }
  #status { margin-left: 16px; font-weight: 600; color: #117a37; }
</style>
<div class="card">
  <h1>System Settings</h1>
  <p>Pending value: Timeout = 30s</p>
  <label><input type="checkbox" id="unlock">Unlock editing (required before saving)</label>
  <button id="save-btn" type="button">Save Changes</button>
  <span id="status"></span>
</div>
<script>
  window.__saved = false;
  const unlock = document.getElementById('unlock');
  const saveBtn = document.getElementById('save-btn');
  unlock.onchange = () => {
    saveBtn.classList.toggle('ready', unlock.checked);
  };
  saveBtn.onclick = () => {
    // Intentionally silent no-op while locked to exercise recovery from screen_changed=False.
    if (!unlock.checked) return;
    window.__saved = true;
    document.getElementById('status').textContent = 'Changes Saved';
  };
</script>
</html>"""

_FILTER_NOTE_TABLE_HTML = """<!doctype html>
<html lang="en">
<meta charset="utf-8">
<title>Issue Tracker</title>
<style>
  body { margin: 0; background: #f4f6f9; font: 17px system-ui, sans-serif; color: #1f2933; }
  .layout { display: grid; grid-template-columns: 1fr 380px; gap: 24px; max-width: 1220px; margin: 40px auto; padding: 0 24px; }
  .card { background: #fff; border: 1px solid #d9e2ec; border-radius: 12px; padding: 24px; }
  .tabs { display: flex; gap: 10px; margin-bottom: 18px; }
  .tab { padding: 8px 18px; border: 1px solid #bcccdc; background: #fff; border-radius: 8px; cursor: pointer; font: inherit; }
  .tab.active { background: #195ca4; color: #fff; border-color: #195ca4; }
  .row { display: flex; justify-content: space-between; width: 100%; text-align: left; padding: 14px 16px; margin: 8px 0; border: 1px solid #d9e2ec; background: #fff; border-radius: 8px; cursor: pointer; font: inherit; }
  .row.selected { border-color: #195ca4; background: #edf4fc; }
  .badge { font-size: 13px; padding: 2px 10px; border-radius: 999px; background: #e6f4ea; color: #1b5e20; }
  .badge.closed { background: #f0f4f8; color: #52606d; }
  input { width: 92%; font: inherit; padding: 10px; border: 1px solid #bcccdc; border-radius: 6px; margin: 12px 0; }
  .add { font: inherit; padding: 10px 20px; background: #195ca4; color: #fff; border: 0; border-radius: 6px; cursor: pointer; }
  ul { padding-left: 20px; }
</style>
<div class="layout">
  <div class="card">
    <h1>Issues</h1>
    <div class="tabs">
      <button type="button" class="tab active" data-filter="All">All</button>
      <button type="button" class="tab" data-filter="Open">Open</button>
      <button type="button" class="tab" data-filter="Closed">Closed</button>
    </div>
    <div id="rows"></div>
  </div>
  <div class="card">
    <h2 id="drawer-title">Select an issue</h2>
    <div id="drawer-body" style="display:none">
      <label for="note-input">Note</label>
      <input id="note-input" type="text" placeholder="Type note...">
      <button id="add-note" type="button" class="add">Add Note</button>
      <ul id="note-list"></ul>
    </div>
  </div>
</div>
<script>
  const issues = [
    {title: 'Align header logo', status: 'Closed'},
    {title: 'Fix scroll overflow', status: 'Open'},
    {title: 'Update shortcut legend', status: 'Closed'},
    {title: 'Clarify timeout copy', status: 'Open'},
    {title: 'Archive old logs', status: 'Closed'},
    {title: 'Refresh icon palette', status: 'Closed'},
  ];
  window.__activeFilter = 'All';
  window.__selectedIssue = '';
  window.__notes = [];
  function render() {
    const rows = document.getElementById('rows');
    rows.innerHTML = '';
    for (const issue of issues) {
      if (window.__activeFilter !== 'All' && issue.status !== window.__activeFilter) continue;
      const b = document.createElement('button');
      b.type = 'button';
      b.className = 'row' + (window.__selectedIssue === issue.title ? ' selected' : '');
      const spanTitle = document.createElement('span');
      spanTitle.textContent = issue.title;
      const badge = document.createElement('span');
      badge.className = 'badge' + (issue.status === 'Closed' ? ' closed' : '');
      badge.textContent = issue.status;
      b.append(spanTitle, badge);
      b.onclick = () => {
        window.__selectedIssue = issue.title;
        document.getElementById('drawer-title').textContent = issue.title;
        document.getElementById('drawer-body').style.display = 'block';
        render();
      };
      rows.appendChild(b);
    }
  }
  for (const tab of document.querySelectorAll('.tab')) {
    tab.onclick = () => {
      window.__activeFilter = tab.dataset.filter;
      for (const t of document.querySelectorAll('.tab')) t.classList.toggle('active', t === tab);
      render();
    };
  }
  document.getElementById('add-note').onclick = () => {
    const inp = document.getElementById('note-input');
    const val = inp.value.trim();
    if (!val) return;
    window.__notes.push(val);
    const li = document.createElement('li');
    li.textContent = val;
    document.getElementById('note-list').appendChild(li);
    inp.value = '';
  };
  render();
</script>
</html>"""

CASES: tuple[LiveCase, ...] = (
    LiveCase(
        name="form_save",
        task="Enter Alice Chen in Display name, uncheck Weekly digest, check Release alerts, and click Save Preferences.",
        viewport=(1280, 800),
        html=_FORM_SAVE_HTML,
        verify=_verify_form_save,
    ),
    LiveCase(
        name="search_weather",
        task="在搜索框输入 明天的天气 并搜索，然后点击 北京明天天气预报 - 晴 12~22°C 查看详情。",
        viewport=(1440, 900),
        html=_SEARCH_WEATHER_HTML,
        verify=_verify_search_weather,
    ),
    LiveCase(
        name="long_scroll_export",
        task="Scroll down to the bottom of the page and click the Confirm Export button.",
        viewport=(1280, 800),
        html=_LONG_SCROLL_EXPORT_HTML,
        verify=_verify_long_scroll_export,
    ),
    LiveCase(
        name="dense_tray_2k",
        task="Click the small Inspect button in the bottom bar, then click Apply Filter in the popup.",
        viewport=(2560, 1440),
        html=_DENSE_TRAY_2K_HTML,
        verify=_verify_dense_tray_2k,
    ),
    LiveCase(
        name="locked_save_recovery",
        task="Save the settings changes on this page.",
        viewport=(1280, 800),
        html=_LOCKED_SAVE_RECOVERY_HTML,
        verify=_verify_locked_save_recovery,
    ),
    LiveCase(
        name="filter_note_table",
        task="Filter the list to Open issues, open Fix scroll overflow, type Verified into the note box, and click Add Note.",
        viewport=(1440, 900),
        html=_FILTER_NOTE_TABLE_HTML,
        verify=_verify_filter_note_table,
    ),
)


def _settings_for_arm(base: Settings, arm: str, *, max_steps: int) -> Settings:
    patch: dict[str, Any] = {
        "gateway_url": "",
        "gateway_profile": "auto",
        "realtime": False,
        "temporal_context": False,
        "l2_base_url": "",
        "grounder_base_url": "",
        "voice_input": "off",
        "memory_enabled": False,
        "record_trajectory": False,
        "takeover_guard": False,
        "focus_guard": False,
        "vision_only": False,
        "policy": "balanced",
        "max_steps": max_steps,
        "step_delay_ms": 40,
        "cursor_speed": 0,
        "stream_actions": True,
    }
    if arm == "baseline_tools":
        patch.update(
            openai_tool_calling=True,
            openai_json_format="pixel",
            openai_hd_points=False,
        )
    elif arm == "normalized":
        patch.update(
            openai_tool_calling=False,
            openai_json_format="json_object",
            openai_hd_points=True,
            system2_verify_done="off",
        )
    elif arm == "normalized_s2":
        patch.update(
            openai_tool_calling=False,
            openai_json_format="json_object",
            openai_hd_points=True,
            system2_verify_done="auto",
        )
    elif arm == "flash":
        patch.update(
            openai_tool_calling=False,
            openai_json_format="flash",
            flash_thinking="auto",
        )
    else:
        raise ValueError(f"Unknown arm: {arm!r}")
    # Preserve API key and endpoint without exposing them in logs.
    s = copy.deepcopy(base)
    s.update(patch)
    s.normalize()
    return s


def _classify_outcome(
    *,
    verified: bool,
    timed_out: bool,
    result: dict[str, Any] | None,
    error_code: str,
) -> str:
    if verified:
        return "verified"
    if timed_out:
        return "timeout"
    if not result:
        return "error"
    status = str(result.get("status") or "")
    stop_reason = str(result.get("stop_reason") or "")
    if status == "done":
        return "false_done"
    if stop_reason == "loop_guard" or error_code == "loop_guard":
        return "loop_guard"
    if status == "error":
        code = error_code.lower()
        if "timeout" in code:
            return "timeout"
        if code in {"invalid", "invalid_action", "malformed_output"}:
            return "invalid"
        if code in {"blocked", "client_obscured", "control_conflict", "task_scope"}:
            return "blocked"
        return "error"
    if status == "stopped":
        return "handoff"
    return "no_effect"


async def _run_one(
    case: LiveCase,
    arm: str,
    base_settings: Settings,
    *,
    trial_index: int,
    max_steps: int,
    timeout_s: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    settings = _settings_for_arm(base_settings, arm, max_steps=max_steps)

    async def serve(_request: web.Request) -> web.Response:
        return web.Response(text=case.html, content_type="text/html", headers={"Cache-Control": "no-store"})

    app = web.Application()
    app.router.add_get("/", serve)

    events: list[dict[str, Any]] = []
    confirm_count = 0
    error_code = ""
    error_message = ""
    first_effect_ms: float | None = None
    usage_cache_hit_tokens = 0
    flash_cache_hit_tokens = 0
    started = 0.0
    timed_out = False
    result: dict[str, Any] | None = None
    verified = False

    async with browser_origin(app) as origin:
        runtime = BrowserRuntime(origin + "/", case.viewport)
        store = Store(":memory:")
        provider = create_provider(settings)
        holder: dict[str, AgentEngine] = {}

        async def broadcaster(ev: dict[str, Any]) -> None:
            nonlocal confirm_count, error_code, error_message, first_effect_ms, usage_cache_hit_tokens, flash_cache_hit_tokens
            events.append(ev)
            ev_type = ev.get("type")
            data = ev.get("data") or {}
            if ev_type == "confirm_request":
                confirm_count += 1
                asyncio.get_running_loop().call_soon(holder["engine"].resolve_confirmation, True)
            elif ev_type == "error":
                error_code = str(data.get("code") or "")
                error_message = str(data.get("message") or "")[:240]
            elif ev_type == "action" and first_effect_ms is None and data.get("ok") is True:
                act = data.get("action") or {}
                if act.get("type") not in _NON_EFFECT_ACTIONS:
                    first_effect_ms = max(1.0, round((time.perf_counter() - started) * 1000.0, 2))
            elif ev_type == "usage":
                hit = data.get("prompt_cache_hit_tokens")
                if type(hit) is int and hit > 0:
                    usage_cache_hit_tokens += hit
            elif ev_type == "flash_turn":
                hit = data.get("prompt_cache_hit_tokens")
                if type(hit) is int and hit > 0:
                    flash_cache_hit_tokens += hit

        try:
            await runtime.start()
            engine = AgentEngine(settings, runtime, store, broadcaster=broadcaster, provider=provider)
            holder["engine"] = engine
            started = time.perf_counter()
            try:
                result = await asyncio.wait_for(engine.run_task(case.task), timeout=timeout_s)
            except asyncio.TimeoutError:
                timed_out = True
                await engine.stop(reason="timeout")
            except Exception as exc:  # noqa: BLE001
                error_code = type(exc).__name__
                error_message = str(exc)[:240]
            elapsed_ms = max(1.0, round((time.perf_counter() - started) * 1000.0, 2))
            try:
                verified = await asyncio.wait_for(case.verify(runtime._page), timeout=3.0)
            except Exception as exc:  # noqa: BLE001
                error_message = f"{error_message} | verify_error={type(exc).__name__}: {exc}".strip(" |")
        finally:
            try:
                await provider.aclose()
            except Exception:  # noqa: BLE001
                pass
            await runtime.aclose()
            store._conn.close()

    if first_effect_ms is not None:
        first_effect_ms = min(first_effect_ms, elapsed_ms)
    prompt_tokens = max(0, int((result or {}).get("input_tokens") or 0))
    completion_tokens = max(0, int((result or {}).get("output_tokens") or 0))
    steps = max(0, int((result or {}).get("steps") or 0))
    cache_hit_tokens = usage_cache_hit_tokens if usage_cache_hit_tokens > 0 else flash_cache_hit_tokens
    cache_hit_tokens = min(cache_hit_tokens, prompt_tokens)
    outcome = _classify_outcome(verified=verified, timed_out=timed_out, result=result, error_code=error_code)

    trial = {
        "condition": "browser_live",
        "case": case.name,
        "trial": trial_index,
        "arm": arm,
        "outcome": outcome,
        "elapsed_ms": elapsed_ms,
        "first_effect_ms": first_effect_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "prompt_cache_hit_tokens": cache_hit_tokens,
        "steps": steps,
    }
    detail = {
        "case": case.name,
        "trial": trial_index,
        "arm": arm,
        "outcome": outcome,
        "verified": verified,
        "status": (result or {}).get("status"),
        "stop_reason": (result or {}).get("stop_reason"),
        "error_code": error_code,
        "error_message": error_message,
        "confirm_count": confirm_count,
        "elapsed_ms": elapsed_ms,
        "first_effect_ms": first_effect_ms,
        "steps": steps,
        "actions": [
            {
                "step": (ev.get("data") or {}).get("step"),
                "type": ((ev.get("data") or {}).get("action") or {}).get("type"),
                "ok": (ev.get("data") or {}).get("ok"),
                "detail": str((ev.get("data") or {}).get("detail") or "")[:120],
            }
            for ev in events
            if ev.get("type") == "action"
        ],
    }
    return trial, detail


async def _run_suite(
    *,
    arms: list[str],
    cases: list[LiveCase],
    trials_per_case: int,
    max_steps: int,
    timeout_s: float,
    baseline: str,
    out_path: Path | None,
) -> dict[str, Any]:
    base_settings = load_settings()
    if not base_settings.effective_api_key:
        raise RuntimeError("No API key found in settings or environment.")
    trials: list[dict[str, Any]] = []
    details: list[dict[str, Any]] = []
    for trial_index in range(trials_per_case):
        for case in cases:
            for arm in arms:
                trial, detail = await _run_one(
                    case,
                    arm,
                    base_settings,
                    trial_index=trial_index,
                    max_steps=max_steps,
                    timeout_s=timeout_s,
                )
                trials.append(trial)
                details.append(detail)
                print(
                    f"[{arm}] {case.name}#{trial_index}: outcome={trial['outcome']} "
                    f"steps={trial['steps']} elapsed={trial['elapsed_ms']:.0f}ms "
                    f"tok={trial['prompt_tokens'] + trial['completion_tokens']}"
                    + (f" err={detail['error_code']}" if detail["error_code"] else ""),
                    flush=True,
                )
    report = compare_pareto(trials, baseline=baseline)
    markdown = format_markdown(report)
    payload = {
        "model": base_settings.effective_model,
        "base_url": base_settings.effective_base_url,
        "arms": arms,
        "cases": [c.name for c in cases],
        "trials": trials,
        "details": details,
        "report": report,
        "markdown": markdown,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Confirm live API requests against configured endpoint.")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--cases", nargs="+", choices=[c.name for c in CASES], default=[c.name for c in CASES])
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--timeout", type=float, default=90.0)
    parser.add_argument("--baseline", default="baseline_tools")
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if not args.live:
        parser.error("Refusing to make API calls without --live.")
    selected = [c for c in CASES if c.name in set(args.cases)]
    payload = asyncio.run(
        _run_suite(
            arms=list(args.arms),
            cases=selected,
            trials_per_case=max(1, args.trials),
            max_steps=max(1, args.max_steps),
            timeout_s=max(10.0, args.timeout),
            baseline=args.baseline,
            out_path=args.out,
        )
    )
    print("\n" + payload["markdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
