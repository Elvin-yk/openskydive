#!/usr/bin/env python3
"""Local same-origin interactive web arena for Linux Browser CUA live testing."""

from __future__ import annotations

import argparse
import asyncio
import sys

from aiohttp import web

from experiments.whitebox.browser_cua_tasks import (
    HTML_CLICK_SUBMIT,
    HTML_DELAYED_WAIT,
    HTML_DENSE_TOOLBAR,
    HTML_DYNAMIC_TRACK,
    HTML_TWO_STEP_MODAL,
)

INDEX_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>White-Box Linux CUA Arena</title>
<style>
  body { margin: 0; font-family: system-ui, sans-serif; background: #0f172a; color: #f8fafc; padding: 36px 48px; }
  h1 { margin: 0 0 8px 0; font-size: 28px; }
  p { color: #94a3b8; margin: 0 0 28px 0; }
  .grid { display: grid; grid-template-columns: repeat(2, minmax(260px, 1fr)); gap: 18px; max-width: 900px; }
  a.card { display: block; padding: 20px; border-radius: 12px; background: #1e293b; border: 1px solid #334155;
           color: #f8fafc; text-decoration: none; transition: border-color 0.15s; }
  a.card:hover { border-color: #38bdf8; }
  .tag { display: inline-block; font-size: 12px; padding: 3px 8px; border-radius: 999px; background: #0ea5e9; color: #082f49; font-weight: 700; margin-bottom: 8px; }
  .title { font-size: 18px; font-weight: 700; margin-bottom: 6px; }
  .desc { font-size: 13px; color: #cbd5e1; line-height: 1.45; }
</style></head>
<body>
  <h1>OpenSkydive White-Box HybridKV · Linux Browser CUA Arena</h1>
  <p>Pure-pixel, zero-DOM, same-origin test apps served on boden-4090-single and driven by remote A100 Qwen3.5 HybridCache.</p>
  <div class="grid">
    <a class="card" href="/two_step_modal">
      <div class="tag">Multi-Step Memory</div>
      <div class="title">1. Two-Step Settings Modal</div>
      <div class="desc">Click "打开设置", then click "确认保存" in the newly opened modal. Tests cross-frame HybridCache memory.</div>
    </a>
    <a class="card" href="/delayed_wait">
      <div class="tag">&lt;SILENT&gt; Early Exit</div>
      <div class="title">2. Delayed Button Wait</div>
      <div class="desc">Wait while loading (~800ms), then click "Continue" immediately once visible. Tests 0-token Wait early exit.</div>
    </a>
    <a class="card" href="/dense_toolbar">
      <div class="tag">High-Res Inspect</div>
      <div class="title">3. Dense 16-Icon Toolbar</div>
      <div class="desc">Click the tiny orange "CSV" button among 16 tightly packed icons. Tests entropy-triggered 262K→1M inspect.</div>
    </a>
    <a class="card" href="/dynamic_track">
      <div class="tag">Closed-Loop Tracking</div>
      <div class="title">4. Dynamic Moving Target (5x)</div>
      <div class="desc">Click the moving red TARGET button 5 consecutive times as it teleports across the canvas.</div>
    </a>
    <a class="card" href="/click_submit">
      <div class="tag">Baseline Grounding</div>
      <div class="title">5. Single-Step Publish Form</div>
      <div class="desc">Click the blue "发布" button in the top-right form panel without hitting Cancel or Draft.</div>
    </a>
  </div>
</body></html>
"""


def create_arena_app() -> web.Application:
    app = web.Application()
    routes = {
        "/": INDEX_HTML,
        "/click_submit": HTML_CLICK_SUBMIT,
        "/two_step_modal": HTML_TWO_STEP_MODAL,
        "/dynamic_track": HTML_DYNAMIC_TRACK,
        "/dense_toolbar": HTML_DENSE_TOOLBAR,
        "/delayed_wait": HTML_DELAYED_WAIT,
    }
    for path, html in routes.items():
        async def _handler(_req: web.Request, body: str = html) -> web.Response:
            return web.Response(text=body, content_type="text/html")
        app.router.add_get(path, _handler)
    return app


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8788)
    args = ap.parse_args()
    web.run_app(create_arena_app(), host=args.host, port=args.port, print=None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
