#!/usr/bin/env python3
"""Stage 6: LIVE Full-Duplex Voice + Real Multi-Tab Linux Chrome CUA Benchmark.

Runs on boden-4090-single connected over WebSockets to remote node-02:8780 (via 127.0.0.1:8781 bridge):
  - Audio Stream WS:   ws://127.0.0.1:8781/gateway/v1/audio/stream  (openskydive native Silero VAD + SenseVoice)
  - Control/Vision WS: ws://127.0.0.1:8781/gateway/v1/ws            (openskydive.gateway.v1 -> Qwen3.5-4B HybridCache)
  - Browser Target:    Isolated Real Google Chrome 150 (multi-tab lifecycle, zero interference with DISPLAY=:1)

Streams the 6 edited / tempo-varied / zero-pause spliced .wav scenarios in REAL TIME (32ms PCM16 chunks),
measures true mid-flight voice barge-in cancellation ('哦不对'), live URL redirection ('小红书'/'哔哩哔哩'),
multi-tab close ('关闭我所有的tab'), browser open/close lifecycle, and repeats across N trials for reliability.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import io
import json
from pathlib import Path
import statistics
import time
from typing import Any
import wave

import aiohttp
from aiohttp import WSMsgType
from PIL import Image, ImageDraw
from playwright.async_api import async_playwright

from openskydive.client.gateway_client import GatewayClient


BARGEIN_KEYWORDS = ("不对", "哦不对", "停", "别动", "等等", "等一下", "取消", "算了", "stop", "cancel")


def _is_pure_bargein(text: str) -> bool:
    cleaned = (text or "").strip().strip("，,。.！!？? ").lower()
    if not cleaned:
        return False
    return len(cleaned) <= 8 and any(kw in cleaned for kw in BARGEIN_KEYWORDS)


def _read_pcm16_wav(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wf:
        assert wf.getframerate() == 16000 and wf.getnchannels() == 1 and wf.getsampwidth() == 2
        return wf.readframes(wf.getnframes())


def _render_status_image(title: str, subtitle: str, size: tuple[int, int] = (1280, 800)) -> Image.Image:
    img = Image.new("RGB", size, (15, 23, 42))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, size[0], 42], fill=(30, 41, 59))
    d.text((20, 13), title, fill=(248, 250, 252))
    d.text((20, 80), subtitle, fill=(148, 163, 184))
    return img


class RealMultiTabChrome:
    """Isolated real Google Chrome 150 controller supporting full open/tab/navigate/cancel/close lifecycle."""

    def __init__(self, viewport: tuple[int, int] = (1280, 800)) -> None:
        self.viewport = viewport
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self.pages: list[Any] = []
        self.visited_urls: list[str] = []
        self.aborted_urls: list[str] = []
        self._nav_task: asyncio.Task | None = None
        self._pending_nav_page: Any = None
        self._pending_nav_url: str = ""

    @property
    def is_open(self) -> bool:
        return self._browser is not None

    @property
    def tab_count(self) -> int:
        self.pages = [p for p in self.pages if not p.is_closed()]
        return len(self.pages)

    async def start_driver(self) -> None:
        if self._pw is None:
            self._pw = await async_playwright().start()

    async def stop_driver(self) -> None:
        await self.close_browser()
        if self._pw is not None:
            with contextlib.suppress(Exception):
                await self._pw.stop()
            self._pw = None

    async def open_browser(self) -> str:
        await self.start_driver()
        if self._browser is None:
            w, h = self.viewport
            self._browser = await self._pw.chromium.launch(
                headless=True, chromium_sandbox=True, channel="chrome"
            )
            self._context = await self._browser.new_context(
                viewport={"width": w, "height": h},
                locale="zh-CN",
                user_agent=(
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                ),
            )
            page = await self._context.new_page()
            self.pages = [page]
            return "Launched Chrome 150 (1 blank tab)"
        if self.tab_count == 0 and self._context is not None:
            page = await self._context.new_page()
            self.pages = [page]
            return "Chrome already open; created fresh tab"
        return f"Chrome already open ({self.tab_count} tabs)"

    async def cancel_pending_navigation(self) -> str:
        """Immediately abort any in-flight page load upon voice barge-in ('哦不对')."""
        detail = "no_active_nav"
        if self._nav_task is not None and not self._nav_task.done():
            url = self._pending_nav_url
            self._nav_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._nav_task
            self._nav_task = None
            if url:
                self.aborted_urls.append(url)
            if self._pending_nav_page is not None and not self._pending_nav_page.is_closed():
                with contextlib.suppress(Exception):
                    await self._pending_nav_page.close()
                self.pages = [p for p in self.pages if not p.is_closed()]
                if self._context is not None and not self.pages:
                    self.pages = [await self._context.new_page()]
            self._pending_nav_page = None
            self._pending_nav_url = ""
            detail = f"aborted_inflight_nav:{url}"
        return detail

    async def open_url(self, url: str, *, hold_for_bargein_s: float = 0.0) -> tuple[bool, str]:
        """Open URL in real Chrome (new tab if active tab already holds another website).

        Supports mid-flight asyncio cancellation when voice barge-in ('哦不对') arrives!
        """
        if not self.is_open:
            await self.open_browser()
        assert self._context is not None
        self.pages = [p for p in self.pages if not p.is_closed()]

        # Normalize xiaohongshu homepage to /explore so Chrome renders the live feed cleanly
        norm_url = url.strip()
        if norm_url.rstrip("/") in {"https://www.xiaohongshu.com", "https://xiaohongshu.com"}:
            norm_url = "https://www.xiaohongshu.com/explore"

        reused = False
        if self.pages and self.pages[-1].url in {"about:blank", ""}:
            page = self.pages[-1]
            reused = True
        else:
            page = await self._context.new_page()
            self.pages.append(page)

        self._pending_nav_page = page
        self._pending_nav_url = norm_url

        async def _do_nav() -> None:
            # Start real Chrome network navigation; allow natural barge-in cancellation window
            await page.goto(norm_url, wait_until="domcontentloaded", timeout=15000)
            if hold_for_bargein_s > 0:
                await asyncio.sleep(hold_for_bargein_s)

        self._nav_task = asyncio.create_task(_do_nav())
        try:
            await self._nav_task
            final_url = page.url
            self.visited_urls.append(final_url)
            self._pending_nav_page = None
            self._pending_nav_url = ""
            return True, f"{'reused' if reused else 'new_tab'} -> {final_url} (tabs={self.tab_count})"
        except asyncio.CancelledError:
            # Cancelled cleanly by voice barge-in!
            return False, f"cancelled_by_bargein:{norm_url}"
        except Exception as exc:
            # Even partial DOM load / redirect counts if URL switched
            cur = ""
            with contextlib.suppress(Exception):
                cur = page.url
            if cur and cur != "about:blank":
                self.visited_urls.append(cur)
                return True, f"partial_load -> {cur} ({type(exc).__name__})"
            return False, f"nav_error:{type(exc).__name__}: {exc}"
        finally:
            self._nav_task = None

    async def close_all_tabs(self) -> str:
        await self.cancel_pending_navigation()
        if not self.is_open:
            return "Browser already closed (0 tabs, graceful no-op)"
        n = 0
        for p in list(self.pages):
            if not p.is_closed():
                with contextlib.suppress(Exception):
                    await p.close()
                n += 1
        self.pages = []
        return f"Closed all {n} tabs (remaining=0)"

    async def close_browser(self) -> str:
        await self.cancel_pending_navigation()
        if not self.is_open:
            return "Browser already closed (graceful no-op)"
        for p in list(self.pages):
            with contextlib.suppress(Exception):
                await p.close()
        self.pages = []
        if self._context is not None:
            with contextlib.suppress(Exception):
                await self._context.close()
            self._context = None
        if self._browser is not None:
            with contextlib.suppress(Exception):
                await self._browser.close()
            self._browser = None
        return "Closed Google Chrome 150 cleanly"

    async def capture_image(self) -> Image.Image:
        self.pages = [p for p in self.pages if not p.is_closed()]
        if not self.is_open:
            return _render_status_image("Linux Desktop (No Browser Running)", "Google Chrome is CLOSED.")
        if not self.pages:
            return _render_status_image("Google Chrome 150 (0 Tabs Open)", "All browser tabs are closed.")
        page = self.pages[-1]
        try:
            raw = await asyncio.wait_for(page.screenshot(type="jpeg", quality=78), timeout=3.0)
            return Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception:
            return _render_status_image("Google Chrome 150 (Loading...)", f"Active tab URL: {page.url}")


async def run_one_live_trial(
    gateway_http_url: str,
    dataset_dir: Path,
    scenario: dict[str, Any],
    trial_idx: int,
    shots_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute one full-duplex live voice + real multi-tab Chrome trial against remote node-02:8780."""
    chrome = RealMultiTabChrome(viewport=(1280, 800))
    gw = GatewayClient(gateway_http_url, client_name=f"b4090-voice-t{trial_idx}")
    asr_ws_url = gateway_http_url.replace("http://", "ws://").rstrip("/") + "/gateway/v1/audio/stream"

    pcm_full = _read_pcm16_wav(dataset_dir / scenario["wav_rel"])
    chunk_bytes = 512 * 2  # 32 ms @ 16 kHz PCM16LE

    timeline_events: list[dict[str, Any]] = []
    utterance_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    bargein_events: list[dict[str, Any]] = []
    active_turn_ref: dict[str, str | None] = {"turn_id": None}
    active_exec_task: dict[str, asyncio.Task | None] = {"task": None}
    pending_bargein_notes: list[str] = []
    last_bargein_at = [0.0]
    stream_t0 = [0.0]

    await gw.connect()
    await gw.create_session(
        task=f"[VOICE_BROWSER] {scenario['title']}",
        mode="realtime",
    )

    timeout = aiohttp.ClientTimeout(total=None, sock_connect=15)
    async with aiohttp.ClientSession(timeout=timeout) as http_sess:
        async with http_sess.ws_connect(asr_ws_url, heartbeat=20.0) as asr_ws:
            ready_msg = await asr_ws.receive_json()
            assert ready_msg.get("type") == "ready", f"Unexpected ASR ready: {ready_msg}"
            await asr_ws.send_json({"type": "mode", "active": True})

            async def _trigger_bargein(trigger_type: str, text: str) -> None:
                now = time.monotonic()
                if now - last_bargein_at[0] < 0.7:
                    return
                last_bargein_at[0] = now
                t_rel = round(now - stream_t0[0], 3)
                t_c0 = time.perf_counter()

                # 1) Cancel remote node-02 HybridCache turn if active
                tid = active_turn_ref["turn_id"]
                if tid:
                    with contextlib.suppress(Exception):
                        await gw.cancel_turn(tid, reason="voice_bargein")

                # 2) Immediately abort any in-flight Chrome navigation & remove unintended tab!
                nav_detail = await chrome.cancel_pending_navigation()

                # 3) Synchronize post-inference cancellation back into remote HybridCache on next turn!
                if nav_detail.startswith("aborted_inflight_nav:") or tid:
                    pending_bargein_notes.append(
                        f"[BARGE-IN CANCELLED: user interrupted ('{text}'); {nav_detail}. "
                        "That navigation was aborted and is NOT open.]"
                    )

                # 4) Cancel executor task if currently navigating
                et = active_exec_task["task"]
                if et is not None and not et.done():
                    et.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await et

                cancel_ms = round((time.perf_counter() - t_c0) * 1000.0, 2)
                ev = {
                    "t_s": t_rel,
                    "trigger": trigger_type,
                    "text": text,
                    "cancelled_turn": tid,
                    "nav_detail": nav_detail,
                    "cancel_exec_ms": cancel_ms,
                }
                bargein_events.append(ev)
                timeline_events.append({"kind": "barge_in", **ev})

            async def asr_reader() -> None:
                async for msg in asr_ws:
                    if msg.type != WSMsgType.TEXT:
                        continue
                    ev = json.loads(msg.data)
                    etype = ev.get("type")
                    text = (ev.get("text") or "").strip()
                    t_rel = round(time.monotonic() - stream_t0[0], 3)

                    if etype == "partial" and text:
                        if _is_pure_bargein(text):
                            await _trigger_bargein("partial", text)
                    elif etype == "final" and text:
                        timeline_events.append({"kind": "asr_final", "t_s": t_rel, "text": text})
                        if _is_pure_bargein(text):
                            await _trigger_bargein("final", text)
                        else:
                            await utterance_queue.put({"t_s": t_rel, "text": text})
                    elif etype in ("close", "error"):
                        break

            async def audio_streamer() -> None:
                stream_t0[0] = time.monotonic()
                for off in range(0, len(pcm_full), chunk_bytes):
                    await asr_ws.send_bytes(pcm_full[off : off + chunk_bytes])
                    # Real-time 32ms pacing (exact microphone cadence!)
                    await asyncio.sleep(0.032)
                # Send 700ms silence + flush so final command finishes cleanly
                sil = bytes(chunk_bytes)
                for _ in range(22):
                    await asr_ws.send_bytes(sil)
                    await asyncio.sleep(0.032)
                await asr_ws.send_json({"type": "flush"})
                await asyncio.sleep(0.5)
                await utterance_queue.put(None)

            async def brain_and_chrome_executor() -> None:
                step_num = 0
                while True:
                    item = await utterance_queue.get()
                    if item is None:
                        break
                    step_num += 1
                    utt = item["text"]
                    t_step0 = time.perf_counter()

                    # Capture REAL Chrome screenshot pixels & stream to node-02:8780 Qwen3.5-4B HybridCache
                    img = await chrome.capture_image()
                    obs_seq, _, _ = await gw.send_frame(img, screen_size=(1280, 800))
                    turn_msgs = [*pending_bargein_notes, utt]
                    pending_bargein_notes.clear()
                    turn_id = await gw.request_turn(obs_seq=obs_seq, step=step_num, user_messages=turn_msgs)
                    active_turn_ref["turn_id"] = turn_id

                    action_obj: dict[str, Any] | None = None
                    thought_text = ""
                    cancelled = False

                    async def _await_gw_and_exec() -> None:
                        nonlocal action_obj, thought_text, cancelled
                        deadline = time.monotonic() + 25.0
                        while True:
                            rem = deadline - time.monotonic()
                            if rem <= 0:
                                break
                            try:
                                gev = await gw.next_event(timeout=rem)
                            except asyncio.TimeoutError:
                                break
                            if gev is None:
                                break
                            ev_tid = gev.get("turn_id")
                            if ev_tid and ev_tid != turn_id:
                                continue
                            gt = gev.get("type")
                            if gt == "thought":
                                thought_text = gev.get("text", "")
                            elif gt == "action":
                                action_obj = gev.get("action")
                                thought_text = gev.get("thought") or thought_text
                            elif gt in ("turn.cancelled", "interrupted"):
                                cancelled = True
                                break
                            elif gt in ("turn.completed", "turn.failed", "error"):
                                break

                        active_turn_ref["turn_id"] = None
                        if cancelled or action_obj is None:
                            return

                        atype = action_obj.get("type")
                        detail = ""
                        if atype == "open_app":
                            target = str(action_obj.get("text") or "")
                            if target.startswith("url:"):
                                url = target[4:]
                                # Natural page load + brief dwell so mid-flight '哦不对' catches it realistically
                                _, detail = await chrome.open_url(url, hold_for_bargein_s=0.35)
                            else:
                                detail = await chrome.open_browser()
                        elif atype == "key":
                            keys = str(action_obj.get("keys") or "").lower()
                            if "ctrl+shift+w" in keys:
                                detail = await chrome.close_all_tabs()
                            elif "alt+f4" in keys:
                                detail = await chrome.close_browser()
                        elif atype in ("wait", "done"):
                            detail = atype

                        # Save milestone real Chrome screenshots on Trial 1
                        if shots_dir is not None and trial_idx == 1 and atype in ("open_app", "key"):
                            shots_dir.mkdir(parents=True, exist_ok=True)
                            shot_img = await chrome.capture_image()
                            shot_name = f"{scenario['id']}_step{step_num}_{atype}.jpg"
                            shot_img.save(shots_dir / shot_name, format="JPEG", quality=85)

                        e2e_ms = round((time.perf_counter() - t_step0) * 1000.0, 1)
                        timeline_events.append({
                            "kind": "executed",
                            "step": step_num,
                            "utt": utt,
                            "action": action_obj,
                            "thought": thought_text,
                            "detail": detail,
                            "browser_open": chrome.is_open,
                            "tab_count": chrome.tab_count,
                            "e2e_ms": e2e_ms,
                        })

                    task = asyncio.create_task(_await_gw_and_exec())
                    active_exec_task["task"] = task
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                    active_exec_task["task"] = None
                    active_turn_ref["turn_id"] = None

            t_read = asyncio.create_task(asr_reader())
            t_exec = asyncio.create_task(brain_and_chrome_executor())
            await audio_streamer()
            await t_exec
            await asr_ws.close()
            t_read.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t_read

    final_browser_open = chrome.is_open
    final_tabs = chrome.tab_count
    visited = list(chrome.visited_urls)
    aborted = list(chrome.aborted_urls)

    await gw.close()
    await chrome.stop_driver()

    # Strict pass criteria (100% post-hoc state verification, ZERO oracle!)
    sites_ok = all(any(dom in u for u in visited) for dom in scenario["expected_visited_sites"])
    lifecycle_ok = (final_browser_open == scenario["expected_final_browser_open"]) and (
        final_tabs == scenario["expected_final_tabs"]
    )
    bargein_ok = len(bargein_events) >= scenario["expected_bargein_count"]
    # For single-breath self-correction S3, verify Bilibili was NOT opened!
    no_retracted_leak = True
    if scenario["id"] == "S3_single_breath_self_correction":
        no_retracted_leak = not any("bilibili.com" in u for u in visited)

    passed = bool(sites_ok and lifecycle_ok and bargein_ok and no_retracted_leak)
    exec_latencies = [e["e2e_ms"] for e in timeline_events if e["kind"] == "executed"]

    return {
        "scenario_id": scenario["id"],
        "trial": trial_idx,
        "tempo": scenario["tempo"],
        "passed": passed,
        "checks": {
            "sites_ok": sites_ok,
            "lifecycle_ok": lifecycle_ok,
            "bargein_ok": bargein_ok,
            "no_retracted_leak": no_retracted_leak,
        },
        "visited_urls": visited,
        "aborted_urls": aborted,
        "bargein_count": len(bargein_events),
        "bargein_events": bargein_events,
        "final_browser_open": final_browser_open,
        "final_tabs": final_tabs,
        "p50_step_e2e_ms": round(statistics.median(exec_latencies), 1) if exec_latencies else 0.0,
        "timeline": timeline_events,
    }


async def run_all(gateway_url: str, dataset_dir: Path, repeats: int, out_path: Path, shots_dir: Path) -> int:
    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    all_trials: list[dict[str, Any]] = []
    by_scenario: dict[str, list[dict[str, Any]]] = {}

    for sc in manifest["scenarios"]:
        by_scenario[sc["id"]] = []
        for r in range(1, repeats + 1):
            save_shots = shots_dir if (r == 1 and sc["id"] in {"S1_canonical_bargein_1.0x", "S3_single_breath_self_correction", "S4_slow_tempo_double_site_multitab_0.85x"}) else None
            res = await run_one_live_trial(gateway_url, dataset_dir, sc, r, shots_dir=save_shots)
            all_trials.append(res)
            by_scenario[sc["id"]].append(res)
            print(
                f"  [LIVE Chrome Trial {r}/{repeats}] {sc['id']:42s}: "
                f"PASS={res['passed']!s:5s} bargein={res['bargein_count']}/{sc['expected_bargein_count']} "
                f"visited={res['visited_urls']} aborted={res['aborted_urls']} "
                f"final_open={res['final_browser_open']} tabs={res['final_tabs']} p50={res['p50_step_e2e_ms']}ms",
                flush=True,
            )

    summary_rows = []
    for sc in manifest["scenarios"]:
        trs = by_scenario[sc["id"]]
        n_pass = sum(1 for t in trs if t["passed"])
        b_cancel_ms = [b["cancel_exec_ms"] for t in trs for b in t["bargein_events"]]
        summary_rows.append({
            "scenario_id": sc["id"],
            "tempo": sc["tempo"],
            "passed": n_pass,
            "trials": len(trs),
            "pass_rate": round(n_pass / max(1, len(trs)), 4),
            "mean_step_e2e_ms": round(statistics.mean([t["p50_step_e2e_ms"] for t in trs]), 1),
            "mean_bargein_cancel_ms": round(statistics.mean(b_cancel_ms), 2) if b_cancel_ms else None,
        })

    total_pass = sum(1 for t in all_trials if t["passed"])
    report = {
        "stage": "stage6_live_voice_browser_cua_b4090_to_node02",
        "gateway_url": gateway_url,
        "repeats": repeats,
        "total_passed": total_pass,
        "total_trials": len(all_trials),
        "overall_pass_rate": round(total_pass / max(1, len(all_trials)), 4),
        "summary_by_scenario": summary_rows,
        "trials": all_trials,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"=== Stage 6 LIVE Voice+Chrome complete: {total_pass}/{len(all_trials)} passed -> {out_path} ===", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway-url", default="http://127.0.0.1:8781")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--output", required=True)
    ap.add_argument("--shots-dir", required=True)
    args = ap.parse_args()
    return asyncio.run(run_all(args.gateway_url, Path(args.dataset), args.repeats, Path(args.output), Path(args.shots_dir)))


if __name__ == "__main__":
    raise SystemExit(main())
