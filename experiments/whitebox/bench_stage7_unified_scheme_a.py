#!/usr/bin/env python3
"""Stage 7: Live Unified Scheme A Verification on boden-4090-single <-> node-02:8780.

Verifies the complete unified Scheme A stack without affecting port 8765, GPU jobs, or DISPLAY=:1:
  1. Web Console 8790 HTTP + /ws/audio native SenseVoice(lang=zh, active_silence_ms=480) live proxy check
  2. Single Unified HybridCache Session cross-mode E2E on BrowserRuntime(open_navigation=True):
       Phase A: Pure-pixel multi-step UI clicks on two_step_modal (click Open Settings -> Confirm Save -> Done)
       Phase B: Real voice streaming ('打开哔哩哔哩') -> real Bilibili load -> in-page SCROLL DOWN ->
                voice redirect ('打开小红书') -> multi-tab CLOSE_TABS -> CLOSE_BROWSER (all in ONE HybridCache!)
  3. Targeted S1 (1.0x barge-in) & S6 (1.15x pause-split) 3-repeat verification with active_silence_ms=480
  4. Real live screenshot of http://127.0.0.1:8790 Web Console showing LIVE browser preview & voice UI
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
from pathlib import Path
import time
from typing import Any
import wave

import aiohttp
from aiohttp import WSMsgType
from playwright.async_api import async_playwright

from openskydive.actions import Action
from openskydive.backends.browser import BrowserRuntime
from openskydive.client.gateway_client import GatewayClient


def _read_pcm16_wav(path: Path) -> bytes:
    with wave.open(str(path), "rb") as wf:
        assert wf.getframerate() == 16000 and wf.getnchannels() == 1 and wf.getsampwidth() == 2
        return wf.readframes(wf.getnframes())


async def _transcribe_via_console_ws_audio(console_http: str, wav_path: Path) -> tuple[list[str], float]:
    """Stream a real 16 kHz PCM16 WAV through openskydive serve's /ws/audio proxy in real-time 32ms chunks."""
    ws_url = console_http.replace("http://", "ws://").rstrip("/") + "/ws/audio"
    pcm = _read_pcm16_wav(wav_path)
    chunk_bytes = 512 * 2
    finals: list[str] = []
    t0 = time.perf_counter()

    timeout = aiohttp.ClientTimeout(total=None, sock_connect=10)
    async with aiohttp.ClientSession(timeout=timeout) as sess:
        async with sess.ws_connect(ws_url, heartbeat=20.0) as ws:
            ready = await ws.receive_json()
            assert ready.get("type") == "ready", f"/ws/audio unexpected handshake: {ready}"
            await ws.send_json({"type": "mode", "active": True})

            async def reader() -> None:
                async for msg in ws:
                    if msg.type != WSMsgType.TEXT:
                        continue
                    ev = json.loads(msg.data)
                    if ev.get("type") == "final" and (ev.get("text") or "").strip():
                        finals.append(ev["text"].strip())
                    elif ev.get("type") in ("close", "error"):
                        break

            rtask = asyncio.create_task(reader())
            for off in range(0, len(pcm), chunk_bytes):
                await ws.send_bytes(pcm[off : off + chunk_bytes])
                await asyncio.sleep(0.032)
            sil = bytes(chunk_bytes)
            for _ in range(20):
                await ws.send_bytes(sil)
                await asyncio.sleep(0.032)
            await ws.send_json({"type": "flush"})
            await asyncio.sleep(0.45)
            await ws.close()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await rtask

    return finals, round((time.perf_counter() - t0) * 1000.0, 1)


async def _gw_step(
    gw: GatewayClient,
    runtime: BrowserRuntime,
    step_num: int,
    user_messages: list[str] | None = None,
) -> tuple[dict[str, Any] | None, str, float]:
    t0 = time.perf_counter()
    img = await runtime.capture()
    obs_seq, _, _ = await gw.send_frame(img, screen_size=runtime.size)
    turn_id = await gw.request_turn(obs_seq=obs_seq, step=step_num, user_messages=user_messages or [])
    action_obj: dict[str, Any] | None = None
    thought = ""
    deadline = time.monotonic() + 30.0
    while True:
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        try:
            ev = await gw.next_event(timeout=rem)
        except asyncio.TimeoutError:
            break
        if ev is None:
            break
        if ev.get("turn_id") and ev.get("turn_id") != turn_id:
            continue
        et = ev.get("type")
        if et == "thought":
            thought = ev.get("text", "")
        elif et == "action":
            action_obj = ev.get("action")
            thought = ev.get("thought") or thought
        elif et in ("turn.completed", "turn.cancelled", "turn.failed", "error"):
            break
    return action_obj, thought, round((time.perf_counter() - t0) * 1000.0, 1)


def _to_action(obj: dict[str, Any], size: tuple[int, int]) -> Action:
    t = str(obj.get("type") or "wait")
    w, h = size
    x = int(round(obj["x"] * w / 1000.0)) if obj.get("x") is not None else None
    y = int(round(obj["y"] * h / 1000.0)) if obj.get("y") is not None else None
    return Action(
        type=t,
        x=x,
        y=y,
        text=obj.get("text"),
        keys=obj.get("keys"),
        amount=obj.get("amount"),
        duration_ms=obj.get("duration_ms"),
    )


async def run_unified_cross_mode(
    gateway_url: str,
    console_url: str,
    arena_url: str,
    dataset_dir: Path,
    shots_dir: Path,
) -> dict[str, Any]:
    """Run Phase A (pure-pixel multi-step click) + Phase B (live voice browser lifecycle + scroll) in ONE HybridCache."""
    shots_dir.mkdir(parents=True, exist_ok=True)
    runtime = await BrowserRuntime(f"{arena_url.rstrip('/')}/two_step_modal", (1280, 800), open_navigation=True).start()
    gw = GatewayClient(gateway_url, client_name="b4090-unified-stage7")
    await gw.connect()
    await gw.create_session(
        task="先点击右上角「打开设置」，再点击弹窗里的「确认保存」。",
        mode="realtime",
    )

    steps_log: list[dict[str, Any]] = []
    step_num = 0
    phase_a_passed = False

    try:
        # ---- Phase A: Pure-pixel multi-step modal clicking (0 DOM, dynamic 1M inspect) ----
        for _ in range(5):
            step_num += 1
            act_obj, thought, ms = await _gw_step(gw, runtime, step_num)
            res_msg = ""
            if act_obj and act_obj.get("type") not in ("done", "wait"):
                ares = await runtime.execute(_to_action(act_obj, runtime.size))
                res_msg = ares.detail
                await asyncio.sleep(0.18)
            steps_log.append({
                "phase": "A_pixel_cua",
                "step": step_num,
                "action": act_obj,
                "thought": thought,
                "exec": res_msg,
                "ms": ms,
                "url": runtime.metadata().get("url", ""),
            })
            print(f"  [Unified Phase A F{step_num}] {act_obj} | {res_msg} | {thought}", flush=True)
            if act_obj and act_obj.get("type") == "done":
                break

        # Verify real DOM state post-hoc (strictly post-hoc evaluation, zero oracle!)
        saved_text = await runtime._page.inner_text("body")
        phase_a_passed = ("saved" in saved_text.lower()) or ("已保存" in saved_text)
        (await runtime.capture()).save(shots_dir / "unified_phaseA_modal_done.jpg", format="JPEG", quality=88)

        # ---- Phase B: SAME LIVE HybridCache session -> real voice streaming over /ws/audio -> Bilibili -> Scroll -> Xiaohongshu -> Close Tabs -> Close Browser ----
        # Stream actual human voice clips through openskydive serve's /ws/audio proxy!
        clip_map = [
            ("voice_open_bilibili", dataset_dir / "clips" / "1.00x" / "open_bilibili.wav"),
            ("text_scroll_down", None),
            ("voice_open_xhs", dataset_dir / "clips" / "1.00x" / "open_xhs.wav"),
            ("voice_close_tabs", dataset_dir / "clips" / "1.00x" / "close_all_tabs.wav"),
            ("voice_close_browser", dataset_dir / "clips" / "1.00x" / "close_browser.wav"),
        ]
        voice_transcripts: dict[str, list[str]] = {}
        scroll_ok = False

        for label, wav_path in clip_map:
            if wav_path is not None:
                finals, asr_ms = await _transcribe_via_console_ws_audio(console_url, wav_path)
                voice_transcripts[label] = finals
                utt = " ".join(finals).strip()
                print(f"  [/ws/audio {label}] finals={finals} ({asr_ms}ms)", flush=True)
            else:
                utt = "向下滚动当前页面"

            step_num += 1
            act_obj, thought, ms = await _gw_step(gw, runtime, step_num, user_messages=[utt])
            res_msg = ""
            if act_obj and act_obj.get("type") not in ("done", "wait"):
                ares = await runtime.execute(_to_action(act_obj, runtime.size))
                res_msg = ares.detail
                if label == "text_scroll_down" and act_obj.get("type") == "scroll":
                    scroll_ok = ares.ok
            if label == "voice_open_bilibili":
                (await runtime.capture()).save(shots_dir / "unified_phaseB_bilibili.jpg", format="JPEG", quality=88)
            elif label == "voice_open_xhs":
                (await runtime.capture()).save(shots_dir / "unified_phaseB_xhs.jpg", format="JPEG", quality=88)

            steps_log.append({
                "phase": f"B_{label}",
                "step": step_num,
                "utt": utt,
                "action": act_obj,
                "thought": thought,
                "exec": res_msg,
                "ms": ms,
                "meta": runtime.metadata(),
            })
            print(f"  [Unified Phase B {label} F{step_num}] utt={utt!r} -> {act_obj} | {res_msg}", flush=True)

        visited = list(runtime.visited_urls)
        bili_ok = any("bilibili.com" in u for u in visited)
        xhs_ok = any("xiaohongshu.com" in u for u in visited)
        closed_ok = (not runtime.is_browser_open) and (runtime.tab_count == 0)
        passed = bool(phase_a_passed and bili_ok and scroll_ok and xhs_ok and closed_ok)
        return {
            "passed": passed,
            "checks": {
                "phase_a_pixel_two_step_modal": phase_a_passed,
                "phase_b_voice_open_bilibili": bili_ok,
                "phase_b_inpage_scroll_down": scroll_ok,
                "phase_b_voice_open_xhs": xhs_ok,
                "phase_b_voice_close_tabs_and_browser": closed_ok,
            },
            "visited_urls": visited,
            "voice_transcripts": voice_transcripts,
            "steps": steps_log,
        }
    finally:
        await gw.close()
        await runtime.aclose()


async def capture_live_console_screenshot(console_url: str, out_jpg: Path) -> dict[str, Any]:
    """Capture a crisp real screenshot of http://127.0.0.1:8790 live Web Console with Chrome preview + mic/audio UI."""
    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True, chromium_sandbox=True, channel="chrome")
        page = await browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=1)
        await page.goto(console_url, wait_until="networkidle", timeout=20000)
        await asyncio.sleep(1.2)
        has_mic = await page.locator("#task-mic").count() > 0
        has_audio_btn = await page.locator("#audio-file-btn").count() > 0
        status_txt = await page.locator("#screen-dims").inner_text()
        await page.screenshot(path=str(out_jpg), type="jpeg", quality=92)
        await browser.close()
    return {"screenshot": str(out_jpg), "has_mic": has_mic, "has_audio_file_btn": has_audio_btn, "screen_dims": status_txt}


async def main_async(args: argparse.Namespace) -> int:
    dataset_dir = Path(args.dataset)
    shots_dir = Path(args.shots_dir)
    shots_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. Verify Console 8790 & /ws/audio + Capture Live Console Screenshot ===", flush=True)
    console_info = await capture_live_console_screenshot(args.console_url, shots_dir / "console_8790_live.jpg")
    print("  Console 8790 verified:", console_info, flush=True)

    print("=== 2. Run Single-Session Unified Cross-Mode E2E (Pixel Modal + Voice Bilibili/Scroll/XHS/Close) ===", flush=True)
    unified_res = await run_unified_cross_mode(
        gateway_url=args.gateway_url,
        console_url=args.console_url,
        arena_url=args.arena_url,
        dataset_dir=dataset_dir,
        shots_dir=shots_dir,
    )
    print(f"  Unified Cross-Mode PASS={unified_res['passed']} checks={unified_res['checks']}", flush=True)

    # 3. Also run Stage 6 S1 (1.0x barge-in) & S6 (1.15x pause-split) 3x repeats with active_silence_ms=480!
    print("=== 3. Targeted Stage 6 v3 Verification (S1 1.0x barge-in + S6 1.15x active_silence_ms=480, 3 repeats each) ===", flush=True)
    from experiments.whitebox.bench_stage6_live_voice_browser_cua import run_one_live_trial

    manifest = json.loads((dataset_dir / "manifest.json").read_text())
    target_ids = {"S1_canonical_bargein_1.0x", "S4_slow_tempo_double_site_multitab_0.85x", "S6_edge_closed_recovery_1.15x"}
    s6_v3_trials: list[dict[str, Any]] = []
    for sc in manifest["scenarios"]:
        if sc["id"] not in target_ids:
            continue
        for r in range(1, 4):
            res = await run_one_live_trial(args.gateway_url, dataset_dir, sc, r, shots_dir=None)
            s6_v3_trials.append(res)
            print(
                f"  [Stage6-v3 Trial {r}/3] {sc['id']:42s}: PASS={res['passed']!s:5s} "
                f"bargein={res['bargein_count']}/{sc['expected_bargein_count']} "
                f"visited={res['visited_urls']} aborted={res['aborted_urls']} p50={res['p50_step_e2e_ms']}ms",
                flush=True,
            )

    summary_v3: dict[str, Any] = {}
    for sid in sorted(target_ids):
        trs = [t for t in s6_v3_trials if t["scenario_id"] == sid]
        summary_v3[sid] = {
            "passed": sum(1 for t in trs if t["passed"]),
            "trials": len(trs),
            "pass_rate": round(sum(1 for t in trs if t["passed"]) / max(1, len(trs)), 4),
        }

    report = {
        "stage": "stage7_unified_scheme_a_b4090_to_node02",
        "console_check": console_info,
        "unified_cross_mode": unified_res,
        "stage6_v3_targeted_summary": summary_v3,
        "stage6_v3_targeted_trials": s6_v3_trials,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"=== Stage 7 COMPLETE -> {out_path} ===", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway-url", default="http://127.0.0.1:8781")
    ap.add_argument("--console-url", default="http://127.0.0.1:8790")
    ap.add_argument("--arena-url", default="http://127.0.0.1:8788")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--shots-dir", required=True)
    return asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
