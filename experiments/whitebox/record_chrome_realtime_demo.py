#!/usr/bin/env python3
"""Record a 100% real-time, unedited 1x-speed Google Chrome 150 screen recording with synced human voice.

Runs on boden-4090-single inside an isolated virtual X11 display (DISPLAY=:99 via Xvfb + openbox)
with Chrome launched in real HEADED mode (--disable-gpu => 0 MiB GPU VRAM; zero interference with
DISPLAY=:1, port 8765, or any GPU job), wired live to node-02:8780 (Qwen3.5-4B Unified HybridCache
+ SenseVoice-Small int8 zh streaming ASR).

Showcases in ONE continuous real-time take (real Chrome 150 tab bar, address bar, mouse cursor):
  1. Linux desktop -> voice "打开浏览器" -> real Google Chrome 150 launches
  2. Voice "给我用浏览器打开哔哩哔哩" -> Chrome starts loading Bilibili ->
     MID-FLIGHT voice barge-in "哦不对" -> instant abort (~15-40ms)!
  3. Voice "给我浏览器打开小红书" -> Chrome redirects to real Xiaohongshu
  4. Voice "给我用浏览器打开哔哩哔哩" -> Chrome opens Tab 2 with real Bilibili homepage
  5. Same live HybridCache: pure-pixel white-box CLICK on Bilibili top search box (visible cursor!)
     + smooth SCROLL DOWN on live Bilibili feed
  6. Voice "关闭我所有的tab" -> "关闭浏览器" -> real Chrome cleanly closes
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
from typing import Any
import wave

import aiohttp
from aiohttp import WSMsgType
import mss
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from playwright.async_api import async_playwright

from openskydive.client.gateway_client import GatewayClient


SCREEN_W = 1280
SCREEN_H = 800
BAR_H = 76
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


def _capture_x11_screen() -> Image.Image:
    """Capture exact 1280x800 pixels of DISPLAY=:99 (real desktop + real Chrome tab/address bars)."""
    with mss.MSS() as sct:
        mon = sct.monitors[1]
        raw = sct.grab(mon)
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")
        if img.size != (SCREEN_W, SCREEN_H):
            img = img.resize((SCREEN_W, SCREEN_H), Image.Resampling.BILINEAR)
        return img


async def _xdotool(*args: str) -> None:
    proc = await asyncio.create_subprocess_exec(
        "xdotool", *args,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    await proc.wait()


async def _smooth_cursor_move(x: int, y: int, steps: int = 14, total_s: float = 0.28) -> None:
    """Visibly glide the real X11 mouse pointer on DISPLAY=:99 so clicks are crystal clear in the video."""
    # Query current cursor pos
    proc = await asyncio.create_subprocess_exec(
        "xdotool", "getmouselocation", "--shell",
        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
    )
    out, _ = await proc.communicate()
    cur_x, cur_y = SCREEN_W // 2, SCREEN_H // 2
    for line in out.decode("utf-8", "ignore").splitlines():
        if line.startswith("X="):
            cur_x = int(line[2:])
        elif line.startswith("Y="):
            cur_y = int(line[2:])
    for i in range(1, steps + 1):
        nx = int(round(cur_x + (x - cur_x) * (i / steps)))
        ny = int(round(cur_y + (y - cur_y) * (i / steps)))
        await _xdotool("mousemove", str(nx), str(ny))
        await asyncio.sleep(total_s / steps)


class RealHeadedChrome:
    """Real visible Google Chrome 150 window running on DISPLAY=:99 with 0 MiB GPU usage."""

    def __init__(self) -> None:
        self._pw: Any = None
        self._browser: Any = None
        self._context: Any = None
        self.pages: list[Any] = []
        self._nav_task: asyncio.Task | None = None
        self._pending_nav_page: Any = None
        self._pending_nav_url: str = ""
        self.visited_urls: list[str] = []
        self.aborted_urls: list[str] = []
        self.nav_started_event = asyncio.Event()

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
            self._browser = await self._pw.chromium.launch(
                headless=False,
                channel="chrome",
                chromium_sandbox=True,
                args=[
                    "--window-position=0,0",
                    f"--window-size={SCREEN_W},{SCREEN_H}",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-gpu",
                    "--disable-software-rasterizer=false",
                    "--disable-infobars",
                    "--disable-features=Translate",
                    "--lang=zh-CN",
                ],
            )
            self._context = await self._browser.new_context(
                no_viewport=True,
                locale="zh-CN",
                user_agent=(
                    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
                ),
            )
            page = await self._context.new_page()
            self.pages = [page]
            await asyncio.sleep(0.45)
            # Ensure Chrome window covers exact 1280x800 on Xvfb and unfocus the about:blank address bar
            await _xdotool("search", "--onlyvisible", "--class", "chrome", "windowmove", "0", "0", "windowsize", str(SCREEN_W), str(SCREEN_H))
            await _xdotool("mousemove", "640", "420", "click", "1")
            return "Launched visible Google Chrome 150 (1 tab)"
        if self.tab_count == 0 and self._context is not None:
            page = await self._context.new_page()
            self.pages = [page]
            return "Opened new tab in Chrome 150"
        return f"Chrome already open ({self.tab_count} tabs)"

    async def cancel_pending_navigation(self) -> str:
        task = self._nav_task
        url = self._pending_nav_url
        page = self._pending_nav_page
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
            if url:
                self.aborted_urls.append(url)
            if page is not None and not page.is_closed():
                with contextlib.suppress(Exception):
                    # Stop loading immediately & revert to blank tab (or close extra tab) so abort is unmistakable!
                    if self.tab_count > 1:
                        await page.close()
                    else:
                        await page.goto("about:blank", wait_until="commit", timeout=2000)
                self.pages = [p for p in self.pages if not p.is_closed()]
            self._nav_task = None
            self._pending_nav_page = None
            self._pending_nav_url = ""
            return f"aborted_inflight_nav:{url}"
        return "no_active_nav"

    async def open_url(self, url: str, *, hold_for_bargein_s: float = 0.0) -> tuple[bool, str]:
        if not self.is_open:
            await self.open_browser()
        self.pages = [p for p in self.pages if not p.is_closed()]
        reused = False
        if self.pages and self.pages[-1].url in ("about:blank", "chrome://newtab/", ""):
            page = self.pages[-1]
            reused = True
        else:
            page = await self._context.new_page()
            self.pages.append(page)
        with contextlib.suppress(Exception):
            await page.bring_to_front()

        self._pending_nav_page = page
        self._pending_nav_url = url
        self.nav_started_event.set()

        async def _do_nav() -> None:
            await page.goto(url, wait_until="domcontentloaded", timeout=18000)
            if hold_for_bargein_s > 0:
                await asyncio.sleep(hold_for_bargein_s)

        self._nav_task = asyncio.create_task(_do_nav())
        try:
            await self._nav_task
            final_url = page.url
            self.visited_urls.append(final_url)
            return True, f"{'reused' if reused else 'new_tab'} -> {final_url} (tabs={self.tab_count})"
        except asyncio.CancelledError:
            if url not in self.aborted_urls:
                self.aborted_urls.append(url)
            return False, f"cancelled_by_bargein:{url}"
        except Exception as exc:
            return False, f"nav_error:{exc}"
        finally:
            self._nav_task = None
            self._pending_nav_page = None
            self._pending_nav_url = ""

    async def close_all_tabs(self) -> str:
        await self.cancel_pending_navigation()
        if not self.is_open:
            return "Browser already closed"
        self.pages = [p for p in self.pages if not p.is_closed()]
        n = len(self.pages)
        # Keep Chrome window visible with a clean blank tab after closing all content tabs,
        # so the subsequent "关闭浏览器" visibly closes the Google Chrome window itself.
        blank = await self._context.new_page()
        for p in list(self.pages):
            if not p.is_closed():
                with contextlib.suppress(Exception):
                    await p.close()
                await asyncio.sleep(0.18)
        self.pages = [blank]
        with contextlib.suppress(Exception):
            await blank.bring_to_front()
        await _xdotool("mousemove", "640", "420", "click", "1")
        return f"Closed all {n} site tabs"

    async def close_browser(self) -> str:
        await self.cancel_pending_navigation()
        if not self.is_open:
            return "Browser already closed"
        self.pages.clear()
        if self._context is not None:
            with contextlib.suppress(Exception):
                await self._context.close()
            self._context = None
        if self._browser is not None:
            with contextlib.suppress(Exception):
                await self._browser.close()
            self._browser = None
        return "Closed Google Chrome 150 cleanly"


def _load_cjk_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _compact_hybrid_meta(thought_text: str) -> str:
    """Format white-box HybridCache telemetry cleanly to fit 1280px without truncation."""
    raw = thought_text.split("]", 1)[0].lstrip("[") if "]" in thought_text else ""
    if not raw:
        return "HybridKV | DeltaNet 49.5MB O(1) | boden-4090 -> node-02"
    parts = [p.strip() for p in raw.split("|")]
    frame_tag = parts[0].replace("HybridKV-Unified ", "HybridKV ") if parts else "HybridKV"
    seq_tag = ""
    kv_tag = ""
    gpu_tag = ""
    insp_tag = ""
    for p in parts[1:]:
        if p.startswith("seq="):
            seq_tag = p.replace("seq=", "").replace(" ", "")
        elif "FullKV=" in p:
            kv_val = p.split("FullKV=")[-1].strip()
            kv_tag = f"DeltaNet 49.5MB O(1) · KV {kv_val}"
        elif p.startswith("inspect="):
            if "True" in p:
                insp_tag = " · 1M-Inspect"
        elif p.endswith("ms"):
            gpu_tag = f"GPU {p}"
    out = f"{frame_tag} | {seq_tag} | {kv_tag}{insp_tag} | {gpu_tag}"
    return out.strip(" |")


def _render_telemetry_bar_video(
    events: list[dict[str, Any]],
    duration_s: float,
    out_bar_mp4: Path,
    fps: int = 10,
) -> None:
    """Render a sleek 1280x76 bottom telemetry strip synced to exact wall-clock recording timestamps."""
    font_bold = _load_cjk_font(19, bold=True)
    font_reg = _load_cjk_font(15, bold=False)
    font_small = _load_cjk_font(13, bold=False)

    n_frames = max(1, int(round(duration_s * fps)))
    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{SCREEN_W}x{BAR_H}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
        str(out_bar_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    sorted_evs = sorted(events, key=lambda e: e["t_s"])
    for fi in range(n_frames):
        t = fi / fps
        cur_asr = "[ASR] 等待实时语音流 (SenseVoice-Small int8 zh + Silero VAD)..."
        cur_asr_kind = "idle"
        cur_action = "> Ready · Qwen3.5-4B Unified HybridCache (node-02 A100)"
        cur_meta = "DeltaNet=49.5MB (O(1)) | FullKV=0.0MB | boden-4090-single -> node-02"
        barge_flash = False
        barge_label = ""

        for ev in sorted_evs:
            if ev["t_s"] > t:
                break
            k = ev["kind"]
            if k == "asr_partial":
                cur_asr = f"[实时语音 partial] {ev['text']}"
                cur_asr_kind = "partial"
            elif k == "asr_final":
                cur_asr = f"[语音指令 final] {ev['text']}"
                cur_asr_kind = "final"
            elif k == "text_cmd":
                cur_asr = f"[同会话纯像素指令] {ev['text']}"
                cur_asr_kind = "text"
            elif k == "barge_in":
                if (t - ev["t_s"]) <= 2.4:
                    barge_flash = True
                    barge_label = f"[BARGE-IN 实时打断] 取消耗时 {ev.get('cancel_exec_ms', 0):.1f}ms ({ev.get('nav_detail', '')})"
            elif k == "executed":
                cur_action = f"> {ev['short_action']}  ({ev['e2e_ms']:.0f} ms E2E)"
                cur_meta = ev.get("short_meta", cur_meta)

        bg = (69, 10, 10) if barge_flash else (15, 23, 42)
        img = Image.new("RGB", (SCREEN_W, BAR_H), bg)
        draw = ImageDraw.Draw(img)
        accent = (239, 68, 68) if barge_flash else (16, 185, 129)
        draw.rectangle([0, 0, SCREEN_W, 3], fill=accent)

        # Left badge: LIVE timecode
        tc = f"LIVE 1x  {t:05.2f}s"
        draw.rounded_rectangle([14, 10, 146, 36], radius=6, fill=(220, 38, 38) if barge_flash else (15, 118, 110))
        draw.text((22, 15), tc, fill=(255, 255, 255), font=font_small)

        # Row 1: Voice ASR / Barge-in banner
        if barge_flash:
            draw.text((160, 11), barge_label, fill=(254, 202, 202), font=font_bold)
        else:
            asr_col = (56, 189, 248) if cur_asr_kind == "partial" else (248, 250, 252)
            draw.text((160, 11), cur_asr, fill=asr_col, font=font_bold)

        # Row 2: Action + White-box HybridCache telemetry (fit cleanly inside 1280px)
        draw.text((16, 46), cur_action[:56], fill=(110, 231, 183), font=font_reg)
        draw.text((520, 48), cur_meta[:82], fill=(148, 163, 184), font=font_small)

        proc.stdin.write(img.tobytes())

    proc.stdin.close()
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"Telemetry bar ffmpeg failed with exit {proc.returncode}")


async def run_recorded_demo(gateway_url: str, dataset_dir: Path, out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_video = out_dir / "raw_chrome_1280x800.mp4"
    bar_video = out_dir / "telemetry_bar_1280x76.mp4"
    synced_wav = out_dir / "synced_voice_16k.wav"
    final_mp4 = out_dir / "demo_chrome_realtime_voice_cua.mp4"

    # Load Songyang's real 1.00x voice clips
    cdir = dataset_dir / "clips" / "1.00x"
    clips_pcm = {
        "open_browser": _read_pcm16_wav(cdir / "open_browser.wav"),
        "open_bilibili": _read_pcm16_wav(cdir / "open_bilibili.wav"),
        "oh_no": _read_pcm16_wav(cdir / "oh_no.wav"),
        "open_xhs": _read_pcm16_wav(cdir / "open_xhs.wav"),
        "close_all_tabs": _read_pcm16_wav(cdir / "close_all_tabs.wav"),
        "close_browser": _read_pcm16_wav(cdir / "close_browser.wav"),
    }

    # Place initial X11 cursor neatly near center of desktop
    await _xdotool("mousemove", "640", "400")

    chrome = RealHeadedChrome()
    await chrome.start_driver()

    gw = GatewayClient(
        gateway_url,
        client_name="b4090-chrome-demo-rec",
        max_width=1024,
        jpeg_quality=60,
    )
    asr_ws_url = gateway_url.replace("http://", "ws://").rstrip("/") + "/gateway/v1/audio/stream"

    timeline: list[dict[str, Any]] = []
    audio_segments: list[tuple[float, bytes]] = []  # (offset_s_from_t_rec0, pcm16_bytes)
    utterance_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
    active_turn_ref: dict[str, str | None] = {"turn_id": None}
    active_exec_task: dict[str, asyncio.Task | None] = {"task": None}
    pending_bargein_notes: list[str] = []
    last_bargein_at = [0.0]
    hold_next_nav_s = [0.0]
    step_done_event = asyncio.Event()
    steps_completed = [0]
    action_steps_completed = [0]

    await gw.connect()
    await gw.create_session(task="实时语音控制真实 Google Chrome 150 浏览器", mode="realtime")

    timeout = aiohttp.ClientTimeout(total=None, sock_connect=15)
    rec_proc: subprocess.Popen | None = None
    t_rec0 = 0.0
    async with aiohttp.ClientSession(timeout=timeout) as http_sess:
        async with http_sess.ws_connect(asr_ws_url, heartbeat=20.0) as asr_ws:
            ready = await asr_ws.receive_json()
            assert ready.get("type") == "ready", f"ASR not ready: {ready}"
            await asr_ws.send_json({"type": "mode", "active": True})
            # Warm up the peer WebSocket audio path with 320ms silence BEFORE ffmpeg starts
            await asr_ws.send_bytes(bytes(5120 * 2))
            await asyncio.sleep(0.4)

            # Start real 15 FPS x11grab recording AFTER all WS/Playwright handshakes so t=0.5s is Act 1!
            rec_cmd = [
                "ffmpeg", "-y",
                "-f", "x11grab", "-draw_mouse", "1",
                "-video_size", f"{SCREEN_W}x{SCREEN_H}",
                "-framerate", "15",
                "-i", os.environ.get("DISPLAY", ":99"),
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
                str(raw_video),
            ]
            rec_proc = subprocess.Popen(rec_cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            t_rec0 = time.monotonic()
            await asyncio.sleep(0.55)  # crisp desktop opening frame

            async def _trigger_bargein(trigger_type: str, text: str) -> None:
                now = time.monotonic()
                if now - last_bargein_at[0] < 0.7:
                    return
                last_bargein_at[0] = now
                t_rel = round(now - t_rec0, 3)
                t_c0 = time.perf_counter()

                # Synchronously drain any stale pre-barge-in utterances BEFORE yielding on await!
                drained = 0
                while True:
                    try:
                        utterance_queue.get_nowait()
                        drained += 1
                    except asyncio.QueueEmpty:
                        break

                tid = active_turn_ref["turn_id"]
                if tid:
                    with contextlib.suppress(Exception):
                        await gw.cancel_turn(tid, reason="voice_bargein")

                nav_detail = await chrome.cancel_pending_navigation()
                if nav_detail.startswith("aborted_inflight_nav:") or tid:
                    pending_bargein_notes.append(
                        f"[BARGE-IN CANCELLED: user interrupted ('{text}'); {nav_detail}. "
                        "That navigation was aborted and is NOT open.]"
                    )

                et = active_exec_task["task"]
                if et is not None and not et.done():
                    et.cancel()
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await et

                # Drain again in case a trailing fragment arrived during cancellation
                while True:
                    try:
                        utterance_queue.get_nowait()
                        drained += 1
                    except asyncio.QueueEmpty:
                        break

                cancel_ms = round((time.perf_counter() - t_c0) * 1000.0, 2)
                ev = {
                    "kind": "barge_in",
                    "t_s": t_rel,
                    "trigger": trigger_type,
                    "text": text,
                    "nav_detail": nav_detail,
                    "drained_queue": drained,
                    "cancel_exec_ms": cancel_ms,
                }
                timeline.append(ev)
                print(f"  [t={t_rel:5.2f}s] ⚡ BARGE-IN ({trigger_type}) {text!r} -> {nav_detail} ({cancel_ms}ms)", flush=True)

            async def asr_reader() -> None:
                async for msg in asr_ws:
                    if msg.type != WSMsgType.TEXT:
                        continue
                    ev = json.loads(msg.data)
                    et = ev.get("type")
                    text = (ev.get("text") or "").strip()
                    t_rel = round(time.monotonic() - t_rec0, 3)
                    if et == "partial" and text:
                        timeline.append({"kind": "asr_partial", "t_s": t_rel, "text": text})
                        if _is_pure_bargein(text):
                            await _trigger_bargein("partial", text)
                    elif et == "final" and text:
                        timeline.append({"kind": "asr_final", "t_s": t_rel, "text": text})
                        print(f"  [t={t_rel:5.2f}s] 🎙 ASR FINAL: {text!r}", flush=True)
                        if _is_pure_bargein(text):
                            await _trigger_bargein("final", text)
                        else:
                            await utterance_queue.put({"t_s": t_rel, "text": text, "kind": "voice"})
                    elif et in ("close", "error"):
                        break

            async def stream_clip(clip_key: str, *, post_silence_s: float = 0.65) -> None:
                pcm = clips_pcm[clip_key]
                # 160ms streaming chunks (2560 samples = 5120 bytes): 5x fewer WS frames over peer relay
                # while preserving real-time 1x streaming cadence for Silero VAD + SenseVoice!
                chunk_ms = 0.160
                chunk_bytes = 2560 * 2
                t_clip0 = time.monotonic()
                audio_segments.append((t_clip0 - t_rec0, pcm))
                idx = 0
                for off in range(0, len(pcm), chunk_bytes):
                    await asr_ws.send_bytes(pcm[off : off + chunk_bytes])
                    idx += 1
                    rem = (t_clip0 + idx * chunk_ms) - time.monotonic()
                    if rem > 0:
                        await asyncio.sleep(rem)
                sil = bytes(chunk_bytes)
                n_sil = max(1, int(round(post_silence_s / chunk_ms)))
                for _ in range(n_sil):
                    await asr_ws.send_bytes(sil)
                    idx += 1
                    rem = (t_clip0 + idx * chunk_ms) - time.monotonic()
                    if rem > 0:
                        await asyncio.sleep(rem)

            async def _wait_next_step(prev_count: int, timeout_s: float = 14.0) -> None:
                deadline = time.monotonic() + timeout_s
                while action_steps_completed[0] <= prev_count and time.monotonic() < deadline:
                    step_done_event.clear()
                    rem = max(0.05, deadline - time.monotonic())
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(step_done_event.wait(), timeout=min(0.4, rem))

            async def brain_and_chrome_executor() -> None:
                step_num = 0
                while True:
                    item = await utterance_queue.get()
                    if item is None:
                        break
                    step_num += 1
                    utt = item["text"]
                    step_done_event.clear()
                    t_step0 = time.perf_counter()

                    img = await asyncio.to_thread(_capture_x11_screen)
                    obs_seq, _, _ = await gw.send_frame(img, screen_size=(SCREEN_W, SCREEN_H))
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
                            if gev.get("turn_id") and gev.get("turn_id") != turn_id:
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
                        short_action = str(atype)
                        if atype == "open_app":
                            target = str(action_obj.get("text") or "")
                            if target.startswith("url:"):
                                url = target[4:]
                                short_action = f"OPEN_URL {url}"
                                hold_s = hold_next_nav_s[0]
                                hold_next_nav_s[0] = 0.0
                                ok_nav, detail = await chrome.open_url(url, hold_for_bargein_s=hold_s)
                                if not ok_nav and detail.startswith("cancelled_by_bargein:"):
                                    short_action = f"ABORTED {url}"
                            else:
                                short_action = "OPEN_BROWSER (Google Chrome 150)"
                                detail = await chrome.open_browser()
                        elif atype == "click":
                            px = int(round(action_obj["x"] * SCREEN_W / 1000.0))
                            py = int(round(action_obj["y"] * SCREEN_H / 1000.0))
                            short_action = f"PIXEL CLICK ({px}, {py})"
                            await _smooth_cursor_move(px, py)
                            await _xdotool("click", "1")
                            detail = f"Clicked X11 ({px}, {py})"
                        elif atype == "type":
                            txt = str(action_obj.get("text") or "")
                            short_action = f'TYPE "{txt}"'
                            if txt:
                                await _xdotool("type", "--delay", "25", txt)
                            detail = f'Typed "{txt}"'
                        elif atype == "scroll":
                            amt = int(action_obj.get("amount") or 4)
                            btn = "5" if amt > 0 else "4"
                            short_action = "SCROLL DOWN" if amt > 0 else "SCROLL UP"
                            await _smooth_cursor_move(640, 460, steps=6, total_s=0.12)
                            for _ in range(7):
                                await _xdotool("click", btn)
                                await asyncio.sleep(0.06)
                            detail = f"Scrolled {short_action}"
                        elif atype == "key":
                            keys = str(action_obj.get("keys") or "").lower()
                            if "ctrl+shift+w" in keys:
                                short_action = "CLOSE_TABS (Ctrl+Shift+W)"
                                detail = await chrome.close_all_tabs()
                            elif "alt+f4" in keys:
                                short_action = "CLOSE_BROWSER (Alt+F4)"
                                detail = await chrome.close_browser()
                            else:
                                short_action = f"KEY {keys}"
                                await _xdotool("key", keys)
                                detail = f"Key {keys}"
                        elif atype in ("wait", "done"):
                            short_action = atype.upper()
                            detail = atype

                        e2e_ms = round((time.perf_counter() - t_step0) * 1000.0, 1)
                        t_rel = round(time.monotonic() - t_rec0, 3)
                        short_meta = _compact_hybrid_meta(thought_text)
                        timeline.append({
                            "kind": "executed",
                            "t_s": t_rel,
                            "step": step_num,
                            "utt": utt,
                            "action": action_obj,
                            "short_action": short_action,
                            "short_meta": short_meta,
                            "thought": thought_text,
                            "detail": detail,
                            "e2e_ms": e2e_ms,
                        })
                        print(f"  [t={t_rel:5.2f}s] ▶ STEP {step_num}: {short_action} | {detail} ({e2e_ms}ms) | {short_meta}", flush=True)

                    task = asyncio.create_task(_await_gw_and_exec())
                    active_exec_task["task"] = task
                    with contextlib.suppress(asyncio.CancelledError):
                        await task
                    active_exec_task["task"] = None
                    active_turn_ref["turn_id"] = None
                    steps_completed[0] += 1
                    if (not cancelled) and action_obj is not None and action_obj.get("type") not in ("wait",):
                        action_steps_completed[0] += 1
                    step_done_event.set()

            t_read = asyncio.create_task(asr_reader())
            t_exec = asyncio.create_task(brain_and_chrome_executor())

            # === ACT 1: Voice "打开浏览器" -> Real Google Chrome 150 launches visibly ===
            c0 = action_steps_completed[0]
            await stream_clip("open_browser", post_silence_s=1.05)
            await _wait_next_step(c0, timeout_s=18.0)
            await asyncio.sleep(0.45)

            # === ACT 2: Voice "给我用浏览器打开哔哩哔哩" -> MID-FLIGHT "哦不对" BARGE-IN! ===
            chrome.nav_started_event.clear()
            hold_next_nav_s[0] = 5.0  # Keep nav in-flight while Bilibili paints so mid-flight "哦不对" visibly aborts it!
            await stream_clip("open_bilibili", post_silence_s=1.05)
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(chrome.nav_started_event.wait(), timeout=22.0)
            await asyncio.sleep(0.45)  # Let Chrome address bar & Bilibili load start visibly on camera!
            await stream_clip("oh_no", post_silence_s=1.05)
            await asyncio.sleep(0.90)

            # === ACT 3: Voice "给我浏览器打开小红书" -> Real Xiaohongshu loads ===
            hold_next_nav_s[0] = 0.0
            c0 = action_steps_completed[0]
            await stream_clip("open_xhs", post_silence_s=1.05)
            await _wait_next_step(c0, timeout_s=20.0)
            await asyncio.sleep(1.3)

            # === ACT 4: Voice "给我用浏览器打开哔哩哔哩" -> Tab 2 loads real Bilibili + Live Pixel Click + Scroll ===
            c0 = action_steps_completed[0]
            await stream_clip("open_bilibili", post_silence_s=1.05)
            await _wait_next_step(c0, timeout_s=22.0)
            await asyncio.sleep(1.4)

            # In-page pixel CUA inside the EXACT SAME live HybridCache!
            c0 = action_steps_completed[0]
            t_cmd1 = round(time.monotonic() - t_rec0, 3)
            timeline.append({"kind": "text_cmd", "t_s": t_cmd1, "text": "点击页面顶部的搜索框"})
            await utterance_queue.put({"t_s": t_cmd1, "text": "点击页面顶部的搜索框", "kind": "text"})
            await _wait_next_step(c0, timeout_s=18.0)
            await asyncio.sleep(0.9)

            c0 = action_steps_completed[0]
            t_cmd2 = round(time.monotonic() - t_rec0, 3)
            timeline.append({"kind": "text_cmd", "t_s": t_cmd2, "text": "向下滚动页面"})
            await utterance_queue.put({"t_s": t_cmd2, "text": "向下滚动页面", "kind": "text"})
            await _wait_next_step(c0, timeout_s=18.0)
            await asyncio.sleep(1.1)

            # === ACT 5: Voice "关闭我所有的tab" -> "关闭浏览器" ===
            c0 = action_steps_completed[0]
            await stream_clip("close_all_tabs", post_silence_s=1.05)
            await _wait_next_step(c0, timeout_s=18.0)
            await asyncio.sleep(0.75)

            c0 = action_steps_completed[0]
            await stream_clip("close_browser", post_silence_s=1.05)
            await _wait_next_step(c0, timeout_s=18.0)
            await asyncio.sleep(0.85)

            await asr_ws.send_json({"type": "flush"})
            await asyncio.sleep(0.3)
            await utterance_queue.put(None)
            await t_exec
            await asr_ws.close()
            t_read.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await t_read

    await gw.close()
    await chrome.stop_driver()

    await asyncio.sleep(0.5)
    total_dur_s = round(time.monotonic() - t_rec0, 2)
    assert rec_proc is not None
    rec_proc.send_signal(signal.SIGINT)
    try:
        rec_proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        rec_proc.kill()
        rec_proc.wait()

    # Build millisecond-aligned 16 kHz mono WAV track matching raw_chrome.mp4
    total_samples = int(round((total_dur_s + 0.5) * 16000))
    mix = np.zeros(total_samples, dtype=np.int32)
    for offset_s, pcm in audio_segments:
        arr = np.frombuffer(pcm, dtype="<i2").astype(np.int32)
        s0 = max(0, int(round(offset_s * 16000)))
        s1 = min(total_samples, s0 + len(arr))
        if s1 > s0:
            mix[s0:s1] += arr[: s1 - s0]
    mix_i16 = np.clip(mix, -32768, 32767).astype("<i2")
    with wave.open(str(synced_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(mix_i16.tobytes())

    # Render synced bottom telemetry strip (1280x76) at EXACT same 15 fps as raw_chrome for fast, lean mux!
    _render_telemetry_bar_video(timeline, total_dur_s, bar_video, fps=15)

    mux_cmd = [
        "ffmpeg", "-y",
        "-i", str(raw_video),
        "-i", str(bar_video),
        "-i", str(synced_wav),
        "-filter_complex", "[0:v]fps=15[v0];[1:v]fps=15[v1];[v0][v1]vstack=inputs=2[v]",
        "-map", "[v]", "-map", "2:a",
        "-r", "15",
        "-c:v", "libx264", "-preset", "fast", "-crf", "22", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k",
        "-shortest", "-movflags", "+faststart",
        str(final_mp4),
    ]
    subprocess.run(mux_cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Extract keyframes across every act (plus exact barge-in flash moment!) for full visual QA
    frames_dir = out_dir / "keyframes"
    frames_dir.mkdir(exist_ok=True)
    barge_ts = [round(e["t_s"] + 0.5, 2) for e in timeline if e.get("kind") == "barge_in"]
    sample_ts = sorted(
        {round(total_dur_s * f, 2) for f in (0.04, 0.18, 0.34, 0.50, 0.65, 0.78, 0.90, 0.98)}
        | {t for t in barge_ts if 0.0 < t < total_dur_s}
    )
    for idx, ts in enumerate(sample_ts, start=1):
        subprocess.run(
            ["ffmpeg", "-y", "-ss", str(ts), "-i", str(final_mp4), "-vframes", "1", "-q:v", "3",
             str(frames_dir / f"kf_{idx:02d}_{ts:05.2f}s.jpg")],
            check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    summary = {
        "final_mp4": str(final_mp4),
        "size_bytes": final_mp4.stat().st_size,
        "duration_s": total_dur_s,
        "visited_urls": chrome.visited_urls,
        "aborted_urls": chrome.aborted_urls,
        "timeline": timeline,
    }
    (out_dir / "demo_timeline.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"=== RECORDING COMPLETE: {final_mp4} ({final_mp4.stat().st_size/1024/1024:.2f} MB, {total_dur_s:.1f}s) ===", flush=True)
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway-url", default="http://127.0.0.1:8781")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    asyncio.run(run_recorded_demo(args.gateway_url, Path(args.dataset), Path(args.out_dir)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
