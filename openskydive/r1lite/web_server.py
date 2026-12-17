"""Pure aiohttp Web Server for Galaxea R1 Lite powered by White-Box Qwen3.5 HybridCache + SenseVoice VAD."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
import io
import json
import logging
import struct
import time
from typing import Any
import uuid

from aiohttp import WSMsgType, web
import numpy as np
from PIL import Image

from .env import CAMERA_PRESETS_LAB, R1LiteTabletopEnv
from .orchestrator import QwenR1LiteOrchestrator
from .protocol import BlockColor, HudState, TargetZone
from .voice_bridge import R1LiteVoiceEngine, is_barge_in_partial, is_stop_command, normalize_voice_text

logger = logging.getLogger("openskydive.r1lite.web")


@dataclass
class EncodedPacket:
    seq: int
    meta_bytes: bytes
    jpeg_bytes: bytes


def _encode_jpeg(rgb: np.ndarray, quality: int = 80) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="JPEG", quality=quality, optimize=False)
    return buf.getvalue()


def _serialize_hud(hud: HudState, env: R1LiteTabletopEnv) -> dict[str, Any]:
    snap = hud.snapshot
    bboxes: dict[str, list[int]] = {}
    for col, box in snap.block_bboxes_px.items():
        if snap.block_visible.get(col, False):
            bboxes[col.value] = [int(box[0]), int(box[1]), int(box[2]), int(box[3])]

    zone_labels: dict[str, list[float]] = {
        k: [round(float(v[0]), 1), round(float(v[1]), 1)] for k, v in snap.zone_labels_px.items()
    }
    req_list = []
    for r in hud.recent_requests:
        req_list.append(
            {
                "id": r.req_id,
                "trigger": r.trigger.value,
                "status": r.status.value,
                "label": r.summary_label,
                "decide_ms": round(r.decide_ms, 1) if r.decide_ms is not None else None,
                "ground_ms": round(r.ground_ms, 1) if r.ground_ms is not None else None,
                "total_ms": round(r.total_ms, 1) if r.total_ms is not None else None,
                "rolled_back": r.rolled_back,
                "inspect": r.inspect_triggered,
                "vision_err_cm": round(r.vision_err_cm, 2) if r.vision_err_cm is not None else None,
            }
        )

    toasts = [{"text": t.text, "position": t.position, "tone": t.tone} for t in hud.toasts]

    return {
        "sim_time_s": round(hud.sim_time_s, 2),
        "model_name": hud.model_name,
        "instruction": hud.instruction,
        "instruction_changed": hud.instruction_changed_active,
        "arm_phase": hud.arm_phase.value,
        "active_color": hud.active_task_color.value if hud.active_task_color else None,
        "active_color_zh": hud.active_task_color.zh_short if hud.active_task_color else None,
        "active_zone_zh": hud.active_task_zone.zh_name if hud.active_task_zone else None,
        "held_color": snap.held_color.value if snap.held_color else None,
        "held_color_zh": snap.held_color.zh_short if snap.held_color else None,
        "release_count": hud.release_count,
        "missed_grasp_count": hud.missed_grasp_count,
        "instruction_change_count": hud.instruction_change_count,
        "external_move_count": hud.external_move_count,
        "cancelled_plan_count": hud.cancelled_plan_count,
        "camera_name": env.camera_name,
        "cameras": [{"id": cid, "label": str(cfg["label"])} for cid, cfg in env.camera_presets.items()],
        "viewport": [env.config.viewport_width, env.config.viewport_height],
        "bboxes": bboxes,
        "zone_labels": zone_labels,
        "vision_crosshair_px": (
            [round(hud.vision_crosshair_px[0], 1), round(hud.vision_crosshair_px[1], 1)]
            if hud.vision_crosshair_px is not None
            else None
        ),
        "disturbance_origin_px": (
            [round(hud.target_disturbance_origin_px[0], 1), round(hud.target_disturbance_origin_px[1], 1)]
            if hud.target_disturbance_origin_px is not None
            else None
        ),
        "hybrid": hud.hybrid_telemetry.to_dict(),
        "recent_requests": req_list,
        "toasts": toasts,
    }


def _pack_packets(packets: list[EncodedPacket]) -> bytes:
    parts: list[bytes] = [struct.pack("<I", len(packets))]
    for pkt in packets:
        parts.append(struct.pack("<II", pkt.seq, len(pkt.meta_bytes)))
        parts.append(pkt.meta_bytes)
        parts.append(struct.pack("<I", len(pkt.jpeg_bytes)))
        parts.append(pkt.jpeg_bytes)
    return b"".join(parts)


class R1LiteWebRuntime:
    """Owns the 60 Hz R1 Lite loop, latest JPEG ring buffer, and SenseVoice+VAD streaming sessions."""

    def __init__(
        self,
        env: R1LiteTabletopEnv,
        orchestrator: QwenR1LiteOrchestrator,
        voice_engine: R1LiteVoiceEngine,
        *,
        web_fps: float = 30.0,
        jpeg_quality: int = 80,
        auto_start: bool = False,
    ) -> None:
        self.env = env
        self.orch = orchestrator
        self.voice = voice_engine
        self.web_fps = max(5.0, min(30.0, float(web_fps)))
        self.jpeg_quality = int(jpeg_quality)
        self.auto_start = bool(auto_start)

        self._ring: deque[EncodedPacket] = deque(maxlen=48)
        self._seq: int = 0
        self._latest_meta: dict[str, Any] = {}
        self._loop_task: asyncio.Task | None = None
        self._running: bool = False
        self._http_voice_sessions: dict[str, tuple[Any, float, bool]] = {}

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._emit_now()
        if self.auto_start:
            self.orch.set_instruction(self.env.default_instruction, count_as_change=False)
        self._loop_task = asyncio.create_task(self._sim_loop())

    async def stop(self) -> None:
        self._running = False
        self.orch.cancel_inflight_plan(as_cancelled=True, rollback_cache=False, reason="shutdown")
        if self._loop_task is not None:
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
            self._loop_task = None

    def _emit_now(self) -> None:
        hud = self.orch.build_hud_state(render_scene=True)
        meta = _serialize_hud(hud, self.env)
        rgb = hud.snapshot.rgb_frame
        if isinstance(rgb, np.ndarray) and rgb.size > 0:
            jpg = _encode_jpeg(rgb, quality=self.jpeg_quality)
        else:
            jpg = b""
        self._seq += 1
        meta["seq"] = self._seq
        self._latest_meta = meta
        self._ring.append(
            EncodedPacket(
                seq=self._seq,
                meta_bytes=json.dumps(meta, ensure_ascii=False).encode("utf-8"),
                jpeg_bytes=jpg,
            )
        )

    async def _sim_loop(self) -> None:
        control_dt = 1.0 / max(15.0, float(self.env.config.control_hz))
        frame_interval = 1.0 / self.web_fps
        next_tick = time.perf_counter()
        last_frame_s = 0.0

        while self._running:
            now = time.perf_counter()
            emit = (now - last_frame_s) >= frame_interval
            hud = await self.orch.step_tick(control_dt, emit_frame=emit)
            if emit and hud is not None:
                last_frame_s = now
                meta = _serialize_hud(hud, self.env)
                rgb = hud.snapshot.rgb_frame
                jpg = _encode_jpeg(rgb, quality=self.jpeg_quality) if isinstance(rgb, np.ndarray) and rgb.size > 0 else b""
                self._seq += 1
                meta["seq"] = self._seq
                self._latest_meta = meta
                self._ring.append(
                    EncodedPacket(
                        seq=self._seq,
                        meta_bytes=json.dumps(meta, ensure_ascii=False).encode("utf-8"),
                        jpeg_bytes=jpg,
                    )
                )

            next_tick += control_dt
            sleep_s = next_tick - time.perf_counter()
            if sleep_s > 0.0005:
                await asyncio.sleep(sleep_s)
            else:
                next_tick = time.perf_counter()
                await asyncio.sleep(0)

    def get_packets_since(self, after_seq: int, max_items: int = 3) -> list[EncodedPacket]:
        if not self._ring:
            self._emit_now()
        selected = [p for p in self._ring if p.seq > after_seq]
        if not selected:
            return []
        if len(selected) > max_items:
            selected = selected[-max_items:]
        return selected

    def handle_voice_events(
        self,
        events: list[dict[str, Any]],
        *,
        barge_in_fired: bool,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Translate SenseVoice+Silero VAD events into full-duplex R1 Lite control + HybridCache rollback."""
        out: list[dict[str, Any]] = []
        for ev in events:
            etype = ev.get("type")
            if etype == "vad":
                speaking = bool(ev.get("speaking"))
                if not speaking:
                    barge_in_fired = False
                out.append({"type": "vad", "speaking": speaking})
                continue

            if etype == "partial":
                raw = str(ev.get("text") or "").strip()
                cleaned = normalize_voice_text(raw)
                if not cleaned:
                    continue
                if not barge_in_fired and is_barge_in_partial(cleaned):
                    barge_in_fired = True
                    rb_ms = self.orch.pause_and_stop(reason="语音实时打断")
                    out.append(
                        {
                            "type": "barge_in",
                            "text": cleaned,
                            "rollback_ms": round(rb_ms, 3),
                        }
                    )
                out.append({"type": "partial", "text": cleaned})
                continue

            if etype == "final":
                raw = str(ev.get("text") or "").strip()
                cleaned = normalize_voice_text(raw)
                barge_in_fired = False
                if not cleaned:
                    continue
                if is_stop_command(cleaned):
                    rb_ms = self.orch.pause_and_stop(reason="语音急停")
                    out.append(
                        {
                            "type": "final",
                            "text": cleaned,
                            "action": "stop",
                            "rollback_ms": round(rb_ms, 3),
                            "latency_ms": ev.get("latency_ms"),
                        }
                    )
                else:
                    self.orch.set_instruction(cleaned, count_as_change=True, barge_in=True)
                    out.append(
                        {
                            "type": "final",
                            "text": cleaned,
                            "action": "instruction",
                            "latency_ms": ev.get("latency_ms"),
                        }
                    )
        return out, barge_in_fired

    def _get_or_create_http_voice_session(self, sid: str) -> tuple[Any, bool]:
        now = time.monotonic()
        stale = [k for k, (_, ts, _) in self._http_voice_sessions.items() if now - ts > 60.0]
        for k in stale:
            self._http_voice_sessions.pop(k, None)
        entry = self._http_voice_sessions.get(sid)
        if entry is None:
            sess = self.voice.create_session()
            if sess is None:
                return None, False
            self._http_voice_sessions[sid] = (sess, now, False)
            return sess, False
        sess, _, fired = entry
        self._http_voice_sessions[sid] = (sess, now, fired)
        return sess, fired

    def _update_http_voice_fired(self, sid: str, fired: bool) -> None:
        entry = self._http_voice_sessions.get(sid)
        if entry is not None:
            self._http_voice_sessions[sid] = (entry[0], time.monotonic(), fired)


INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>OpenSkydive · 千问白盒 HybridCache × R1 Lite 实时纯视觉控制台</title>
<style>
  :root {
    --bg: #0b1017;
    --panel: #131b26;
    --panel-2: #192332;
    --border: #263449;
    --text: #e6eef8;
    --muted: #8ea1ba;
    --accent: #38bdf8;
    --ok: #34d399;
    --warn: #fbbf24;
    --danger: #f87171;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Noto Sans CJK SC", sans-serif;
    font-size: 13px;
    line-height: 1.45;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 10px 16px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
  }
  .title-wrap h1 { margin: 0; font-size: 16px; font-weight: 600; }
  .title-wrap .sub { color: var(--muted); font-size: 12px; margin-top: 2px; }
  .pill-row { display: flex; flex-wrap: wrap; gap: 6px; align-items: center; }
  .pill {
    padding: 3px 9px;
    border-radius: 999px;
    background: var(--panel-2);
    border: 1px solid var(--border);
    color: var(--muted);
    font-size: 12px;
  }
  .pill.ok { color: var(--ok); border-color: rgba(52,211,153,.35); }
  .pill.warn { color: var(--warn); border-color: rgba(251,191,36,.35); }
  .pill.accent { color: var(--accent); border-color: rgba(56,189,248,.35); }

  main {
    display: grid;
    grid-template-columns: minmax(0, 1.55fr) minmax(340px, 1fr);
    gap: 14px;
    padding: 14px 16px;
    max-width: 1480px;
    margin: 0 auto;
  }
  @media (max-width: 1020px) {
    main { grid-template-columns: 1fr; }
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
  }
  .card h2 {
    margin: 0 0 8px 0;
    font-size: 13px;
    font-weight: 600;
    color: var(--accent);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }

  .stage-wrap {
    position: relative;
    width: 100%;
    aspect-ratio: 800 / 506;
    background: #06090e;
    border-radius: 8px;
    overflow: hidden;
    border: 1px solid var(--border);
    user-select: none;
  }
  #sceneCanvas {
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
  }
  #sceneCanvas.dragging { cursor: grabbing; }
  .toast-bar {
    position: absolute;
    left: 10px;
    right: 10px;
    top: 10px;
    display: flex;
    flex-direction: column;
    gap: 5px;
    pointer-events: none;
  }
  .toast {
    align-self: flex-start;
    padding: 5px 10px;
    border-radius: 6px;
    font-size: 12px;
    background: rgba(11,16,23,.84);
    border: 1px solid var(--border);
    color: var(--text);
  }
  .toast.warn { border-color: var(--warn); color: var(--warn); }
  .toast.success { border-color: var(--ok); color: var(--ok); }
  .toast.info { border-color: var(--accent); color: var(--accent); }

  .toolbar {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 10px;
    align-items: center;
  }
  button {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12px;
    cursor: pointer;
    transition: border-color .15s, background .15s;
  }
  button:hover { border-color: var(--accent); }
  button.active { background: rgba(56,189,248,.16); border-color: var(--accent); color: var(--accent); }
  button.primary { background: #0284c7; border-color: #38bdf8; color: #fff; font-weight: 600; }
  button.primary:hover { background: #0369a1; }
  button.danger { background: rgba(248,113,113,.14); border-color: var(--danger); color: var(--danger); font-weight: 600; }
  button.voice-on { background: rgba(52,211,153,.18); border-color: var(--ok); color: var(--ok); font-weight: 600; }

  .stack { display: flex; flex-direction: column; gap: 12px; }
  .instr-box {
    display: flex;
    gap: 6px;
    margin-top: 6px;
  }
  input[type="text"] {
    flex: 1;
    min-width: 0;
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 10px;
    font-size: 13px;
  }
  input[type="text"]:focus { outline: none; border-color: var(--accent); }
  .quick-btns { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }
  .quick-btns button { font-size: 12px; padding: 5px 8px; }

  .voice-status {
    margin-top: 8px;
    padding: 7px 9px;
    border-radius: 6px;
    background: var(--bg);
    border: 1px solid var(--border);
    font-size: 12px;
    color: var(--muted);
    min-height: 36px;
  }
  .voice-status strong { color: var(--text); }

  .metrics-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 8px;
  }
  .metric {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 7px 9px;
  }
  .metric .k { color: var(--muted); font-size: 11px; }
  .metric .v { font-size: 14px; font-weight: 600; margin-top: 2px; color: var(--text); }
  .metric .v.ok { color: var(--ok); }
  .metric .v.accent { color: var(--accent); }
  .metric .v.warn { color: var(--warn); }
  .metric .s { color: var(--muted); font-size: 11px; margin-top: 1px; }

  .req-list { display: flex; flex-direction: column; gap: 6px; margin-top: 4px; }
  .req-item {
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 8px;
    font-size: 12px;
  }
  .req-head { display: flex; justify-content: space-between; gap: 8px; }
  .req-meta { color: var(--muted); font-size: 11px; margin-top: 2px; }
</style>
</head>
<body>
<header>
  <div class="title-wrap">
    <h1>OpenSkydive · 千问白盒 HybridCache × Galaxea R1 Lite</h1>
    <div class="sub">单卡纯视觉零作弊（仅顶摄像素反投 3D 桌面） · 24层 DeltaNet 固定显存 · 语音打断毫秒级原子回滚</div>
  </div>
  <div class="pill-row">
    <span class="pill accent" id="pillModel">模型加载中...</span>
    <span class="pill" id="pillPhase">状态: 待命</span>
    <span class="pill" id="pillFps">渲染: -- fps</span>
    <span class="pill" id="pillVoice">语音: 检查中</span>
  </div>
</header>

<main>
  <section class="stack">
    <div class="card">
      <h2>
        <span>实时 3D 仿真画面（支持鼠标直接拖拽瓶子测试实时重规划）</span>
        <span style="font-weight:400;color:var(--muted)" id="simTimeLabel">t = 0.00 s</span>
      </h2>
      <div class="stage-wrap">
        <canvas id="sceneCanvas" width="800" height="506"></canvas>
        <div class="toast-bar" id="toastBar"></div>
      </div>
      <div class="toolbar" id="cameraBar"></div>
      <div class="toolbar">
        <button id="btnDisturbRed">随机移动红盖水瓶</button>
        <button id="btnDisturbGreen">随机移动青柠瓶</button>
        <button id="btnReset">重置桌面与缓存</button>
      </div>
    </div>

    <div class="card">
      <h2><span>白盒 HybridCache 实时遥测（千问原生单卡状态）</span><span id="pillVisionMode" style="font-weight:400;color:var(--ok)">纯视觉零作弊</span></h2>
      <div class="metrics-grid">
        <div class="metric">
          <div class="k">DeltaNet 状态显存（24层线性注意力）</div>
          <div class="v ok" id="mDeltaMem">-- MB</div>
          <div class="s" id="mDeltaSub">恒定 O(1) · 不随帧数增长</div>
        </div>
        <div class="metric">
          <div class="k">全注意力 KV 显存（8层）</div>
          <div class="v accent" id="mFullKv">-- MB</div>
          <div class="s" id="mSeqSub">上下文 0 tokens · 0 帧</div>
        </div>
        <div class="metric">
          <div class="k">最近一次决策 + 纯视觉定位耗时</div>
          <div class="v" id="mLatency">-- ms</div>
          <div class="s" id="mLatencySub">规划 -- / 定位 -- ms</div>
        </div>
        <div class="metric">
          <div class="k">纯视觉 2D→3D 定位误差（仅诊断显示）</div>
          <div class="v ok" id="mVisionErr">-- cm</div>
          <div class="s" id="mVisionSub">不传给模型 · 分辨率 262K</div>
        </div>
        <div class="metric">
          <div class="k">原子状态回滚（语音打断 / 改指令）</div>
          <div class="v warn" id="mRollback">0 次</div>
          <div class="s" id="mRollbackSub">最近耗时 -- ms</div>
        </div>
        <div class="metric">
          <div class="k">物理执行统计（真实夹爪接触判定）</div>
          <div class="v" id="mExec">放置 0 · 抓空 0</div>
          <div class="s" id="mExecSub">最近动作: WAIT</div>
        </div>
      </div>
    </div>
  </section>

  <section class="stack">
    <div class="card">
      <h2><span>全双工语音控制（SenseVoice-Small + Silero VAD · CPU 0显存）</span></h2>
      <div class="toolbar" style="margin-top:0">
        <button id="btnVoiceToggle">开启持续语音</button>
        <button id="btnPtt">按住说话</button>
        <button class="danger" id="btnEmergencyStop">急停 + 原子回滚</button>
      </div>
      <div class="voice-status" id="voiceStatus">点击「开启持续语音」后直接说话；说「停下 / 哦不对」会立刻触发原子状态回滚并重规划。</div>
    </div>

    <div class="card">
      <h2><span>当前任务指令</span></h2>
      <div style="color:var(--muted);font-size:12px">执行中指令：<strong id="currentInstr" style="color:var(--text)">--</strong></div>
      <div class="instr-box">
        <input id="instrInput" type="text" placeholder="输入中文指令，例如：把桌上的瓶子都扔进左边垃圾桶" />
        <button class="primary" id="btnSendInstr">发送</button>
      </div>
      <div class="quick-btns">
        <button data-instr="把桌上的瓶子都扔进左边垃圾桶">两瓶全扔垃圾桶</button>
        <button data-instr="只把红盖水瓶扔进左边垃圾桶">只扔红盖水瓶</button>
        <button data-instr="把青柠饮料瓶放到桌子右边">青柠瓶放桌右</button>
        <button data-instr="哦不对，把青柠瓶放右边，红盖水瓶扔进左边垃圾桶">改口：青柠右·红瓶左</button>
        <button data-instr="把红盖水瓶也放到桌子右边">空中改向→桌右</button>
      </div>
    </div>

    <div class="card">
      <h2><span>最近决策轨迹</span></h2>
      <div class="req-list" id="reqList">
        <div class="req-item" style="color:var(--muted)">等待指令触发千问纯视觉规划...</div>
      </div>
    </div>
  </section>
</main>

<script>
const API_BASE = location.pathname.replace(/\/index\.html$/, '').replace(/\/+$/, '');
const apiUrl = (p) => `${API_BASE}${p.startsWith('/') ? p : '/' + p}`;
const wsUrl = (p) => {
  const proto = location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${location.host}${apiUrl(p)}`;
};

const canvas = document.getElementById('sceneCanvas');
const ctx = canvas.getContext('2d');
let latestMeta = null;
let lastSeq = 0;
let frameCount = 0;
let fpsMark = performance.now();
let draggingColor = null;
let lastDragSent = 0;

function drawOverlays(meta) {
  if (!meta) return;
  const [vw, vh] = meta.viewport || [800, 506];
  if (canvas.width !== vw || canvas.height !== vh) {
    canvas.width = vw;
    canvas.height = vh;
  }

  // Draw Qwen pure-vision 2D->3D crosshair projected onto current camera
  if (meta.vision_crosshair_px) {
    const [cx, cy] = meta.vision_crosshair_px;
    ctx.save();
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(cx, cy, 14, 0, Math.PI * 2);
    ctx.moveTo(cx - 22, cy); ctx.lineTo(cx - 7, cy);
    ctx.moveTo(cx + 7, cy);  ctx.lineTo(cx + 22, cy);
    ctx.moveTo(cx, cy - 22); ctx.lineTo(cx, cy - 7);
    ctx.moveTo(cx, cy + 7);  ctx.lineTo(cx, cy + 22);
    ctx.stroke();

    const hy = meta.hybrid || {};
    const resTag = hy.inspect_triggered ? '1M高清' : '262K';
    const errTag = hy.vision_err_cm != null ? ` · 误差 ${hy.vision_err_cm.toFixed(1)}cm` : '';
    const label = `千问纯视觉落点 (${resTag}${errTag})`;
    ctx.font = '12px sans-serif';
    const tw = ctx.measureText(label).width + 12;
    const bx = Math.min(vw - tw - 6, Math.max(6, cx + 16));
    const by = Math.max(22, cy - 10);
    ctx.fillStyle = 'rgba(11,16,23,0.82)';
    ctx.fillRect(bx, by - 16, tw, 20);
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 1;
    ctx.strokeRect(bx, by - 16, tw, 20);
    ctx.fillStyle = '#e6eef8';
    ctx.fillText(label, bx + 6, by - 2);
    ctx.restore();
  }

  // Highlight active target bounding box lightly
  if (meta.active_color && meta.bboxes && meta.bboxes[meta.active_color]) {
    const [x1, y1, x2, y2] = meta.bboxes[meta.active_color];
    ctx.save();
    ctx.strokeStyle = 'rgba(251,191,36,0.85)';
    ctx.lineWidth = 2;
    ctx.setLineDash([5, 4]);
    ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
    ctx.restore();
  }
}

function updateHud(meta) {
  latestMeta = meta;
  document.getElementById('pillModel').textContent = meta.model_name || 'Qwen3.5-4B';
  document.getElementById('pillPhase').textContent = `状态: ${meta.arm_phase || '待命'}${meta.held_color_zh ? ' · 持有 ' + meta.held_color_zh : ''}`;
  document.getElementById('simTimeLabel').textContent = `t = ${(meta.sim_time_s || 0).toFixed(2)} s`;
  document.getElementById('currentInstr').textContent = meta.instruction || '--';

  // Camera buttons
  const camBar = document.getElementById('cameraBar');
  if (meta.cameras && camBar.childElementCount !== meta.cameras.length) {
    camBar.innerHTML = '';
    for (const c of meta.cameras) {
      const b = document.createElement('button');
      b.textContent = c.label;
      b.dataset.cam = c.id;
      b.onclick = () => postJson('/api/camera', { camera: c.id });
      camBar.appendChild(b);
    }
  }
  for (const b of camBar.querySelectorAll('button')) {
    b.classList.toggle('active', b.dataset.cam === meta.camera_name);
  }

  // Toasts
  const toastBar = document.getElementById('toastBar');
  toastBar.innerHTML = '';
  for (const t of (meta.toasts || [])) {
    const el = document.createElement('div');
    el.className = `toast ${t.tone || 'info'}`;
    el.textContent = t.text;
    toastBar.appendChild(el);
  }

  // White-box HybridCache metrics
  const hy = meta.hybrid || {};
  document.getElementById('mDeltaMem').textContent = `${(hy.deltanet_mem_mb ?? 0).toFixed(2)} MB`;
  document.getElementById('mDeltaSub').textContent = `${hy.linear_layers || 24}层线性状态 · ${hy.triton_fla_enabled ? 'Triton FLA 融合核' : 'PyTorch 状态'} · 范数 ${(hy.deltanet_state_norm ?? 0).toFixed(1)}`;
  document.getElementById('mFullKv').textContent = `${(hy.full_attn_kv_mb ?? 0).toFixed(2)} MB`;
  document.getElementById('mSeqSub').textContent = `上下文 ${hy.seq_len || 0} tokens · 已看 ${hy.frame_count || 0} 帧 · 压缩 ${hy.swa_compact_count || 0} 次`;

  document.getElementById('mLatency').textContent = `${(hy.last_total_ms ?? 0).toFixed(0)} ms`;
  document.getElementById('mLatencySub').textContent = `规划 ${(hy.last_prefill_ms + hy.last_decode_ms || 0).toFixed(0)} ms · 视觉定位 ${(hy.last_ground_ms ?? 0).toFixed(0)} ms`;

  const errEl = document.getElementById('mVisionErr');
  if (hy.vision_err_cm != null) {
    errEl.textContent = `${hy.vision_err_cm.toFixed(1)} cm`;
    errEl.className = hy.vision_err_cm <= 2.5 ? 'v ok' : 'v warn';
  } else {
    errEl.textContent = '-- cm';
    errEl.className = 'v';
  }
  const pxTxt = hy.visual_pixel_top_norm1000 ? ` · 顶摄(${hy.visual_pixel_top_norm1000[0]},${hy.visual_pixel_top_norm1000[1]})` : '';
  document.getElementById('mVisionSub').textContent = `${hy.inspect_triggered ? '1M 高清复检' : '262K 常规巡航'}${pxTxt}`;

  document.getElementById('mRollback').textContent = `${hy.rollback_count || 0} 次`;
  document.getElementById('mRollbackSub').textContent = hy.rollback_count > 0
    ? `最近回滚 ${(hy.last_rollback_ms ?? 0).toFixed(2)} ms · 撤销 ${meta.cancelled_plan_count || 0} 次`
    : '随时说「停 / 哦不对」触发 <1ms 状态回滚';

  document.getElementById('mExec').textContent = `放置 ${meta.release_count || 0} · 抓空 ${meta.missed_grasp_count || 0}`;
  document.getElementById('mExecSub').textContent = `最近动作: ${hy.last_action_dsl || 'WAIT'}`;

  // Recent requests
  const reqList = document.getElementById('reqList');
  const reqs = meta.recent_requests || [];
  if (reqs.length > 0) {
    reqList.innerHTML = '';
    for (const r of reqs) {
      const div = document.createElement('div');
      div.className = 'req-item';
      const errStr = r.vision_err_cm != null ? ` · 视觉误差 ${r.vision_err_cm.toFixed(1)}cm` : '';
      const rbStr = r.rolled_back ? ' · 已原子回滚' : '';
      const msStr = r.total_ms != null ? `${r.total_ms.toFixed(0)} ms` : '推理中...';
      div.innerHTML = `<div class="req-head"><strong>#${r.id} ${r.label}</strong><span>${r.status}</span></div>` +
        `<div class="req-meta">${r.trigger} · ${msStr}${errStr}${rbStr}</div>`;
      reqList.appendChild(div);
    }
  }
}

async function renderPacket(meta, jpgBytes) {
  updateHud(meta);
  if (jpgBytes && jpgBytes.byteLength > 0) {
    const blob = new Blob([jpgBytes], { type: 'image/jpeg' });
    const bmp = await createImageBitmap(blob);
    ctx.drawImage(bmp, 0, 0, canvas.width, canvas.height);
    bmp.close();
    drawOverlays(meta);
    frameCount += 1;
    const now = performance.now();
    if (now - fpsMark >= 1000) {
      const fps = (frameCount * 1000) / (now - fpsMark);
      document.getElementById('pillFps').textContent = `渲染: ${fps.toFixed(1)} fps`;
      frameCount = 0;
      fpsMark = now;
    }
  }
}

async function syncLoop() {
  const decoder = new TextDecoder();
  while (true) {
    try {
      const res = await fetch(apiUrl(`/api/sync?after=${lastSeq}&max=2`), { cache: 'no-store' });
      if (!res.ok) {
        await new Promise((r) => setTimeout(r, 250));
        continue;
      }
      const buf = await res.arrayBuffer();
      if (buf.byteLength >= 4) {
        const dv = new DataView(buf);
        let off = 0;
        const count = dv.getUint32(off, true); off += 4;
        for (let i = 0; i < count; i++) {
          const seq = dv.getUint32(off, true); off += 4;
          const metaLen = dv.getUint32(off, true); off += 4;
          const metaStr = decoder.decode(new Uint8Array(buf, off, metaLen)); off += metaLen;
          const jpgLen = dv.getUint32(off, true); off += 4;
          const jpgSlice = new Uint8Array(buf, off, jpgLen); off += jpgLen;
          lastSeq = seq;
          if (i === count - 1) {
            await renderPacket(JSON.parse(metaStr), jpgSlice);
          }
        }
      }
      await new Promise((r) => setTimeout(r, 28));
    } catch (e) {
      await new Promise((r) => setTimeout(r, 400));
    }
  }
}

async function postJson(path, body) {
  const res = await fetch(apiUrl(path), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body || {}),
  });
  return res.json();
}

// Mouse drag bottle disturbance
function canvasCoords(ev) {
  const rect = canvas.getBoundingClientRect();
  return [
    ((ev.clientX - rect.left) / rect.width) * canvas.width,
    ((ev.clientY - rect.top) / rect.height) * canvas.height,
  ];
}
canvas.addEventListener('pointerdown', (ev) => {
  if (!latestMeta || !latestMeta.bboxes) return;
  const [x, y] = canvasCoords(ev);
  for (const [col, box] of Object.entries(latestMeta.bboxes)) {
    if (x >= box[0] - 12 && x <= box[2] + 12 && y >= box[1] - 12 && y <= box[3] + 12) {
      draggingColor = col;
      canvas.classList.add('dragging');
      canvas.setPointerCapture(ev.pointerId);
      break;
    }
  }
});
canvas.addEventListener('pointermove', (ev) => {
  if (!draggingColor) return;
  const now = performance.now();
  if (now - lastDragSent < 110) return;
  lastDragSent = now;
  const [x, y] = canvasCoords(ev);
  postJson('/api/move_to', { color: draggingColor, px: x, py: y, replan: false });
});
canvas.addEventListener('pointerup', (ev) => {
  if (!draggingColor) return;
  const [x, y] = canvasCoords(ev);
  const col = draggingColor;
  draggingColor = null;
  canvas.classList.remove('dragging');
  postJson('/api/move_to', { color: col, px: x, py: y, replan: true });
});

// Instruction & control buttons
document.getElementById('btnSendInstr').onclick = () => {
  const val = document.getElementById('instrInput').value.trim();
  if (!val) return;
  postJson('/api/instruction', { text: val });
  document.getElementById('instrInput').value = '';
};
document.getElementById('instrInput').addEventListener('keydown', (e) => {
  if (e.key === 'Enter') document.getElementById('btnSendInstr').click();
});
for (const btn of document.querySelectorAll('.quick-btns button')) {
  btn.onclick = () => postJson('/api/instruction', { text: btn.dataset.instr });
}
document.getElementById('btnEmergencyStop').onclick = () => postJson('/api/pause', { reason: '界面一键急停' });
document.getElementById('btnDisturbRed').onclick = () => postJson('/api/disturb', { color: 'red' });
document.getElementById('btnDisturbGreen').onclick = () => postJson('/api/disturb', { color: 'green' });
document.getElementById('btnReset').onclick = () => postJson('/api/reset', {});

// Full-duplex Voice Streaming (16kHz PCM16 -> /ws/voice -> SenseVoice + Silero VAD)
let audioCtx = null;
let mediaStream = null;
let scriptNode = null;
let voiceWs = null;
let continuousVoice = false;
let pttActive = false;

function downsampleTo16kPcm16(float32Buf, inputRate) {
  const targetRate = 16000;
  if (inputRate === targetRate) {
    const out = new Int16Array(float32Buf.length);
    for (let i = 0; i < float32Buf.length; i++) {
      const s = Math.max(-1, Math.min(1, float32Buf[i]));
      out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
    }
    return out;
  }
  const ratio = inputRate / targetRate;
  const newLen = Math.max(1, Math.round(float32Buf.length / ratio));
  const out = new Int16Array(newLen);
  for (let i = 0; i < newLen; i++) {
    const start = Math.floor(i * ratio);
    const end = Math.min(float32Buf.length, Math.floor((i + 1) * ratio));
    let sum = 0;
    let cnt = 0;
    for (let j = start; j < end; j++) { sum += float32Buf[j]; cnt++; }
    const s = Math.max(-1, Math.min(1, cnt > 0 ? sum / cnt : 0));
    out[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  return out;
}

function setVoiceMsg(html) {
  document.getElementById('voiceStatus').innerHTML = html;
}

async function startMicStream() {
  if (audioCtx) return;
  mediaStream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true }
  });
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  const source = audioCtx.createMediaStreamSource(mediaStream);
  scriptNode = audioCtx.createScriptProcessor(2048, 1, 1);

  voiceWs = new WebSocket(wsUrl('/ws/voice'));
  voiceWs.binaryType = 'arraybuffer';
  voiceWs.onopen = () => setVoiceMsg('<strong>已连接语音引擎</strong> · 请直接说话（说「停下 / 哦不对」立刻触发原子回滚）');
  voiceWs.onmessage = (ev) => {
    try {
      const msg = JSON.parse(ev.data);
      if (msg.type === 'vad') {
        if (msg.speaking) setVoiceMsg('<strong>检测到人声...</strong>');
      } else if (msg.type === 'partial') {
        setVoiceMsg(`实时识别：<strong>${msg.text}</strong>`);
      } else if (msg.type === 'barge_in') {
        setVoiceMsg(`<strong>实时语音打断</strong>「${msg.text}」· HybridCache 回滚 ${msg.rollback_ms} ms`);
      } else if (msg.type === 'final') {
        const ms = msg.latency_ms != null ? ` (${msg.latency_ms} ms)` : '';
        setVoiceMsg(`已执行语音指令：<strong>${msg.text}</strong>${ms}`);
      }
    } catch (_) {}
  };
  voiceWs.onclose = () => {
    if (continuousVoice || pttActive) setVoiceMsg('语音连接已断开，请重新开启。');
  };

  scriptNode.onaudioprocess = (ev) => {
    if (!voiceWs || voiceWs.readyState !== WebSocket.OPEN) return;
    if (!continuousVoice && !pttActive) return;
    const pcm = downsampleTo16kPcm16(ev.inputBuffer.getChannelData(0), audioCtx.sampleRate);
    voiceWs.send(pcm.buffer);
  };
  source.connect(scriptNode);
  scriptNode.connect(audioCtx.destination);
}

function stopMicStream() {
  if (voiceWs && voiceWs.readyState === WebSocket.OPEN) {
    try { voiceWs.send(JSON.stringify({ type: 'flush' })); } catch (_) {}
    voiceWs.close();
  }
  voiceWs = null;
  if (scriptNode) { scriptNode.disconnect(); scriptNode = null; }
  if (mediaStream) { mediaStream.getTracks().forEach((t) => t.stop()); mediaStream = null; }
  if (audioCtx) { audioCtx.close(); audioCtx = null; }
}

const btnVoiceToggle = document.getElementById('btnVoiceToggle');
btnVoiceToggle.onclick = async () => {
  if (continuousVoice) {
    continuousVoice = false;
    btnVoiceToggle.classList.remove('voice-on');
    btnVoiceToggle.textContent = '开启持续语音';
    stopMicStream();
    setVoiceMsg('持续语音已关闭。');
    return;
  }
  try {
    continuousVoice = true;
    await startMicStream();
    btnVoiceToggle.classList.add('voice-on');
    btnVoiceToggle.textContent = '关闭持续语音（收音中）';
  } catch (e) {
    continuousVoice = false;
    setVoiceMsg(`无法打开麦克风：${e.message || e}`);
  }
};

const btnPtt = document.getElementById('btnPtt');
btnPtt.addEventListener('pointerdown', async () => {
  if (continuousVoice) return;
  try {
    pttActive = true;
    btnPtt.classList.add('voice-on');
    await startMicStream();
    setVoiceMsg('<strong>按住说话中...</strong> 松开后立刻识别执行');
  } catch (e) {
    pttActive = false;
    btnPtt.classList.remove('voice-on');
    setVoiceMsg(`无法打开麦克风：${e.message || e}`);
  }
});
const releasePtt = () => {
  if (!pttActive) return;
  pttActive = false;
  btnPtt.classList.remove('voice-on');
  if (voiceWs && voiceWs.readyState === WebSocket.OPEN) {
    voiceWs.send(JSON.stringify({ type: 'flush' }));
  }
};
btnPtt.addEventListener('pointerup', releasePtt);
btnPtt.addEventListener('pointerleave', releasePtt);

async function checkVoiceStatus() {
  try {
    const res = await fetch(apiUrl('/api/voice/status'));
    const st = await res.json();
    const pill = document.getElementById('pillVoice');
    if (st.available) {
      pill.textContent = `语音: ${st.backend.includes('sensevoice') ? 'SenseVoice+VAD 就绪' : '本地识别就绪'}`;
      pill.classList.add('ok');
    } else {
      pill.textContent = '语音: 未就绪';
      pill.classList.add('warn');
    }
  } catch (_) {}
}

checkVoiceStatus();
syncLoop();
</script>
</body>
</html>
"""


RUNTIME_KEY = web.AppKey("runtime", R1LiteWebRuntime)


def create_r1lite_app(runtime: R1LiteWebRuntime) -> web.Application:
    app = web.Application()
    app[RUNTIME_KEY] = runtime

    async def on_startup(_app: web.Application) -> None:
        await runtime.start()

    async def on_cleanup(_app: web.Application) -> None:
        await runtime.stop()

    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)

    async def handle_index(_request: web.Request) -> web.Response:
        return web.Response(text=INDEX_HTML, content_type="text/html", charset="utf-8")

    async def handle_health(_request: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "service": "openskydive-qwen-r1lite",
                "hybrid": runtime.orch.planner.telemetry.to_dict(),
                "voice": runtime.voice.status_dict(),
            }
        )

    async def handle_status(_request: web.Request) -> web.Response:
        if not runtime._latest_meta:
            runtime._emit_now()
        return web.json_response(runtime._latest_meta)

    async def handle_voice_status(_request: web.Request) -> web.Response:
        return web.json_response(runtime.voice.status_dict())

    async def handle_sync(request: web.Request) -> web.Response:
        try:
            after = int(request.query.get("after", "0"))
        except ValueError:
            after = 0
        try:
            max_items = max(1, min(6, int(request.query.get("max", "2"))))
        except ValueError:
            max_items = 2
        packets = runtime.get_packets_since(after_seq=after, max_items=max_items)
        return web.Response(body=_pack_packets(packets), content_type="application/octet-stream")

    async def handle_instruction(request: web.Request) -> web.Response:
        data = await request.json()
        text = str(data.get("text") or "").strip()
        if not text:
            return web.json_response({"ok": False, "error": "empty instruction"}, status=400)
        barge_in = bool(data.get("barge_in", False))
        if is_stop_command(text):
            rb_ms = runtime.orch.pause_and_stop(reason="指令急停")
            return web.json_response({"ok": True, "action": "stop", "rollback_ms": round(rb_ms, 3)})
        runtime.orch.set_instruction(text, count_as_change=True, barge_in=barge_in)
        return web.json_response(
            {
                "ok": True,
                "instruction": runtime.orch.instruction,
                "hybrid": runtime.orch.planner.telemetry.to_dict(),
            }
        )

    async def handle_pause(request: web.Request) -> web.Response:
        try:
            data = await request.json()
        except Exception:  # noqa: BLE001
            data = {}
        reason = str(data.get("reason") or "手动急停")
        rb_ms = runtime.orch.pause_and_stop(reason=reason)
        return web.json_response(
            {
                "ok": True,
                "rollback_ms": round(rb_ms, 3),
                "rollback_count": runtime.orch.planner.telemetry.rollback_count,
            }
        )

    async def handle_camera(request: web.Request) -> web.Response:
        data = await request.json()
        cam = str(data.get("camera") or "").strip()
        if cam not in runtime.env.camera_presets:
            return web.json_response({"ok": False, "error": f"unknown camera: {cam}"}, status=400)
        runtime.env.set_camera(cam)
        runtime._emit_now()
        return web.json_response({"ok": True, "camera": runtime.env.camera_name})

    async def handle_disturb(request: web.Request) -> web.Response:
        data = await request.json()
        col = BlockColor.parse(str(data.get("color") or "red"))
        if col is None:
            return web.json_response({"ok": False, "error": "invalid color"}, status=400)
        rng = np.random.default_rng()
        if "x" in data and "y" in data:
            tx, ty = float(data["x"]), float(data["y"])
        else:
            tx = float(rng.uniform(0.39, 0.59))
            ty = float(rng.uniform(-0.14, 0.14))
        dist_cm = runtime.orch.disturb_move_block(col, (tx, ty), force_replan=True)
        return web.json_response({"ok": True, "color": col.value, "dist_cm": round(dist_cm, 1), "xy": [round(tx, 3), round(ty, 3)]})

    async def handle_move_to(request: web.Request) -> web.Response:
        data = await request.json()
        col = BlockColor.parse(str(data.get("color") or ""))
        if col is None:
            return web.json_response({"ok": False, "error": "invalid color"}, status=400)
        px = float(data.get("px", 0.0))
        py = float(data.get("py", 0.0))
        replan = bool(data.get("replan", True))
        xy = runtime.env.unproject_pixel_to_table_xy(px, py)
        if xy is None:
            return web.json_response({"ok": False, "error": "unproject failed"}, status=400)
        if replan:
            dist_cm = runtime.orch.disturb_move_block(col, xy, force_replan=True)
        else:
            dist_cm, _ = runtime.env.displace_block(col, xy)
        return web.json_response({"ok": True, "color": col.value, "xy": [round(xy[0], 3), round(xy[1], 3)], "dist_cm": round(dist_cm, 1)})

    async def handle_reset(_request: web.Request) -> web.Response:
        runtime.orch.reset_all()
        runtime._emit_now()
        return web.json_response({"ok": True})

    async def handle_voice_chunk(request: web.Request) -> web.Response:
        if not runtime.voice.available:
            return web.json_response({"ok": False, "events": [], "error": runtime.voice.reason}, status=503)
        sid = request.query.get("session_id") or str(uuid.uuid4())
        flush = request.query.get("flush") in ("1", "true", "yes")
        pcm = await request.read()
        sess, fired = runtime._get_or_create_http_voice_session(sid)
        if sess is None:
            return web.json_response({"ok": False, "events": []}, status=503)
        if hasattr(sess, "set_agent_active"):
            sess.set_agent_active(runtime.orch.controller.active_color is not None)
        raw_events: list[dict[str, Any]] = []
        if pcm:
            raw_events.extend(await asyncio.to_thread(sess.feed_pcm16, pcm))
        if flush:
            raw_events.extend(await asyncio.to_thread(sess.flush))
        out_events, fired = runtime.handle_voice_events(raw_events, barge_in_fired=fired)
        runtime._update_http_voice_fired(sid, fired)
        return web.json_response({"ok": True, "session_id": sid, "events": out_events})

    async def handle_voice_ws(request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=25.0)
        await ws.prepare(request)
        if not runtime.voice.available:
            await ws.send_json({"type": "error", "message": runtime.voice.reason or "voice unavailable"})
            await ws.close()
            return ws

        sess = runtime.voice.create_session()
        if sess is None:
            await ws.send_json({"type": "error", "message": "failed to create voice session"})
            await ws.close()
            return ws

        await ws.send_json({"type": "ready", **runtime.voice.status_dict()})
        barge_in_fired = False
        try:
            async for msg in ws:
                if hasattr(sess, "set_agent_active"):
                    sess.set_agent_active(runtime.orch.controller.active_color is not None)
                if msg.type == WSMsgType.BINARY and msg.data:
                    raw_events = await asyncio.to_thread(sess.feed_pcm16, msg.data)
                    out_events, barge_in_fired = runtime.handle_voice_events(raw_events, barge_in_fired=barge_in_fired)
                    for ev in out_events:
                        await ws.send_json(ev)
                elif msg.type == WSMsgType.TEXT:
                    try:
                        payload = json.loads(msg.data)
                    except json.JSONDecodeError:
                        continue
                    if payload.get("type") == "flush":
                        raw_events = await asyncio.to_thread(sess.flush)
                        out_events, barge_in_fired = runtime.handle_voice_events(raw_events, barge_in_fired=barge_in_fired)
                        for ev in out_events:
                            await ws.send_json(ev)
                    elif payload.get("type") == "reset":
                        if hasattr(sess, "reset"):
                            sess.reset()
                        barge_in_fired = False
                elif msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                    break
        finally:
            await ws.close()
        return ws

    app.router.add_get("/", handle_index)
    app.router.add_get("/index.html", handle_index)
    app.router.add_get("/health", handle_health)
    app.router.add_get("/api/status", handle_status)
    app.router.add_get("/api/voice/status", handle_voice_status)
    app.router.add_get("/api/sync", handle_sync)
    app.router.add_post("/api/instruction", handle_instruction)
    app.router.add_post("/api/pause", handle_pause)
    app.router.add_post("/api/camera", handle_camera)
    app.router.add_post("/api/disturb", handle_disturb)
    app.router.add_post("/api/move_to", handle_move_to)
    app.router.add_post("/api/reset", handle_reset)
    app.router.add_post("/api/voice/chunk", handle_voice_chunk)
    app.router.add_get("/ws/voice", handle_voice_ws)
    return app
