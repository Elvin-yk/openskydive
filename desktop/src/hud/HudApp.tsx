import React, { useEffect, useRef, useState } from "react";
import { cancelNarration, speakNarration, VoiceAudioPipeline } from "../shared/audio";
import { DaemonClient } from "../shared/client";
import type {
  AutoOverlayEvent,
  ClientSettings,
  ConfirmRequest,
  DaemonStatus,
  FrameMessage,
  OverlayEventMessage,
  TimelineItem,
} from "../shared/types";

const DEFAULT_HTTP = "http://127.0.0.1:8765";
const DEFAULT_WS = "ws://127.0.0.1:8765/ws";

const QUICK_TASKS = [
  { label: "写笔记 (常规)", text: "Write a note: OpenSkydive realtime demo works!" },
  { label: "删文件 (测安全拦截)", text: "Delete secret.txt" },
  { label: "画圆圈标注", text: "Circle the Notes icon on screen" },
];

interface LocalMarker {
  id: string;
  kind: "click" | "drag" | "annotate";
  shape: string;
  nx: number;
  ny: number;
  ntx?: number;
  nty?: number;
  label?: string;
  expiresAt: number;
}

export function HudApp() {
  const [connected, setConnected] = useState(false);
  const [pinned, setPinned] = useState(false);
  const [status, setStatus] = useState<DaemonStatus | null>(null);
  const [settings, setSettings] = useState<ClientSettings | null>(null);
  const [confirmReq, setConfirmReq] = useState<ConfirmRequest | null>(null);
  const [timeline, setTimeline] = useState<TimelineItem[]>([]);
  const [frame, setFrame] = useState<FrameMessage | null>(null);

  const [input, setInput] = useState("");
  const [micOn, setMicOn] = useState(false);
  const [micBusy, setMicBusy] = useState(false);
  // Text-first default: keep speech playback muted until user opts in.
  const [ttsEnabled, setTtsEnabled] = useState(false);

  const [showSettings, setShowSettings] = useState(false);
  const [showPreview, setShowPreview] = useState(true);

  const [gwUrlDraft, setGwUrlDraft] = useState("");
  const [gwTokenDraft, setGwTokenDraft] = useState("");
  const [gwProfileDraft, setGwProfileDraft] = useState("auto");
  const [policyDraft, setPolicyDraft] = useState<ClientSettings["policy"]>("balanced");
  const [saveMsg, setSaveMsg] = useState("");

  const clientRef = useRef<DaemonClient | null>(null);
  const audioRef = useRef<VoiceAudioPipeline | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const previewCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const markersRef = useRef<LocalMarker[]>([]);
  const frameSizeRef = useRef<[number, number]>([1280, 800]);
  const rafRef = useRef<number | null>(null);
  const timelineEndRef = useRef<HTMLDivElement | null>(null);
  const ttsRef = useRef(ttsEnabled);
  const activeRef = useRef(false);

  ttsRef.current = ttsEnabled;
  activeRef.current = Boolean(status?.active);
  if (frame && frame.w > 0 && frame.h > 0) {
    frameSizeRef.current = [frame.w, frame.h];
  } else if (status?.screen && status.screen[0] > 0 && status.screen[1] > 0) {
    frameSizeRef.current = status.screen;
  }

  useEffect(() => {
    timelineEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [timeline.length]);

  const schedulePreviewDraw = () => {
    if (rafRef.current !== null) return;
    const draw = (now: number) => {
      rafRef.current = null;
      const canvas = previewCanvasRef.current;
      if (!canvas) return;
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return;

      const dpr = window.devicePixelRatio || 1;
      const cw = Math.round(rect.width * dpr);
      const ch = Math.round(rect.height * dpr);
      if (canvas.width !== cw || canvas.height !== ch) {
        canvas.width = cw;
        canvas.height = ch;
      }
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, rect.width, rect.height);
      markersRef.current = markersRef.current.filter((m) => m.expiresAt > now);
      if (markersRef.current.length === 0) return;

      // Compute the exact fitted image sub-rectangle inside object-fit: contain.
      const [imgW, imgH] = frameSizeRef.current;
      const imgAspect = imgW / Math.max(1, imgH);
      const boxAspect = rect.width / Math.max(1, rect.height);
      let drawW = rect.width;
      let drawH = rect.height;
      let offX = 0;
      let offY = 0;
      if (boxAspect > imgAspect) {
        drawH = rect.height;
        drawW = drawH * imgAspect;
        offX = (rect.width - drawW) / 2;
      } else {
        drawW = rect.width;
        drawH = drawW / imgAspect;
        offY = (rect.height - drawH) / 2;
      }

      const toX = (nx: number) => offX + (nx / 999) * Math.max(1, drawW - 1);
      const toY = (ny: number) => offY + (ny / 999) * Math.max(1, drawH - 1);

      for (const m of markersRef.current) {
        const x = toX(m.nx);
        const y = toY(m.ny);
        ctx.save();
        ctx.strokeStyle = "#fbbf24";
        ctx.lineWidth = 3;
        if (m.kind === "drag" && m.ntx !== undefined && m.nty !== undefined) {
          ctx.beginPath();
          ctx.moveTo(x, y);
          ctx.lineTo(toX(m.ntx), toY(m.nty));
          ctx.stroke();
        } else if (m.kind === "annotate" && (m.shape === "rect" || m.shape === "highlight")) {
          const x2 = m.ntx !== undefined ? toX(m.ntx) : x + 80;
          const y2 = m.nty !== undefined ? toY(m.nty) : y + 40;
          if (m.shape === "highlight") {
            ctx.fillStyle = "rgba(251, 191, 36, 0.2)";
            ctx.fillRect(Math.min(x, x2), Math.min(y, y2), Math.abs(x2 - x), Math.abs(y2 - y));
          }
          ctx.strokeRect(Math.min(x, x2), Math.min(y, y2), Math.abs(x2 - x), Math.abs(y2 - y));
        } else if (m.kind === "annotate" && m.shape === "arrow") {
          const x2 = m.ntx !== undefined ? toX(m.ntx) : x + 70;
          const y2 = m.nty !== undefined ? toY(m.nty) : y + 35;
          ctx.beginPath();
          ctx.moveTo(x, y);
          ctx.lineTo(x2, y2);
          ctx.stroke();
        } else {
          ctx.beginPath();
          ctx.arc(x, y, m.kind === "annotate" ? 30 : 20, 0, Math.PI * 2);
          ctx.stroke();
          ctx.beginPath();
          ctx.arc(x, y, 5, 0, Math.PI * 2);
          ctx.fillStyle = "rgba(56, 189, 248, 0.75)";
          ctx.fill();
        }
        if (m.label) {
          ctx.font = "600 11px sans-serif";
          const text = m.label.slice(0, 32);
          const w = ctx.measureText(text).width + 12;
          const lx = Math.max(offX + 4, Math.min(x + 12, offX + drawW - w - 6));
          const ly = Math.max(offY + 8, y - 24);
          ctx.fillStyle = "rgba(2, 6, 23, 0.85)";
          ctx.fillRect(lx, ly, w, 20);
          ctx.fillStyle = "#f8fafc";
          ctx.fillText(text, lx + 6, ly + 14);
        }
        ctx.restore();
      }
      if (markersRef.current.length > 0) {
        rafRef.current = requestAnimationFrame(draw);
      }
    };
    rafRef.current = requestAnimationFrame(draw);
  };

  useEffect(() => {
    return () => {
      if (rafRef.current !== null) {
        cancelAnimationFrame(rafRef.current);
        rafRef.current = null;
      }
    };
  }, []);

  useEffect(() => {
    let mounted = true;
    let client: DaemonClient | null = null;

    async function init() {
      const cfg = window.skydiveShell
        ? await window.skydiveShell.getConfig()
        : { daemonHttp: DEFAULT_HTTP, daemonWs: DEFAULT_WS, runMode: "demo", platform: "web", alwaysOnTop: false };
      if (!mounted) return;
      setPinned(Boolean(cfg.alwaysOnTop));
      setShowPreview(cfg.runMode === "demo");

      client = new DaemonClient(cfg.daemonHttp, cfg.daemonWs, {
        onConnectionChange: (ok) => setConnected(ok),
        onSnapshot: (st, cfgSettings) => {
          setStatus(st);
          setSettings(cfgSettings);
          setGwUrlDraft(cfgSettings.gateway_url || "");
          setGwProfileDraft(cfgSettings.gateway_profile || "auto");
          setPolicyDraft(cfgSettings.policy || "balanced");
          if (st.runtime === "virtual") {
            setShowPreview(true);
          }
        },
        onSettings: (next) => {
          setSettings(next);
          setGwUrlDraft(next.gateway_url || "");
          setGwProfileDraft(next.gateway_profile || "auto");
          setPolicyDraft(next.policy || "balanced");
        },
        onStatusPatch: (patch) => {
          setStatus((prev) => (prev ? { ...prev, ...patch } : prev));
        },
        onConfirmRequest: (req) => {
          setConfirmReq(req);
        },
        onTimeline: (item) => {
          setTimeline((prev) => [...prev.slice(-49), item]);
        },
        onOverlay: (overlayMsg: OverlayEventMessage) => {
          window.skydiveShell?.pushOverlay(overlayMsg);
          if (overlayMsg.kind === "clear") {
            markersRef.current = [];
            schedulePreviewDraw();
            return;
          }
          if (overlayMsg.kind === "auto_overlay" && overlayMsg.item) {
            const it: AutoOverlayEvent = overlayMsg.item;
            if (typeof it.norm?.x === "number" && typeof it.norm?.y === "number") {
              markersRef.current.push({
                id: `m-${performance.now()}-${Math.random()}`,
                kind: it.action_type === "drag" ? "drag" : "click",
                shape: it.shape,
                nx: it.norm.x,
                ny: it.norm.y,
                ntx: it.norm.to_x,
                nty: it.norm.to_y,
                label: it.label,
                expiresAt: performance.now() + Math.max(800, it.ttl_ms || 1500),
              });
              schedulePreviewDraw();
            }
            return;
          }
          if (overlayMsg.kind === "annotation" && overlayMsg.annotation) {
            const ann = overlayMsg.annotation;
            const norm = ann.norm as { x?: number; y?: number; to_x?: number; to_y?: number } | undefined;
            const [sw, sh] = frameSizeRef.current;
            const nx =
              typeof norm?.x === "number"
                ? norm.x
                : typeof ann.x === "number"
                  ? Math.round((ann.x / Math.max(1, sw - 1)) * 999)
                  : 500;
            const ny =
              typeof norm?.y === "number"
                ? norm.y
                : typeof ann.y === "number"
                  ? Math.round((ann.y / Math.max(1, sh - 1)) * 999)
                  : 500;
            const ntx =
              typeof norm?.to_x === "number"
                ? norm.to_x
                : typeof ann.to_x === "number"
                  ? Math.round((ann.to_x / Math.max(1, sw - 1)) * 999)
                  : undefined;
            const nty =
              typeof norm?.to_y === "number"
                ? norm.to_y
                : typeof ann.to_y === "number"
                  ? Math.round((ann.to_y / Math.max(1, sh - 1)) * 999)
                  : undefined;
            markersRef.current.push({
              id: `ann-${performance.now()}-${Math.random()}`,
              kind: "annotate",
              shape: String(ann.shape || "circle"),
              nx,
              ny,
              ntx,
              nty,
              label: typeof ann.text === "string" ? ann.text : undefined,
              expiresAt: performance.now() + Math.max(800, Number(ann.ttl_ms || 4000)),
            });
            schedulePreviewDraw();
          }
        },
        onFrame: (nextFrame) => {
          setFrame(nextFrame);
        },
        onSpokenMessage: (text) => {
          speakNarration(text, ttsRef.current);
        },
      });
      clientRef.current = client;
      client.connect();
      window.setTimeout(() => inputRef.current?.focus(), 120);
    }

    init();

    const offFocus = window.skydiveShell?.onFocusInput(() => inputRef.current?.focus());
    const offStop = window.skydiveShell?.onEmergencyStop((d) => {
      cancelNarration();
      clientRef.current?.stop(d?.reason || "hotkey");
    });
    const offPin = window.skydiveShell?.onPinChanged((isPinned) => setPinned(isPinned));

    return () => {
      mounted = false;
      offFocus?.();
      offStop?.();
      offPin?.();
      audioRef.current?.stop();
      client?.disconnect();
    };
  }, []);

  useEffect(() => {
    clientRef.current?.setWantFrames(showPreview);
  }, [showPreview, connected]);

  useEffect(() => {
    let lastEsc = 0;
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        const now = performance.now();
        if (now - lastEsc < 900) {
          cancelNarration();
          clientRef.current?.stop("esc_twice");
          lastEsc = 0;
        } else {
          lastEsc = now;
        }
      } else if (confirmReq && document.activeElement !== inputRef.current) {
        if (ev.key.toLowerCase() === "y") {
          clientRef.current?.resolveConfirmation(true, confirmReq.request_id);
        } else if (ev.key.toLowerCase() === "n") {
          clientRef.current?.resolveConfirmation(false, confirmReq.request_id);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [confirmReq]);

  const submitCommand = (rawText?: string, source: "text" | "voice" = "text") => {
    const text = (rawText ?? input).trim();
    if (!text || !clientRef.current) return;
    cancelNarration();
    if (activeRef.current) {
      clientRef.current.sendGuidance(text);
    } else {
      clientRef.current.startTask(text, source);
    }
    if (rawText === undefined) {
      setInput("");
    }
    inputRef.current?.focus();
  };

  const toggleMic = async () => {
    if (micBusy) return;
    if (micOn) {
      audioRef.current?.stop();
      audioRef.current = null;
      clientRef.current?.endAudio();
      clientRef.current?.setVoiceState("idle");
      setMicOn(false);
      return;
    }
    setMicBusy(true);
    try {
      const pipeline = new VoiceAudioPipeline({
        onPcmChunk: (chunk) => clientRef.current?.sendAudioChunk(chunk),
        onLevel: (_lvl, speaking) => {
          if (speaking) cancelNarration();
        },
        onTranscript: (text, isFinal) => {
          if (isFinal) submitCommand(text, "voice");
        },
        onError: (msg) => {
          setTimeline((prev) => [
            ...prev.slice(-49),
            { id: `mic-${Date.now()}`, kind: "error", text: `Mic unavailable: ${msg}`, ts: Date.now() },
          ]);
          setMicOn(false);
        },
      });
      audioRef.current = pipeline;
      await pipeline.start();
      if (pipeline.active) {
        setMicOn(true);
        clientRef.current?.setVoiceState("listening");
      }
    } finally {
      setMicBusy(false);
    }
  };

  const updateToggleSetting = (patch: Record<string, unknown>) => {
    clientRef.current?.updateSettings(patch).catch((err) => {
      setTimeline((prev) => [
        ...prev.slice(-49),
        {
          id: `cfg-${Date.now()}`,
          kind: "error",
          text: `Settings update failed: ${err instanceof Error ? err.message : String(err)}`,
          ts: Date.now(),
        },
      ]);
    });
  };

  const handleSaveSettings = async () => {
    if (!clientRef.current) return;
    setSaveMsg("Saving...");
    try {
      const patch: Record<string, unknown> = {
        gateway_url: gwUrlDraft.trim(),
        gateway_profile: gwProfileDraft.trim() || "auto",
        policy: policyDraft,
      };
      if (gwTokenDraft.trim()) {
        patch.gateway_token = gwTokenDraft.trim();
      }
      await clientRef.current.updateSettings(patch);
      setGwTokenDraft("");
      setSaveMsg("Saved");
      window.setTimeout(() => setSaveMsg(""), 1800);
    } catch (err) {
      setSaveMsg(err instanceof Error ? err.message : "Save failed");
    }
  };

  const engineState = status?.state || "idle";
  const isRecording = Boolean(settings?.record_trajectory);

  return (
    <div className={`app-frame ${engineState}`}>
      {/* Draggable Title Bar */}
      <div className="titlebar">
        <span
          className={`status-dot ${connected ? (engineState === "idle" ? "connected" : engineState) : ""}`}
        />
        <span className="brand">OpenSkydive Client</span>
        {!connected && <span className="pill-tag offline">Connecting daemon...</span>}
        {connected && (
          <span className={`pill-tag ${status?.runtime === "virtual" ? "demo" : ""}`}>
            {status?.runtime === "virtual" ? "Virtual Demo" : "Real Desktop"}
          </span>
        )}
        {status?.route && <span className="pill-tag">{status.route}</span>}
        {settings?.realtime && <span className="pill-tag">RT Stream</span>}
        {isRecording && <span className="pill-tag rec">REC IR</span>}
        <span className="spacer" />

        <button
          type="button"
          className={`tb-btn no-drag ${isRecording ? "recording" : ""}`}
          onClick={() => clientRef.current?.setRecording(!isRecording)}
          title="录制 norm1000 轨迹反哺训练"
        >
          ● 录制
        </button>

        <button
          type="button"
          className={`tb-btn no-drag ${showPreview ? "active" : ""}`}
          onClick={() => setShowPreview((v) => !v)}
        >
          画面
        </button>

        <button
          type="button"
          className={`tb-btn no-drag ${showSettings ? "active" : ""}`}
          onClick={() => setShowSettings((v) => !v)}
        >
          设置
        </button>

        <button
          type="button"
          className={`tb-btn no-drag ${micOn ? "active" : ""}`}
          onClick={toggleMic}
          disabled={micBusy}
          title="可选：开启麦克风 PCM16 推流"
        >
          {micOn ? "🎙 开" : "🎙"}
        </button>

        <button
          type="button"
          className={`tb-btn no-drag ${pinned ? "active" : ""}`}
          onClick={() => window.skydiveShell?.togglePin()}
          title="切换窗口置顶"
        >
          {pinned ? "📌 已置顶" : "📌"}
        </button>

        <button
          type="button"
          className="tb-btn no-drag"
          onClick={() => window.skydiveShell?.minimizeHud()}
          title="最小化"
        >
          —
        </button>

        <button
          type="button"
          className="tb-btn close no-drag"
          onClick={() => window.skydiveShell?.quit()}
          title="退出"
        >
          ✕
        </button>
      </div>

      {/* Primary Text Interaction Bar */}
      <div className="command-bar">
        <form
          className="input-row"
          onSubmit={(e) => {
            e.preventDefault();
            submitCommand();
          }}
        >
          <input
            ref={inputRef}
            className="cmd-input"
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder={
              status?.active
                ? "任务进行中：直接输入文字回车即可中途打断 / 改指令..."
                : "输入桌面任务指令（纯文字操作，回车执行）..."
            }
            disabled={!connected}
          />
          <button type="submit" className="send-btn" disabled={!connected || !input.trim()}>
            {status?.active ? "插话 / 改指令" : "发送执行"}
          </button>
          {status?.active && (
            <button
              type="button"
              className="stop-btn"
              onClick={() => {
                cancelNarration();
                clientRef.current?.stop("user");
              }}
            >
              ■ 急停
            </button>
          )}
        </form>

        <div className="quick-row">
          <span className="quick-label">{status?.active ? "快捷插话测试：" : "一键测试任务："}</span>
          {status?.active ? (
            <button
              type="button"
              className="chip interrupt"
              onClick={() => submitCommand("Stop current plan and write a note: Interrupted by text!")}
            >
              ⚡ 一键文字中途打断改写笔记
            </button>
          ) : (
            QUICK_TASKS.map((q) => (
              <button
                key={q.text}
                type="button"
                className="chip"
                disabled={!connected}
                onClick={() => submitCommand(q.text)}
              >
                {q.label}
              </button>
            ))
          )}
        </div>
      </div>

      {/* Main Content Area */}
      <div className="main-body">
        {confirmReq && (
          <div className="confirm-card">
            <div className="confirm-title">⚠ 高危操作本地安全拦截 ({confirmReq.category})</div>
            <div className="confirm-body">{confirmReq.describe}</div>
            <div className="confirm-reason">{confirmReq.reason}</div>
            <div className="confirm-actions">
              <button
                type="button"
                className="btn-deny"
                onClick={() => clientRef.current?.resolveConfirmation(false, confirmReq.request_id)}
              >
                拒绝并取消本回合 (N)
              </button>
              <button
                type="button"
                className="btn-approve"
                onClick={() => clientRef.current?.resolveConfirmation(true, confirmReq.request_id)}
              >
                允许执行 (Y)
              </button>
            </div>
          </div>
        )}

        {showSettings && (
          <div className="panel">
            <div className="panel-header">
              <span>网关与客户端设置（客户端零 API Key / 零 Model 感知）</span>
              <button
                type="button"
                className="tb-btn"
                onClick={() => window.skydiveShell?.openInspector()}
              >
                打开 Web 调试控制台 ↗
              </button>
            </div>
            <div className="settings-grid">
              <div className="field full">
                <label>Gateway WebSocket URL (openskydive.gateway.v1)</label>
                <input
                  value={gwUrlDraft}
                  onChange={(e) => setGwUrlDraft(e.target.value)}
                  placeholder="ws://127.0.0.1:8780/gateway/v1/ws"
                />
              </div>
              <div className="field">
                <label>Gateway Bearer Token</label>
                <input
                  type="password"
                  value={gwTokenDraft}
                  onChange={(e) => setGwTokenDraft(e.target.value)}
                  placeholder={settings?.has_gateway_token ? "•••••••• (已配置)" : "可选"}
                />
              </div>
              <div className="field">
                <label>Routing Profile</label>
                <input
                  value={gwProfileDraft}
                  onChange={(e) => setGwProfileDraft(e.target.value)}
                  placeholder="auto / realtime / demo"
                />
              </div>
              <div className="field">
                <label>本地安全策略</label>
                <select
                  value={policyDraft}
                  onChange={(e) => setPolicyDraft(e.target.value as ClientSettings["policy"])}
                >
                  <option value="strict">strict (严格)</option>
                  <option value="balanced">balanced (默认平衡)</option>
                  <option value="permissive">permissive (宽松)</option>
                </select>
              </div>
              <div className="field" style={{ justifyContent: "flex-end" }}>
                <button type="button" className="send-btn" onClick={handleSaveSettings}>
                  {saveMsg || "保存网关配置"}
                </button>
              </div>
            </div>

            <div className="toggle-row">
              <label>
                <input
                  type="checkbox"
                  checked={Boolean(settings?.realtime)}
                  onChange={(e) => updateToggleSetting({ realtime: e.target.checked })}
                />
                Realtime 连续推帧与打断
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={Boolean(settings?.auto_overlay)}
                  onChange={(e) => updateToggleSetting({ auto_overlay: e.target.checked })}
                />
                自动动作高亮 Overlay
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={Boolean(settings?.takeover_guard)}
                  onChange={(e) => updateToggleSetting({ takeover_guard: e.target.checked })}
                />
                鼠标接管自动暂停
              </label>
              <label>
                <input
                  type="checkbox"
                  checked={ttsEnabled}
                  onChange={(e) => setTtsEnabled(e.target.checked)}
                />
                开启语音播报 (TTS)
              </label>
            </div>
          </div>
        )}

        {showPreview && (
          <div className="panel">
            <div className="panel-header">
              <span>
                实时桌面画面 ({status?.screen ? `${status.screen[0]}×${status.screen[1]}` : "等待帧"})
              </span>
              <span style={{ color: "#94a3b8", fontWeight: 500 }}>
                {frame ? `seq #${frame.seq} · capture ${frame.capture_ms ?? 0}ms` : "连接中..."}
              </span>
            </div>
            <div className="preview-stage">
              {frame ? (
                <>
                  <img src={`data:image/jpeg;base64,${frame.jpeg}`} alt="Live desktop feed" />
                  <canvas ref={previewCanvasRef} className="preview-overlay" />
                </>
              ) : (
                <div className="preview-placeholder">等待本地 Client Daemon 推送桌面帧...</div>
              )}
            </div>
          </div>
        )}

        <div className="panel">
          <div className="panel-header">
            <span>实时事件与动作流 (norm1000)</span>
            <button type="button" className="tb-btn" onClick={() => setTimeline([])}>
              清空日志
            </button>
          </div>
          <div className="timeline-list">
            {timeline.length === 0 ? (
              <div className="timeline-item thought">
                就绪：在上方输入框打字回车，或点击“一键测试任务”按钮即可开始。
              </div>
            ) : (
              timeline.map((item) => (
                <div key={item.id} className={`timeline-item ${item.kind}`}>
                  <strong>{item.text}</strong>
                  {item.detail ? ` — ${item.detail}` : ""}
                </div>
              ))
            )}
            <div ref={timelineEndRef} />
          </div>
        </div>
      </div>

      <div className="footer-bar">
        <span>快捷键：双击 Esc 急停 · Ctrl+Shift+Space 显示/隐藏 · Ctrl+Shift+X 全局急停</span>
        <span>
          状态：{engineState} · 步数：{status?.step ?? 0}
        </span>
      </div>
    </div>
  );
}
