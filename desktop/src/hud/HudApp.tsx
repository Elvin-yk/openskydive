import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { cancelNarration, speakNarration, VoiceAudioPipeline } from "../shared/audio";
import { DaemonClient, type StreamingAudioHandle } from "../shared/client";
import type {
  ClientSettings,
  ConfirmRequest,
  DaemonStatus,
  OverlayEventMessage,
  TimelineItem,
} from "../shared/types";

const DEFAULT_HTTP = "http://127.0.0.1:9998";
const DEFAULT_WS = "ws://127.0.0.1:9998/ws";

const COLLAPSED_W = 92;
const COLLAPSED_H = 92;
const EXPANDED_W = 420;
const STATUS_TOAST_W = 300;
const STATUS_TOAST_H = 148;

function isLocalUrl(url: string): boolean {
  const low = (url || "").toLowerCase();
  return low.includes("127.0.0.1") || low.includes("localhost") || low.includes("::1");
}

const VOICE_STOP_SUBSTRINGS_ZH = ["停", "别动", "别点", "暂停", "取消", "算了", "不要动"];
const VOICE_STOP_WORDS_EN = new Set(["stop", "halt", "cancel", "abort", "pause"]);

function isVoiceStopCommand(raw: string): boolean {
  const cleaned = raw
    .trim()
    .toLowerCase()
    .replace(/^[，,。.！!？?、\s]+|[，,。.！!？?、\s]+$/g, "");
  if (!cleaned) return false;
  // Match any short stop phrase (<= 10 chars, e.g. "停停下", "快停", "先停一下", "stop now").
  if (cleaned.length <= 10 && VOICE_STOP_SUBSTRINGS_ZH.some((kw) => cleaned.includes(kw))) {
    return true;
  }
  const words = cleaned.split(/\s+/);
  return words.length <= 3 && words.some((w) => VOICE_STOP_WORDS_EN.has(w));
}

const SINGLE_CHAR_VALID_COMMANDS = new Set(["上", "下", "左", "右"]);

function isLikelyVoiceNoiseWhenIdle(raw: string): boolean {
  const cleaned = raw
    .trim()
    .toLowerCase()
    .replace(/^[，,。.！!？?、\s]+|[，,。.！!？?、\s]+$/g, "");
  if (!cleaned) return true;
  if (SINGLE_CHAR_VALID_COMMANDS.has(cleaned)) return false;
  // Drop single-char non-command noise or repeated-character echo ("你你你你你").
  if (cleaned.length <= 1) return true;
  if (/^(.)\1{2,}$/.test(cleaned)) return true;
  return false;
}

function MicIcon({ size = 16 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round">
      <rect x="9" y="2" width="6" height="12" rx="3" />
      <path d="M5 10a7 7 0 0 0 14 0" />
      <line x1="12" y1="17" x2="12" y2="21" />
      <line x1="9" y1="21" x2="15" y2="21" />
    </svg>
  );
}

function SendIcon({ size = 15 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round">
      <line x1="22" y1="2" x2="11" y2="13" />
      <polygon points="22 2 15 22 11 13 2 9 22 2" />
    </svg>
  );
}

function OrbLogoIcon() {
  return (
    <svg width="24" height="24" viewBox="0 0 24 24" fill="none">
      <path
        d="M12 3.2c4.4 0 8 3.2 8.7 7.4-.9-.8-2.2-1.3-3.7-1.3-2.1 0-3.8 1-5 2.4-1.2-1.4-2.9-2.4-5-2.4-1.5 0-2.8.5-3.7 1.3C4 6.4 7.6 3.2 12 3.2Z"
        fill="rgba(255,255,255,0.95)"
      />
      <path
        d="M12 11.7v6.6m0 0-2.6-2.4M12 18.3l2.6-2.4"
        stroke="rgba(255,255,255,0.95)"
        strokeWidth="2.1"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function HudApp() {
  const [connected, setConnected] = useState(false);
  const [pinned, setPinned] = useState(true);
  const [status, setStatus] = useState<DaemonStatus | null>(null);
  const [settings, setSettings] = useState<ClientSettings | null>(null);
  const [confirmReq, setConfirmReq] = useState<ConfirmRequest | null>(null);
  const [latestNotice, setLatestNotice] = useState<TimelineItem | null>(null);
  const [history, setHistory] = useState<TimelineItem[]>([]);
  const [showHistory, setShowHistory] = useState(false);

  const [expanded, setExpanded] = useState(true);
  const [shareHud, setShareHud] = useState(false);
  const [demo, setDemo] = useState(false);
  const [input, setInput] = useState("");
  const [micOn, setMicOn] = useState(false);
  const [transcribing, setTranscribing] = useState(false);
  const [audioLevel, setAudioLevel] = useState(0);
  const [voiceHint, setVoiceHint] = useState("");
  const [toastText, setToastText] = useState("");
  const [dispatchError, setDispatchError] = useState("");

  const clientRef = useRef<DaemonClient | null>(null);
  const audioRef = useRef<VoiceAudioPipeline | null>(null);
  const streamAsrRef = useRef<StreamingAudioHandle | null>(null);
  const partialStoppedRef = useRef(false);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const popoverRef = useRef<HTMLDivElement | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const settingsRef = useRef<ClientSettings | null>(null);
  const statusRef = useRef<DaemonStatus | null>(null);
  const expandedRef = useRef(false);
  const micOnRef = useRef(false);
  const transcribingRef = useRef(false);
  const sttQueueRef = useRef<Blob[]>([]);
  const sttBusyRef = useRef(false);

  settingsRef.current = settings;
  statusRef.current = status;
  expandedRef.current = expanded;
  micOnRef.current = micOn;
  transcribingRef.current = transcribing;

  // Drag detection state for the floating orb.
  const dragRef = useRef<{
    active: boolean;
    moved: boolean;
    startScreenX: number;
    startScreenY: number;
    lastScreenX: number;
    lastScreenY: number;
  }>({
    active: false,
    moved: false,
    startScreenX: 0,
    startScreenY: 0,
    lastScreenX: 0,
    lastScreenY: 0,
  });

  const showBriefToast = useCallback((msg: string, ms = 3200) => {
    setToastText(msg);
    if (toastTimerRef.current !== null) {
      window.clearTimeout(toastTimerRef.current);
    }
    toastTimerRef.current = window.setTimeout(() => {
      setToastText("");
      toastTimerRef.current = null;
    }, ms);
  }, []);

  const syncWindowLayout = useCallback(() => {
    if (!window.skydiveShell?.setOrbLayout) return;
    const forceOpen = Boolean(confirmReq);
    if (expanded || forceOpen) {
      const popH = popoverRef.current ? Math.ceil(popoverRef.current.getBoundingClientRect().height) : 132;
      const totalH = Math.min(540, Math.max(168, popH + 104));
      window.skydiveShell.setOrbLayout({
        expanded: true,
        width: EXPANDED_W,
        height: totalH,
      });
      return;
    }
    if (micOn || transcribing || toastText) {
      window.skydiveShell.setOrbLayout({
        expanded: false,
        width: STATUS_TOAST_W,
        height: STATUS_TOAST_H,
      });
      return;
    }
    window.skydiveShell.setOrbLayout({
      expanded: false,
      width: COLLAPSED_W,
      height: COLLAPSED_H,
    });
  }, [expanded, confirmReq, micOn, transcribing, toastText]);

  useLayoutEffect(() => {
    syncWindowLayout();
  }, [syncWindowLayout, latestNotice, showHistory, voiceHint, status?.state, status?.step]);

  // Keep server-side Silero VAD endpointing synced with agent execution state
  // (650ms idle for complete sentences vs 380ms active for fast barge-in/stop).
  useEffect(() => {
    streamAsrRef.current?.setAgentActive(Boolean(status?.active));
  }, [status?.active]);

  useEffect(() => {
    if (!popoverRef.current || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => {
      syncWindowLayout();
    });
    ro.observe(popoverRef.current);
    return () => ro.disconnect();
  }, [expanded, confirmReq, syncWindowLayout]);

  const handingOff = useRef(false);
  const stopGeneration = useRef(0);
  const withTargetFocus = useCallback(async (dispatch: () => void) => {
    if (handingOff.current) return;
    const generation = stopGeneration.current;
    setDispatchError("");
    handingOff.current = true;
    try {
      if (statusRef.current?.runtime === "real" && window.skydiveShell?.yieldFocus) {
        setExpanded(false);
        setShowHistory(false);
        if (!await window.skydiveShell.yieldFocus()) {
          setExpanded(true);
          setDispatchError("请先切换回目标窗口，再重试。");
          return;
        }
      }
      if (generation === stopGeneration.current) dispatch();
    } catch {
      setExpanded(true);
      setDispatchError("任务未发送，请检查连接和目标窗口后重试。");
    } finally {
      handingOff.current = false;
    }
  }, []);

  const approve = useCallback((id: string) => {
    void withTargetFocus(() => {
      if (!clientRef.current?.resolveConfirmation(true, id)) {
        setDispatchError("确认未送达，请等连接恢复后重新核对动作。");
      }
    });
  }, [withTargetFocus]);

  const submitCommand = useCallback(
    (rawText?: string, source: "text" | "voice" = "text") => {
      // Keep the voice callbacks and the socket effect stable while editing.
      const text = (rawText ?? inputRef.current?.value ?? "").trim();
      if (!text || !clientRef.current || !statusRef.current) return;
      cancelNarration();
      const { active, session_id } = statusRef.current;
      const client = clientRef.current;
      void withTargetFocus(() => {
        const current = statusRef.current;
        if (clientRef.current !== client || active !== current?.active || session_id !== current?.session_id) {
          setExpanded(true);
          setDispatchError("任务已切换，请检查输入后重新发送。");
          return;
        }
        const sent = active ? client.sendGuidance(text) : client.startTask(text, source);
        if (!sent) {
          setExpanded(true);
          setDispatchError("连接已断开，内容未发送。请在连接恢复后重试。");
          return;
        }
        if (active) showBriefToast("已发送补充指令", 1800);
        if (rawText === undefined) setInput((value) => value.trim() === text ? "" : value);
      });
    },
    [showBriefToast, withTargetFocus],
  );

  const processRecordedWav = useCallback(
    async (wav: Blob) => {
      if (!clientRef.current) return;
      const curSettings = settingsRef.current;
      if (curSettings?.provider === "codex") return;
      const inGateway = Boolean(statusRef.current?.gateway_mode || curSettings?.gateway_url);
      setTranscribing(true);
      setVoiceHint("正在识别语音...");
      try {
        const res = await clientRef.current.transcribeAudio(wav, {
          language: curSettings?.voice_lang || "",
          model: curSettings?.effective_stt_model || curSettings?.stt_model || "whisper-1",
        });
        if (settingsRef.current?.provider === "codex") return;
        if (!res.ok) {
          // If the connected gateway has no STT enabled (e.g. native-audio-only vLLM),
          // gracefully fall back to forwarding the raw PCM16 stream directly to the gateway.
          const gwUnavailable = Boolean((res as unknown as { gateway_stt_unavailable?: boolean }).gateway_stt_unavailable);
          if (inGateway && gwUnavailable) {
            if (statusRef.current?.active) {
              showBriefToast("🎙 原生语音已发送至网关", 2200);
            } else {
              showBriefToast("🎙 原生语音直送网关推理中…", 2400);
              submitCommand(
                "Listen to the spoken instruction in the audio clip and act on the screenshot.",
                "voice",
              );
            }
            return;
          }
          const errMsg = res.error || `语音识别失败 (HTTP ${res.status})`;
          setLatestNotice({
            id: `stt-err-${Date.now()}`,
            kind: "error",
            text: errMsg,
            ts: Date.now(),
          });
          setExpanded(true);
          showBriefToast("语音识别失败，请检查设置中的 API / STT 配置", 4000);
          return;
        }
        const text = (res.text || "").trim();
        if (!text) {
          if (!micOnRef.current) {
            showBriefToast("未识别到清晰语音，请再试一次", 2200);
          }
          return;
        }
        // Instant voice emergency stop while running (no VLM round-trip needed!).
        if (statusRef.current?.active && isVoiceStopCommand(text)) {
          cancelNarration();
          stopGeneration.current++;
          clientRef.current.stop("voice_stop");
          showBriefToast(`🛑 语音已停止（“${text}”）`, 2400);
          return;
        }
        const autoSend = curSettings?.voice_auto_send !== false;
        if (autoSend) {
          if (statusRef.current?.active) {
            showBriefToast(`🎙 打断/插话：${text.slice(0, 30)}`, 2600);
          } else {
            showBriefToast(`🎙 ${text.slice(0, 34)}`, 2600);
          }
          submitCommand(text, "voice");
        } else {
          setInput(text);
          setExpanded(true);
          window.setTimeout(() => inputRef.current?.focus(), 60);
        }
      } catch (err) {
        const msg = err instanceof Error ? err.message : String(err);
        setLatestNotice({
          id: `stt-ex-${Date.now()}`,
          kind: "error",
          text: `语音识别出错：${msg}`,
          ts: Date.now(),
        });
        setExpanded(true);
      } finally {
        setTranscribing(false);
        if (micOnRef.current) {
          setVoiceHint("自由说已开启 · 随时可说话或打断");
          clientRef.current?.setVoiceState("listening");
        } else {
          setVoiceHint("");
          clientRef.current?.setVoiceState("idle");
        }
      }
    },
    [showBriefToast, submitCommand],
  );

  const enqueueRecordedWav = useCallback(
    async (wav: Blob | null) => {
      if (!wav) {
        if (!micOnRef.current) setVoiceHint("");
        return;
      }
      // Keep queue bounded so rapid follow-up/barge-in phrases never back up.
      if (sttQueueRef.current.length >= 2) {
        sttQueueRef.current.shift();
      }
      sttQueueRef.current.push(wav);
      if (sttBusyRef.current) return;
      sttBusyRef.current = true;
      try {
        while (sttQueueRef.current.length > 0) {
          const nextWav = sttQueueRef.current.shift();
          if (nextWav) {
            await processRecordedWav(nextWav);
          }
        }
      } finally {
        sttBusyRef.current = false;
      }
    },
    [processRecordedWav],
  );

  const dispatchSpokenText = useCallback(
    (rawText: string) => {
      if (settingsRef.current?.provider === "codex") return;
      const text = rawText.trim();
      if (!text || !clientRef.current) return;
      if (statusRef.current?.active && isVoiceStopCommand(text)) {
        cancelNarration();
        stopGeneration.current++;
        clientRef.current.stop("voice_stop");
        showBriefToast(`🛑 语音已停止（“${text}”）`, 2400);
        return;
      }
      if (!statusRef.current?.active && isLikelyVoiceNoiseWhenIdle(text)) {
        return;
      }
      const curSettings = settingsRef.current;
      const autoSend = curSettings?.voice_auto_send !== false;
      if (autoSend) {
        if (statusRef.current?.active) {
          showBriefToast(`🎙 打断/插话：${text.slice(0, 30)}`, 2600);
        } else {
          showBriefToast(`🎙 ${text.slice(0, 34)}`, 2600);
        }
        submitCommand(text, "voice");
      } else {
        setInput(text);
        setExpanded(true);
        window.setTimeout(() => inputRef.current?.focus(), 60);
      }
    },
    [showBriefToast, submitCommand],
  );

  const toggleVoice = useCallback(async () => {
    if (settingsRef.current?.provider === "codex") {
      showBriefToast("Codex CLI 暂只支持文字指令", 2400);
      return;
    }
    if (micOnRef.current) {
      const pipeline = audioRef.current;
      const streamAsr = streamAsrRef.current;
      audioRef.current = null;
      streamAsrRef.current = null;
      partialStoppedRef.current = false;
      setMicOn(false);
      setAudioLevel(0);
      clientRef.current?.endAudio();
      if (streamAsr) {
        pipeline?.stop();
        if (streamAsr.isOpen()) {
          streamAsr.flush();
          window.setTimeout(() => streamAsr.close(), 260);
        } else {
          streamAsr.close();
        }
        setVoiceHint("");
        clientRef.current?.setVoiceState("idle");
        return;
      }
      if (pipeline) {
        const { wav } = pipeline.stopAndExportWav();
        if (wav) {
          await enqueueRecordedWav(wav);
        } else {
          setVoiceHint("");
          clientRef.current?.setVoiceState("idle");
        }
      } else {
        setVoiceHint("");
        clientRef.current?.setVoiceState("idle");
      }
      return;
    }

    cancelNarration();
    partialStoppedRef.current = false;

    const startFallbackClientVad = async () => {
      if (audioRef.current) return;
      setVoiceHint("自由说已开启 · 随时可说话或打断");
      const pipeline = new VoiceAudioPipeline({
        onPcmChunk: (chunk) => clientRef.current?.sendAudioChunk(chunk),
        onLevel: (lvl, speaking) => {
          setAudioLevel(lvl);
          if (speaking) cancelNarration();
        },
        onSpeechStart: () => {
          cancelNarration();
          setVoiceHint(statusRef.current?.active ? "🎙 检测到插话，正在听..." : "🎙 正在聆听...");
        },
        onUtterance: (wav) => {
          clientRef.current?.endAudio();
          void enqueueRecordedWav(wav);
        },
        onError: (msg) => {
          audioRef.current = null;
          setMicOn(false);
          setAudioLevel(0);
          setVoiceHint("");
          setLatestNotice({
            id: `mic-err-${Date.now()}`,
            kind: "error",
            text: `无法启动麦克风：${msg}`,
            ts: Date.now(),
          });
          setExpanded(true);
        },
      });

      audioRef.current = pipeline;
      await pipeline.start({
        continuous: true,
        utteranceSilenceMs: 550,
        preRollMs: 350,
        maxUtteranceMs: 15000,
      });
      if (pipeline.active) {
        setMicOn(true);
        clientRef.current?.setVoiceState("listening");
      } else {
        audioRef.current = null;
        setVoiceHint("");
      }
    };

    // Prefer true-streaming gateway ASR (sherpa-onnx Streaming Paraformer + Silero VAD)
    // when available; transparently fall back to client VAD + HTTP STT otherwise.
    const client = clientRef.current;
    if (!client) return;
    setVoiceHint("正在连接流式语音...");
    let handle: StreamingAudioHandle | null = null;
    handle = client.openStreamingAudio({
      onReady: async () => {
        // Streaming ASR path: PCM goes to the streaming ASR socket only. The
        // gateway step model receives the final transcript; forwarding raw PCM to
        // /ws as well duplicated audio and triggered 6s pre-session buffering.
        const pipeline = new VoiceAudioPipeline({
          onPcmChunk: (chunk) => {
            handle?.sendPcm(chunk);
          },
          onLevel: (lvl) => setAudioLevel(lvl),
          onError: (msg) => {
            handle?.close();
            streamAsrRef.current = null;
            audioRef.current = null;
            setMicOn(false);
            setAudioLevel(0);
            setVoiceHint("");
            setLatestNotice({
              id: `mic-err-${Date.now()}`,
              kind: "error",
              text: `无法启动麦克风：${msg}`,
              ts: Date.now(),
            });
            setExpanded(true);
          },
        });
        audioRef.current = pipeline;
        streamAsrRef.current = handle;
        await pipeline.start({ streamOnly: true });
        if (pipeline.active) {
          setMicOn(true);
          handle?.setAgentActive(Boolean(statusRef.current?.active));
          setVoiceHint("⚡ SenseVoice 自由说 · 随时开口打断");
          clientRef.current?.setVoiceState("listening");
        } else {
          handle?.close();
          streamAsrRef.current = null;
          audioRef.current = null;
          setVoiceHint("");
        }
      },
      onVad: (speaking) => {
        if (speaking) {
          partialStoppedRef.current = false;
          cancelNarration();
          setToastText("");
          setVoiceHint(statusRef.current?.active ? "🎙 检测到插话，正在听..." : "🎙 正在聆听...");
        } else if (micOnRef.current) {
          setVoiceHint("⚡ SenseVoice 自由说 · 随时开口打断");
        }
      },
      onPartial: (text) => {
        const clean = text.trim();
        if (!clean) return;
        cancelNarration();
        setToastText("");
        setVoiceHint(`🎙 ${clean}…`);
        // Instant mid-utterance stop barge-in: no need to wait for trailing silence!
        if (statusRef.current?.active && !partialStoppedRef.current && isVoiceStopCommand(clean)) {
          partialStoppedRef.current = true;
          stopGeneration.current++;
          clientRef.current?.stop("voice_stop");
          showBriefToast(`🛑 瞬间急停（“${clean}”）`, 2200);
        }
      },
      onFinal: (text) => {
        const clean = text.trim();
        const alreadyStopped = partialStoppedRef.current;
        partialStoppedRef.current = false;
        if (micOnRef.current) {
          setVoiceHint("⚡ SenseVoice 自由说 · 随时开口打断");
        }
        if (!clean) return;
        if (alreadyStopped && isVoiceStopCommand(clean)) {
          return;
        }
        dispatchSpokenText(clean);
      },
      onUnavailable: () => {
        if (streamAsrRef.current === handle) {
          streamAsrRef.current = null;
        }
        void startFallbackClientVad();
      },
      onClose: () => {
        if (streamAsrRef.current === handle) {
          streamAsrRef.current = null;
          if (micOnRef.current) {
            audioRef.current?.stop();
            audioRef.current = null;
            setMicOn(false);
            setAudioLevel(0);
            setVoiceHint("");
            showBriefToast("流式语音连接已断开", 2400);
          }
        }
      },
    });
  }, [dispatchSpokenText, enqueueRecordedWav, showBriefToast]);

  const useCodex = settings?.provider === "codex";
  useEffect(() => {
    if (!useCodex || !micOn) return;
    // Discard buffered audio when switching to a text-only connection.
    sttQueueRef.current.length = 0;
    audioRef.current?.stop();
    streamAsrRef.current?.close();
    audioRef.current = null;
    streamAsrRef.current = null;
    setMicOn(false);
    setAudioLevel(0);
    setVoiceHint("");
    clientRef.current?.setVoiceState("idle");
  }, [useCodex, micOn]);

  // Connect daemon + wire Electron shell events.
  useEffect(() => {
    let mounted = true;
    let client: DaemonClient | null = null;

    async function init() {
      const cfg = window.skydiveShell
        ? await window.skydiveShell.getConfig()
        : { daemonHttp: DEFAULT_HTTP, daemonWs: DEFAULT_WS, runMode: "real", platform: "web", alwaysOnTop: true, shareHud: false };
      if (!mounted) return;
      setPinned(Boolean(cfg.alwaysOnTop ?? true));
      setShareHud(Boolean(cfg.shareHud));
      setDemo(cfg.runMode === "demo");

      client = new DaemonClient(cfg.daemonHttp, cfg.daemonWs, {
        onConnectionChange: (ok) => {
          setConnected(ok);
          if (!ok) {
            stopGeneration.current++;
            if (handingOff.current) {
              setExpanded(true);
              setDispatchError("连接已断开，请在恢复后重新核对任务。");
            }
            setStatus(null);
            setConfirmReq(null);
          }
        },
        onSnapshot: (st, cfgSettings) => {
          setStatus(st);
          setSettings(cfgSettings);
        },
        onSettings: (next) => {
          setSettings(next);
          setStatus((prev) =>
            prev
              ? {
                  ...prev,
                  gateway_mode: Boolean(next.gateway_url),
                  gateway_url: next.gateway_url || "",
                }
              : prev,
          );
        },
        onStatusPatch: (patch) => {
          setStatus((prev) => (prev ? { ...prev, ...patch } : prev));
        },
        onConfirmRequest: (req) => {
          setConfirmReq(req);
          if (req) setExpanded(true);
        },
        onTimeline: (item) => {
          setHistory((prev) => [...prev.slice(-24), item]);
          if (
            item.kind === "done" ||
            item.kind === "ask" ||
            item.kind === "error" ||
            item.kind === "message" ||
            item.kind === "action"
          ) {
            setLatestNotice(item);
          }
          if (item.kind === "ask") {
            setShowHistory(false);
            setExpanded(true);
          } else if (item.kind === "done") {
            showBriefToast(item.text.slice(0, 64), 4200);
          } else if (item.kind === "action" && item.ok === false) {
            showBriefToast(item.text.slice(0, 64), 4000);
          } else if (item.kind === "error") {
            showBriefToast(`错误：${item.text.slice(0, 48)}`, 4500);
          }
        },
        onOverlay: (overlayMsg: OverlayEventMessage) => {
          window.skydiveShell?.pushOverlay(overlayMsg);
        },
        onFrame: () => {
          // Floating orb does not subscribe to preview frames.
        },
        onSpokenMessage: (text) => {
          speakNarration(text, Boolean(settingsRef.current?.voice_tts));
        },
      });
      clientRef.current = client;
      client.setWantFrames(false);
      client.connect();
    }

    init();

    const offFocus = window.skydiveShell?.onFocusInput(() => {
      setExpanded(true);
      window.setTimeout(() => inputRef.current?.focus(), 60);
    });
    const offToggleInput = window.skydiveShell?.onToggleInput(() => {
      setExpanded((prev) => {
        const next = !prev;
        if (next) {
          window.setTimeout(() => inputRef.current?.focus(), 60);
        } else {
          setShowHistory(false);
          window.setTimeout(() => window.skydiveShell?.releaseFocus(), 30);
        }
        return next;
      });
    });
    const offToggleVoice = window.skydiveShell?.onToggleVoice(() => {
      void toggleVoice();
    });
    const offPauseResume = window.skydiveShell?.onTogglePauseResume(() => {
      void withTargetFocus(() => clientRef.current?.resume());
    });
    const offToggleRec = window.skydiveShell?.onToggleRecording(() => {
      const nextRec = !Boolean(settingsRef.current?.record_trajectory);
      clientRef.current?.setRecording(nextRec);
      showBriefToast(nextRec ? "已开启轨迹录制 (IR)" : "已停止轨迹录制", 2000);
    });
    const offStop = window.skydiveShell?.onEmergencyStop((d) => {
      stopGeneration.current++;
      cancelNarration();
      clientRef.current?.stop(d?.reason || "hotkey");
      showBriefToast("已紧急停止任务", 2000);
    });
    const offPin = window.skydiveShell?.onPinChanged((isPinned) => setPinned(isPinned));

    return () => {
      mounted = false;
      offFocus?.();
      offToggleInput?.();
      offToggleVoice?.();
      offPauseResume?.();
      offToggleRec?.();
      offStop?.();
      offPin?.();
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
      audioRef.current?.stop();
      streamAsrRef.current?.close();
      if (clientRef.current === client) clientRef.current = null;
      client?.disconnect();
    };
  }, [showBriefToast, toggleVoice, withTargetFocus]);

  // Keyboard shortcuts inside orb window: Esc collapses, double Esc stops, Y/N resolves confirm.
  useEffect(() => {
    let lastEsc = 0;
    const onKeyDown = (ev: KeyboardEvent) => {
      if (ev.key === "Escape") {
        const now = performance.now();
        if (statusRef.current?.active && now - lastEsc < 800) {
          cancelNarration();
          stopGeneration.current++;
          clientRef.current?.stop("esc_twice");
          lastEsc = 0;
          return;
        }
        lastEsc = now;
        if (expandedRef.current && !confirmReq) {
          setExpanded(false);
          setShowHistory(false);
          window.setTimeout(() => window.skydiveShell?.releaseFocus(), 30);
        }
      } else if (confirmReq && !ev.repeat && !ev.isComposing && !ev.ctrlKey && !ev.metaKey && !ev.altKey && document.activeElement !== inputRef.current) {
        if (ev.key.toLowerCase() === "y") {
          approve(confirmReq.request_id);
        } else if (ev.key.toLowerCase() === "n") {
          clientRef.current?.resolveConfirmation(false, confirmReq.request_id);
        }
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [confirmReq, approve]);

  // Pointer drag vs click handling on the floating orb.
  const onOrbPointerDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (e.button !== 0) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = {
      active: true,
      moved: false,
      startScreenX: e.screenX,
      startScreenY: e.screenY,
      lastScreenX: e.screenX,
      lastScreenY: e.screenY,
    };
  };

  const onOrbPointerMove = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (!dragRef.current.active) return;
    const totalDx = e.screenX - dragRef.current.startScreenX;
    const totalDy = e.screenY - dragRef.current.startScreenY;
    if (!dragRef.current.moved && Math.hypot(totalDx, totalDy) > 4) {
      dragRef.current.moved = true;
    }
    if (dragRef.current.moved) {
      const dx = e.screenX - dragRef.current.lastScreenX;
      const dy = e.screenY - dragRef.current.lastScreenY;
      dragRef.current.lastScreenX = e.screenX;
      dragRef.current.lastScreenY = e.screenY;
      if (dx !== 0 || dy !== 0) {
        window.skydiveShell?.moveOrbBy(dx, dy);
      }
    }
  };

  const onOrbPointerUp = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (!dragRef.current.active) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) {
      e.currentTarget.releasePointerCapture(e.pointerId);
    }
    const wasMoved = dragRef.current.moved;
    dragRef.current.active = false;
    dragRef.current.moved = false;
    if (wasMoved) return;

    // If currently recording in collapsed mode, clicking the orb stops & transcribes.
    if (micOn && !expanded) {
      void toggleVoice();
      return;
    }

    setExpanded((prev) => {
      const next = !prev;
      if (next) {
        window.setTimeout(() => inputRef.current?.focus(), 60);
      } else {
        setShowHistory(false);
        window.setTimeout(() => window.skydiveShell?.releaseFocus(), 30);
      }
      return next;
    });
  };

  const onOrbContextMenu = (e: React.MouseEvent) => {
    e.preventDefault();
    window.skydiveShell?.showOrbContextMenu({
      expanded,
      active: Boolean(status?.active),
      paused: status?.state === "paused",
      recording: Boolean(settings?.record_trajectory),
      micOn,
      pinned,
      runtime: status?.runtime || "real",
    });
  };

  const engineState = status?.state || "idle";
  const isGatewayMode = Boolean(status?.gateway_mode || settings?.gateway_url);
  const needsApiSetup =
    connected &&
    settings !== null &&
    !isGatewayMode &&
    !useCodex &&
    !settings.has_api_key &&
    !isLocalUrl(settings.base_url || settings.effective_base_url || "");

  const orbMood = !connected
    ? "offline"
    : confirmReq
      ? "confirm"
      : micOn
        ? "listening"
        : transcribing
          ? "transcribing"
          : engineState === "paused"
            ? "paused"
            : status?.active
              ? "running"
              : "idle";

  const showCompactToast = !expanded && !confirmReq && Boolean(micOn || transcribing || toastText);
  const pulseScale = micOn ? 1 + Math.min(0.45, audioLevel * 0.55) : 1;

  const gatewayHostLabel = (() => {
    const raw = status?.gateway_url || settings?.gateway_url || "";
    if (!raw) return "Gateway";
    try {
      const u = new URL(raw);
      return status?.route ? `Gateway · ${status.route}` : `Gateway · ${u.host}`;
    } catch {
      return status?.route ? `Gateway · ${status.route}` : "Gateway";
    }
  })();

  const surface = status?.runtime === "virtual" ? "模拟桌面" : status?.runtime === "browser" ? "隔离网页" : "真实桌面";
  const planner = demo ? "脚本演示" : settings?.vision_only ? "纯视觉" : settings?.local_fast_commands ? "混合" : "模型";
  const stateLabel = !connected
    ? "正在连接..."
    : micOn
      ? "聆听中"
      : transcribing
        ? "识别中"
        : engineState === "paused"
          ? "已暂停（你已接管鼠标）"
          : engineState === "waiting_user"
            ? "等待补充指令"
            : status?.active
              ? `执行中 · 第 ${status.step || 1} 步`
              : isGatewayMode
                ? gatewayHostLabel
                : settings?.effective_model || settings?.model || (useCodex ? "Codex CLI" : "就绪");
  const statusText = [
    status?.active && stateLabel,
    shareHud && "共享可见",
    connected && status && surface,
    connected && status && planner,
    useCodex && settings?.codex_fast && "已请求 Fast",
    !status?.active && stateLabel,
  ].filter(Boolean).join(" · ");

  return (
    <div className="orb-stage">
      {/* Compact floating toast when collapsed (voice listening / result feedback) */}
      {showCompactToast && (
        <div className={`mini-toast ${micOn ? "listening" : ""}`}>
          {micOn ? (
            <div className="mini-voice-row">
              <span className="voice-dot" />
              <span>{toastText || voiceHint || "自由说已开启..."}</span>
              <button
                type="button"
                className="mini-stop-mic"
                onClick={() => void toggleVoice()}
              >
                闭麦
              </button>
            </div>
          ) : transcribing ? (
            <span>正在转写语音...</span>
          ) : (
            <span className="mini-toast-text">{toastText}</span>
          )}
        </div>
      )}

      {/* Expanded Floating Input Bubble */}
      {(expanded || Boolean(confirmReq)) && (
        <div ref={popoverRef} className="orb-popover">
          <div className="pop-header">
            <span className={`pop-dot ${orbMood}`} />
            <span className="pop-status" title={shareHud ? `${statusText}（任务和确认内容可能被录屏）` : statusText}>
              {statusText}
            </span>
            <span className="pop-spacer" />

            {status && status.runtime !== "real" && window.skydiveShell && (
              <button className="pop-pill" type="button" onClick={() => window.skydiveShell?.openInspector()}
                      title="打开本地控制台查看画面">画面</button>
            )}
            {status?.active && engineState === "paused" && (
              <button
                type="button"
                className="pop-pill resume"
                onClick={() => {
                  void withTargetFocus(() => clientRef.current?.resume());
                }}
              >
                ▶ 继续
              </button>
            )}

            {status?.active && (
              <button
                type="button"
                className="pop-pill stop"
                onClick={() => {
                  cancelNarration();
                  stopGeneration.current++;
                  clientRef.current?.stop("user");
                }}
              >
                ■ 停止
              </button>
            )}

            {history.length > 0 && (
              <button
                type="button"
                className={`pop-icon-btn ${showHistory ? "active" : ""}`}
                onClick={() => setShowHistory((v) => !v)}
                title="查看最近动态"
              >
                ≡
              </button>
            )}

            <button
              type="button"
              className="pop-icon-btn"
              onClick={() => window.skydiveShell?.openSettings()}
              title="打开设置"
            >
              ⚙
            </button>

            {!confirmReq && (
              <button
                type="button"
                className="pop-icon-btn"
                onClick={() => {
                  setExpanded(false);
                  setShowHistory(false);
                  window.setTimeout(() => window.skydiveShell?.releaseFocus(), 30);
                }}
                title="收起 (Esc)"
              >
                ✕
              </button>
            )}
          </div>

          {needsApiSetup && (
            <div className="setup-banner">
              <span>尚未配置 LLM API Key</span>
              <button
                type="button"
                className="setup-btn"
                onClick={() => window.skydiveShell?.openSettings()}
              >
                前往设置 →
              </button>
            </div>
          )}

          {confirmReq && (
            <div className="confirm-box">
              <div className="confirm-head">⚠ 安全拦截 ({confirmReq.category})</div>
              <div className="confirm-desc">{confirmReq.describe}</div>
              <div className="confirm-reason">{confirmReq.reason}</div>
              <div className="confirm-btns">
                <button
                  type="button"
                  className="cbtn deny"
                  onClick={() => clientRef.current?.resolveConfirmation(false, confirmReq.request_id)}
                >
                  拒绝 (N)
                </button>
                <button
                  type="button"
                  className="cbtn allow"
                  onClick={() => approve(confirmReq.request_id)}
                >
                  允许执行 (Y)
                </button>
              </div>
            </div>
          )}

          {(micOn || transcribing) && (
            <div className="voice-bar">
              <span className={`voice-dot ${transcribing ? "spin" : ""}`} />
              <span className="voice-bar-text">{voiceHint || (transcribing ? "正在识别语音..." : "正在聆听...")}</span>
              {micOn && (
                <div className="voice-meter">
                  <div className="voice-meter-fill" style={{ width: `${Math.max(8, Math.round(audioLevel * 100))}%` }} />
                </div>
              )}
            </div>
          )}

          {dispatchError && <div className="notice-line error" role="alert">{dispatchError}</div>}
          {!showHistory && latestNotice && !dispatchError && (
            <div className={`notice-line ${latestNotice.ok === false ? "error" : latestNotice.kind}`}>
              <span className="notice-text" title={latestNotice.detail}>{latestNotice.text}</span>
            </div>
          )}

          {showHistory && history.length > 0 && (
            <div className="mini-history">
              {history.slice(-8).map((item) => (
                <div key={item.id} className={`hist-item ${item.ok === false ? "error" : item.kind}`} title={item.detail}>
                  <span className="hist-tag">{item.kind}</span>
                  <span className="hist-text">{item.text}</span>
                </div>
              ))}
            </div>
          )}

          <form
            className="input-pill"
            onSubmit={(e) => {
              e.preventDefault();
              submitCommand();
            }}
          >
            <input
              ref={inputRef}
              className="pill-input"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              placeholder={
                engineState === "waiting_user"
                  ? "补充目标名称或位置，回车继续..."
                  : status?.active
                    ? "输入文字回车中途插话或改指令..."
                    : "说一句或输入任务，回车执行..."
              }
              disabled={!connected}
            />
            <button
              type="button"
              className={`mic-btn ${micOn ? "recording" : ""} ${transcribing ? "busy" : ""}`}
              onClick={() => void toggleVoice()}
              disabled={!connected || useCodex}
              title={useCodex ? "Codex CLI 暂只支持文字指令" : micOn ? "关闭自由说麦克风 (Ctrl+Shift+V)" : "开启实时自由说/随时打断 (Ctrl+Shift+V)"}
            >
              <MicIcon size={16} />
            </button>
            <button
              type="submit"
              className="send-circle-btn"
              disabled={!connected || !status || !input.trim()}
              title="发送执行"
            >
              <SendIcon size={14} />
            </button>
          </form>
        </div>
      )}

      {/* Floating Orb Anchor (fixed at bottom-right of transparent window) */}
      <div className="orb-anchor">
        {micOn && (
          <span
            className="orb-voice-ring"
            style={{ transform: `scale(${pulseScale.toFixed(3)})` }}
          />
        )}
        <button
          type="button"
          className={`orb-btn ${orbMood} ${expanded ? "is-open" : ""}`}
          onPointerDown={onOrbPointerDown}
          onPointerMove={onOrbPointerMove}
          onPointerUp={onOrbPointerUp}
          onContextMenu={onOrbContextMenu}
          title="左键点击展开输入 · 按住拖动位置 · 右键菜单"
        >
          <span className="orb-sheen" />
          <span className="orb-core">
            {micOn ? <MicIcon size={22} /> : <OrbLogoIcon />}
          </span>
          {status?.active && (status.step || 0) > 0 && (
            <span className="orb-step-badge">{status.step}</span>
          )}
          {needsApiSetup && !status?.active && <span className="orb-alert-dot" />}
        </button>
      </div>
    </div>
  );
}
