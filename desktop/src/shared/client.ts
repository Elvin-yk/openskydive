import type {
  AutoOverlayEvent,
  ClientSettings,
  ConfirmAlternative,
  ConfirmRequest,
  DaemonStatus,
  FrameMessage,
  GatewayCapabilities,
  GatewayModelIdentity,
  GatewayReadiness,
  OverlayEventMessage,
  ProviderTestResult,
  TimelineItem,
  TranscribeResult,
} from "./types";

export function validVoiceText(value: string): boolean {
  return value.length > 0 && Array.from(value).length <= 256 && value.trim() === value &&
    !/["\p{C}\p{Zl}\p{Zp}]|[^\S ]/u.test(value);
}

export type SpeechOrigin = Pick<DaemonStatus, "state" | "session_id" | "revision"> & { review?: boolean };

export function interruptible(origin: SpeechOrigin): boolean {
  return !!origin.session_id && (origin.state === "running" || origin.state === "waiting_confirmation");
}

/** Pair local speech detection and ordered ASR events without assuming every endpoint has text. */
export class SpeechCapture {
  origin: SpeechOrigin | null = null;
  private ended: SpeechOrigin | null = null;
  private reviewSession: string | null = null;
  sequence = 0;

  begin(current: SpeechOrigin, source: "local" | "vad", review = false): boolean {
    // VAD and final events share an ordered socket. A new VAD start retires
    // the previous endpoint even if the recognizer filtered its audio.
    if (source === "vad") this.ended = null;
    if (this.origin) {
      // An unrecognized local sound must not block a fresh interruption.
      // A delayed VAD echo alone cannot interrupt a different session.
      if (source !== "local" || !interruptible(current) ||
          (this.origin.session_id === current.session_id && interruptible(this.origin))) return false;
    }
    const interrupt = interruptible(current);
    if (interrupt) this.reviewSession = current.session_id;
    this.origin = { state: current.state, session_id: current.session_id };
    if (current.state === "waiting_user") this.origin.revision = current.revision;
    // A cancellation can finish before the first transcript arrives. A
    // second phrase is still a correction, even for recorded uploads.
    if (review || (current.state === "idle" && this.reviewSession && this.reviewSession === current.session_id)) {
      this.origin.review = true;
    }
    this.sequence++;
    return interrupt;
  }

  end(): void {
    if (this.origin) this.ended = this.origin;
    this.origin = null;
  }

  finish(): SpeechOrigin | null {
    if (this.ended) {
      const completed = this.ended;
      this.ended = null;
      // Fresh local speech supersedes a final that was already in flight.
      return this.origin ? null : completed;
    }
    const completed = this.origin;
    this.origin = null;
    return completed;
  }

  requireReview(session: string): void {
    // The local detector and the daemon handoff travel on different channels.
    this.reviewSession = session;
    for (const pending of [this.origin, this.ended]) {
      if (pending?.state === "idle" && pending.session_id === session) pending.review = true;
    }
  }

  releaseReview(): void {
    this.reviewSession = null;
  }

  clear(invalidate = false): void {
    this.origin = this.ended = null;
    this.releaseReview();
    if (invalidate) this.sequence++;
  }
}

/** Only an idle utterance or the answer to a pending question can auto-send. */
export function speechDisposition(origin: SpeechOrigin, current: SpeechOrigin | null, _hasDraft = false): "send" | "draft" | "discard" {
  if (!current || current.session_id !== origin.session_id) return "discard";
  if (origin.state === "idle" && current.state !== "idle") return "discard";
  if (origin.state === "waiting_user" && (current.state !== "waiting_user" || !origin.session_id ||
      origin.revision !== current.revision)) return "discard";
  if (origin.review) return "draft";
  return origin.state === "idle" || origin.state === "waiting_user" ? "send" : "draft";
}

export interface StreamingAudioHandlers {
  onReady?: (backend: string) => void;
  onVad?: (speaking: boolean) => void;
  onPartial?: (text: string) => void;
  onFinal?: (text: string, latencyMs: number) => void;
  onUnavailable?: (reason: string, backend?: string) => void;
  onClose?: (code?: string) => void;
}

export interface StreamingAudioHandle {
  sendPcm: (pcm16: ArrayBuffer) => void;
  setAgentActive: (active: boolean) => void;
  flush: () => Promise<boolean>;
  reset: () => void;
  close: () => void;
  isOpen: () => boolean;
}

export interface DaemonClientHandlers {
  onConnectionChange: (connected: boolean) => void;
  onSnapshot: (status: DaemonStatus, settings: ClientSettings) => void;
  onSettings: (settings: ClientSettings) => void;
  onStatusPatch: (patch: Partial<DaemonStatus>) => void;
  onConfirmRequest: (req: ConfirmRequest | null) => void;
  onTimeline: (item: TimelineItem) => void;
  onOverlay: (msg: OverlayEventMessage) => void;
  onFrame: (frame: FrameMessage) => void;
  onSpokenMessage?: (text: string) => void;
  onVoiceStopped?: () => void;
}

const plannerNames = new Map([
  ["flash", "DeepSeek Flash"], ["direct", "直连模型"], ["step", "Step 网关"],
  ["realtime", "实时网关"], ["continuous", "B 持续会话"], ["mock", "演示脚本"],
  ["l0", "L0 本地快捷指令"], ["qwen4", "Qwen4-35B-A3B"], ["holo4", "Holo4-35B-A3B"],
]);

/** Protocol v2 response-level confidence: one finite scalar in 0..100. */
export function validConfidence(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) && value >= 0 && value <= 100 ? value : null;
}

/** Negotiated action chunk size; never assume more than 1..8 from the wire. */
export function validActionCount(value: unknown): number | null {
  return typeof value === "number" && Number.isInteger(value) && value >= 1 && value <= 8 ? value : null;
}

export function formatConfidence(value: number): string {
  return Number.isInteger(value) ? String(value) : value.toFixed(1);
}

export function plannerSummary(
  planner?: string, proposal?: string, confidence?: number | null, actionCount?: number | null,
): string {
  const name = plannerNames.get(planner || "");
  if (!name) return "";
  if (!proposal || planner === "l0") return "本轮选用 " + name;
  const extras: string[] = [];
  const count = validActionCount(actionCount);
  const conf = validConfidence(confidence);
  if (count !== null) extras.push(`${count} 动作块`);
  if (conf !== null) extras.push(`置信度 ${formatConfidence(conf)}`);
  return name + " 已返回 " + proposal + (extras.length ? `（${extras.join(" · ")}）` : "") + "，执行前由本机核验";
}

function controlFailure(code: string, cause: unknown): string {
  switch (cause) {
    case "disabled": return "目标控件已禁用，未执行。";
    case "ambiguous": return "有多个同名或重叠的控件，未执行。请说明要操作哪一个。";
    case "partial": return "未能完整读取窗口控件，未执行。请等窗口加载后重试。";
    case "mismatch": return "名称或编号指向的控件与建议位置不一致，未执行。";
    case "distance": return "建议位置离指定控件太远，未执行。";
    case "taskbar": return "未能在任务栏核对指定图标，未执行。";
    case "outside_view": return "校正后的位置超出了本轮截图，未执行。";
    case "unresolved": return "重新查看后仍无法确定原目标，未执行。";
    case "foreground_changed": return "前台窗口已切换，未执行。请切回目标窗口。";
    case "pixels_changed": return "准备操作时目标区域的画面变了，未执行。";
    case "window_moved": return "目标窗口移动或调整了大小，未执行。";
    case "display_changed": return "屏幕布局、尺寸或缩放发生变化，未执行。";
    case "navigation_changed": return "浏览器页面已刷新或跳转，已拦截旧操作。请核对当前页面。";
    case "capture_failed": return "执行前无法再次截取目标，未执行。";
    case "control_mismatch": return "执行前无法核对原控件的身份或位置，未执行。";
    default: return code === "control_changed" ? "窗口或目标已变化，未执行。" : "本机未能核验目标，未执行。";
  }
}

export class DaemonClient {
  private ws: WebSocket | null = null;
  private wsUrl: string;
  private httpUrl: string;
  private handlers: DaemonClientHandlers;
  private reconnectTimer: number | null = null;
  private destroyed = false;
  private ready = false;
  private revision?: number;
  private wantFrames = false;

  constructor(httpUrl: string, wsUrl: string, handlers: DaemonClientHandlers) {
    this.httpUrl = httpUrl.replace(/\/$/, "");
    this.wsUrl = wsUrl;
    this.handlers = handlers;
  }

  connect(): void {
    this.destroyed = false;
    this.openSocket();
  }

  disconnect(): void {
    this.destroyed = true;
    this.ready = false;
    this.revision = undefined;
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.ws) {
      this.ws.close();
      this.ws = null;
    }
  }

  setWantFrames(enabled: boolean): void {
    this.wantFrames = enabled;
    this.send({ type: "frames", enabled });
  }

  startTask(text: string, source: "text" | "voice" = "text", utterance?: string, previousSession?: string | null): boolean {
    return this.send({ type: "task", text, source, utterance, revision: this.revision, previous_session: previousSession });
  }

  sendGuidance(text: string, replyTo?: string, replyRevision?: number): boolean {
    return this.send({ type: "message", text, revision: this.revision, reply_to: replyTo,
      ...(replyRevision !== undefined && { source: "voice", reply_revision: replyRevision }) });
  }

  stop(reason = "user"): void {
    this.handlers.onOverlay({ kind: "clear" });
    this.send({ type: "stop", reason });
  }

  resume(): void {
    this.send({ type: "resume" });
  }

  resolveConfirmation(approved: boolean, requestId: string, hudClick = false, alternative?: ConfirmAlternative, voiceText?: string): boolean {
    if (alternative && (approved || !requestId)) return false;
    if (voiceText !== undefined && (!approved || !requestId || !validVoiceText(voiceText))) return false;
    return this.send({
      type: "confirm", approved, request_id: requestId, ...(hudClick && { hud_click: true }),
      ...(alternative && { alternative }),
      ...(voiceText !== undefined && { voice_text: voiceText }),
    });
  }

  setRecording(enabled: boolean): boolean {
    return this.send({ type: "recording", enabled });
  }

  clearAnnotations(): void {
    this.send({ type: "clear_annotations" });
  }

  setVoiceState(state: "idle" | "listening" | "speaking", utterance?: string): void {
    this.send({ type: "voice_state", state, utterance, revision: this.revision });
  }

  sendAudioChunk(pcm16: ArrayBuffer): boolean {
    const ws = this.ws;
    if (!this.ready || !ws || ws.readyState !== WebSocket.OPEN || ws.bufferedAmount + pcm16.byteLength > 32000) {
      return false;
    }
    ws.send(pcm16);
    return true;
  }

  endAudio(): void {
    this.send({ type: "audio_end", revision: this.revision });
  }

  interruptForSpeech(sessionId?: string): boolean {
    return this.send({ type: "speech_interrupt", revision: this.revision, session_id: sessionId });
  }

  openStreamingAudio(handlers: StreamingAudioHandlers, revision?: number): StreamingAudioHandle {
    const audioWsUrl = new URL(this.wsUrl.replace(/\/ws(\?.*)?$/, "/ws/audio$1"));
    if (revision !== undefined) audioWsUrl.searchParams.set("revision", String(revision));
    const ws = new WebSocket(audioWsUrl);
    ws.binaryType = "arraybuffer";
    let settled = false;
    let ready = false;
    let flushed: ((ok: boolean) => void) | undefined;

    const failTimer = window.setTimeout(() => {
      if (!settled) {
        settled = true;
        try {
          ws.close();
        } catch {
          // ignore
        }
        handlers.onUnavailable?.("streaming_timeout");
      }
    }, 8000);

    ws.onmessage = (ev) => {
      if (typeof ev.data !== "string") return;
      let msg: Record<string, unknown>;
      try {
        msg = JSON.parse(ev.data) as Record<string, unknown>;
      } catch {
        return;
      }
      const mtype = String(msg.type || "");
      if (mtype === "ready") {
        if (settled) return;
        window.clearTimeout(failTimer);
        settled = true;
        if (msg.sample_rate !== undefined && msg.sample_rate !== 16000) {
          ws.close();
          handlers.onUnavailable?.("incompatible_sample_rate");
          return;
        }
        ready = true;
        handlers.onReady?.(String(msg.backend || "sherpa-onnx"));
      } else if (mtype === "unavailable" || mtype === "error") {
        window.clearTimeout(failTimer);
        if (!settled) {
          settled = true;
          handlers.onUnavailable?.(
            String(msg.error || msg.reason || "unavailable"),
            mtype === "unavailable" && typeof msg.backend === "string" ? msg.backend : undefined,
          );
        } else if (ready) {
          ready = false;
          ws.close();
          handlers.onClose?.(typeof msg.code === "string" ? msg.code : undefined);
        }
      } else if (!ready) {
        return; // A failed probe must not deliver a second command via late ASR events.
      } else if (mtype === "flushed") {
        flushed?.(true);
      } else if (mtype === "vad") {
        handlers.onVad?.(Boolean(msg.speaking));
      } else if (mtype === "partial") {
        handlers.onPartial?.(String(msg.text || ""));
      } else if (mtype === "final") {
        handlers.onFinal?.(String(msg.text || ""), Number(msg.latency_ms || 0));
      }
    };

    ws.onerror = () => {
      window.clearTimeout(failTimer);
      if (!settled) {
        settled = true;
        handlers.onUnavailable?.("ws_error");
      }
    };

    ws.onclose = () => {
      flushed?.(false);
      window.clearTimeout(failTimer);
      if (!settled) {
        settled = true;
        handlers.onUnavailable?.("ws_closed");
      } else if (ready) {
        ready = false;
        handlers.onClose?.();
      }
    };

    return {
      sendPcm: (pcm16: ArrayBuffer) => {
        if (ready && ws.readyState === WebSocket.OPEN) {
          // Allow a healthy buffer (16s of PCM16) so a transient ASR/CPU
          // stall never closes the continuous audio stream and aborts the task.
          if (ws.bufferedAmount + pcm16.byteLength > 512 * 1024) {
            ws.close();
            ready = false;
            handlers.onClose?.();
            return;
          }
          ws.send(pcm16);
        }
      },
      setAgentActive: (active: boolean) => {
        if (ready && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "mode", active: Boolean(active) }));
        }
      },
      flush: async () => {
        if (!ready || ws.readyState !== WebSocket.OPEN || flushed) return false;
        return new Promise<boolean>((resolve) => {
          const timer = window.setTimeout(() => flushed?.(false), 2500);
          flushed = ok => {
            window.clearTimeout(timer);
            flushed = undefined;
            resolve(ok);
          };
          ws.send(JSON.stringify({ type: "flush" }));
        });
      },
      reset: () => {
        if (ready && ws.readyState === WebSocket.OPEN) {
          ws.send(JSON.stringify({ type: "reset" }));
        }
      },
      close: () => {
        flushed?.(false);
        window.clearTimeout(failTimer);
        settled = true;
        ready = false;
        try {
          ws.close();
        } catch {
          // ignore
        }
      },
      isOpen: () => ready && ws.readyState === WebSocket.OPEN,
    };
  }

  async updateSettings(patch: Record<string, unknown>): Promise<ClientSettings> {
    const res = await fetch(`${this.httpUrl}/api/settings`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patch),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({ error: res.statusText }));
      throw new Error(err.error || "Failed to update settings");
    }
    return (await res.json()) as ClientSettings;
  }

  async testProviderConnection(params: { base_url?: string; api_key?: string }): Promise<ProviderTestResult> {
    const res = await fetch(`${this.httpUrl}/api/provider/test`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(params),
    });
    const data = (await res.json().catch(() => ({ ok: false, status: res.status, latency_ms: 0, models: [], error: res.statusText }))) as ProviderTestResult;
    return data;
  }

  async transcribeAudio(
    wavBlob: Blob,
    opts?: { language?: string; model?: string; revision?: number; signal?: AbortSignal },
  ): Promise<TranscribeResult> {
    const qs = new URLSearchParams();
    if (opts?.language) qs.set("language", opts.language);
    if (opts?.model) qs.set("model", opts.model);
    if (opts?.revision !== undefined) qs.set("revision", String(opts.revision));
    const suffix = qs.toString() ? `?${qs.toString()}` : "";
    const res = await fetch(`${this.httpUrl}/api/audio/transcribe${suffix}`, {
      method: "POST",
      redirect: "error",
      headers: { "Content-Type": wavBlob.type || "audio/wav" },
      body: wavBlob,
      signal: opts?.signal,
    });
    const data = (await res.json().catch(() => null)) as TranscribeResult | null;
    if (!res.ok || data?.ok !== true || typeof data.text !== "string" || data.error ||
        (data.status !== undefined && (!Number.isInteger(data.status) || data.status < 200 || data.status >= 300))) {
      return { ok: false, status: res.ok ? 502 : res.status, latency_ms: 0, text: "" };
    }
    return data;
  }

  async startVoiceClip(wav: Blob, revision: number, signal?: AbortSignal): Promise<void> {
    const res = await fetch(`${this.httpUrl}/api/session/start?revision=${revision}`, {
      method: "POST", redirect: "error", headers: { "Content-Type": "audio/wav" }, body: wav, signal,
    });
    if (!res.ok) {
      const data = await res.json().catch(() => ({}));
      throw new Error(data.error || `无法提交语音（HTTP ${res.status}）`);
    }
  }

  async fetchSettings(): Promise<ClientSettings> {
    const res = await fetch(`${this.httpUrl}/api/settings`);
    if (!res.ok) {
      throw new Error(`Failed to fetch settings (HTTP ${res.status})`);
    }
    return (await res.json()) as ClientSettings;
  }

  private send(payload: Record<string, unknown>): boolean {
    if (!this.ws || this.ws.readyState !== WebSocket.OPEN) return false;
    if (!this.ready && payload.type !== "stop" && payload.type !== "frames") return false;
    this.ws.send(JSON.stringify(payload));
    return true;
  }

  private openSocket(): void {
    if (this.destroyed) return;
    this.ready = false;
    this.revision = undefined;
    // Opt out before the server queues a potentially large first screenshot.
    const url = new URL(this.wsUrl);
    if (!this.wantFrames) url.searchParams.set("frames", "0");
    const ws = new WebSocket(url);
    this.ws = ws;

    ws.onopen = () => {
      if (this.ws !== ws || this.destroyed) return;
      this.send({ type: "frames", enabled: this.wantFrames });
    };

    ws.onclose = () => {
      if (this.ws !== ws) return;
      this.ready = false;
      this.revision = undefined;
      this.handlers.onOverlay({ kind: "clear" });
      this.handlers.onConnectionChange(false);
      if (!this.destroyed) {
        this.reconnectTimer = window.setTimeout(() => this.openSocket(), 1400);
      }
    };

    ws.onerror = () => {
      // handled by onclose reconnect
    };

    ws.onmessage = (ev) => {
      if (this.ws !== ws || this.destroyed || typeof ev.data !== "string") return;
      let msg: Record<string, unknown>;
      try {
        msg = JSON.parse(ev.data) as Record<string, unknown>;
      } catch {
        return;
      }
      // The first snapshot binds settings, task state and the revision of
      // this socket. Do not replay earlier events or queue user input.
      if (!this.ready && msg?.type !== "snapshot") return;
      this.handleMessage(msg);
    };
  }

  private handleMessage(msg: Record<string, unknown>): void {
    const mtype = msg.type;
    if (mtype === "snapshot") {
      const data = msg.data as { status: DaemonStatus; settings: ClientSettings };
      if (data?.status && data?.settings) {
        this.revision = data.settings.connection_revision;
        this.handlers.onSnapshot(data.status, data.settings);
        this.handlers.onConfirmRequest(data.status.confirmation || null);
        this.handlers.onOverlay({
          kind: "state",
          state: data.status.state,
          runtime: data.status.runtime,
          screen: data.status.screen,
        });
        if (this.ws && !this.ready) {
          this.ready = true;
          this.handlers.onConnectionChange(true);
        }
      }
      return;
    }
    if (mtype === "voice_state") {
      const state = msg.data as { state?: string; client?: boolean };
      if (state?.state === "stopped" && state.client === false) this.handlers.onVoiceStopped?.();
      return;
    }
    if (mtype === "settings") {
      this.revision = (msg.data as ClientSettings).connection_revision;
      this.handlers.onSettings(msg.data as ClientSettings);
      return;
    }
    if (mtype === "frame") {
      this.handlers.onFrame(msg.data as FrameMessage);
      return;
    }
    if (mtype === "error") {
      const code = String(msg.code || "");
      this.handlers.onTimeline({
        id: `err-${Date.now()}-${Math.random()}`,
        kind: "error",
        text: code === "confirmation_required" ? "请核对当前请求，使用确认或拒绝按钮。"
          : code === "confirmation_invalid" ? "确认已失效或内容不完整，请核对当前请求。"
          : String(msg.message || "Error"),
        ts: Date.now(),
      });
      return;
    }
    if (mtype !== "event") return;

    const event = msg.event as { type: string; data: Record<string, unknown>; ts?: number; session_id?: string };
    if (!event) return;
    const etype = event.type;
    const data = event.data || {};
    const now = Date.now();

    if (etype === "state") {
      const st = String(data.state || "idle") as DaemonStatus["state"];
      const patch: Partial<DaemonStatus> = {
        state: st,
        active: st !== "idle",
      };
      if (typeof data.session_id === "string") patch.session_id = data.session_id;
      if (typeof data.revision === "number") patch.revision = data.revision;
      if (st === "idle") patch.recording_active = false;
      else if (typeof data.recording === "boolean") patch.recording_active = data.recording;
      if (typeof data.task === "string") patch.task = data.task;
      this.handlers.onStatusPatch(patch);
      // Guide can finish only milliseconds after an annotation. Preserve its
      // lifetime across successful completion and periodic idle snapshots.
      if (st === "idle") {
        this.handlers.onConfirmRequest(null);
        if (data.status && data.status !== "done") this.handlers.onOverlay({ kind: "clear" });
      } else if (st === "running" && patch.session_id && patch.task) {
        this.handlers.onOverlay({ kind: "clear" });
      }
      this.handlers.onOverlay({ kind: "state", state: st });
      return;
    }

    if (etype === "gateway_session") {
      const patch: Partial<DaemonStatus> = { route: String(data.route || "") || null };
      if (data.capabilities && typeof data.capabilities === "object") {
        patch.gateway_capabilities = data.capabilities as GatewayCapabilities;
      }
      if (data.model && typeof data.model === "object") {
        patch.gateway_model = data.model as GatewayModelIdentity;
      }
      if (data.readiness && typeof data.readiness === "object") {
        patch.gateway_readiness = data.readiness as GatewayReadiness;
      }
      this.handlers.onStatusPatch(patch);
      return;
    }

    if (etype === "task" || (etype === "user_message" && !data.confirm)
        || (etype === "confirm_result" && data.alternative === "point")) {
      this.handlers.onStatusPatch?.({
        planner: "", first_proposal: "", first_confidence: null, first_action_count: null,
      });
    }

    const local = etype === "tier" && data.tier === "L0";
    if (local || (etype === "observation" && data.path_start === true) || etype === "model_proposal") {
      const planner = local ? "l0" : String(data.planner || "");
      const proposal = etype === "model_proposal" ? String(data.kind || "") : "";
      const confidence = etype === "model_proposal" ? validConfidence(data.confidence) : null;
      const count = etype === "model_proposal" ? validActionCount(data.response_action_count) : null;
      const text = plannerSummary(planner, proposal, confidence, count);
      if (text) {
        this.handlers.onStatusPatch?.({
          planner, first_proposal: proposal,
          ...(confidence !== null && { first_confidence: confidence }),
          ...(count !== null && { first_action_count: count }),
        });
        this.handlers.onTimeline({ id: etype + "-" + now, kind: "message", ts: now, text });
      }
    }

    if (etype === "confidence_decision") {
      this.handlers.onStatusPatch?.({ confidence_decision: data });
      return;
    }

    if (etype === "observation" && typeof data.control_hint_count === "number") {
      this.handlers.onTimeline({
        id: "hints-" + now, kind: "message", ts: now,
        text: data.control_hint_count > 0 ? `本轮附带 ${data.control_hint_count} 条控件摘要` : "本轮没有可共享的控件摘要",
      });
      return;
    }

    if (etype === "grounding_rejected" && data.reason === "distance") {
      this.handlers.onTimeline({
        id: "grounding-review-" + now, kind: "message", ts: now,
        text: "Holo 建议的位置偏离原目标太远，已舍弃该建议。请核对原位置。",
      });
      return;
    }

    if (etype === "grounding" && data.source === "windows_uia") {
      this.handlers.onTimeline({
        id: `uia-${now}`, kind: "message", ts: now,
        text: `Windows ${data.surface === "taskbar" ? "任务栏" : "控件"}定位 · ${data.role}  (${data.original}) → (${data.refined})`,
      });
      return;
    }

    if (etype === "key_progress") {
      this.handlers.onTimeline({
        id: `direction-${now}-${data.sent}`, kind: "message", ts: now,
        text: `方向键已发送 ${data.sent}/${data.total} · ${data.key}`,
      });
      return;
    }

    if (etype === "reobserve" && (data.reason === "invalid_envelope" || data.reason === "direction_conflict")) {
      this.handlers.onTimeline({
        id: "retry-" + now, kind: "message", ts: now,
        text: data.reason === "invalid_envelope"
          ? "模型没有返回单个有效动作，已丢弃本次回复并重新观察。"
          : "模型建议与指令不符，已拦截并重新观察。",
      });
      return;
    }

    if (etype === "reobserve" && data.reason === "control_retry") {
      this.handlers.onTimeline({
        id: "control-" + now, kind: "message", ts: now,
        text: "尚未点击。正在重新查看当前窗口，核对目标位置。",
      });
      return;
    }

    if (etype === "reobserve" && data.reason === "search_conflict") {
      this.handlers.onTimeline({
        id: "search-" + now, kind: "message", ts: now,
        text: "已拦截不确定的搜索操作，正在重新查看搜索框。",
      });
      return;
    }

    if (etype === "entry_verification" && data.status === "unknown") {
      this.handlers.onTimeline({
        id: "entry-" + now, kind: "message", ts: now,
        text: "已发送输入，编辑器未提供足够信息核对文字。请检查文档。",
      });
      return;
    }

    if (etype === "thought") {
      this.handlers.onTimeline({
        id: `t-${now}-${Math.random()}`,
        kind: "thought",
        text: String(data.text || ""),
        ts: now,
      });
      return;
    }

    if (etype === "message") {
      const text = String(data.text || "");
      this.handlers.onTimeline({
        id: `m-${now}-${Math.random()}`,
        kind: "message",
        text,
        ts: now,
      });
      if (text) {
        this.handlers.onSpokenMessage?.(text);
      }
      return;
    }

    if (etype === "action") {
      this.handlers.onStatusPatch({ step: Number(data.step || 0) });
      const description = String(data.describe || "action");
      const action = data.action as { type?: string } | undefined;
      let text = data.denied === true ? "已拒绝这一步，未执行。" : data.focus_blocked
        ? `焦点不符，未执行 ${description}`
        : data.ok === false
          ? `未完成 ${description} · ${data.detail || "操作失败"}`
          : action?.type === "key" && data.ok
            ? `按键已发送 · ${description}`
            : description;
      const confidence = validConfidence(data.confidence);
      const chunkCount = validActionCount(data.response_action_count ?? data.count);
      const chunkIndex = typeof data.index === "number" && Number.isInteger(data.index) && data.index >= 0
        ? data.index : undefined;
      const extras: string[] = [];
      if (chunkCount !== null && chunkCount > 1) {
        extras.push(chunkIndex !== undefined
          ? `动作 ${Math.min(chunkIndex + 1, chunkCount)}/${chunkCount}`
          : `${chunkCount} 动作块`);
      }
      if (confidence !== null) extras.push(`置信度 ${formatConfidence(confidence)}`);
      if (extras.length) text += ` · ${extras.join(" · ")}`;
      this.handlers.onTimeline({
        id: `a-${now}-${Math.random()}`,
        kind: "action",
        text,
        detail: data.denied === true ? "" : String(data.detail || ""),
        ok: Boolean(data.ok),
        ...(confidence !== null && { confidence }),
        ...(chunkIndex !== undefined && chunkCount !== null && { chunkIndex, chunkCount }),
        ts: now,
      });
      return;
    }

    if (etype === "auto_overlay") {
      this.handlers.onOverlay({
        kind: "auto_overlay",
        item: data as unknown as AutoOverlayEvent,
        screen: Array.isArray(data.screen) ? (data.screen as [number, number]) : undefined,
      });
      return;
    }

    if (etype === "overlay_snapshot") {
      this.handlers.onOverlay({ kind: "overlay_snapshot", ...data } as unknown as OverlayEventMessage);
      return;
    }

    if (etype === "overlay_action") {
      this.handlers.onOverlay({ kind: "overlay_action", ...data } as unknown as OverlayEventMessage);
      return;
    }

    if (etype === "annotation") {
      // Agent annotations that are mirrored by an overlay_snapshot must not be
      // drawn twice; manual /api/annotate events omit this flag and stay legacy.
      const ann = (data.annotation as Record<string, unknown>) || {};
      if (data.snapshot_managed === true || ann.snapshot_managed === true) return;
      this.handlers.onOverlay({
        kind: "annotation",
        annotation: ann,
        expires_at: Number(data.expires_at || Date.now() / 1000 + 4),
        screen: Array.isArray(data.screen) ? (data.screen as [number, number]) : undefined,
      });
      return;
    }

    if (etype === "annotation_clear") {
      this.handlers.onOverlay({ kind: "clear" });
      return;
    }

    if (etype === "confirm_request") {
      this.handlers.onConfirmRequest(data as unknown as ConfirmRequest);
      return;
    }

    if (etype === "confirm_result") {
      this.handlers.onConfirmRequest(null);
      return;
    }

    if (etype === "stopped") {
      const reason = data.reason;
      const text = reason === "action_declined" ? "已拒绝这一步，任务已停止。"
        : reason === "safety_blocked" ? "安全检查拦截了这一步，任务已停止。"
        : reason === "dictation_declined" ? "已取消本次听写，未输入文字。"
        : reason === "edit_declined" ? "已取消本次编辑。"
        : "";
      if (text) {
        this.handlers.onTimeline({ id: "stop-" + now, kind: "safety", code: String(reason), text, ts: now });
      }
      return;
    }

    if (etype === "ask") {
      const text = String(data.text || "");
      this.handlers.onTimeline({
        id: `ask-${now}-${Math.random()}`,
        kind: "ask",
        text,
        ts: now,
      });
      if (text) this.handlers.onSpokenMessage?.(text);
      return;
    }

    if (etype === "done") {
      const result = String(data.text || "任务已结束。");
      const text = data.reason === "entry_checked" && data.text_verification === "matched"
        ? "已核对输入文字，请确认目标文档或表单。"
        : data.reason === "control_already_set" && data.control_verification === "matched" ? "目标已处于要求的状态，没有点击。"
        : data.reason === "control_checked" && data.control_verification === "matched" ? "已操作一次，核对后目标状态符合要求。"
        : data.reason === "notepad_edited" && data.text_verification === "matched" ? result
        : data.reason === "click_dispatched" && data.effect === "toggled" ? "已点击一次，已核对开关状态发生变化。"
        : data.reason === "click_dispatched" && data.effect === "selected" ? "已点击一次，已核对目标处于选中状态。"
        : data.reason === "click_dispatched" && data.effect === "control_unchanged" ? "已点击一次，目标控件状态未变，请核对。"
        : data.reason === "click_dispatched" && data.effect === "changed" ? "点击后画面有变化，请核对实际效果。"
        : data.reason === "click_dispatched" && data.effect === "unchanged" ? "已点击一次，未检测到画面变化，请核对。"
        : data.reason === "click_dispatched" ? "已发送一次点击，实际效果待核对。"
        : data.verification === "unknown" && data.reason !== "preview_only" ? "结果待核对 · " + result : result;
      this.handlers.onTimeline({
        id: `done-${now}-${Math.random()}`,
        kind: "done",
        text,
        ts: now,
      });
      this.handlers.onSpokenMessage?.(text);
      return;
    }

    if (etype === "error") {
      const code = String(data.code || "");
      let protection = "";
      if (code === "dictation_incomplete") {
        protection = "没听到要输入的正文。可修改原话，或重说整句后核对草稿。";
      } else if (code === "speech_fragment") {
        protection = "只听到了部分指令，未执行。请补全动作和目标。";
      } else if (code === "speech_target") {
        protection = "无法确认唯一的操作目标，未执行。请修改原话，保留完整名称和操作限制。";
      } else if (code === "edit_needs_phrase") {
        protection = "请说出要重复的具体文字，例如“把记事本里的蓝天再复制一遍”。未读写剪贴板。";
      } else if (code === "dictation_reply") {
        protection = "旧任务已停止。请把这条输入指令单独再说一次。";
      } else if (code === "dictation_destination") {
        protection = "听到的目标和当前记事本不一致，未输入。请核对原话。";
      } else if (code === "dictation_target" && ["window_changed", "document_changed"].includes(String(data.cause))) {
        protection = "核对时窗口或文档已切换，未输入。请回到目标文档后重试。";
      } else if (code === "dictation_target" && data.cause === "foreground_unavailable") {
        protection = "没有找到可输入的前台窗口，未输入。请先切换到目标窗口。";
      } else if (code === "dictation_target" && data.cause === "pointer_down") {
        protection = "鼠标仍处于按下状态，未输入。请松开按键后重试。";
      } else if (code === "dictation_target" || code === "document_unavailable") {
        protection = "无法确认输入位置。请把光标放回目标正文，取消选中后重试。";
      } else if (code === "document_preparation") {
        protection = data.cause === "step_budget"
          ? "追加或替换至少需要两步。请检查最大步数，尚未移动光标。"
          : "无法准备这次编辑。请检查文档，将光标放在正文里并取消选中。";
      } else if (code === "document_changed") {
        protection = "文档、选区或要写入的文字发生变化，已停止。请先检查正文和选区。";
      } else if (code === "entry_target_mismatch" || code === "entry_focus_changed") {
        protection = "输入目标或光标位置有变化，已停止。请检查当前窗口和输入位置。";
      } else if (code === "dictation_ambiguous") {
        protection = "没听清要输入的内容，请一次只说一条指令。";
      } else if (code === "edit_disabled") {
        protection = "记事本局部编辑需要开启本地组合操作和控件辅助。";
      } else if (code === "edit_missing") {
        protection = "没找到完全一致的文字。请核对拼写、空格和大小写。";
      } else if (code === "edit_multiple") {
        protection = "找到了多处相同文字。请说一段更长、只出现一次的内容。";
      } else if (code === "edit_distance" || code === "edit_selection") {
        protection = "无法安全定位这段文字。请先选中完整目标，再发出编辑指令。";
      } else if (code === "edit_focus" || code === "entry_focus") {
        protection = "未能核对输入位置。请先点进目标正文或空白输入框。";
      } else if (code === "edit_unsupported") {
        protection = "当前只支持短的单行记事本文档。请先在一行普通文字上测试。";
      } else if (code === "edit_changed" || code === "edit_uncertain") {
        protection = "无法核实记事本变化，已停止。请先检查选区和正文。";
      } else if (code === "step_abstained") {
        if (data.cause === "spoken_target") {
          protection = "没能核对目标名称，未点击。请修改原话，核对空格、连字符和文件扩展名。";
        } else if (data.clarification === "target") {
          protection = "已停止。要操作哪个项目？请在新指令中说出屏幕上显示的完整名称。";
        } else if (data.clarification === "state") {
          protection = "已停止。需要改成什么状态？请在新指令中说出项目名称和目标状态。";
        } else if (data.clarification === "scope") {
          protection = "已停止。请用一条新指令说明这次要完成的一件事。";
        } else {
          protection = "无法确定下一步，已停止。请检查当前窗口，再说一条新指令。";
        }
      } else if (code === "unverified_result") {
        protection = "已尝试操作，无法核实结果。请先检查当前窗口，避免重复操作。";
      } else if (code === "entry_mismatch" || code === "document_range_mismatch") {
        protection = "输入结果与预期不符，已停止。请先检查已输入的文字，避免重复操作。";
      } else if (code === "gateway_lost") {
        protection = "网关连接中断，已停止。请先检查目标窗口，避免重复操作。";
      } else if (code === "rate_limited") {
        protection = "服务繁忙，已停止。请先检查当前窗口，稍后再试。";
      } else if (code === "guide_repeated") {
        protection = "已停止重复标注。未操作应用，请核对位置或换个目标。";
      } else if (code === "display_unavailable") {
        protection = "无法核对主屏幕和缩放设置，已停止。请检查显示设置。";
      } else if (code === "input_release_failed") {
        protection = "未能松开全部按键或鼠标按钮，已停止。请先检查键盘和鼠标状态。";
      } else if (code === "held_input_conflict") {
        protection = "上一步仍按着键或鼠标按钮，已拦截后续操作。请直接指定完整快捷键或拖动动作。";
      } else if (code === "input_uncertain" || code === "native_input_uncertain") {
        protection = "无法确认操作是否生效，已停止。请先检查当前窗口，避免重复操作。";
      } else if (code === "loop_guard") {
        protection = "检测到重复动作且画面没有变化，已停止。请检查目标窗口后重试。";
      } else if (code === "no_progress" || code === "repeated_click") {
        protection = code === "no_progress" ? "连续两次操作都没有看到变化，已停止。请检查目标窗口。" : "目标区域没有变化，已拦截重复点击。";
      } else if (code === "control_scope") {
        protection = "已拦截超出指令范围的操作。请一次只指定一个目标和一项操作。";
      } else if (code === "control_state_missing" || code === "control_state_target") {
        protection = data.cause === "spoken_target"
          ? "没能核对目标名称或状态，未点击。请修改原话，核对空格、连字符和文件扩展名。"
          : "没能核对目标名称或状态，未点击。请确认名称和当前窗口。";
      } else if (code === "control_state_mismatch") {
        protection = "操作后目标状态与要求不符，已停止。请检查选中或勾选状态。";
      } else if (code === "control_state_unknown") {
        protection = "已操作一次，未能读回状态。请先检查目标，避免重复点击。";
      } else if (code === "click_not_sent") {
        protection = "模型未给出点击位置，未执行。请确认目标在屏幕上可见。";
      } else if (code === "click_scope") {
        protection = "模型建议的操作超出了单击指令，已拦截。";
      } else if (code === "click_uncertain") {
        protection = "点击结果不确定，已停止重试。请检查目标窗口。";
      } else if (code === "client_obscured") {
        protection = "目标被悬浮球挡住了，未执行。请移开悬浮球后重试。";
      } else if (code === "control_changed" || code === "control_conflict") {
        protection = controlFailure(code, data.cause);
      } else if (code === "invalid_envelope") {
        protection = "模型回复中无法确认唯一动作，已停止。本次回复没有执行。";
      } else if (code === "direction_conflict") {
        protection = "模型建议与方向键指令不符，已停止。请检查焦点或指定方向。";
      } else if (code === "protected_document") {
        protection = "请先切走 OpenSkydive 配置文件，再重试。";
      } else if (code === "protected_screen") {
        switch (data.reason) {
          case "client_window": protection = "请收起 OpenSkydive 窗口，切到目标窗口后重试。"; break;
          case "client_caption": protection = "请切出 OpenSkydive 控制台或设置页，再重试。"; break;
          default: protection = "前台窗口受保护，请切到目标窗口后重试。";
        }
      }
      this.handlers.onOverlay({ kind: "clear" });
      const beforeInput = ["control_state_target", "control_state_missing", "step_abstained"].includes(code)
        && data.cause === "spoken_target";
      const earlySpeech = ["dictation_incomplete", "dictation_destination", "dictation_ambiguous", "dictation_target",
        "speech_fragment", "speech_target", "edit_needs_phrase"].includes(code) && data.spoken_draft === true;
      const editable = (beforeInput || earlySpeech) && typeof event.session_id === "string" && event.session_id;
      const span = data.edit_range;
      const namedTarget = beforeInput || code === "dictation_destination" || code === "dictation_ambiguous";
      const canSelect = editable && namedTarget && Array.isArray(span) && span.length === 2 &&
        span.every(Number.isSafeInteger) && span[0] >= 0 && span[0] < span[1];
      this.handlers.onTimeline({
        id: `e-${now}-${Math.random()}`,
        kind: "error",
        code,
        ...(editable && { retrySession: editable }),
        ...(canSelect && { retryRange: [span[0], span[1]] as [number, number] }),
        text: protection || String(data.message || "Error"),
        detail: String(data.hint || ((code === "control_conflict" || code === "control_changed") && data.message) || ""),
        ts: now,
      });
      return;
    }

    if (etype === "recording_saved") {
      this.handlers.onTimeline({
        id: `rec-${now}-${Math.random()}`,
        kind: "recording",
        text: `Trajectory saved (${data.steps ?? 0} steps)`,
        detail: String(data.path || ""),
        ok: true,
        ts: now,
      });
    }
  }
}
