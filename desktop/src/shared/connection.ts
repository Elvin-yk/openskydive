import type {
  ClientSettings, GatewayAdapterStatus, GatewayCapabilities, GatewayModelIdentity, GatewayReadiness,
  GatewayTestResult, GatewayVisualBudget, ProviderTestResult, VoiceInput, VoiceRoute,
} from "./types";

// Recipes only. The saved connection fields remain the single source of truth.
export const HOLO4_PROFILE = "holo4";
export const HOLO4_MODEL = "Hcompany/Holo4-35B-A3B";
export const HOLO4_LICENSE = "Apache-2.0";
export const QWEN4_PROFILE = "qwen4";
export const QWEN4_MODEL = "Qwen/Qwen4-35B-A3B";
export const QWEN4_FP8_MODEL = "Qwen/Qwen4-35B-A3B-FP8";
export const QWEN4_LICENSE = "Apache-2.0";
export const QWEN4_ENGINE = "SGLang 1.0.1";
export const GATEWAY_FRAME_WIDTHS = [0, 1280, 1920] as const;

// Canonical openskydive.actions.v3 action names. A gateway may expose only a
// negotiated subset; the client never claims the others.
export const CANONICAL_ACTIONS_V3 = [
  "open_app", "click", "double_click", "right_click", "middle_click", "move", "drag",
  "mouse_down", "mouse_up", "release", "scroll", "type", "key", "key_down", "key_up",
  "wait", "annotate", "ink", "ink_move", "ink_down", "ink_up", "stroke", "hold",
  "append", "fill", "canvas", "canvas_list", "clear", "inspect", "review", "confirm",
  "confirm_cancel", "stop", "hangup", "task_activate", "task_dismiss", "task_finish",
  "ask", "done", "noop",
] as const;

export const CONNECTION_PRESETS = [
  { name: "API 直连", architecture: "A", profile: null },
  { name: "分步网关", architecture: "A", profile: "step" },
  { name: "Qwen4 网关", architecture: "A", profile: QWEN4_PROFILE },
  { name: "Holo4 网关", architecture: "A", profile: HOLO4_PROFILE },
  { name: "Realtime 兼容", architecture: "B", profile: "native-realtime" },
  { name: "持续推流", architecture: "B", profile: "continuous" },
] as const;

export const LOCAL_GATEWAY = "ws://127.0.0.1:8780/gateway/v1/ws";
export const LOCAL_CONTINUOUS = "ws://127.0.0.1:17880/gateway/v1/ws";
export const LOCAL_ASR = "http://127.0.0.1:17881";

export function isHolo4Profile(profile: string | null | undefined): boolean {
  return profile === HOLO4_PROFILE;
}

export function isQwen4Profile(profile: string | null | undefined): boolean {
  return profile === QWEN4_PROFILE;
}

/** Explicit local visual A/step gateway profiles (Qwen4, Holo4). */
export function isVisualGatewayProfile(profile: string | null | undefined): boolean {
  return isQwen4Profile(profile) || isHolo4Profile(profile);
}

export function visualProfileLabel(profile: string | null | undefined): string {
  if (isQwen4Profile(profile)) return "Qwen4";
  if (isHolo4Profile(profile)) return "Holo4";
  return "";
}

export function connectionFields(
  useGateway: boolean, url: string, profile: string,
  saved?: Pick<ClientSettings, "gateway_profile" | "realtime" | "temporal_context"> | null,
) {
  const selected = useGateway ? profile || "auto" : "auto";
  const visual = isVisualGatewayProfile(selected);
  const keepAdvanced = selected !== "step" && !visual && architectureFor(selected) === "A" &&
    saved?.gateway_profile === selected;
  const realtime = !visual && useGateway && (keepAdvanced ? saved.realtime :
    ["realtime", "local-realtime", "native-realtime", "continuous"].includes(selected));
  return {
    gateway_url: useGateway ? url.trim() : "",
    gateway_profile: selected,
    realtime,
    temporal_context: visual
      ? false
      : selected === "continuous"
        ? saved?.gateway_profile === "continuous" && saved.temporal_context === true
        : useGateway && (keepAdvanced ? saved.temporal_context : realtime),
  };
}

type VoiceSettings = Pick<ClientSettings, "gateway_profile" | "gateway_url" | "stt_base_url" | "has_stt_api_key"
  | "voice_input" | "connection"> & { provider?: string; base_url?: string; effective_base_url?: string };

export function profileOf(s: Pick<ClientSettings, "gateway_url" | "gateway_profile">): string | null {
  return s.gateway_url ? s.gateway_profile || "auto" : null;
}

export function architectureFor(profile: string | null) {
  return profile === "native-realtime" || profile === "continuous" ? "B" : "A";
}

export function supportsSharedStt(provider?: string) {
  return provider === undefined || provider === "openai" || provider === "deepseek";
}

/** Holo4/Qwen4 CrossLink/native audio is opt-in metadata; missing fields fail closed. */
export function holo4Crosslink(
  capabilities?: GatewayCapabilities | null,
  model?: GatewayModelIdentity | null,
): boolean {
  if (model?.features?.audio_crosslink === true) return true;
  if (capabilities?.crosslink === true || capabilities?.native_audio === true) return true;
  return capabilities?.audio === true && capabilities?.incremental_audio === true;
}

/** Qwen4 uses the same fail-closed CrossLink capability semantics as Holo4. */
export function qwen4Crosslink(
  capabilities?: GatewayCapabilities | null,
  model?: GatewayModelIdentity | null,
): boolean {
  return holo4Crosslink(capabilities, model);
}

export function voiceChoices(
  profile: string | null, provider?: string, capabilities?: GatewayCapabilities | null,
): VoiceInput[] {
  if (profile === "native-realtime") return [];
  if (profile === "continuous") return ["off", "native", "stream", "gateway"];
  if (isVisualGatewayProfile(profile)) {
    return [
      "off",
      ...(holo4Crosslink(capabilities) ? ["native" as const] : []),
      "gateway", "stream", "whisper",
    ];
  }
  if (profile === null) return supportsSharedStt(provider) ? ["off", "shared", "whisper", "stream"] : ["off", "whisper", "stream"];
  return profile === "step" ? ["off", "gateway", "stream", "whisper", "clip"] : ["off", "gateway", "stream", "whisper"];
}

/** Resolve drafts and older daemons locally. For a live connection prefer the daemon's decision. */
export function voiceRoute(s: VoiceSettings): VoiceRoute {
  if (s.connection) return s.connection.voice;
  const profile = profileOf(s);
  if (profile === "native-realtime") return "native";
  const selection = s.voice_input ?? "auto";
  if (selection !== "auto") {
    if (isVisualGatewayProfile(profile) && selection === "native") {
      // CrossLink request. The gateway still has to negotiate audio and
      // incremental audio, otherwise session creation fails closed.
      return "native";
    }
    if (!voiceChoices(profile, s.provider).includes(selection)) return "unavailable";
    if ((selection === "whisper" || selection === "stream") && !s.stt_base_url?.trim()) return "unavailable";
    if (selection === "shared" && s.base_url !== undefined && !s.base_url.trim() && !s.effective_base_url?.trim()) {
      return "unavailable";
    }
    return selection;
  }
  if (profile === "continuous" || (profile === null && s.provider === "codex")) return "off";
  if (s.stt_base_url?.trim()) return "whisper";
  if (profile !== null) return s.has_stt_api_key ? "unavailable" : "gateway";
  if (!supportsSharedStt(s.provider)) return "off";
  if (s.base_url !== undefined && !s.base_url.trim() && !s.effective_base_url?.trim()) return "unavailable";
  return "shared";
}

/** Choose one recipient before opening the microphone. The native preset bypasses ASR altogether. */
export function voiceInput(settings: VoiceSettings | null) {
  if (!settings) return "unavailable";
  const route = voiceRoute(settings);
  if (route === "gateway" || route === "stream") return "probe";
  if (route === "shared" || route === "whisper") return "transcribe";
  return route;
}

/** Only legacy realtime profiles can use PCM when the gateway explicitly reports STT off. */
export function resolveRecordedInput(settings: VoiceSettings | null, backend?: string) {
  const input = voiceInput(settings);
  if (input !== "probe") return input;
  if (settings?.gateway_profile === "continuous" || (settings && voiceRoute(settings) === "stream")) return "unavailable";
  if (backend !== "off") return "transcribe";
  return (settings?.voice_input ?? "auto") === "auto" &&
    ["realtime", "local-realtime"].includes(settings?.gateway_profile ?? "") ? "native" : "unavailable";
}

// Drafts live only in the settings window. In particular, inactive passwords
// must never travel in a PUT, even if a different preset was just edited.
export function connectionDraft(s: ClientSettings) {
  const profile = profileOf(s);
  const native = architectureFor(profile) === "B";
  const holoEnabled = s.grounder_base_url?.replace(/\/+$/, "") === "local://holo";
  return {
    profile,
    provider: s.gateway_url ? "" : s.provider,
    model: s.provider === "codex" ? s.model || "" : s.effective_model || s.model || "",
    codexFast: s.provider === "codex" && s.codex_fast === true,
    baseUrl: s.effective_base_url || s.base_url || "",
    apiKey: "",
    output: s.openai_tool_calling !== false ? "tools" : s.openai_json_format || "pixel",
    flashThinking: s.flash_thinking || "auto",
    hdPoints: s.openai_hd_points === true,
    holoEnabled,
    holoPath: holoEnabled || !s.grounder_base_url ? s.grounder_model || "" : "",
    holoPrecision: s.holo_precision || "auto",
    holoLoad: s.holo_load || "auto",
    holoIdle: String(s.holo_idle_minutes ?? 0),
    holoZoom: s.grounder_zoom_crop !== false,
    tier: s.tier_mode || "auto",
    monitor: s.monitor !== "off",
    frameWidth: String(GATEWAY_FRAME_WIDTHS.includes((s.gateway_frame_width ?? 0) as 0 | 1280 | 1920)
      ? s.gateway_frame_width ?? 0 : 0),
    gateway: { url: !native && s.gateway_url ? s.gateway_url : LOCAL_GATEWAY, token: "" },
    live: { url: native ? s.gateway_url : LOCAL_GATEWAY, token: "" },
    voice: s.voice_input ?? "auto",
    sttUrl: s.stt_base_url || "",
    sttKey: "",
    clearSttKey: false,
    sttModel: s.stt_model || s.effective_stt_model || "whisper-1",
    language: s.voice_lang || "",
    autoSend: s.voice_auto_send !== false,
    tts: !!s.voice_tts,
    visionOnly: !!s.vision_only,
    previousFrame: profile === "continuous" && s.temporal_context === true,
    anchor: s.grounding_anchor !== false,
    shareControls: s.share_controls === true && !s.vision_only,
    nativeControls: s.windows_uia_actions === true,
    localFast: s.local_fast_commands !== false,
    localMacros: s.local_macros === true,
    stream: s.stream_actions !== false,
    maxSteps: String(s.max_steps || 40),
    policy: s.policy,
    takeover: s.takeover_guard !== false,
    focus: s.focus_guard !== false,
    protectedWindows: s.focus_guard_windows || "",
    overlay: s.auto_overlay !== false,
    record: !!s.record_trajectory,
  };
}

export type ConnectionDraft = ReturnType<typeof connectionDraft>;

/** Compare the current selection to the saved probe without sending an inference request. */
export function catalogNotice(draft: ConnectionDraft, catalog: ProviderTestResult) {
  const raw = draft.model.trim();
  const name = draft.provider === "gemini" ? raw.replace(/^models\//, "") : raw;
  const prefix = `已读取 ${catalog.models.length} 个模型 · ${catalog.latency_ms} ms。`;
  if (!name) return { ok: true, text: prefix + "请选择接受截图的模型。" };
  if (!catalog.models.includes(name)) return { ok: false, text: prefix + "这页列表中没有所选模型，请核对模型 ID。" };
  const flags = catalog.advertised?.[name];
  const api = draft.provider === "openai" || draft.provider === "deepseek";
  let issue = "";
  if (flags?.generation === false) issue = "未列出 generateContent，无法确认能否生成动作。";
  else if (flags?.vision === false) issue = "所选模型未列出图片输入，请选择视觉模型。";
  else if (api && draft.output === "tools" && flags?.tools === false) issue = "所选模型未列出工具调用。";
  else if (api && ["normalized", "norm1000", "flash"].includes(draft.output) && flags?.response_format === false)
    issue = "所选模型未列出结构化输出。";
  return {
    ok: !issue,
    text: prefix + (issue || (flags?.vision ? "目录声明支持图片。" : "目录未说明图片能力。")) + "未发送截图或测试推理。",
  };
}

export interface Holo4CapabilityReport {
  ok: boolean;
  actions: string[];
  ignoredActions: string[];
  maxActions: number | null;
  confidence: boolean;
  confidenceHead: boolean;
  mtp: boolean;
  mtpLayers: number;
  thought: boolean;
  format: string | null;
  formats: string[];
  maxFrameWidth: number | null;
  requestedWidth: number;
  effectiveWidth: number | null;
  crosslink: boolean;
  model?: GatewayModelIdentity;
  readiness?: GatewayReadiness;
  visualBudget?: GatewayVisualBudget;
  problems: string[];
  notes: string[];
}

function validFrameWidth(value: unknown): number | null {
  return typeof value === "number" && Number.isInteger(value) && value >= 320 && value <= 4096 ? value : null;
}

function requestedWidth(value: number | string | undefined): number {
  const width = typeof value === "number" ? value : Number(String(value ?? 0));
  return width === 1280 || width === 1920 ? width : 0;
}

export type Qwen4CapabilityReport = Holo4CapabilityReport;

type CapabilityReportOptions = {
  model?: GatewayModelIdentity | null;
  readiness?: GatewayReadiness | null;
  frameWidth?: number | string;
  voice?: string;
};

/** Fail-closed interpretation of gateway capability + model identity fields. */
function gatewayCapabilityReport(
  capabilities: GatewayCapabilities | undefined | null,
  options: CapabilityReportOptions = {},
): Holo4CapabilityReport {
  const caps = capabilities ?? {};
  const model = options.model ?? undefined;
  const readiness = options.readiness ?? undefined;
  const visualBudget = model?.visual_budget;
  const problems: string[] = [];
  const notes: string[] = [];
  const rawActions = Array.isArray(caps.actions) ? caps.actions : [];
  const canonical = CANONICAL_ACTIONS_V3 as readonly string[];
  const actions = rawActions.filter((name): name is string => typeof name === "string" && canonical.includes(name));
  const ignoredActions = rawActions.filter(name => typeof name !== "string" || !canonical.includes(name)).map(String);
  if (!capabilities || typeof capabilities !== "object") problems.push("网关未返回能力声明。");
  if (actions.length === 0) problems.push("网关未声明可执行的规范动作集合（actions）。");
  if (ignoredActions.length > 0) notes.push(`忽略 ${ignoredActions.length} 个未协商或未知动作，不向客户端广告。`);

  const rawMax = caps.max_actions;
  const maxActions = typeof rawMax === "number" && Number.isInteger(rawMax) && rawMax >= 1 && rawMax <= 8 ? rawMax : null;
  if (maxActions === null) problems.push("网关未声明有效动作块上限（max_actions 应为 1–8）。");
  else if (maxActions < 3) notes.push(`协商动作块上限为 ${maxActions}，低于 3 动作窗口。`);

  const confidence = caps.confidence === true;
  if (!confidence) notes.push("网关未声明响应级置信度（0–100 单一标量），界面不会显示置信度。");
  const confidenceHead = model?.features?.confidence_head === true || model?.output?.confidence_head === true;
  if (confidence && !confidenceHead) notes.push("响应级 confidence 元数据已声明；校准置信度头未声明。");

  const mtp = caps.mtp === true;
  const rawMtpLayers = typeof caps.mtp_layers === "number" && Number.isInteger(caps.mtp_layers) && caps.mtp_layers >= 0
    ? caps.mtp_layers
    : typeof model?.features?.mtp_layers === "number" && Number.isInteger(model.features.mtp_layers) && model.features.mtp_layers >= 0
      ? model.features.mtp_layers : 0;
  const mtpLayers = mtp ? rawMtpLayers : 0;
  if (!mtp) notes.push("MTP 投机解码未声明；最多 3 个动作来自协议解析，不宣称 MTP 加速。");

  const format = typeof caps.format === "string" && caps.format.trim()
    ? caps.format.trim()
    : caps.compact_v2 === true
      ? "compact_v2"
      : typeof model?.output?.default_format === "string" && model.output.default_format.trim()
        ? model.output.default_format.trim()
        : null;
  const formats = Array.isArray(model?.output?.formats)
    ? model.output.formats.filter((item): item is string => typeof item === "string")
    : format ? [format] : [];
  const thought = caps.thought === true || format === null || format.startsWith("compact");

  const maxFrameWidth = validFrameWidth(caps.max_frame_width) ?? validFrameWidth(visualBudget?.max_width);
  const wantWidth = requestedWidth(options.frameWidth);
  const effectiveWidth = maxFrameWidth !== null
    ? (wantWidth ? Math.min(wantWidth, maxFrameWidth) : maxFrameWidth)
    : (wantWidth || null);
  if (wantWidth === 1920 && (maxFrameWidth === null || maxFrameWidth < 1920)) {
    problems.push(
      maxFrameWidth === null
        ? "网关未声明 max_frame_width，无法确认 1080p 能力。"
        : `网关声明最大画面宽度 ${maxFrameWidth}px，无法保证 1080p（1920px）。请选择 720p/自动或调整网关上限。`,
    );
  } else if (wantWidth === 1280 && maxFrameWidth !== null && maxFrameWidth < 1280) {
    notes.push(`网关声明最大宽度 ${maxFrameWidth}px，低于 720p 请求，将按协商上限发送。`);
  }

  const crosslink = holo4Crosslink(caps, model);
  if (!crosslink) notes.push("网关未声明 CrossLink/原生音频；语音使用外部 STT（网关 ASR、独立流式 ASR 或 Whisper）。");
  if (options.voice === "native") {
    if (crosslink) notes.push("网关已声明 CrossLink 原生音频；保存后会话仍需协商 audio/incremental_audio。");
    else problems.push("网关未声明 CrossLink 原生音频能力，无法启用原生音频；请选择外部 STT 或关闭麦克风。");
  }
  if (readiness?.state === "unavailable") {
    problems.push(`网关报告模型不可用：${readiness.detail || "模型服务未就绪"}`);
  }

  return {
    ok: problems.length === 0,
    actions,
    ignoredActions,
    maxActions,
    confidence,
    confidenceHead,
    mtp,
    mtpLayers,
    thought,
    format,
    formats,
    maxFrameWidth,
    requestedWidth: wantWidth,
    effectiveWidth,
    crosslink,
    model,
    readiness,
    visualBudget,
    problems,
    notes,
  };
}

export function holo4CapabilityReport(
  capabilities: GatewayCapabilities | undefined | null,
  options: CapabilityReportOptions = {},
): Holo4CapabilityReport {
  return gatewayCapabilityReport(capabilities, options);
}

export function qwen4CapabilityReport(
  capabilities: GatewayCapabilities | undefined | null,
  options: CapabilityReportOptions = {},
): Qwen4CapabilityReport {
  return gatewayCapabilityReport(capabilities, options);
}

function probeIdentityFor(
  result: GatewayTestResult, profile: string, pattern: RegExp,
): { adapter?: GatewayAdapterStatus; model?: GatewayModelIdentity; readiness?: GatewayReadiness } {
  const adapters = Array.isArray(result.adapters) ? result.adapters : [];
  const adapter = adapters.find(item =>
    item.route === profile ||
    pattern.test(`${item.route ?? ""} ${item.model?.id ?? ""} ${item.model?.repository ?? ""} ${item.model?.fp8_repository ?? ""}`))
    ?? adapters[0];
  const model = result.model ?? adapter?.model ?? undefined;
  const readiness = result.readiness ?? adapter?.readiness;
  return { adapter, model, readiness };
}

/** Pick the Holo4 adapter identity/readiness from a gateway probe. */
export function holo4ProbeIdentity(result: GatewayTestResult): {
  adapter?: GatewayAdapterStatus; model?: GatewayModelIdentity; readiness?: GatewayReadiness;
} {
  return probeIdentityFor(result, HOLO4_PROFILE, /holo4/i);
}

/** Pick the Qwen4 adapter identity/readiness from a gateway probe. */
export function qwen4ProbeIdentity(result: GatewayTestResult): {
  adapter?: GatewayAdapterStatus; model?: GatewayModelIdentity; readiness?: GatewayReadiness;
} {
  return probeIdentityFor(result, QWEN4_PROFILE, /qwen4/i);
}

export interface Holo4ProbeNotice {
  ok: boolean;
  text: string;
  report: Holo4CapabilityReport;
}

export type Qwen4ProbeNotice = Holo4ProbeNotice;

function gatewayProbeNotice(
  result: GatewayTestResult,
  draft: Pick<ConnectionDraft, "frameWidth" | "voice">,
  label: string,
  identity: (value: GatewayTestResult) => { model?: GatewayModelIdentity; readiness?: GatewayReadiness },
): Holo4ProbeNotice {
  const { model, readiness } = identity(result);
  const report = gatewayCapabilityReport(result.capabilities, {
    model, readiness, frameWidth: draft.frameWidth, voice: draft.voice,
  });
  if (!report.ok) return { ok: false, text: report.problems.join(" "), report };
  const parts = [
    `${label} 能力已协商 · ${result.latency_ms} ms`,
    `${report.actions.length} 个规范动作`,
    `最多 ${report.maxActions} 动作块`,
    report.confidence ? "置信度元数据已声明" : "置信度未声明",
    report.format ? `输出 ${report.format}` : "输出格式未声明",
    report.maxFrameWidth ? `画面≤${report.maxFrameWidth}px` : "宽度未声明",
    report.crosslink ? "CrossLink 原生音频已声明" : "CrossLink 未声明，使用外部 STT",
    readiness?.state ? `就绪 ${readiness.state}` : "",
  ].filter(Boolean);
  return { ok: true, text: parts.join(" · ") + "。未发送画面、任务或音频。", report };
}

export function holo4ProbeNotice(
  result: GatewayTestResult,
  draft: Pick<ConnectionDraft, "frameWidth" | "voice">,
): Holo4ProbeNotice {
  return gatewayProbeNotice(result, draft, "Holo4", holo4ProbeIdentity);
}

export function qwen4ProbeNotice(
  result: GatewayTestResult,
  draft: Pick<ConnectionDraft, "frameWidth" | "voice">,
): Qwen4ProbeNotice {
  return gatewayProbeNotice(result, draft, "Qwen4", qwen4ProbeIdentity);
}

export function activeGateway(draft: ConnectionDraft) {
  return architectureFor(draft.profile) === "B" ? draft.live : draft.gateway;
}

/** A draft may only enable sharing for the already saved action destination. */
export function canShareControls(d: ConnectionDraft, saved: ClientSettings) {
  if (!saved.windows_uia || saved.windows_uia.status === "unavailable" || d.visionOnly ||
      typeof saved.share_controls !== "boolean" || d.profile !== profileOf(saved)) return false;
  const prior = connectionDraft(saved);
  if (d.profile !== null) {
    return (d.profile === "continuous" || (d.profile !== "native-realtime" && saved.connection?.mode === "step")) &&
      activeGateway(d).url.trim() === activeGateway(prior).url.trim();
  }
  if (!d.provider || d.provider === "mock" || d.provider !== prior.provider || d.model.trim() !== prior.model.trim()) return false;
  if (d.provider === "codex") return d.codexFast === prior.codexFast;
  return d.baseUrl.trim().replace(/\/+$/, "") === prior.baseUrl.trim().replace(/\/+$/, "") &&
    (!saved.l2_base_url || d.tier === prior.tier);
}

export function isFlashEndpoint(d: ConnectionDraft) {
  return d.profile === null && ["openai", "deepseek"].includes(d.provider) &&
    /^https:\/\/api\.deepseek\.com(?:\/v1)?(?:\/chat\/completions)?\/*$/.test(d.baseUrl.trim());
}

export function editConnection(d: ConnectionDraft, fields: Partial<ConnectionDraft>, saved: ClientSettings) {
  const next = { ...d, ...fields };
  if ("sttUrl" in fields && !fields.clearSttKey) next.clearSttKey = false;
  if (fields.output === "flash") next.tier = "L3";
  if (next.output === "flash" && next.profile === null &&
      (!isFlashEndpoint(next) || next.model.trim() !== "deepseek-flash")) next.output = "normalized";
  return next.shareControls && !canShareControls(next, saved) ? { ...next, shareControls: false } : next;
}

export function savedSpeechKey(d: ConnectionDraft, saved: ClientSettings) {
  return !!saved.has_stt_api_key &&
    saved.stt_base_url?.replace(/\/+$/, "") === d.sttUrl.trim().replace(/\/+$/, "");
}

export function usesLocalAsr(d: ConnectionDraft, saved: ClientSettings) {
  return draftVoice(d, saved) === "stream" && d.sttUrl.trim().replace(/\/+$/, "") === LOCAL_ASR &&
    !d.sttKey.trim() && (d.clearSttKey || !savedSpeechKey(d, saved));
}

/** Use one destination and the same masked-key behavior for a probe and a save. */
export function speechEndpoint(d: ConnectionDraft, saved: ClientSettings) {
  return {
    stt_base_url: d.sttUrl.trim(),
    ...(d.sttKey.trim() && { stt_api_key: d.sttKey.trim() }),
    ...(d.clearSttKey && savedSpeechKey(d, saved) && usesLocalAsr(d, saved) && { clear_stt_api_key: true }),
  };
}

export function localAsrError(reason: string): string {
  const messages: Record<string, string> = {
    starting: "本机 ASR 正在启动，请稍后重试。",
    dependencies: '请在客户端的 Python 环境中运行 python -m pip install -e ".[asr]"，然后重新测试。',
    models: "缺少本机语音模型。保存本机设置后可下载并启动。",
    download: "语音模型下载失败，请检查网络或手动准备 SenseVoice 和 Silero VAD。",
    port: "本机 17881 端口已被占用，未找到可用的免密流式 ASR。请检查服务或密钥。",
    timeout: "本机 ASR 启动超时，请检查服务后重试。",
    process: "本机 ASR 进程已退出。请点击「测试流式转写」重试。",
    model: "语音模型加载失败，请检查 SenseVoice 和 Silero VAD 文件。",
  };
  return messages[reason] || "本机 ASR 暂时不可用，请在设置中重新测试。";
}

export function draftVoice(draft: ConnectionDraft, saved: ClientSettings, capabilities?: GatewayCapabilities | null): VoiceRoute {
  if (draft.profile === "native-realtime") return "native";
  if (isVisualGatewayProfile(draft.profile) && draft.voice === "native") {
    // ``undefined`` means the draft has not been probed in this session, so
    // preserve an explicit saved choice; after a probe, missing CrossLink
    // capability disables native audio (fail closed).
    if (capabilities !== undefined && !holo4Crosslink(capabilities)) return "unavailable";
    return "native";
  }
  if (draft.voice !== "auto") return draft.voice;
  return voiceRoute({
    gateway_url: draft.profile === null ? "" : "gateway",
    gateway_profile: draft.profile || "auto",
    provider: draft.provider,
    base_url: draft.baseUrl,
    stt_base_url: draft.sttUrl,
    has_stt_api_key: !!draft.sttKey || savedSpeechKey(draft, saved),
  });
}

/** Keep the selected voice module if compatible. Do not revive an unrelated saved credential. */
export function changeProfile(draft: ConnectionDraft, profile: string | null): ConnectionDraft {
  const voice = draft.voice;
  const keep = profile === "native-realtime" || voice === "auto" || voiceChoices(profile, draft.provider).includes(voice);
  const live = draft.live;
  const defaultUrl = draft.profile === "continuous" ? LOCAL_CONTINUOUS : LOCAL_GATEWAY;
  const useDefault = !live.token && live.url === defaultUrl && architectureFor(profile) === "B";
  return {
    ...draft, profile, voice: keep ? voice : "off",
    shareControls: profile === draft.profile && draft.shareControls,
    live: useDefault ? { url: profile === "continuous" ? LOCAL_CONTINUOUS : LOCAL_GATEWAY, token: "" } : live,
  };
}

export function settingsPatch(d: ConnectionDraft, saved: ClientSettings, capabilities?: GatewayCapabilities | null): Record<string, unknown> {
  const gw = activeGateway(d);
  const useGateway = d.profile !== null;
  const codex = !useGateway && d.provider === "codex";
  if (useGateway && !gw.url.trim()) throw new Error("请填写网关地址。");
  const frameWidth = Number(d.frameWidth);
  if (!GATEWAY_FRAME_WIDTHS.includes(frameWidth as 0 | 1280 | 1920)) {
    throw new Error("画面宽度应为自动、720p（1280）或 1080p（1920）。");
  }
  const patch: Record<string, unknown> = {
    ...connectionFields(useGateway, gw.url, d.profile || "auto", saved),
    connection_revision: saved.connection_revision,
    voice_tts: d.tts,
    policy: d.policy,
    ...(!codex && { monitor: d.monitor ? "auto" : "off" }),
    takeover_guard: d.takeover,
    focus_guard: d.focus,
    focus_guard_windows: d.protectedWindows.trim(),
    auto_overlay: d.overlay,
    ...(d.record !== Boolean(saved.record_trajectory) && { record_trajectory: d.record }),
    vision_only: d.visionOnly,
  };
  if (isVisualGatewayProfile(d.profile)) patch.gateway_frame_width = frameWidth;
  else if (saved.gateway_frame_width) patch.gateway_frame_width = 0;
  if (saved.holo_supported && !codex) {
    if (d.holoEnabled) {
      if (!d.holoPath.trim() || /:\/\/|^(?:\\\\|\/\/)/.test(d.holoPath.trim())) {
        throw new Error("请填写本机 Holo 模型目录。");
      }
      if (!/^\d+$/.test(d.holoIdle) || Number(d.holoIdle) > 1440) {
        throw new Error("Holo 空闲时间应为 0 到 1440 之间的整分钟数。");
      }
      Object.assign(patch, {
        grounder_base_url: "local://holo", grounder_model: d.holoPath.trim(), grounder_zoom_crop: d.holoZoom,
        holo_precision: d.holoPrecision, holo_load: d.holoLoad, holo_idle_minutes: Number(d.holoIdle),
      });
    } else if (connectionDraft(saved).holoEnabled) {
      patch.grounder_base_url = "";
    }
  }
  if (useGateway && gw.token.trim()) patch.gateway_token = gw.token.trim();
  if (d.profile === "continuous") patch.temporal_context = d.previousFrame;
  if (saved.windows_uia) {
    if (typeof saved.share_controls === "boolean") patch.share_controls = d.shareControls && canShareControls(d, saved);
    patch.windows_uia_actions = !d.visionOnly && d.anchor && d.nativeControls && d.policy !== "guide"
      && (d.profile === null || d.profile === "step" || isVisualGatewayProfile(d.profile))
      && saved.windows_uia.status !== "unavailable";
  }
  // Both drivers share the desktop execution policy. L0 needs text, which
  // still includes keyboard instructions when using the native gateway.
  if (!d.visionOnly) {
    patch.local_fast_commands = d.localFast;
    if (d.localFast && d.policy !== "guide" && typeof saved.local_macros === "boolean") {
      patch.local_macros = d.localMacros;
    }
    patch.grounding_anchor = d.anchor;
  }
  if (!/^\d+$/.test(d.maxSteps) || Number(d.maxSteps) < 1 || Number(d.maxSteps) > 200) {
    throw new Error("任务步数应为 1 到 200 之间的整数。");
  }
  patch.max_steps = Number(d.maxSteps);
  patch.stream_actions = d.stream;
  if (d.profile === "native-realtime") return patch;

  if (!useGateway && !codex && saved.l2_base_url && d.provider && d.provider !== "mock") patch.tier_mode = d.tier;
  if (!useGateway && d.provider) {
    patch.provider = d.provider;
    if (codex) {
      patch.codex_fast = d.codexFast;
      patch.model = d.model.trim();
    } else if (d.provider !== "mock") {
      if (!d.baseUrl.trim() || !d.model.trim()) throw new Error("请填写视觉 API 的地址和模型。");
      patch.base_url = d.baseUrl.trim();
      patch.model = d.model.trim();
      if (d.apiKey.trim()) patch.api_key = d.apiKey.trim();
      if (["openai", "deepseek"].includes(d.provider)) {
        patch.openai_tool_calling = d.output === "tools";
        patch.openai_json_format = d.output === "tools" ? "pixel" : d.output;
        patch.openai_hd_points = d.output !== "pixel" && d.output !== "flash" && d.hdPoints;
        if (d.output === "flash") {
          if (!isFlashEndpoint(d) || d.model.trim() !== "deepseek-flash") {
            throw new Error("Flash 电脑操作需要 DeepSeek 官方 HTTPS 地址和 deepseek-flash 模型。");
          }
          patch.tier_mode = "L3";
          patch.flash_thinking = d.flashThinking;
        }
      }
    }
  }
  const input = draftVoice(d, saved, capabilities);
  const choices = voiceChoices(d.profile, d.provider, capabilities);
  // CrossLink native audio is selected only after capability confirmation.
  // When no probe result is available in this form session, an explicit saved
  // choice stays readable; the gateway still fails closed at session creation.
  const unverifiedNative = isVisualGatewayProfile(d.profile) && input === "native" && capabilities === undefined;
  if (input === "unavailable" || (!choices.includes(input) && !unverifiedNative)) {
    throw new Error("请为当前连接选择可用的语音输入。");
  }
  // Make a standard choice explicit when switching away from a gateway
  // with a masked direct provider. The daemon might restore a different API.
  patch.voice_input = !useGateway && !d.provider ? input : d.voice;
  if (input === "whisper" || input === "stream") {
    if (!d.sttUrl.trim()) throw new Error("请填写独立转写服务的地址。");
    Object.assign(patch, speechEndpoint(d, saved));
  }
  if (input === "whisper" || input === "shared") {
    if (!d.sttModel.trim()) throw new Error("请填写转写模型。");
    patch.stt_model = d.sttModel.trim();
  }
  if (["gateway", "whisper", "shared", "stream"].includes(input)) {
    if (input !== "stream" && d.profile !== "continuous") patch.voice_lang = d.language;
    patch.voice_auto_send = d.autoSend;
  }
  return patch;
}
