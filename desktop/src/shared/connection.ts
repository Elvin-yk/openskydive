import { sentences, t } from "./i18n.ts";
import type {
  ClientSettings, GatewayAdapterStatus, GatewayCapabilities, GatewayModelIdentity, GatewayReadiness,
  GatewayTestResult, GatewayVisualBudget, ModelCheckResult, ProviderTestResult, VoiceInput, VoiceRoute,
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
  { name: t("Direct API"), architecture: "A", profile: null },
  { name: t("Step gateway"), architecture: "A", profile: "step" },
  { name: t("Qwen4 gateway"), architecture: "A", profile: QWEN4_PROFILE },
  { name: t("Holo4 gateway"), architecture: "A", profile: HOLO4_PROFILE },
  { name: t("Realtime compatible"), architecture: "B", profile: "native-realtime" },
  { name: t("Continuous streaming"), architecture: "B", profile: "continuous" },
] as const;

export interface ApiService {
  id: string;
  name: string;
  provider: string;
  url: string;
  /** The same service for accounts opened in another region. */
  intl?: string;
  /** Tried in this order. The account's own model list decides which one is used. */
  models: string[];
  output?: string;
  /** Only prefixes that no other service uses. A bare "sk-" says nothing. */
  key?: RegExp;
  local?: boolean;
}

// Fills in the saved connection fields. The choice itself is never stored.
export const API_SERVICES: ApiService[] = [
  { id: "openai", name: "OpenAI", provider: "openai", url: "https://api.openai.com/v1",
    models: ["gpt-6-luna", "gpt-6.1-terra"], key: /^sk-(?:proj|svcacct)-/ },
  { id: "anthropic", name: "Claude", provider: "anthropic", url: "https://api.anthropic.com",
    models: ["claude-sonnet-5-6", "claude-opus-5-6", "claude-haiku-5-5"], key: /^sk-ant-/ },
  { id: "gemini", name: "Gemini", provider: "gemini", url: "https://generativelanguage.googleapis.com",
    models: ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"], key: /^AIza/ },
  { id: "openrouter", name: "OpenRouter", provider: "openai", url: "https://openrouter.ai/api/v1",
    models: ["anthropic/claude-sonnet-5.6", "openai/gpt-6.1-terra", "google/gemini-3.8-flash"], key: /^sk-or-/,
    // Tool calls would have to return each model's own reasoning records on the next step.
    output: "normalized" },
  { id: "deepseek", name: "DeepSeek", provider: "deepseek", url: "https://api.deepseek.com/v1",
    models: ["deepseek-flash"], output: "compact" },
  { id: "qwen", name: t("Qwen · Alibaba Cloud"), provider: "openai", url: "https://dashscope.aliyuncs.com/compatible-mode/v1",
    intl: "https://dashscope-intl.aliyuncs.com/compatible-mode/v1", models: ["qwen3.7-plus"] },
  { id: "ollama", name: "Ollama", provider: "openai", url: "http://127.0.0.1:11434/v1",
    models: ["qwen3-vl:8b"], local: true },
];

const trimUrl = (url: string) => url.trim().replace(/\/+$/, "");

export function serviceOf(d: { provider: string; baseUrl: string }): ApiService | undefined {
  const url = trimUrl(d.baseUrl);
  return API_SERVICES.find(s => s.provider === d.provider && (url === s.url || url === s.intl));
}

/** What "Other" starts from: the user's own saved address, never the one of the service shown before. */
export function ownApi(saved: ClientSettings): Partial<ConnectionDraft> & { baseUrl: string; model: string } {
  const { provider, baseUrl, model, output, tier } = connectionDraft(saved);
  const own = baseUrl && !["", "codex", "mock"].includes(provider) && !serviceOf({ provider, baseUrl });
  return own ? { provider, baseUrl, model, output, tier } : { baseUrl: "", model: "" };
}

/** Name the service a pasted key belongs to. Only the draft changes and nothing is sent. */
export function serviceForKey(key: string): ApiService | undefined {
  return API_SERVICES.find(s => s.key?.test(key.trim()));
}

/** Keep the chosen model if the account has it, otherwise use the first suggestion it does have. */
export function pickModel(service: ApiService | undefined, model: string, available: string[]): string {
  if (!service || !available.length || available.includes(model)) return model;
  return service.models.find(name => available.includes(name))
    ?? (service.local ? available.find(name => /vl|vision|llava|gemma/i.test(name)) : undefined) ?? model;
}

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
  const prefix = t("Found {models} models · {latency_ms} ms.", { models: catalog.models.length, latency_ms: catalog.latency_ms });
  if (!name) return { ok: true, text: sentences(prefix, t("Choose a model that accepts screenshots.")) };
  if (!catalog.models.includes(name)) return { ok: false, text: sentences(prefix, t("The selected model isn't on this page of the list. Check the model ID.")) };
  const flags = catalog.advertised?.[name];
  const api = draft.provider === "openai" || draft.provider === "deepseek";
  let issue = "";
  if (flags?.generation === false) issue = t("generateContent isn't listed, so it's unclear whether the model can produce actions.");
  else if (flags?.vision === false) issue = t("The selected model doesn't list image input. Choose a vision model.");
  else if (api && draft.output === "tools" && flags?.tools === false) issue = t("The selected model doesn't list tool calls.");
  else if (api && ["normalized", "norm1000", "flash"].includes(draft.output) && flags?.response_format === false)
    issue = t("The selected model doesn't list structured output.");
  return {
    ok: !issue,
    text: sentences(prefix, issue || (flags?.vision ? t("The catalog says it accepts images.") : t("The catalog doesn't say whether it accepts images.")), t("This model hasn't been tried yet.")),
  };
}

/** Say what to do next. The local service reports a category, never the provider's own text. */
export function modelCheckNotice(result: ModelCheckResult, d: ConnectionDraft) {
  const model = d.model.trim();
  const service = serviceOf(d)?.name || trimUrl(d.baseUrl).replace(/^\w+:\/\//, "").split("/")[0];
  if (result.ok) return { ok: true, text: t("{model} works. It found the button in the test picture in {seconds} s.", { model, seconds: (result.latency_ms / 1000).toFixed(1) }) };
  const problems: Record<string, string> = {
    no_key: t("Paste your API key first."),
    key: t("{service} rejected the key. Copy it again and check that it belongs to this service.", { service }),
    credit: t("The key is valid, but the account has no credit left. Add credit on the provider's website, then check again."),
    limit: t("{service} is limiting requests right now. Wait a minute and check again.", { service }),
    model: t("This account can't use {model}. Choose another model.", { model }),
    rejected: t("{model} didn't accept the test picture. Choose a model that can see images.", { model }),
    missed: t("{model} answered but didn't click the right button, so it may click the wrong things on your screen. Choose another model.", { model }),
    reply: t("{model} answered in a form OpenSkydive can't use. Choose another model.", { model }),
    certificate: t("Couldn't verify the certificate of {service}, so nothing was sent. A proxy or security app may be intercepting the connection.", { service }),
    network: t("Couldn't reach {url}. Check the address and your network.", { url: d.baseUrl.trim() }),
    timeout: t("{model} took too long to answer. Check again or choose a faster model.", { model }),
    service: t("{service} has a problem right now. Try again later.", { service }),
  };
  return { ok: false, text: problems[result.reason ?? ""] || t("The check failed. Try again.") };
}

/**
 * Check a direct API on demand. The model list is free. Then one built-in picture goes to the
 * selected model, because only a real answer proves that the key, credit and model all work.
 */
export async function checkApi(d: ConnectionDraft, saved: ClientSettings, post: (path: string, body: unknown) => Promise<unknown>) {
  const service = serviceOf(d);
  const connection = { provider: d.provider, base_url: d.baseUrl.trim(), api_key: d.apiKey.trim() || undefined };
  const list = await post("provider/test", connection) as ProviderTestResult;
  const catalog = list.ok ? list : null;
  const next = { ...d, model: pickModel(service, d.model.trim(), catalog?.models ?? []) };
  const stop = (text: string) => ({ catalog, model: next.model, notice: { ok: false, text } });
  const fail = (reason: string) => stop(modelCheckNotice({ ok: false, reason, latency_ms: 0 }, next).text);
  // The daemon may hold a key from an environment variable, so only the reply shows that none was sent.
  if (!list.ok && (list.status === 401 || list.status === 403)) return fail(d.apiKey.trim() || savedApiKey(d, saved) ? "key" : "no_key");
  if (!list.ok && !list.status) {
    return service?.local ? stop(t("Ollama isn't running on this computer. Open it, then check again.")) : fail(list.reason ?? "network");
  }
  if (!next.model) return stop(t("Choose a model that accepts screenshots."));
  // A service that says the model can't see needs no paid request to confirm it.
  if (catalog?.advertised?.[next.model]?.vision === false) return stop(catalogNotice(next, catalog).text);
  if (service?.local && catalog && !catalog.models.includes(next.model)) {
    return stop(t("{model} isn't installed. Run “ollama pull {model}”, then check again.", { model: next.model }));
  }
  const result = await post("provider/try", {
    ...connection, model: next.model, openai_tool_calling: d.output === "tools",
    openai_json_format: d.output === "tools" ? "pixel" : d.output, flash_thinking: d.flashThinking,
  }) as ModelCheckResult;
  return { catalog, model: next.model, notice: modelCheckNotice(result, next) };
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
  if (!capabilities || typeof capabilities !== "object") problems.push(t("The gateway returned no capability declaration."));
  if (actions.length === 0) problems.push(t("The gateway doesn't declare any canonical actions it can run (actions)."));
  if (ignoredActions.length > 0) notes.push(t("Ignored {ignoredActions} unnegotiated or unknown actions. They are not offered to the client.", { ignoredActions: ignoredActions.length }));

  const rawMax = caps.max_actions;
  const maxActions = typeof rawMax === "number" && Number.isInteger(rawMax) && rawMax >= 1 && rawMax <= 8 ? rawMax : null;
  if (maxActions === null) problems.push(t("The gateway doesn't declare a valid action chunk limit (max_actions should be 1–8)."));
  else if (maxActions < 3) notes.push(t("The negotiated chunk limit is {maxActions}, below the 3-action window.", { maxActions }));

  const confidence = caps.confidence === true;
  if (!confidence) notes.push(t("The gateway doesn't declare response confidence (one value, 0–100), so none is shown."));
  const confidenceHead = model?.features?.confidence_head === true || model?.output?.confidence_head === true;
  if (confidence && !confidenceHead) notes.push(t("Response confidence metadata is declared, but the calibrated confidence head is not."));

  const mtp = caps.mtp === true;
  const rawMtpLayers = typeof caps.mtp_layers === "number" && Number.isInteger(caps.mtp_layers) && caps.mtp_layers >= 0
    ? caps.mtp_layers
    : typeof model?.features?.mtp_layers === "number" && Number.isInteger(model.features.mtp_layers) && model.features.mtp_layers >= 0
      ? model.features.mtp_layers : 0;
  const mtpLayers = mtp ? rawMtpLayers : 0;
  if (!mtp) notes.push(t("MTP speculative decoding isn't declared. Up to 3 actions come from protocol parsing, not MTP acceleration."));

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
        ? t("The gateway doesn't declare max_frame_width, so 1080p can't be confirmed.")
        : t("The gateway declares a maximum screen width of {maxFrameWidth}px, which can't guarantee 1080p (1920px). Choose 720p or Auto, or change the gateway limit.", { maxFrameWidth }),
    );
  } else if (wantWidth === 1280 && maxFrameWidth !== null && maxFrameWidth < 1280) {
    notes.push(t("The gateway declares a maximum width of {maxFrameWidth}px, below the 720p request. The negotiated limit will be used.", { maxFrameWidth }));
  }

  const crosslink = holo4Crosslink(caps, model);
  if (!crosslink) notes.push(t("The gateway doesn't declare CrossLink or native audio. Voice uses external STT (gateway ASR, separate streaming ASR or Whisper)."));
  if (options.voice === "native") {
    if (crosslink) notes.push(t("The gateway declares CrossLink native audio. After saving, the session still has to negotiate audio/incremental_audio."));
    else problems.push(t("The gateway doesn't declare CrossLink native audio, so it can't be turned on. Choose external STT or turn off the microphone."));
  }
  if (readiness?.state === "unavailable") {
    problems.push(t("The gateway reports that the model is unavailable: {detail}", { detail: readiness.detail || t("the model service isn't ready") }));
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
    t("{label} capabilities negotiated · {latency_ms} ms", { label, latency_ms: result.latency_ms }),
    t("{actions} canonical actions", { actions: report.actions.length }),
    t("up to {maxActions} actions per chunk", { maxActions: report.maxActions }),
    report.confidence ? t("confidence metadata declared") : t("confidence not declared"),
    report.format ? t("output {format}", { format: report.format }) : t("output format not declared"),
    report.maxFrameWidth ? t("screen ≤{maxFrameWidth}px", { maxFrameWidth: report.maxFrameWidth }) : t("width not declared"),
    report.crosslink ? t("CrossLink native audio declared") : t("CrossLink not declared, using external STT"),
    readiness?.state ? t("readiness {state}", { state: readiness.state }) : "",
  ].filter(Boolean);
  return { ok: true, text: t("{parts}. No screen, task or audio was sent.", { parts: parts.join(" · ") }), report };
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

/** A saved key belongs to one address. The daemon drops it when the address changes. */
export function savedApiKey(d: ConnectionDraft, saved: ClientSettings) {
  return !!saved.has_api_key && d.provider === saved.provider && trimUrl(d.baseUrl) === saved.effective_base_url;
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
    starting: t("Local ASR is starting. Try again shortly."),
    dependencies: t("Run python -m pip install -e \".[asr]\" in the client's Python environment, then test again."),
    models: t("The local speech model is missing. Save the local setup, then download and start it."),
    download: t("The speech model download failed. Check the network, or prepare SenseVoice and Silero VAD by hand."),
    port: t("Port 17881 is in use on this computer, and no streaming ASR without a key was found there. Check the service or key."),
    timeout: t("Local ASR took too long to start. Check the service and try again."),
    process: t("Local ASR exited. Choose “Test streaming transcription” to try again."),
    model: t("The speech model failed to load. Check the SenseVoice and Silero VAD files."),
  };
  return messages[reason] || t("Local ASR is unavailable right now. Test it again in Settings.");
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

export type UiMode = "cloud_a" | "local_a" | "local_b";
export type LocalAKind = "ollama" | "local_http" | "gateway";

export function isLoopbackUrl(url: string): boolean {
  return /^(?:https?|wss?):\/\/(?:127\.0\.0\.1|localhost|\[::1\])(?::\d+)?(?:\/|$)/i.test(url.trim());
}

export function localAsrFields(): Pick<ConnectionDraft, "voice" | "sttUrl" | "sttKey" | "clearSttKey"> {
  return { voice: "stream", sttUrl: LOCAL_ASR, sttKey: "", clearSttKey: true };
}

export function uiModeOf(d: Pick<ConnectionDraft, "profile" | "provider" | "baseUrl">): UiMode {
  if (architectureFor(d.profile) === "B") return "local_b";
  if (d.profile !== null) return "local_a";
  if (serviceOf(d)?.local || (d.provider && !["codex", "mock"].includes(d.provider) && isLoopbackUrl(d.baseUrl))) {
    return "local_a";
  }
  return "cloud_a";
}

export function localAKindOf(d: Pick<ConnectionDraft, "profile" | "provider" | "baseUrl">): LocalAKind {
  if (d.profile !== null) return "gateway";
  if (serviceOf(d)?.id === "ollama") return "ollama";
  return "local_http";
}

export function autoVoiceForMode(d: ConnectionDraft, mode: UiMode, _saved: ClientSettings): Partial<ConnectionDraft> {
  if (mode === "local_b") return { voice: "native" };
  if (d.voice === "off") return {};
  if ((d.voice === "whisper" || d.voice === "stream") && d.sttUrl.trim()) return {};
  if (mode === "local_a" && d.profile !== null && d.voice === "gateway") return {};
  if (mode === "cloud_a" && supportsSharedStt(d.provider) && serviceOf(d)?.id !== "deepseek" && d.voice === "shared") {
    return {};
  }
  return localAsrFields();
}

export function applyUiMode(
  draft: ConnectionDraft,
  mode: UiMode,
  saved: ClientSettings,
  memory?: Partial<Record<"cloud_a" | "local_a", ConnectionDraft>>,
): ConnectionDraft {
  if (uiModeOf(draft) === mode) return draft;
  const savedDraft = connectionDraft(saved);
  if (mode === "cloud_a") {
    const base = changeProfile(draft, null);
    const remembered = memory?.cloud_a;
    const prior = remembered ?? (!saved.gateway_url && uiModeOf(savedDraft) === "cloud_a" ? savedDraft : undefined);
    const deepseek = API_SERVICES.find(item => item.id === "deepseek")!;
    const candidate: ConnectionDraft = prior ? {
      ...base,
      provider: prior.provider,
      baseUrl: prior.baseUrl,
      model: prior.model,
      output: prior.output,
      flashThinking: prior.flashThinking,
      hdPoints: prior.hdPoints,
      codexFast: prior.codexFast,
      apiKey: remembered ? prior.apiKey : "",
      tier: prior.tier,
    } : {
      ...base,
      provider: deepseek.provider,
      baseUrl: deepseek.url,
      model: deepseek.models[0],
      output: deepseek.output || "compact",
      apiKey: "",
      tier: "L3",
    };
    return editConnection(candidate, autoVoiceForMode({ ...candidate, voice: draft.voice }, "cloud_a", saved), saved);
  }
  if (mode === "local_a") {
    const remembered = memory?.local_a;
    const prior = remembered ?? (uiModeOf(savedDraft) === "local_a" ? savedDraft : undefined);
    const ollama = API_SERVICES.find(item => item.id === "ollama")!;
    const base = changeProfile(draft, prior ? prior.profile : null);
    const candidate: ConnectionDraft = prior ? {
      ...base,
      provider: prior.provider,
      baseUrl: prior.baseUrl,
      model: prior.model,
      output: prior.output,
      flashThinking: prior.flashThinking,
      hdPoints: prior.hdPoints,
      codexFast: prior.codexFast,
      apiKey: remembered ? prior.apiKey : "",
      tier: prior.tier,
      gateway: prior.gateway,
      frameWidth: prior.frameWidth,
    } : {
      ...base,
      provider: ollama.provider,
      baseUrl: ollama.url,
      model: ollama.models[0],
      output: "tools",
      apiKey: "",
      tier: "L3",
    };
    return editConnection(candidate, autoVoiceForMode({ ...candidate, voice: draft.voice }, "local_a", saved), saved);
  }
  const next = changeProfile(draft, "continuous");
  const live = !next.live.token && (!next.live.url.trim() || next.live.url === LOCAL_GATEWAY)
    ? { url: LOCAL_CONTINUOUS, token: "" }
    : next.live;
  return editConnection({ ...next, live, voice: "native" }, {}, saved);
}

export function initialWelcomeDraft(saved: ClientSettings): ConnectionDraft {
  const draft = connectionDraft(saved);
  const fresh = !saved.has_api_key && !saved.gateway_url && (!saved.voice_input || saved.voice_input === "auto")
    && !saved.stt_base_url;
  if (!fresh) return draft;
  const defaultCloud = saved.provider === "openai" && !saved.base_url;
  const deepseek = API_SERVICES.find(item => item.id === "deepseek")!;
  return {
    ...draft,
    ...(defaultCloud ? {
      provider: deepseek.provider,
      baseUrl: deepseek.url,
      model: deepseek.models[0],
      output: deepseek.output || "compact",
      tier: "L3",
    } : {}),
    ...localAsrFields(),
  };
}

export function hasAdvancedConfig(d: ConnectionDraft, saved: ClientSettings): boolean {
  if (d.profile === null && ["codex", "mock"].includes(d.provider)) return true;
  if (d.profile === "native-realtime" || isVisualGatewayProfile(d.profile) || d.profile === "step") return true;
  if (d.profile !== null && architectureFor(d.profile) === "A") return true;
  if (d.profile === null && uiModeOf(d) === "local_a" && localAKindOf(d) === "local_http") return true;
  if (d.output === "flash" || d.hdPoints) return true;
  if (d.holoEnabled || d.visionOnly || d.shareControls || d.record || Boolean(saved.l2_base_url)) return true;
  const voice = draftVoice(d, saved);
  if (d.voice === "whisper" || d.voice === "clip" || d.voice === "shared") return true;
  if (d.voice === "stream" && !usesLocalAsr(d, saved)) return true;
  if (d.profile === "continuous" && (voice === "stream" || voice === "gateway")) return true;
  return false;
}

export function settingsPatch(d: ConnectionDraft, saved: ClientSettings, capabilities?: GatewayCapabilities | null): Record<string, unknown> {
  const gw = activeGateway(d);
  const useGateway = d.profile !== null;
  const codex = !useGateway && d.provider === "codex";
  if (useGateway && !gw.url.trim()) throw new Error(t("Enter the gateway address."));
  const frameWidth = Number(d.frameWidth);
  if (!GATEWAY_FRAME_WIDTHS.includes(frameWidth as 0 | 1280 | 1920)) {
    throw new Error(t("Screen width must be Auto, 720p (1280) or 1080p (1920)."));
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
        throw new Error(t("Enter the local Holo model folder."));
      }
      if (!/^\d+$/.test(d.holoIdle) || Number(d.holoIdle) > 1440) {
        throw new Error(t("Holo idle time must be a whole number of minutes from 0 to 1440."));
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
    throw new Error(t("Maximum steps must be a whole number from 1 to 200."));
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
      if (!d.baseUrl.trim() || !d.model.trim()) throw new Error(t("Enter the vision API address and model."));
      patch.base_url = d.baseUrl.trim();
      patch.model = d.model.trim();
      if (d.apiKey.trim()) patch.api_key = d.apiKey.trim();
      if (["openai", "deepseek"].includes(d.provider)) {
        patch.openai_tool_calling = d.output === "tools";
        patch.openai_json_format = d.output === "tools" ? "pixel" : d.output;
        patch.openai_hd_points = !["pixel", "flash", "compact"].includes(d.output) && d.hdPoints;
        if (d.output === "flash") {
          if (!isFlashEndpoint(d) || d.model.trim() !== "deepseek-flash") {
            throw new Error(t("Flash computer use needs the official DeepSeek HTTPS address and the deepseek-flash model."));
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
    throw new Error(t("Choose a voice input that works with this connection."));
  }
  // Make a standard choice explicit when switching away from a gateway
  // with a masked direct provider. The daemon might restore a different API.
  patch.voice_input = !useGateway && !d.provider ? input : d.voice;
  if (input === "whisper" || input === "stream") {
    if (!d.sttUrl.trim()) throw new Error(t("Enter the address of the separate transcription service."));
    Object.assign(patch, speechEndpoint(d, saved));
  }
  if (input === "whisper" || input === "shared") {
    if (!d.sttModel.trim()) throw new Error(t("Enter the transcription model."));
    patch.stt_model = d.sttModel.trim();
  }
  if (["gateway", "whisper", "shared", "stream"].includes(input)) {
    if (input !== "stream" && d.profile !== "continuous") patch.voice_lang = d.language;
    patch.voice_auto_send = d.autoSend;
  }
  return patch;
}
