import type { ClientSettings, VoiceInput, VoiceRoute } from "./types";

// Recipes only. The saved connection fields remain the single source of truth.
export const CONNECTION_PRESETS = [
  { name: "API 直连", architecture: "A", profile: null },
  { name: "分步网关", architecture: "A", profile: "step" },
  { name: "Realtime 兼容", architecture: "B", profile: "native-realtime" },
  { name: "持续推流", architecture: "B", profile: "continuous" },
] as const;

export const LOCAL_GATEWAY = "ws://127.0.0.1:8780/gateway/v1/ws";
export const LOCAL_CONTINUOUS = "ws://127.0.0.1:17880/gateway/v1/ws";
export const LOCAL_ASR = "http://127.0.0.1:17881";

export function connectionFields(
  useGateway: boolean, url: string, profile: string,
  saved?: Pick<ClientSettings, "gateway_profile" | "realtime" | "temporal_context"> | null,
) {
  const selected = useGateway ? profile || "auto" : "auto";
  const keepAdvanced = selected !== "step" && architectureFor(selected) === "A" && saved?.gateway_profile === selected;
  const realtime = useGateway && (keepAdvanced ? saved.realtime :
    ["realtime", "local-realtime", "native-realtime", "continuous"].includes(selected));
  return {
    gateway_url: useGateway ? url.trim() : "",
    gateway_profile: selected,
    realtime,
    temporal_context: selected === "continuous"
      ? saved?.gateway_profile === "continuous" && saved.temporal_context === true
      : useGateway && (keepAdvanced ? saved.temporal_context : realtime),
  };
}

type VoiceSettings = Pick<ClientSettings, "gateway_profile" | "gateway_url" | "stt_base_url" | "has_stt_api_key"
  | "voice_input" | "connection"> & { provider?: string };

export function profileOf(s: Pick<ClientSettings, "gateway_url" | "gateway_profile">): string | null {
  return s.gateway_url ? s.gateway_profile || "auto" : null;
}

export function architectureFor(profile: string | null) {
  return profile === "native-realtime" || profile === "continuous" ? "B" : "A";
}

export function supportsSharedStt(provider?: string) {
  return provider === undefined || provider === "openai" || provider === "deepseek";
}

export function voiceChoices(profile: string | null, provider?: string): VoiceInput[] {
  if (profile === "native-realtime") return [];
  if (profile === "continuous") return ["off", "native", "stream", "gateway"];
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
    if (!voiceChoices(profile, s.provider).includes(selection)) return "unavailable";
    if ((selection === "whisper" || selection === "stream") && !s.stt_base_url?.trim()) return "unavailable";
    return selection;
  }
  if (profile === "continuous" || (profile === null && s.provider === "codex")) return "off";
  if (s.stt_base_url?.trim()) return "whisper";
  if (profile !== null) return s.has_stt_api_key ? "unavailable" : "gateway";
  return supportsSharedStt(s.provider) ? "shared" : "off";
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
  return {
    profile,
    provider: s.gateway_url ? "" : s.provider,
    model: s.provider === "codex" ? s.model || "" : s.effective_model || s.model || "",
    codexFast: s.provider === "codex" && s.codex_fast === true,
    baseUrl: s.effective_base_url || s.base_url || "",
    apiKey: "",
    output: s.openai_tool_calling !== false ? "tools" : s.openai_json_format || "pixel",
    hdPoints: s.openai_hd_points === true,
    tier: s.tier_mode || "auto",
    monitor: s.monitor !== "off",
    gateway: { url: !native && s.gateway_url ? s.gateway_url : LOCAL_GATEWAY, token: "" },
    live: { url: native ? s.gateway_url : LOCAL_GATEWAY, token: "" },
    voice: s.voice_input ?? "auto",
    sttUrl: s.stt_base_url || "",
    sttKey: "",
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

export function editConnection(d: ConnectionDraft, fields: Partial<ConnectionDraft>, saved: ClientSettings) {
  const next = { ...d, ...fields };
  return next.shareControls && !canShareControls(next, saved) ? { ...next, shareControls: false } : next;
}

export function draftVoice(draft: ConnectionDraft, saved: ClientSettings): VoiceRoute {
  if (draft.profile === "native-realtime") return "native";
  if (draft.voice !== "auto") return draft.voice;
  return voiceRoute({
    gateway_url: draft.profile === null ? "" : "gateway",
    gateway_profile: draft.profile || "auto",
    provider: draft.provider,
    stt_base_url: draft.sttUrl,
    has_stt_api_key: !!(draft.sttKey || (saved.has_stt_api_key && saved.stt_base_url === draft.sttUrl.trim())),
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

export function settingsPatch(d: ConnectionDraft, saved: ClientSettings): Record<string, unknown> {
  const gw = activeGateway(d);
  const useGateway = d.profile !== null;
  const codex = !useGateway && d.provider === "codex";
  if (useGateway && !gw.url.trim()) throw new Error("请填写网关地址。");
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
    record_trajectory: d.record,
    vision_only: d.visionOnly,
  };
  if (useGateway && gw.token.trim()) patch.gateway_token = gw.token.trim();
  if (d.profile === "continuous") patch.temporal_context = d.previousFrame;
  if (saved.windows_uia) {
    if (typeof saved.share_controls === "boolean") patch.share_controls = d.shareControls && canShareControls(d, saved);
    patch.windows_uia_actions = !d.visionOnly && d.anchor && d.nativeControls && d.policy !== "guide"
      && (d.profile === null || d.profile === "step") && saved.windows_uia.status !== "unavailable";
  }
  // Both drivers share the desktop execution policy. L0 needs text, which
  // still includes keyboard instructions when using the native gateway.
  if (!d.visionOnly) {
    patch.local_fast_commands = d.localFast;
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
        patch.openai_hd_points = d.output !== "pixel" && d.hdPoints;
      }
    }
  }
  const input = draftVoice(d, saved);
  if (input === "unavailable" || !voiceChoices(d.profile, d.provider).includes(input)) {
    throw new Error("请为当前连接选择可用的语音输入。");
  }
  // Make a standard choice explicit when switching away from a gateway
  // with a masked direct provider. The daemon might restore a different API.
  patch.voice_input = !useGateway && !d.provider ? input : d.voice;
  if (input === "whisper" || input === "stream") {
    if (!d.sttUrl.trim()) throw new Error("请填写独立转写服务的地址。");
    patch.stt_base_url = d.sttUrl.trim();
    if (d.sttKey.trim()) patch.stt_api_key = d.sttKey.trim();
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
