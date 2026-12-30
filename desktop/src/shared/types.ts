import type { PolicyMenu } from "./policy";

export interface ShellConfig {
  daemonHttp: string;
  daemonWs: string;
  daemonToken?: string;
  runMode: string;
  shareHud?: boolean;
  shareSettings?: boolean;
  platform: string;
  alwaysOnTop?: boolean;
}

export type PermissionState = "granted" | "missing" | "unknown";

export interface DesktopAccess {
  platform: string;
  packaged: boolean;
  /** Null on systems that do not gate these capabilities per application. */
  permissions: Record<"screen" | "accessibility" | "microphone", PermissionState> | null;
}

/** First-run window only. Permission prompts open after an explicit click. */
export interface WelcomeBridge {
  access: () => Promise<DesktopAccess>;
  requestAccess: (kind: "screen" | "accessibility" | "microphone") => Promise<void>;
  startDemo: () => void;
  relaunch: () => void;
  finish: (openInput: boolean) => void;
}

export interface SkydiveShellBridge {
  /** Resolved before the page loads. The choice is empty when it follows the system. */
  language?: string;
  languageChoice?: string;
  setLanguage?: (language: string) => Promise<boolean>;
  relaunch?: () => void;
  openKeyPage?: (service: string) => void;
  openLog?: () => void;
  getConfig: () => Promise<ShellConfig>;
  setOrbLayout: (layout: {
    expanded: boolean;
    width: number;
    height: number;
    anchor?: "bottom-right" | "auto";
  }) => void;
  moveOrbBy: (dx: number, dy: number) => void;
  dodgePoint?: (x: number, y: number) => void;
  showOrbContextMenu: (state: {
    expanded: boolean;
    active: boolean;
    paused: boolean;
    recording: boolean;
    micOn: boolean;
    pinned: boolean;
    runtime: "real" | "virtual" | "browser";
  }) => void;
  /** Mirrors the permission choice in the orb and tray menus. Null while the local service is away. */
  setPolicyMenu?: (menu: PolicyMenu | null) => void;
  onSetPolicy?: (cb: (policy: string) => void) => () => void;
  openSettings: () => void;
  openWelcome?: () => void;
  welcome?: WelcomeBridge;
  closeSettings: () => void;
  /** While changes are unsaved, closing Settings calls back once instead of hiding the window. */
  setSettingsUnsaved?: (unsaved: boolean) => void;
  onConfirmCloseSettings?: (cb: () => void) => () => void;
  minimizeSettings: () => void;
  minimizeHud: () => void;
  releaseFocus: () => void;
  setKeyboardApproval?: (id: string | null, shortcuts: boolean) => void;
  editApproval?: (id: string) => void;
  onApprovalShortcut?: (cb: (id: string, action: "ready" | "unavailable" | "allow" | "deny" | "held") => void) => () => void;
  yieldFocus?: (review?: boolean, approvalId?: string) => Promise<boolean>;
  togglePin: () => void;
  openInspector: () => void;
  quit: () => void;
  pushOverlay: (payload: OverlayEventMessage) => void;
  setOverlayInteractive?: (interactive: boolean) => void;
  setOverlayAnswers?: (visible: boolean) => void;
  editDrawing?: (edit: DrawingEdit) => void;
  onDrawingEdit?: (cb: (edit: DrawingEdit) => void) => () => void;
  onFocusInput: (cb: () => void) => () => void;
  onToggleInput: (cb: () => void) => () => void;
  onToggleVoice: (cb: () => void) => () => void;
  onTogglePauseResume: (cb: () => void) => () => void;
  onToggleRecording: (cb: () => void) => () => void;
  onEmergencyStop: (cb: (data: { reason?: string }) => void) => () => void;
  onClearDrawings?: (cb: () => void) => () => void;
  onSharingChanged?: (cb: (visible: boolean) => void) => () => void;
  onPinChanged: (cb: (pinned: boolean) => void) => () => void;
  onOverlayEvent: (cb: (payload: OverlayEventMessage) => void) => () => void;
}

declare global {
  interface Window {
    skydiveShell?: SkydiveShellBridge;
  }
}

export type EngineState =
  | "idle"
  | "running"
  | "paused"
  | "waiting_confirmation"
  | "waiting_user";

export type ConfirmAlternative = "reobserve" | "point" | "clarify";

export interface ConfirmRequest {
  request_id: string;
  step: number;
  describe: string;
  decision: string;
  category: string;
  alternatives?: ConfirmAlternative[];
  voice_text?: string;
  operation?: "insert" | "append" | "replace" | "field";
  reason: string;
  action: Record<string, unknown>;
}

export interface DaemonStatus {
  state: EngineState;
  revision?: number;
  active: boolean;
  drawing?: boolean;
  /** A free drawing, as opposed to marks on the controls of an application. */
  sketch?: boolean;
  /** Until then, short requests such as "bigger" or "undo" mean the last drawing. */
  drawing_focus_until?: number;
  session_id: string | null;
  task: string | null;
  step: number;
  stop_reason: string | null;
  runtime: "real" | "virtual" | "browser";
  screen: [number, number];
  provider?: string;
  model?: string;
  planner?: string;
  first_proposal?: string;
  ownership?: "agent" | "user";
  gateway_mode: boolean;
  policy?: SafetyPolicy;
  safety_guards_enabled?: boolean;
  gateway_url: string;
  route: string | null;
  gateway_capabilities?: GatewayCapabilities;
  gateway_model?: GatewayModelIdentity;
  gateway_readiness?: GatewayReadiness;
  first_confidence?: number | null;
  first_action_count?: number | null;
  confidence_decision?: Record<string, unknown> | null;
  recording: boolean;
  recording_active?: boolean;
  auto_overlay: boolean;
  input_tokens: number;
  output_tokens: number;
  budget_tokens: number;
  confirmation: ConfirmRequest | null;
}

export type SafetyPolicy = "strict" | "balanced" | "permissive" | "guide" | "off";

export type VoiceInput = "auto" | "off" | "shared" | "whisper" | "gateway" | "stream" | "native";
export type VoiceRoute = Exclude<VoiceInput, "auto"> | "native" | "unavailable";

export type LocalAsrStatus = {
  enabled: boolean;
  state: "disabled" | "starting" | "loading" | "downloading" | "ready" | "external" | "failed" | "stopping";
  reason: string;
};

export interface ClientSettings {
  connection_revision?: number;
  connection?: {
    architecture: "A" | "B";
    transport: "direct" | "gateway";
    mode: "step" | "realtime";
    voice: VoiceRoute;
    problem: string;
  };
  voice_input?: VoiceInput;
  persist_settings?: boolean;
  grounder_base_url?: string;
  grounder_model?: string;
  grounder_zoom_crop?: boolean;
  monitor?: "auto" | "off";
  gateway_monitor_origin?: string;
  grounding_anchor?: boolean;
  share_controls?: boolean;
  /** Local control matching on Windows and macOS. */
  windows_uia?: { status: string; count: number; native_activation?: boolean };
  windows_uia_actions?: boolean;
  max_steps?: number;
  provider: string;
  model: string;
  effective_model: string;
  base_url: string;
  effective_base_url: string;
  has_api_key: boolean;
  codex_fast?: boolean;
  openai_tool_calling?: boolean;
  openai_json_format?: "pixel" | "json_object" | "json_schema" | "compact" | "split_tools";
  focus_guard?: boolean;
  focus_guard_windows?: string;
  voice_lang?: string;
  stt_base_url?: string;
  effective_stt_base_url?: string;
  has_stt_api_key?: boolean;
  local_asr?: LocalAsrStatus;
  stt_model?: string;
  effective_stt_model?: string;
  voice_auto_send?: boolean;
  voice_tts?: boolean;
  gateway_url: string;
  has_gateway_token: boolean;
  gateway_profile: string;
  gateway_frame_width?: number;
  vision_only?: boolean;
  local_fast_commands?: boolean;
  safety_guards_enabled?: boolean;
  policy: SafetyPolicy;
  auto_overlay: boolean;
  record_trajectory: boolean;
  recording_active?: boolean;
  takeover_guard: boolean;
  temporal_context: boolean;
  stream_actions: boolean;
  realtime: boolean;
  fps: number;
  cursor_speed: number;
}

export interface ProviderTestResult {
  ok: boolean;
  status: number;
  latency_ms: number;
  models: string[];
  advertised?: Record<string, Partial<Record<"vision" | "generation" | "tools" | "response_format", boolean>>>;
  error?: string;
  /** Set when the connection failed before the service could answer. */
  reason?: "certificate";
  url?: string;
}

export interface ModelCheckResult {
  ok: boolean;
  latency_ms: number;
  /** A fixed category from openskydive/providers/check.py. */
  reason?: string;
}

export interface GatewayCapabilities {
  continuous?: string;
  live_vision?: boolean;
  incremental_audio?: boolean;
  audio?: boolean;
  coordinate_space?: string;
  action_schema?: string;
  actions?: string[];
  max_actions?: number;
  confidence?: boolean;
  mtp?: boolean;
  mtp_layers?: number;
  modes?: string[];
  temporal_frames?: number;
  streaming_actions?: boolean;
  max_frame_width?: number;
  format?: string;
  compact_v2?: boolean;
  thought?: boolean;
  crosslink?: boolean;
  native_audio?: boolean;
  [key: string]: unknown;
}

/** Additive adapter identity exposed by Qwen4 and future gateway adapters. */
export interface GatewayModelOutput {
  default_format?: string;
  formats?: string[];
  coord_space?: string;
  max_actions?: number;
  confidence_metadata?: boolean;
  confidence_head?: boolean;
  [key: string]: unknown;
}

export interface GatewayModelFeatures {
  vision?: boolean;
  live_vision?: boolean;
  streaming_actions?: boolean;
  temporal_frames?: number;
  audio?: boolean;
  incremental_audio?: boolean;
  audio_crosslink?: boolean;
  mtp?: boolean;
  mtp_layers?: number;
  confidence_metadata?: boolean;
  confidence_head?: boolean;
  high_res_crop?: boolean;
  [key: string]: unknown;
}

export interface GatewayVisualBudget {
  name?: string;
  max_width?: number;
  max_pixels?: number;
  patch_size?: number;
  merge_size?: number;
  high_res_crop?: boolean;
  note?: string;
  [key: string]: unknown;
}

export interface GatewayModelIdentity {
  id?: string;
  name?: string;
  served_model?: string;
  repository?: string;
  fp8_repository?: string;
  base_model?: string;
  license?: string;
  architecture?: Record<string, unknown>;
  serving?: Record<string, unknown>;
  request?: Record<string, unknown>;
  visual_budget?: GatewayVisualBudget;
  output?: GatewayModelOutput;
  features?: GatewayModelFeatures;
  planned_attachments?: Record<string, string>;
  s6_export?: {
    repo?: string; adapter?: string; mtp1?: string; confidence?: string;
    calibration_n_actions?: number[]; audio_crosslink?: string; rl?: string; status?: string;
    [key: string]: unknown;
  };
  [key: string]: unknown;
}

export interface GatewayReadiness {
  state?: "unverified" | "ready" | "unavailable" | string;
  checked?: boolean;
  detail?: string;
  checked_at?: number | null;
  [key: string]: unknown;
}

export interface GatewayAdapterStatus {
  route?: string;
  served_model?: string;
  model?: GatewayModelIdentity | null;
  readiness?: GatewayReadiness;
  capabilities?: Partial<GatewayCapabilities> & Record<string, unknown>;
  [key: string]: unknown;
}

export interface GatewayTestResult {
  ok: boolean;
  latency_ms: number;
  gateway_url: string;
  health_url?: string;
  health_ok?: boolean;
  version?: string;
  modes: string[];
  active_sessions?: number;
  capabilities?: GatewayCapabilities;
  route?: string;
  model?: GatewayModelIdentity;
  readiness?: GatewayReadiness;
  adapters?: GatewayAdapterStatus[];
  code?: string;
  error?: string;
}

export interface TranscribeResult {
  ok: boolean;
  status: number;
  latency_ms: number;
  text: string;
  error?: string;
  url?: string;
}

export interface NormCoords {
  x?: number;
  y?: number;
  to_x?: number;
  to_y?: number;
  path?: [number, number][];
  amount?: number;
  points?: [number, number][];
  radius?: number;
  rotation_degrees?: number;
  start_degrees?: number;
  end_degrees?: number;
  shape?: string;
  text?: string;
  [key: string]: unknown;
}

export interface AutoOverlayEvent {
  step: number;
  action_type: string;
  shape: "circle" | "ellipse" | "arrow" | "rect" | "highlight" | "text" | "line" | "arc" | "polyline" | "label" | "platter";
  x: number;
  y: number;
  from_x?: number | null;
  from_y?: number | null;
  to_x?: number | null;
  to_y?: number | null;
  path?: [number, number][];
  button?: string | null;
  click_count?: number | null;
  screen?: [number, number];
  norm?: NormCoords;
  label?: string;
  ttl_ms: number;
  expires_at: number;
}

export type OverlayPoint = [number, number];

export interface OverlayCanvasInfo {
  id: string;
  title?: string;
  created_at?: number;
  active?: boolean;
  item_count?: number;
  [key: string]: unknown;
}

export interface OverlayItem {
  id?: string;
  /** Part of a finished drawing, which stays until the user clears it. */
  kept?: boolean;
  group_id?: string;
  kind?: string;
  shape?: string;
  canvas_id?: string;
  tool?: string;
  mode?: string;
  op?: string;
  x?: number | null;
  y?: number | null;
  to_x?: number | null;
  to_y?: number | null;
  radius?: number | null;
  rotation_degrees?: number | null;
  start_degrees?: number | null;
  end_degrees?: number | null;
  points?: OverlayPoint[];
  text?: string | null;
  color?: string | null;
  fill?: string | null;
  stroke?: string | null;
  tint?: string | null;
  style?: string | null;
  font?: string | null;
  size?: number | null;
  width?: number | null;
  emphasized?: boolean;
  active?: boolean;
  closed?: boolean;
  speed?: number | null;
  created_at?: number;
  expires_at?: number | null;
  expires_at_epoch?: number | null;
  [key: string]: unknown;
}

export interface OverlaySnapshot {
  screen: [number, number];
  active_canvas?: string;
  canvases?: OverlayCanvasInfo[];
  items: OverlayItem[];
  [key: string]: unknown;
}

export type DrawingEdit = { group_id: string } & ({ dx: number; dy: number } | { remove: true });

export interface OverlayEventMessage {
  kind: "auto_overlay" | "annotation" | "overlay_snapshot" | "overlay_action" | "clear" | "state"
    | "answer" | "answer_clear" | "pointer";
  id?: string;
  text?: string;
  all?: boolean;
  x?: number;
  y?: number;
  state?: EngineState;
  runtime?: "real" | "virtual" | "browser";
  screen?: [number, number];
  item?: AutoOverlayEvent;
  annotation?: Record<string, unknown>;
  expires_at?: number | null;
  expires_at_epoch?: number | null;
  step?: number;
  snapshot?: OverlaySnapshot;
  action?: Record<string, unknown>;
  norm_action?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface FrameMessage {
  jpeg: string;
  w: number;
  h: number;
  seq: number;
  ts: number;
  capture_ms?: number;
  encode_ms?: number;
}

export interface TimelineItem {
  id: string;
  code?: string;
  retrySession?: string;
  retryRange?: [number, number];
  kind: "thought" | "message" | "action" | "safety" | "error" | "done" | "ask" | "recording";
  text: string;
  detail?: string;
  ok?: boolean;
  confidence?: number;
  chunkIndex?: number;
  chunkCount?: number;
  /** A finished drawing, which the user can change by voice. */
  drawn?: boolean;
  /** The real desktop already displays this reply in the overlay. */
  answer?: boolean;
  ts: number;
}
