export interface ShellConfig {
  daemonHttp: string;
  daemonWs: string;
  runMode: string;
  platform: string;
  alwaysOnTop?: boolean;
}

export interface SkydiveShellBridge {
  getConfig: () => Promise<ShellConfig>;
  minimizeHud: () => void;
  togglePin: () => void;
  openInspector: () => void;
  openPath: (targetPath: string) => void;
  quit: () => void;
  pushOverlay: (payload: OverlayEventMessage) => void;
  onFocusInput: (cb: () => void) => () => void;
  onEmergencyStop: (cb: (data: { reason?: string }) => void) => () => void;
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

export interface ConfirmRequest {
  request_id: string;
  step: number;
  describe: string;
  decision: string;
  category: string;
  reason: string;
  action: Record<string, unknown>;
}

export interface DaemonStatus {
  state: EngineState;
  active: boolean;
  session_id: string | null;
  task: string | null;
  step: number;
  stop_reason: string | null;
  runtime: "real" | "virtual";
  screen: [number, number];
  gateway_mode: boolean;
  gateway_url: string;
  route: string | null;
  recording: boolean;
  auto_overlay: boolean;
  input_tokens: number;
  output_tokens: number;
  budget_tokens: number;
  confirmation: ConfirmRequest | null;
}

export interface ClientSettings {
  gateway_url: string;
  has_gateway_token: boolean;
  gateway_profile: string;
  policy: "strict" | "balanced" | "permissive";
  auto_overlay: boolean;
  record_trajectory: boolean;
  takeover_guard: boolean;
  temporal_context: boolean;
  stream_actions: boolean;
  realtime: boolean;
  fps: number;
  cursor_speed: number;
}

export interface NormCoords {
  x?: number;
  y?: number;
  to_x?: number;
  to_y?: number;
  path?: [number, number][];
  amount?: number;
}

export interface AutoOverlayEvent {
  step: number;
  action_type: string;
  shape: "circle" | "arrow" | "rect" | "highlight" | "text";
  x: number;
  y: number;
  to_x?: number | null;
  to_y?: number | null;
  norm?: NormCoords;
  label?: string;
  ttl_ms: number;
  expires_at: number;
}

export interface OverlayEventMessage {
  kind: "auto_overlay" | "annotation" | "clear" | "state";
  state?: EngineState;
  runtime?: "real" | "virtual";
  screen?: [number, number];
  item?: AutoOverlayEvent;
  annotation?: Record<string, unknown>;
  expires_at?: number;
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
  kind: "thought" | "message" | "action" | "safety" | "error" | "done" | "ask" | "recording";
  text: string;
  detail?: string;
  ok?: boolean;
  ts: number;
}
