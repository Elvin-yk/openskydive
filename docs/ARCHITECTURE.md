# OpenSkydive architecture

OpenSkydive is a single Python package that exposes an open-source, real-time
computer-use agent through a local web console, REST/WebSocket API and CLI. It
runs against a **real desktop** (Windows first-class; macOS/Linux best-effort)
or a deterministic **virtual demo desktop** that requires no permissions and no
API key.

```
┌──────────────────────────── Web console (web/index.html, app.js, styles.css) ───────────────────────────┐
│  command box · mic / PCM16 stream · live screen (WS JPEG) · canvas annotations · approval modal ·       │
│  activity timeline · settings / memory · sessions history · usage bar                                   │
└───────────────▲───────────────────────────────────────────────────────────────┬─────────────────────────┘
                │ WebSocket JSON (snapshot, frame, event, settings, memories)   │ WS JSON commands + binary PCM16
                ▼                                                               ▼
┌───────────────────────────────────────────── server.py (aiohttp) ───────────────────────────────────────┐
│  REST /api/*  ·  WS /ws hub (per-client queues, frame loop @ fps)  ·  static web/  ·  Esc×2 watcher      │
└───────────────────────────────────────────────┬─────────────────────────────────────────────────────────┘
                                                │ engine events (wrapped {type:"event", event})
                                                ▼
┌───────────────────────────────────────────── agent.py (AgentEngine) ───────────────────────────────────┐
│  session loop: capture frame → PlanContext → streaming provider → incremental JSON action parser →      │
│  TwoTierSafety.assess() → confirm / execute / ask / done → events + SQLite audit log                    │
│  stop (user / Esc×2 / budget) · pause on mouse takeover · mid-task guidance · memory capture            │
└───────────────┬───────────────────────────────────────────┬──────────────────────────────────┬─────────┘
                ▼                                           ▼                                  ▼
┌──── providers/ ─────────────┐            ┌──── backends/ ─────────────┐            ┌──── store.py ──────┐
│ OpenAI-compatible (SSE)     │            │ Runtime interface          │            │ SQLite (WAL-ish)   │
│ Anthropic Messages (SSE)    │            │  VirtualRuntime ──► Virtual│            │ sessions, events,  │
│ Google Gemini (SSE)         │            │   Desktop (Pillow 1280x800)│            │ memories, usage   │
│ MockProvider (scripted)     │            │  RealRuntime (Win32, mss,  │            └────────────────────┘
│ factory.py                  │            │   Tk overlay, esc watcher) │
└─────────────────────────────┘            │  base.py (ActionResult)    │
                                           └────────────────────────────┘
```

## Components

### Core state and configuration (`openskydive/config.py`, `store.py`)
- `Settings` holds provider/model/base URL/API key (or env var), safety policy,
  reasoning monitor mode, FPS, max steps, step delay, cursor speed, annotation
  TTL, takeover guard, custom instructions, memory toggle, stream-actions toggle,
  temporal-context toggle, local token budget. Stored in `~/.openskydive/config.json` (mode 0600); API
  keys are never returned to the browser (`public_dict()` masks them).
- `Store` persists sessions, structured events, memories and token usage in
  `~/.openskydive/openskydive.db`. **No screen frames or audio are written to
  disk** — only the JSON event audit trail is stored.

### Actions (`openskydive/actions.py`)
One JSON object per model turn:
`{"thought": "...", "message": "...", "action": {...}}` with action types:

| Type | Fields | Notes |
| --- | --- | --- |
| `click` / `double_click` / `right_click` | `x`, `y`, `label?` | coordinates in screen pixels, clamped to bounds |
| `move` | `x`, `y` | cursor interpolation respects `cursor_speed` |
| `drag` | `x`, `y`, `to_x`, `to_y` | |
| `scroll` | `amount`, `x?`, `y?` | positive = down |
| `type` | `text` | Unicode |
| `key` | `keys` | `+`-separated chord, e.g. `ctrl+shift+s` |
| `wait` | `duration_ms` | interruptible sleep |
| `annotate` | `shape` (`circle\|arrow\|rect\|highlight\|text`), `x`, `y`, `to_x?`, `to_y?`, `text?`, `ttl_ms?` | overlay + console canvas |
| `ask` | `text` | pauses until user replies |
| `done` | `text?` | completes the session |
| `noop` | `text?` | records an observation without an action |

The parser tolerates fenced JSON, prose around the object, stringified numbers,
trailing commas and common aliases (`doubleclick`, `finish`, `press`, ...).
It also accepts VLA-style **action chunks**
`{"thought": "...", "message": "", "actions": [{...}, {...}]}`: `parse_plans()`
expands them into sequential actions and the engine safety-checks/executes each
one in order (a `done`/denial in the batch stops the remaining actions).

### Streaming model loop (`agent.py`, `providers/`)
- `Provider.stream_raw(ctx)` is an async generator of text chunks.
- The engine runs the stream in a producer task and **incrementally scans for
  complete top-level JSON objects**. Each parsed action is safety-checked and
  executed while the model is still generating the rest of its output (when
  `stream_actions` is enabled). Multiple JSON objects—or a single batched
  `{"actions": [...]}` chunk—can be chained per model turn; a
  `done`/denied/`ask` stops consuming the remaining stream.
- `providers/realtime.py` provides experimental duplex sessions
  (`GeminiLiveSession`, `OpenAIRealtimeSession`) that accept PCM16 audio and
  JPEG screen frames and emit `text_delta` / `turn_complete` / `interrupted`
  events. The web console already forwards raw microphone PCM16 frames over WS
  to `engine.realtime.send_audio` when a session is attached.
- Provider adapters:
  - `OpenAICompatProvider` — `/chat/completions`, SSE, vision image data URLs,
    automatic retry without `stream_options` for servers that reject it,
    `complete_text()` for the safety monitor.
  - `AnthropicProvider` — `/v1/messages`, SSE, image blocks.
  - `GeminiProvider` — `streamGenerateContent?alt=sse`, inline image data.
  - `MockProvider` — deterministic reactive planner for the virtual demo
    desktop (no API key, no network).
- Every model turn receives the current screen frame (plus the previous frame
  as a second image when `temporal_context` is enabled), a compact history of
  previous actions/results, user corrections, custom instructions and saved
  memories. `PlanContext.prev_screen` carries the previous observation and all
  three vision adapters attach it before the current frame.

### Two-tier safety (`safety.py`, `monitor.py`)
- **Tier 1** (`SafetyPolicy`): fast deterministic classification of every action
  using the planner's `label`, the backend's description of what sits under the
  cursor (`VirtualDesktop.describe_point`), the active window title (real
  desktop sensitive-app detection) and typed-command patterns.
- **Tier 2** (`TwoTierSafety`): when tier 1 flags `confirm`/`block` and a monitor
  provider is configured (`monitor=auto`), a text-only reasoning model reviews
  the action in task context. Tier 2 may **escalate** (allow→confirm, confirm→block)
  but can never relax a tier-1 decision; failures fail safe to the tier-1 verdict.
- Confirmation pauses the engine with a `confirm_request` event and an approval
  modal in the console; denial becomes an observation for the next model turn.
- See [SAFETY.md](SAFETY.md) for the full model.

### Runtime backends (`backends/`)
- `base.Runtime` interface: `size`, `capture()`, `execute(action)`,
  `describe_point(x, y)`, `metadata()`, `clear_annotations()`, `close()`.
- `VirtualRuntime` wraps `VirtualDesktop`: a 1280×800 Pillow-rendered desktop
  with Notes, Files, Messages and Photos apps, desktop/taskbar icons, click
  hit-testing, focus/selection/draft state, typed text, sensitive send/delete
  targets, and TTL annotations. Used by the demo, tests, benchmark and dataset
  generator; the omni evaluation script drives `VirtualDesktop` directly.
- `RealRuntime`:
  - **Windows**: per-monitor DPI awareness, `mss` capture (Pillow `ImageGrab`
    fallback), `SendInput` mouse/keyboard (Unicode text, chords, wheel, drag),
    cursor interpolation by `cursor_speed`, click-through Tk layered overlay,
    global double-Esc watcher thread, active-window title in `metadata()`.
  - **macOS**: `screencapture` + `cliclick` / `osascript` (Accessibility and
    Screen Recording permissions required), Tk semi-transparent overlay.
  - **Linux**: `grim`/`gnome-screenshot`/`scrot`/`import` + `xdotool`.
  - `runtime_capabilities()` powers `openskydive doctor`.

### Streaming Video-to-Action front-end (`streaming.py`)

```
Desktop Capture (1-30 fps in server.frame_loop)
   -> ScreenDiffDetector: 64x40 grayscale signature, 16x10 tile diff,
      connected local-change regions, keyframe policy (first / large / periodic),
      UI state machine (initial -> changing -> settling -> ready)
   -> FastUICheckHook slot (0.5-1B fast model: "is UI changed / button usable /
      page ready?"); heuristic stays the always-on fallback, hook errors ignored
   -> streaming vision-action policy (4-11B omni-VLA via providers/agent)
   -> action validation & scheduling (TwoTierSafety + AgentEngine) -> Mouse/Keyboard
```

- `ScreenDiffDetector.analyze(image)` classifies each frame as `initial`,
  `changing` (local regions or ≥6% pixels), `settling`, or `ready` (stable for
  N frames) and marks keyframes cheaply without a model.
- `StreamingVideoMonitor` keeps a bounded in-memory ring of the last 3 keyframes
  (never written to disk) and exposes `snapshot()` / `recent_keyframe_images()`.
- `watcher_decision(probs)` implements the NightWatch-style fast-watcher policy:
  it maps question-bank probabilities (`settled`, `still_changing`, `loading`,
  `dialog`, `error`, `unexpected`, `target_present`, `target_changed`, …) to
  `wait` / `continue` / `cancel` with intervention `wait` / `wake` / `interrupt`
  / `void`. `FastUICheckHook` may return `{"watcher": probs}` alongside
  `ui_ready`; the derived decision is stored in `FrameAnalysis.decision` and
  surfaced in `/api/status` and frame payloads. See
  [DATASETS_AND_MODELS.md](DATASETS_AND_MODELS.md) for the dataset/model catalog.
- Wired into `server.frame_loop`: every captured frame updates the monitor, an
  optional `ctx.fast_ui_hook(prev_keyframe, image, analysis)` can refine the UI
  verdict, and `streaming` metadata is included in both `/api/status` and every
  WS `frame` payload (`seq`, `changed`, `keyframe`, `changed_fraction`,
  `regions`, `mean_delta`, `stable_frames`, `ui_ready`, `ui_state`, `reason`).
  Diffing takes ~1–3 ms/frame on a 1280×800 virtual frame (`perf.diff_ms`).

### Three-tier routing and compact actions (`tiers.py`, `compact.py`)

```
L1  fast gate (always on):  tile diff + keyframes + UI-ready + watcher
                            wait / continue / cancel (millisecond cost)
L2  local light-thinking action policy (<=500 ms target):
                            Qwen2.5-Omni LoRA compact-DSL output, served via
                            local OpenAI-compatible endpoint
L3  external large model:   OpenAI-compatible / Anthropic / Gemini provider,
                            used on complexity, long horizon, failure, timeout
```

- `TierPolicy` scores task complexity (length, multi-step/tool keywords EN+ZH)
  and routes `auto` steps to L2 when short/simple or L3 when complex, beyond
  `l2_max_steps` (12), or after repeated L2 failures. Explicit modes: `L1`
  (local L2 only, no escalation), `L2` (L2 with L3 failure fallback), `L3`
  (external only).
- `TieredProvider` wraps L2 + L3 behind the `Provider` interface: L2's first
  token must arrive within `tier_latency_budget_ms` (default 500 ms); timeout,
  empty stream or error before the first chunk falls back to L3; L2 streaming
  then completes normally; `complete_text` (safety monitor) uses L3. Settings:
  `tier_mode`, `tier_latency_budget_ms`, `l2_base_url`, `l2_model`, `l2_api_key`
  (masked publicly), editable through Settings UI and `PUT /api/settings`.
- The engine attaches the latest L1 `FrameAnalysis` to
  `PlanContext.metadata["stream"]`, emits `tier` events with the planned route
  and `tier_result` events when a fallback/actual tier differs; engine status
  includes the last tier decision and `/api/status` exposes `tiers`.
- `compact.py` defines the low-latency command DSL (`click X Y [label]`,
  `type TEXT`, `key KEYS`, `done TEXT`, ... with optional `think:` line). It
  encodes/parses every action type, supports chunks as multi-line commands, and
  cuts target tokens ~3x vs verbose JSON on the virtual/VideoCUA eval sets.
  `training/train_lora.py --compact` / `evaluate_omni.py --compact` train and
  evaluate it; `--swa-window` / `--swa-global-every` configure hybrid
  sliding-window attention layers on the thinker config.
- Design details, 500 ms budget breakdown and MiMo/DeepSeek SWA/MLA/DSA/NSA
  references: [LATENCY_AND_TIERS.md](LATENCY_AND_TIERS.md).

### Full-duplex gateway (`gateway/`, `protocol/`, `client/`)

- `protocol/gateway_v1.py` + `vision_v1.py` + `actions_v2.py` define
  `openskydive.gateway.v1`: persistent WebSocket `/gateway/v1/ws` with `hello`/
  `welcome`, `session.create` (`mode=step|realtime`), `frame` (JPEG/WebP PNG),
  binary PCM16 `audio`, `user.message`, `turn.request`, `turn.cancel`,
  `action.result`, and downlink `action` (norm1000), `thought`, `message`,
  `interrupted`, `turn.completed`, `route.changed`, usage and resume replay.
- `gateway/adapters.py` defines `InferenceAdapter`/`AdapterSession` and
  registers: `StepProviderAdapter` (step mode, pixel providers), `RealtimeProviderAdapter`
  (wraps native duplex `GeminiLiveSession` / `OpenAIRealtimeSession`),
  `DeepSeekRealtimeSimAdapter` (continuous frames/audio telemetry + SSE
  cancellation), and `LocalVllmRealtimeAdapter` (`gateway/local_realtime.py`) for
  local vLLM compact L2: real PCM16→WAV `input_audio`, latest-frame ring,
  early compact click streaming, pixel→norm1000 conversion and pre-emptive
  abort/re-request on interruption.
- Client daemon (`client/gateway_client.py`, `AgentEngine._gateway_loop`) runs a
  background frame pump in `realtime` mode; frames and audio stream while model
  turns generate, user guidance cancels the active turn and retires queued
  actions. Details and the honest SSE boundary: [FULL_DUPLEX.md](FULL_DUPLEX.md).

### Control plane
- `start_task(task)` creates a session and runs the loop; `send_message(text)`
  injects mid-task guidance (or answers `ask`); `resolve_confirmation(bool)`
  resolves a pending approval; `stop(reason)` cancels model streams, resolves
  pending confirmations/questions, and releases the session.
- Stop sources: Stop button, Esc twice within 1s (browser + Windows global
  watcher), local token budget, API `/api/session/stop`.
- Mouse-takeover pause: in real mode, while waiting for the first model tokens,
  a cursor position change >16 px pauses the session, emits `state: paused`,
  and auto-resumes after the cursor is stable for ~0.7 s.
- `send_message` also recognizes “Remember (that) …” / “记住…” and stores it in
  memory when `memory_enabled`.

### Server and wire protocol (`server.py`)
- REST:
  - `GET /api/health`, `GET /api/status`, `GET|PUT /api/settings`
  - `POST /api/session/start` `{text}` → `{session_id}`
  - `POST /api/session/message` `{text}`, `POST /api/session/stop`,
    `POST /api/session/confirm` `{approved, request_id}`
  - `POST /api/annotate`, `POST /api/annotations/clear`
  - `GET /api/sessions`, `GET /api/sessions/{id}` (session + events)
  - `GET|POST /api/memories`, `DELETE /api/memories/{id}`, `DELETE /api/memories`
  - `GET /api/frame.jpg` (latest JPEG)
- WebSocket `/ws`:
  - server → client: `snapshot`, `frame` (base64 JPEG + capture/diff/encode
    timing + seq + `streaming` analysis), `event` (wrapped engine event; engine
    events include `tier` / `tier_result`), `settings`, `memories`, `error`,
    `pong`
  - client → server (JSON): `task`, `message`, `stop`, `confirm`,
    `clear_annotations`, `frames`, `voice_state`, `ping`
  - binary messages: raw mic PCM16 frames (16 kHz mono), forwarded to a realtime
    voice session if one is connected (`engine.realtime.send_audio`).
- A frame loop captures at `settings.fps` (1–30) only while clients are
  subscribed, runs the streaming diff/keyframe/UI-ready monitor, encodes JPEG off
  the event loop with `asyncio.to_thread`, and drops stale frames for slow
  clients (per-client queues). `/api/status` exposes `streaming` (last analysis,
  keyframes buffered, ring capacity), `perf.diff_ms`, and `tiers` (L1/L2/L3
  availability and budgets).

### Web console (`web/`)
- Zero-build ES modules + CSS, no external network dependencies.
- Live viewport image + `<canvas>` overlay: annotation shapes with enter/expire
  animations and labels, click ripples, agent cursor ring, narration pill,
  listening waveform pill.
- Timeline renders thought / message / action cards (with step, detail, latency,
  coordinates), safety blocks, approval requests, user messages, done/error/ask
  states, annotations and memories.
- Approval modal blocks on sensitive actions with action summary, reason and
  tier trace; deny/close resolves the confirmation as denied.
- Settings modal edits provider/model/base URL/API key, policy, monitor, action
  speed, FPS, steps, budget, custom instructions, toggles, and memories.
- Voice: Web Speech API transcripts (Chrome/Edge) as commands/guidance + raw
  PCM16 microphone streaming over WebSocket for realtime/ASR pipelines.
- Keyboard: `Esc Esc` stop, `Ctrl/⌘+D` voice toggle, `Ctrl/⌘+Space` focus input.

### CLI (`cli.py`)
`serve` (real desktop console), `demo` (virtual desktop + scripted planner),
`run "task"` (headless, `--yes`, `--json`), `bench` (virtual suite + latencies),
`doctor` (capability/permission/provider report), `version`.

## Data flow for one task

1. Browser sends `task` over WS (or REST/CLI).
2. Engine emits `state: running`, `task`; opens a SQLite session.
3. Each turn: runtime captures a frame → `PlanContext` → provider stream.
4. As JSON actions become complete, each is checked by two-tier safety:
   - allow → executed by runtime; `action` event with latency;
   - confirm → `state: waiting_confirmation` + `confirm_request`; waits for UI;
   - block → `safety`/`action` events; skipped and fed back as an observation.
5. `annotate` actions emit `annotation` events with TTL consumed by the canvas
   overlay (and the desktop overlay on real mode).
6. `done` emits `done`, then `state: idle` and `session_end`; the console
   refreshes session history and the SQLite audit log is complete.

## Performance notes

- Engine overhead per step in the virtual benchmark is well under 5 ms; the
  reference suite completes 5/5 tasks at ~200 ms p50 end-to-end with zero step
  delay (dominated by Pillow frame rendering inside each observation).
- Real capture uses `mss` (~45 ms/frame at 1920×1080 on the test machine),
  JPEG encoding runs off the event loop, and the stream FPS is configurable.
- Known performance gaps vs. Skydive: WebSocket/JPEG + browser playback instead
  of WebRTC/H.264/Opus; no server-side omni model streaming audio+video tokens
  yet (see [REVERSE_ENGINEERING.md](REVERSE_ENGINEERING.md) §4 and
  [OMNI_TRAINING.md](OMNI_TRAINING.md)).
