# OpenSkydive

**Open-source real-time computer-use agent for your desktop** — watch, talk,
interrupt, and let an AI operate your computer with an always-on two-tier safety
layer. An independent open alternative inspired by OpenAI's Skydive (announced
14 Dec 2026), built from a static analysis of how Skydive actually works.

[![CI](https://github.com/wr-web/openskydive/actions/workflows/ci.yml/badge.svg)](https://github.com/wr-web/openskydive/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](pyproject.toml)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-openskydive--omni--3b--lora--v2-yellow)](https://huggingface.co/rui232/openskydive-omni-3b-lora-v2)
[![GitHub stars](https://img.shields.io/github/stars/wr-web/openskydive?style=flat&logo=github)](https://github.com/wr-web/openskydive/stargazers)
[![Status](https://img.shields.io/badge/status-alpha-f59e0b.svg)](#limitations--roadmap)

> Independent open-source project. Not affiliated with, endorsed by, or
> sponsored by OpenAI. “Skydive” is used only to identify the product we studied.

## Demo

![OpenSkydive demo: the agent opens Messages, types a message, pauses for approval before clicking Send, then sends it](assets/demo.gif)

[**▶ Watch the demo in full quality (MP4)**](assets/demo.mp4)

Everything runs on the zero-permission **virtual desktop**
(`python -m openskydive demo`) — no API key, no screen-recording permission.
The agent opens Messages, streams its actions into the live timeline, types a
message, then **pauses for approval** before the external Send click; approve
and the message goes out.

Static screenshots: [assets/screenshot-demo.png](assets/screenshot-demo.png) ·
[assets/screenshot-approval.png](assets/screenshot-approval.png)

## Why this exists

OpenAI's **Skydive** is a real-time computer-use interface inside the ChatGPT
macOS app: it streams live desktop video and voice to GPT‑6.1 Terra, executes
actions as it goes, draws annotations on screen, pauses for approval before
sensitive actions, and lets you interrupt at any time by moving the mouse,
double-pressing Esc, or hitting Stop.

We downloaded the public ChatGPT macOS bundle (26.1212.21740), verified its
SHA‑256, and statically dissected the **native Skydive.app**, **SkydiveHelper**,
**LiveKitWebRTC** transport, and the Electron host to understand the *core
capabilities* rather than imitate the surface. The findings — ScreenCaptureKit →
VideoToolbox H.264/HEVC, 48 kHz stereo mic+system audio → Opus over WebRTC, the
data-channel event protocol and newline command DSL, two-tier synchronous safety,
interrupt/takeover mechanics, memory/tasks, and the host IPC — are documented in
[docs/REVERSE_ENGINEERING.md](docs/REVERSE_ENGINEERING.md).

**OpenSkydive** turns those findings into a runnable, inspectable open-source
product you can use today on Windows (plus best-effort macOS/Linux), with a
zero-permission **virtual demo desktop**, a reproducible **benchmark**, and a
**distillation / omni fine-tuning pipeline** for open models.

## Quick start

**New here? → [60-second Quickstart guide](QUICKSTART.md) · [⭐ Star OpenSkydive](https://github.com/wr-web/openskydive)**

```bash
git clone https://github.com/wr-web/openskydive
cd openskydive
python -m pip install -e .
```

### Try the virtual demo (no permissions, no API key)

```bash
python -m openskydive demo
# opens http://127.0.0.1:8765
```

The virtual desktop is a 1280×800 rendered workspace with Notes, Files, Messages,
Photos and a Browser. Pick the first suggestion — **⭐ Star wr-web/openskydive on GitHub** —
and the agent opens the repo page, **pauses for approval** before the external
Star click, then stars the repo:

![OpenSkydive quickstart demo: the agent opens the repo page and stars it after approval](assets/demo-star.gif)

A scripted demo planner drives the full engine, so you can watch the live
stream, timeline, annotations, approval modals and audit log:

- **⭐ Star wr-web/openskydive on GitHub** → opens Browser, pauses for approval, then clicks Star (1,284 → 1,285)
- **Write a note: …** → opens Notes and types your text
- **Send a message: …** → types the message, then **pauses for approval** before clicking Send
- **Delete roadmap.md** → selects the file, then **pauses for approval** before permanent deletion
- **Annotate the photo** → opens Photos and draws a labelled circle around the sun

![Approval modal for a sensitive Send action](assets/screenshot-approval.png)

### Use your real desktop

```bash
export OPENAI_API_KEY=sk-...          # or ANTHROPIC_API_KEY / GEMINI_API_KEY
python -m openskydive serve           # real desktop + local console
python -m openskydive doctor          # check capture / input / permissions / provider
```

- **Windows** is first-class: `mss` capture, Win32 `SendInput` mouse/keyboard
  (Unicode text, chords, drag, scroll), click-through Tk overlay, global
  `Esc Esc` watcher, active-window sensitive-app detection.
- **macOS**: `screencapture` + `cliclick`/`osascript` (grant Screen Recording
  and Accessibility). **Linux**: X11 + `grim`/`scrot` + `xdotool`.
- Any OpenAI-compatible vision endpoint works (OpenAI, Ollama, LM Studio, vLLM,
  OpenRouter, …) via **Settings → Base URL**; Anthropic and Google Gemini have
  native adapters too.

### CLI

```bash
python -m openskydive demo                       # virtual desktop console
python -m openskydive serve                      # real desktop console
python -m openskydive run "Write a note: hi" --demo --yes
python -m openskydive run "Summarize my screen" --yes --json
python -m openskydive bench --out benchmarks/latest.json
python -m openskydive doctor [--demo]
python -m openskydive version
```

## What's inside

| Capability | What OpenSkydive does |
| --- | --- |
| **Live screen stream** | Configurable 1–30 fps capture streamed to the console over WebSocket as JPEG with capture/diff/encode timing metrics; virtual desktop or real screen. |
| **Streaming Video‑to‑Action front-end** | Every captured frame runs through a model-free tile-diff monitor (`openskydive/streaming.py`): 64×40 signature → 16×10 tile diff → connected local-change regions → keyframe policy (first frame, large change ≥6% pixels, periodic heartbeat) → UI readiness state (`initial`/`changing`/`settling`/`ready`). The last 3 keyframes stay in a bounded in-memory ring (never on disk), and an optional 0.5–1B fast-VLM hook can override readiness and return NightWatch-style watcher probabilities, which `watcher_decision()` maps to **wait / continue / cancel** (`wait` / `wake` / `interrupt` / `void`). Analysis is exposed in `/api/status` and each frame payload. |
| **Three-tier latency routing** | **L1** fast gate (streaming diff/keyframes + watcher wait/continue/cancel, ~4 ms/frame), **L2** local light-thinking action model served via an OpenAI-compatible endpoint with a 500 ms first-token budget and compact command DSL (`click 76 124 Notes icon` instead of verbose JSON, ~3× fewer output tokens), **L3** external large model for complex/long-horizon tasks or L2 timeout/error fallback. Configure `tier_mode` (`auto`/`L1`/`L2`/`L3`), L2 URL/model and budget in Settings; tier decisions appear as `tier` / `tier_result` events. See [docs/LATENCY_AND_TIERS.md](docs/LATENCY_AND_TIERS.md). |
| **Streaming action loop** | Model tokens stream over SSE; each complete JSON action object is safety-reviewed and executed *while the model is still generating*. Multiple actions chain in one turn, and VLA‑style action chunks `{"actions":[…]}` are expanded and executed in order with per-action safety checks. |
| **Temporal context** | Optional two-frame input (`temporal_context` / Settings toggle): previous observation + current observation are sent together so the model can verify whether the last action worked (dataset v2 supports the same format). |
| **Full-duplex gateway & realtime adapters** | The client↔gateway transport (`openskydive.gateway.v1`, `/gateway/v1/ws`) is a persistent full-duplex WebSocket: continuous `frame` + binary PCM16 `audio` uplink while actions/thought/interrupted/turn events stream downlink, with resume replay and mid-turn pre-emption. Gateway→model: native duplex WebSocket adapters for Gemini Live (`BidiGenerateContent`) / OpenAI Realtime (`/v1/realtime`) wired for `realtime`/`native-realtime` profiles; a new `LocalVllmRealtimeAdapter` for local vLLM compact v2 L2 with continuous frames/audio (real WAV audio passed to Qwen2.5-Omni `input_audio`), latest-frame-wins, early compact click streaming and abort/re-request interruption. Honest boundary: vLLM Qwen2.5-Omni Thinker itself is turn-based SSE underneath, so the local path is harness-level full duplex; see [docs/FULL_DUPLEX.md](docs/FULL_DUPLEX.md). |
| **Providers** | OpenAI-compatible chat completions (with `stream_options` fallback), Anthropic Messages, Google Gemini, and a deterministic scripted demo planner. Vision screenshots are resized/packed automatically. |
| **Voice** | Web Speech API transcripts as commands or mid-task guidance, plus raw 16 kHz PCM16 microphone streaming over WebSocket (`AudioContext` + `ScriptProcessor`) with a server-side hook for realtime omni models. Ctrl/⌘+D or the mic button toggles listening; a waveform pill shows background listening. |
| **Two-tier safety** | Fast deterministic tier‑1 classifier (labels + UI hit-testing + active-window sensitive apps + typed command patterns) followed by an optional tier‑2 LLM reasoning monitor that runs synchronously only for flagged actions and can only escalate — never relax — a decision. |
| **Human approval** | Console modal shows the action, risk reason and per-tier trace. Deny feeds the refusal back to the model; Stop/Esc×2 cancels pending approvals. Catastrophic shell commands are blocked unconditionally. |
| **Interruptibility** | Stop button, `Esc` twice within 1 s (console + global Windows watcher), mid-task guidance, `ask`/reply stalls, local token budget stop, and mouse-takeover pause while waiting for the model on the real desktop. |
| **Annotations / overlay** | `annotate` actions (circle, arrow, rect, highlight, text) with TTL render in the console canvas overlay and on a click-through desktop overlay (Tk) in real mode. Clear from the toolbar. |
| **Memory & instructions** | Custom instructions, persistent SQLite memory with automatic capture (“Remember that …” / “记住…”), memory editor and reset. |
| **Audit & usage** | Every thought, action, result, safety decision and confirmation is stored as a structured SQLite event trail. Per-session token accounting, live usage bar, local token budget guard. |
| **Demo desktop + benchmark** | Deterministic virtual desktop with five apps — Notes, Files, Messages, Photos and a Browser with a `wr-web/openskydive` GitHub repo page + Star button — and click hit-testing; `openskydive bench` measures success and latency (currently **5/5, p50 ≈ 170–210 ms / p95 ≈ 230–260 ms** with zero step delay; machine-load dependent). |
| **Omni-VLA distillation pipeline** | `training/` generates expert trajectory datasets (v1: 131 train / 49 eval; v2 temporal two-frame + action chunks: 227 train / 85 eval), converts 4 real **VideoCUA** apps (59 tasks → 245 train / 54 eval), validates/merges/imports external datasets, distills from API or CLI teachers, and LoRA/QLoRA-trains **Qwen2.5‑Omni‑3B** and **Qwen2.5‑Omni‑7B (~11B total)** on a 16 GB GPU. See [docs/OMNI_TRAINING.md](docs/OMNI_TRAINING.md). |

## Architecture at a glance

```mermaid
flowchart LR
    UI["Browser console<br/>live screen · canvas overlay<br/>timeline · approval modal<br/>settings · voice"]
    API["aiohttp server<br/>REST + WebSocket hub<br/>JPEG frame loop (1–30 fps)"]
    Stream["Streaming Video-to-Action<br/>tile diff · local regions<br/>keyframes · UI ready<br/>optional 0.5–1B fast check"]
    subgraph Engine["AgentEngine"]
        direction LR
        E1["PlanContext → streaming provider<br/>→ incremental JSON parser"]
        E2["TwoTierSafety<br/>tier-1 heuristic + tier-2 monitor"]
        E3["execute · confirm · ask · done"]
        E1 --> E2 --> E3
    end
    Providers["Providers<br/>OpenAI-compat · Anthropic · Gemini · Mock"]
    Runtimes["Runtimes<br/>VirtualDesktop · RealRuntime<br/>Win32 SendInput/mss/Tk · macOS/Linux"]
    Store[("SQLite store<br/>sessions · events · memories · usage")]

    UI <-->|"WS JSON + PCM16 audio"| API
    API --> Stream
    Stream -->|"keyframes · ui_ready"| Engine
    API --> Engine
    Engine --> Providers
    Engine --> Runtimes
    Engine --> Store
    API --> Store
```

Static console assets (`openskydive/web/`) are served with zero build step.

- Full component/wire-protocol reference: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Safety model and threat assumptions: [docs/SAFETY.md](docs/SAFETY.md)
- Skydive capability teardown and gap analysis: [docs/REVERSE_ENGINEERING.md](docs/REVERSE_ENGINEERING.md)
- Omni model distillation & LoRA training: [docs/OMNI_TRAINING.md](docs/OMNI_TRAINING.md)
- CUA datasets & models catalog (VideoCUA + GroundCUA + NightWatch + AgentNet + ProCUA + ScreenSpot / UI-Vision / OSWorld v2 …): [docs/DATASETS_AND_MODELS.md](docs/DATASETS_AND_MODELS.md)
- Self-built synthetic multi-scenario UI dataset: [docs/SYNTHETIC_UI_DATASET.md](docs/SYNTHETIC_UI_DATASET.md)
- Three-tier latency architecture (L1/L2/L3, compact DSL, hybrid SWA, 500 ms budget): [docs/LATENCY_AND_TIERS.md](docs/LATENCY_AND_TIERS.md)
- v3 staged training plan (data mixtures, mid-training, verifiable RL env, RFT/GRPO post-training): [docs/TRAINING_PLAN.md](docs/TRAINING_PLAN.md)
- v3 real-data experiment log (VideoCUA + GroundCUA + teacher distillation + GRPO/grounding results): [docs/V3_EXPERIMENTS.md](docs/V3_EXPERIMENTS.md)
- Full-duplex inference architecture (gateway WS, native duplex adapters, local vLLM realtime session): [docs/FULL_DUPLEX.md](docs/FULL_DUPLEX.md)

## Skydive teardown highlights

From static analysis of the public ChatGPT 26.1212.21740 bundle and official docs:

- **Realtime media plane**: native `Skydive.app` (`com.openai.sky.dive`, macOS 26+)
  captures with ScreenCaptureKit, encodes H.264/HEVC via VideoToolbox (real-time
  low-latency mode), mixes **microphone + system audio** into 48 kHz stereo PCM →
  Opus, and carries video/audio + an SCTP data channel over **LiveKitWebRTC**.
  Signaling: `https+skydive-v1://chatgpt.com/realtime/sd`.
- **Model protocol**: data-channel events (`computer.commands`,
  `computer.command.results`, `computer.safety.started/finished`,
  `computer.label.updated`, `tool.result.submit`, …) and a newline command DSL
  (`move`, `click`, `drag`, `scroll`, `press`, `hotkey`, `text`, `sleep`,
  `confirm`, `review`, `stop`, `release`, `inspect`, plus drawing/ink commands).
- **Interrupts**: physical input interrupts commands and releases held inputs;
  stop reasons include “Escape pressed twice”, stop shortcut `⌘⇧.`, composer, Dock.
- **Safety**: two-tier synchronous probes → reasoning monitor, auto-review,
  `GuardianCheck`/`SafetyOutcome`, Touch ID approval, sensitive-app bundle lists
  (password managers, terminals, browsers), confirmation handshake.
- **Host integration**: Electron `nightlyCompanionController` gated by Statsig
  `codex-app-skydive`, stages/codesign-verifies the helper, talks NDJSON over
  `/tmp/codex-skydive-*/settings.sock`, and hands off to a LaunchAgent
  `SkydiveHelper` that owns global shortcuts.
- **`@oai/sky` is a different product** (Codex Computer Use): AX-tree desktop
  automation APIs on macOS/Windows/Linux, not Skydive's realtime engine.

See [docs/REVERSE_ENGINEERING.md](docs/REVERSE_ENGINEERING.md) for evidence,
limits, sources and the capability-by-capability comparison table.

## Omni-VLA model distillation & training

Skydive's interruptibility and speed come from a server-side realtime omni model
that consumes continuous video + audio tokens. OpenSkydive ships a reproducible
pipeline for an **omni-VLA hybrid**: an omni backbone (Qwen2.5‑Omni thinker:
audio + vision + text) trained with VLA traits — temporal two-frame context,
batched action chunks, and a VLA action-token codec (`<|act_click|>`, 0–999
coordinate bins, chunk framing in `openskydive/action_codec.py`):

1. **Generate trajectories** — `python training/generate_virtual_dataset.py`
   renders expert trajectories on the virtual desktop (screenshots before every
   action, recent history, JSON action targets, spoken instructions synthesized
   with Windows SAPI in English and Chinese). Add `--prev-frame --chunks` for
   the v2 dataset (227 train / 85 eval records, 157 temporal pairs, 96 chunks).
   **VideoCUA** (ServiceNow, MIT, ~10K real desktop tasks across 87 apps, video
   + cursor/keyboard logs) is converted by `training/import_videocua.py` into
   the same schema — committed 4-app sample: 59 tasks → 299 records (179 single
   + 120 chunks, ~13 MB) — and merged with virtual data by
   `training/merge_datasets.py`. Additional CUA corpora are supported by
   dedicated importers and documented in
   [docs/DATASETS_AND_MODELS.md](docs/DATASETS_AND_MODELS.md): **GroundCUA**
   (3.56M+ grounding annotations → click targets + GroundNext-7B grounding
   model), **NightWatch-Data** (16,205 decision points → wait/continue/cancel
   labels + NightWatch-0.8B fast watcher for the 0.5–1B slot), **AgentNet**
   (22.6K multi-step tasks → action trajectories + OpenCUA models) and
   **ProCUA-SFT** (93,566 synthetic trajectories ≈ 3.1M step samples, CC BY 4.0).
2. **Distill from a teacher** (optional) — `training/distill_teacher.py` labels
   additional tasks/frames with any OpenAI-compatible, Anthropic or Gemini vision
   teacher, or a generic CLI command (`agy` with Gemini 4 / Claude 5.5). Mix in
   public datasets via `training/import_public_dataset.py`
   (see [training/README.md](training/README.md)).
3. **LoRA / QLoRA fine-tune** an open omni model on a 16 GB GPU —
   3B: `python training/train_lora.py --model Qwen/Qwen2.5-Omni-3B --data training/data/virtual_v2 --include-chunks --image-max-pixels 262144`
   (29.9M trainable params, 0.631%); **~11B**: `Qwen/Qwen2.5-Omni-7B` with
   `--load-in-4bit --image-max-pixels 262144` on the mixed virtual + VideoCUA
   dataset (`training/data/mixed_7b`), `--dtype fp16` on T4.
4. **Evaluate** next-action exact match and closed-loop task success on held-out
   tasks — `python training/evaluate_omni.py --prev-frame --audio-rollout`
   (base vs. adapter; the 3B v2 adapter is published on Hugging Face).

Local RTX 5060 Ti result (v2 adapter, 24-record / 8-task eval subset): next-action
exact match **8.3% → 95.8%** (parsed 50% → 100%), closed-loop task success
**0/8 → 7/8** (text 6/6, audio 1/2). The same run on a Kaggle T4 (fp16, r=32,
3 epochs, 85 steps) replicated it: base **1/24 exact, 0/8 rollout** → LoRA
**23/24 exact, 7/8 rollout** (`v2_kaggle_*` result JSONs in `training/results/`).
The v2 LoRA adapter is published on Hugging Face as
[`rui232/openskydive-omni-3b-lora-v2`](https://huggingface.co/rui232/openskydive-omni-3b-lora-v2)
(Qwen Research License — non-commercial research/evaluation only).

Additional model runs (all on one 16 GB RTX 5060 Ti; full tables in
[docs/OMNI_TRAINING.md](docs/OMNI_TRAINING.md) and
[docs/LATENCY_AND_TIERS.md](docs/LATENCY_AND_TIERS.md)):

- **Qwen2.5-Omni-7B QLoRA (~11B total, 4-bit NF4, mixed virtual+VideoCUA)**:
  32 steps, 40.37M trainable params, peak 13.6 GB VRAM →
  [`rui232/openskydive-omni-7b-qlora`](https://huggingface.co/rui232/openskydive-omni-7b-qlora).
  virtual_v2 next-action 5/24 → **10/24 exact** (parsed 83.3% → **100%**, rollout
  0/8 → 1/8); clearly undertrained at 1 epoch — more epochs/rank needed.
- **3B compact low-latency L2 adapter (compact command DSL, ~3× fewer output
  tokens)**: 29.93M trainable params →
  [`rui232/openskydive-omni-3b-compact-lora`](https://huggingface.co/rui232/openskydive-omni-3b-compact-lora).
  virtual_v2 17/24 exact, rollout 4/8; naive `transformers.generate` latency
  dropped 3.77 s → ~1.6 s after explicit EOS / image-pixels 65k / merging LoRA
  (`merge_and_unload`) / fp16 / `inference_mode`. **≤ 500 ms end-to-end is met
  with merged fp16 + vLLM local serving** (FlashAttention v2 + torch.compile,
  `training/export_merged_l2.py`, `training/serve_l2_vllm.sh`): real HTTP
  virtual_v2 24-record benchmark **avg 227.7 ms · p50 223.8 ms · p95 266.2 ms**
  (TTFT p50 128.8 ms), VideoCUA **avg 209.9 ms · p50 221.1 ms**, and full
  OpenSkydive AgentEngine loop (capture → L1 → L2 → parse → safety → execute)
  **230–261 ms per successful step** (3/4 tasks success, 3-step tasks finish in
  0.83–1.18 s).
  **Compact v2** (`mixed_omni_vla` 472 records, 59 steps →
  [`rui232/openskydive-omni-3b-compact-v2-lora`](https://huggingface.co/rui232/openskydive-omni-3b-compact-v2-lora)):
  virtual_v2 18/24 exact (75%) at **avg 242.8 ms / p50 220.6 ms / p95 339.3 ms**,
  VideoCUA avg 206.8 ms / p50 221.6 ms, and AgentEngine **218–304 ms per step**
  (3/4 tasks success; 3-step tasks 0.78–0.97 s). A training-aligned JSON v2 mode
  (`l2_format="json"`) is available for higher-accuracy servers (vLLM at 65k px:
  17/24, avg 592 ms; naive eval at 262k px: 23/24, 7/8 rollout). Full profiling,
  commands and measured tables: [docs/LATENCY_AND_TIERS.md](docs/LATENCY_AND_TIERS.md).
  Hybrid SWA config (`--swa-window 128 --swa-global-every 6` → 30 sliding + 6
  global layers on 3B) loads and runs; analytical 32K-token attention-pair
  reduction 5.77×.

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest                 # 321 unit/integration tests, including optional PyTorch/CUDA checks
python -m openskydive bench      # virtual desktop benchmark
```

```
openskydive/
  openskydive/
    agent.py          engine: streaming parse, safety, exec, control
    actions.py        action schema + tolerant JSON parser
    streaming.py      Streaming Video-to-Action: diff, keyframes, UI readiness, watcher policy
    compact.py        low-latency command DSL for L2 policies
    tiers.py          L1/L2/L3 routing, 500ms budget, fallback to external model
    safety.py         tier-1 deterministic classifier
    monitor.py        tier-2 reasoning monitor combiner
    server.py         aiohttp REST + WS + frame stream
    store.py          SQLite sessions / events / memories / usage
    bench.py          virtual desktop benchmark
    providers/        openai_compat, anthropic, gemini, mock, sse
    backends/         base, virtual desktop, real runtime, overlay
    web/              index.html, styles.css, app.js, favicon.svg
  training/           dataset generator, teacher distillation, LoRA train, evaluate
  docs/               REVERSE_ENGINEERING, ARCHITECTURE, SAFETY, OMNI_TRAINING, DATASETS_AND_MODELS, SYNTHETIC_UI_DATASET, LATENCY_AND_TIERS
  tests/              pytest suite
  benchmarks/         committed benchmark report
  assets/             demo video/GIF and screenshots
```

## Limitations & roadmap

- **Transport**: WebSocket JPEG frames rather than WebRTC + H.264/HEVC + Opus.
  Fine on localhost; WebRTC is the next milestone for remote/low-bandwidth use.
- **Realtime omni provider**: the engine currently pairs streaming vision-action
  turns with browser voice transcripts and a PCM audio hook; a full duplex
  audio+video-token session adapter is next (see [docs/OMNI_TRAINING.md](docs/OMNI_TRAINING.md)).
- **Model parity**: no open model matches GPT‑6.1 Terra out of the box; use a
  frontier provider or the fine-tuning pipeline.
- **OS depth**: no accessibility-tree actions, no mid-action physical-input
  release hook, no system-audio capture, no biometric approval, no remote-desktop
  relay, no server-side task sync.
- macOS/Linux real-desktop backends are best-effort compared to Windows.

## License

[Apache-2.0](LICENSE). Contributions welcome — open an issue or PR.
