# OpenSkydive

**Open-source real-time voice & vision desktop agent** — speak naturally, watch it operate your computer with live screen overlays, interrupt or steer mid-task at any time, and stay protected by an always-on two-tier safety layer.

[![CI](https://github.com/wr-web/openskydive/actions/workflows/ci.yml/badge.svg)](https://github.com/wr-web/openskydive/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](pyproject.toml)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-openskydive--omni--3b--lora--v2-yellow)](https://huggingface.co/rui232/openskydive-omni-3b-lora-v2)
[![Grounding Head](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Grounding%20Head%20v5%20524K-orange)](https://huggingface.co/rui232/openskydive-grounding-head-v5-524k)
[![GitHub stars](https://img.shields.io/github/stars/wr-web/openskydive?style=flat&logo=github)](https://github.com/wr-web/openskydive/stargazers)

> Independent open-source project inspired by OpenAI's Skydive. Not affiliated with, endorsed by, or sponsored by OpenAI.

## Demo

![OpenSkydive demo: the agent opens Messages, types a message, pauses for approval before clicking Send, then sends it](assets/demo.gif)

[**▶ Watch full-quality demo (MP4)**](assets/demo.mp4) · [Virtual desktop screenshot](assets/screenshot-demo.png) · [Approval modal screenshot](assets/screenshot-approval.png)

## Architecture

OpenSkydive separates the **thin desktop client** (floating orb HUD + capture + OS input + safety) from the **inference gateway** (VLM routing + streaming speech recognition), while still supporting single-process local/demo runs.

```mermaid
flowchart LR
    subgraph Client["Thin Desktop Client (Windows first-class, macOS/Linux best-effort)"]
        HUD["Electron Floating Orb HUD<br/>Ctrl+Shift+V Free-Speech · Ctrl+Shift+Space<br/>Click-Through Overlay · Settings"]
        Daemon["Local Daemon (openskydive/server.py)<br/>DXGI 4K Capture (dxcam / mss) · BOX Resize<br/>L0 Local Bypass · Win32 SendInput · Focus/Takeover Guard<br/>Two-Tier Safety · SQLite (WAL)"]
    end

    subgraph Gateway["Inference Gateway (openskydive gateway)"]
        ASR["Local CPU Streaming ASR (0 VRAM)<br/>sherpa-onnx SenseVoice-Small / Paraformer<br/>+ Silero VAD (/gateway/v1/audio/stream)"]
        Adapters["Realtime VLM Adapters (/gateway/v1/ws)<br/>SGLang (Qwen3-VL / UI-TARS-1.5, XGrammar)<br/>vLLM Local Omni · OpenAI / Anthropic / Gemini"]
    end

    HUD <-->|"WS /ws + /ws/audio (16kHz PCM16)"| Daemon
    Daemon <-->|"openskydive.gateway.v1 WS + /audio/stream"| Gateway
```

## Key Features

- **Electron Floating Orb HUD & Native Overlay (`desktop/`)**:
  - Always-on-top floating orb (`Ctrl+Shift+V` continuous voice, `Ctrl+Shift+Space` text input, `Ctrl+Shift+X` emergency stop), click-through annotation overlay, standalone settings window, and capture-protected windows (`setContentProtection`) with automatic click-through passthrough.
  - Client only needs a single **Gateway URL** in gateway mode — no client-side API keys required.
- **Ultra-Fast Screen Capture & Grounding (`openskydive/backends/real.py`, `protocol/vision_v1.py`)**:
  - Windows **DXGI Desktop Duplication (`dxcam`)** (~8 ms 4K grab) with automatic fallback to `mss` / `ImageGrab`, paired with zero-aliasing **`Image.BOX`** downscaling (~48 ms end-to-end 4K → 1280×720 JPEG).
  - Existing-window focus (`EnumWindows` + `SetForegroundWindow`) for instant `<15 ms` app switching, plus optional precision grounding / zoom refinement (`openskydive/grounding.py`).
- **Continuous Free-Speech Voice & Instant Interruption (`openskydive/gateway/streaming_asr.py`, `stt.py`)**:
  - Local CPU **`sherpa-onnx` SenseVoice-Small (int8) + Silero VAD** (0 GPU VRAM, ~60–100 ms latency) with optional **Streaming Paraformer** or **faster-whisper** fallback.
  - Supports continuous listening, mid-task voice steering, instant voice emergency stop (`停 / 停下 / 别动 / stop / cancel`), and voice safety confirmation (`发送 / 确认 / 好的 / yes` or `取消 / 不要 / no`).
- **L0 Bypass + SGLang / vLLM / Cloud VLM Gateway (`openskydive/local_commands.py`, `gateway/`)**:
  - **L0 zero-screenshot local command bypass**: high-frequency app launches, window focus, scrolling, and shortcuts execute in `<50 ms` with 0 VLM calls.
  - **SGLang RadixAttention adapter (`sglang_realtime.py`)**: supports **Qwen3-VL** (`norm1000` + XGrammar `json_schema` + 1–4 batched actions + text-only multi-turn memory + repeat-loop/unchanged-screen guard), **UI-TARS-1.5** native parser, and **Compact DSL** models.
  - Also supports local **vLLM** (`local_realtime.py`), **OpenAI / OpenAI-compatible**, **Anthropic**, **Google Gemini**, and native duplex **Gemini Live / OpenAI Realtime** routes.
- **Always-On Safety, Guide Mode & Takeover Protection (`safety.py`, `monitor.py`, `agent.py`)**:
  - Two-tier safety (fast deterministic classifier + optional reasoning monitor), interactive approval modals, **Guide Mode** (read-only visual annotations without mutating desktop state), foreground focus guard, global `Esc Esc` stop, and low-level `WH_MOUSE_LL` physical mouse takeover pause.
- **Zero-Permission Virtual Demo & Omni-VLA Training (`backends/virtual.py`, `training/`)**:
  - Built-in 5-app virtual desktop (`openskydive demo`) and benchmark (`openskydive bench`) requiring zero OS permissions or API keys.
  - Reproducible trajectory recording, distillation, LoRA/QLoRA, and GRPO training pipeline in `training/`.

## Quick Start

### 1. Install

```bash
git clone https://github.com/wr-web/openskydive
cd openskydive
python -m pip install -e .
```

Optional extras for Windows local desktop + voice:

```bash
# Fast Windows DXGI 4K capture + local CPU streaming ASR (SenseVoice-Small / Paraformer + Silero VAD)
python -m pip install -e ".[asr]" dxcam
```

### 2. Try the Zero-Permission Virtual Demo

No API key or screen permissions needed:

```bash
python -m openskydive demo
# Opens browser console at http://127.0.0.1:9998
```

### Try local streaming vision or connect an existing model

The [local Qwen3.5 GPU gateway](docs/QWEN_STREAM.md) supports continuous
frame intake, visual token injection and bounded action decoding. It can
run on a separate machine from the client. For OpenAI-compatible servers,
Anthropic or Gemini, see [connection setup](QUICKSTART.md#choose-a-model-connection).
Try an [isolated browser](QUICKSTART.md#run-a-model-in-an-isolated-browser)
before enabling real desktop input.

### 3. Run on Your Real Desktop

#### Option A: Local GPU (SGLang + Qwen3-VL / UI-TARS) + Gateway + Electron Floating HUD *(Recommended for local privacy & low latency)*

1. **Start SGLang model server** (e.g. inside WSL2 / Linux with a 12 GB+ GPU):
   ```bash
   SGLANG_HOST=127.0.0.1 SGLANG_PORT=30000 SGLANG_MEM_FRACTION=0.72 SGLANG_CONTEXT_LEN=8192 \
     bash training/serve_l2_sglang.sh /path/to/Qwen3-VL-4B-Instruct-FP8
   ```
   *(For `UI-TARS-1.5-7B-AWQ`, pass its directory and set `--sglang-format ui-tars` below.)*

2. **Start the OpenSkydive Inference Gateway** (serves VLM routing + local CPU SenseVoice-Small/Silero VAD ASR):
   ```bash
   openskydive gateway --host 127.0.0.1 --port 9999 \
     --provider sglang --base-url http://127.0.0.1:30000/v1 \
     --model local-omni --sglang-format json \
     --sglang-coord-space norm1000 --sglang-max-tokens 128 --preload
   ```
   For high-precision clicks with the same SGLang Qwen3-VL server, set Settings
   `grounder_base_url` to the same `/v1` endpoint, `grounder_model` to the served
   model name, and `grounder_zoom_crop=true`; see
   [docs/BASELINE_OPTIMIZATIONS.md](docs/BASELINE_OPTIMIZATIONS.md).

3. **Launch the Electron Desktop HUD** (auto-spawns the local daemon on `127.0.0.1:9998`):
   ```bash
   cd desktop
   npm install
   npm run build:web
   npm start
   ```
   Open **Settings**, point **Gateway URL** to `127.0.0.1:9999`, and press **`Ctrl+Shift+V`** to start continuous free-speech control.

#### Option B: Direct Cloud API (OpenAI / Anthropic / Gemini / OpenAI-compatible)

```bash
export OPENAI_API_KEY=sk-...          # or ANTHROPIC_API_KEY / GEMINI_API_KEY
python -m openskydive serve           # real desktop daemon + web console (http://127.0.0.1:9998)
python -m openskydive doctor          # verify capture, input, permissions, and provider
```

## CLI Reference

```bash
openskydive demo                                  # virtual desktop console (no API key)
openskydive serve                                 # real desktop daemon + web console
openskydive gateway --port 9999 --provider ...    # inference + streaming ASR gateway
openskydive run "Write a note: hi" --demo --yes   # headless single-task run
openskydive bench --out benchmarks/latest.json    # virtual desktop benchmark
openskydive doctor [--demo]                       # environment diagnostics
openskydive version
```

## Project Layout

```text
openskydive/
  desktop/                      Electron floating orb HUD, click-through overlay & settings (React/Vite/TS)
  openskydive/
    agent.py                    AgentEngine: gateway/provider loop, L0 bypass, takeover/focus guards, safety
    local_commands.py           L0 zero-screenshot deterministic command & app/window fast-path
    actions.py                  Action schema & tolerant JSON parser
    grounding.py                Anchor & optional zoom-crop coordinate refinement
    safety.py / monitor.py      Two-tier safety classifier, Guide mode downgrade & reasoning monitor
    streaming.py                Tile-diff screen monitor, keyframe ring & UI readiness watcher
    server.py                   Local daemon HTTP/WS server + /ws/audio gateway proxy
    store.py                    SQLite (WAL) audit log, sessions, memories & token accounting
    backends/                   RealRuntime (DXGI/mss + Win32 SendInput/EnumWindows), VirtualDesktop, Overlay
    client/                     GatewayClient (openskydive.gateway.v1 WS uplink/downlink)
    gateway/                    GatewayServer, SGLangRealtimeAdapter, LocalVllmRealtimeAdapter,
                                OpenAI/Gemini native duplex adapters, sherpa-onnx streaming ASR & Whisper STT
    protocol/                   openskydive.vision.v1, actions.v2, gateway.v1 wire contracts
    providers/                  OpenAI-compatible, Anthropic, Gemini, Mock & SSE streaming
    web/                        Built-in zero-build browser debug console
  training/                     Virtual/VideoCUA/GroundCUA importers, distillation, LoRA/QLoRA, GRPO & serving scripts
  docs/                         Architecture, safety, full-duplex, latency tiers, training & teardown docs
  tests/                        pytest unit & end-to-end integration suite
```

## Documentation

- Architecture & wire protocol: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/FULL_DUPLEX.md](docs/FULL_DUPLEX.md)
- Safety & threat model: [docs/SAFETY.md](docs/SAFETY.md)
- Latency tiers & local serving: [docs/LATENCY_AND_TIERS.md](docs/LATENCY_AND_TIERS.md)
- Omni-VLA training, datasets & v3 experiments: [docs/OMNI_TRAINING.md](docs/OMNI_TRAINING.md) · [docs/TRAINING_PLAN.md](docs/TRAINING_PLAN.md) · [docs/V3_EXPERIMENTS.md](docs/V3_EXPERIMENTS.md) · [docs/DATASETS_AND_MODELS.md](docs/DATASETS_AND_MODELS.md)
- Skydive static teardown reference: [docs/REVERSE_ENGINEERING.md](docs/REVERSE_ENGINEERING.md)
- 60-second quickstart: [QUICKSTART.md](QUICKSTART.md)

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest
npm --prefix desktop run typecheck
npm --prefix desktop run build:web
```

## Current Limitations

- **OS depth**: Windows is first-class (DXGI capture, `SendInput`, `WH_MOUSE_LL` takeover hook, `EnumWindows` window focus); macOS and Linux real-desktop backends remain best-effort. Windows UIA accessibility-tree actions are not yet integrated.
- **Media transport**: Local WebSocket JPEG + 16 kHz PCM16 streaming (low latency on LAN/localhost); WebRTC H.264/Opus is planned for WAN remote desktop use.
- **Small local VLM ceiling**: 4B–7B local VLMs excel at single/short-horizon visual tasks with L0 bypass and batching, but complex multi-window workflows still benefit from stronger cloud planners or a Planner + Grounder split.

## License

[Apache-2.0](LICENSE). Contributions welcome — open an issue or PR.
