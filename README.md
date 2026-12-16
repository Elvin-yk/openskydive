![OpenSkydive — real-time computer use for your desktop, open and inspectable](assets/readme/hero.svg)

[![CI](https://github.com/wr-web/openskydive/actions/workflows/ci.yml/badge.svg?branch=main&style=flat-square)](https://github.com/wr-web/openskydive/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-52C41A?style=flat-square&logo=apache&logoColor=white)](LICENSE) [![Python](https://img.shields.io/badge/python-3.10%2B-1677FF?style=flat-square&logo=python&logoColor=white)](pyproject.toml) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Omni%203B%20LoRA%20v2-722ED1?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/rui232/openskydive-omni-3b-lora-v2) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Grounding%20Head%20524K-722ED1?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/rui232/openskydive-grounding-head-v5-524k) [![GitHub stars](https://img.shields.io/github/stars/wr-web/openskydive?style=flat-square&logo=github&color=1677FF)](https://github.com/wr-web/openskydive/stargazers)

> Independent open-source project inspired by OpenAI's Skydive. Not affiliated with, endorsed by, or sponsored by OpenAI.

[Quick start](#quick-start) · [Floating orb](#run-the-floating-orb) · [Real desktop & local GPU](#real-desktop--local-gpu) · [How it works](#how-it-works) · [Models & training](#models--training) · [CLI](#cli-reference) · [Documentation](#documentation) · [中文验证](#中文快速验证)

## Overview

OpenSkydive is an **open, inspectable real-time computer-use agent** for your desktop. Stream your screen, speak or type a task, and watch an AI operate your computer — while every proposed action is validated locally and sensitive steps pause for your approval.

One control loop runs on a simulated desktop, an isolated browser page, or your own screen. Bring a local GPU worker, a team inference gateway, or a vision API.

| Principle | What it means in practice |
| --- | --- |
| **Real-time, not turn-based** | A 1–30 fps screen stream feeds tile-diff change detection, keyframes and an action stream. Validated actions can execute while the model is still generating later steps. |
| **Safe by construction** | A fast deterministic tier-1 classifier checks every action before OS input. An optional tier-2 reasoning monitor can escalate — never relax — a decision. Sensitive actions wait for human approval. |
| **Interruptible by design** | Stop with a shortcut or double `Esc`, steer mid-task with a new instruction or voice input, or take over the mouse at any moment. |
| **Open at every layer** | Client, gateway, wire protocols, virtual desktop, training pipeline and published model weights are all inspectable and reproducible. |

## Demo

![OpenSkydive 2048 end-to-end recording: an isolated Chrome window on the left plays 2048 while the gateway streams one key command per step on the right](assets/demo-2048.gif)

*A real screen recording: the 3B compact policy plays 2048 in an isolated Chrome window (left) while the gateway logs one model-issued key command per step (right).*

**Scope of this demo.** The policy model is the only decision maker. Each step it receives the current frame and replies with exactly one command — `key left`, `key right`, `key up` or `key down` — and the client sends that key through the normal safety path while the next frame streams in. The setup is deliberately narrowed to isolate the loop: Playwright opens headed Chrome directly on `play2048.co`; requests outside that origin, popups and external links are blocked; scrollbars are hidden, the page is zoomed to 1.35× and prompts are auto-dismissed. With only four legal commands and no cursor or icon grounding, the policy runs for 60 steps; its sequence is still fairly periodic (up / left / down / right loops) rather than a strong strategy. This proves that the **real-time loop + gateway + model-driven action streaming** works end to end — not general desktop capability.

[Watch the full-quality MP4](assets/demo-2048.mp4) · [Virtual desktop approval demo](assets/demo.gif) · [Star-the-repo demo](assets/demo-star.gif) · [Virtual desktop screenshot](assets/screenshot-demo.png)

## Quick start

**Prerequisites:** Python 3.10+, Node.js LTS for the floating orb, and a shell with your Python environment activated. The desktop client also finds a `.venv` at the repository root.

```bash
git clone https://github.com/wr-web/openskydive.git
cd openskydive
python -m pip install -e .
```

| Optional extra | Install | Adds |
| --- | --- | --- |
| Development | `python -m pip install -e ".[dev]"` | `pytest` and `numpy` for the test suite |
| Browser runtime | `python -m pip install -e ".[browser]"` | Playwright driver for isolated browser sessions |
| Streaming ASR | `python -m pip install -e ".[asr]"` | Local CPU SenseVoice / Paraformer + Silero VAD |
| Qwen stream | `python -m pip install -e ".[qwen-stream]"` | PyTorch / Transformers worker for `qwen-stream` |
| Fast Windows capture | `python -m pip install dxcam` | Optional DXGI 4K capture backend |

### Try it with no API key and no permissions

**A. Floating orb on the virtual desktop**

```bash
npm --prefix desktop ci
npm --prefix desktop run start:demo
```

Enter `Write a note: hello` in the orb and press Enter. Click **画面** to inspect the simulated screen. The demo uses a scripted planner and needs no API key. Quit from the tray before switching targets; hiding the orb leaves its service running.

**B. Browser console**

```bash
python -m openskydive demo
# Open http://127.0.0.1:9998
```

Launches a 1280×800 virtual desktop with Notes, Files, Messages, Photos and a Browser. Built-in tasks exercise the full loop: **⭐ Star wr-web/openskydive on GitHub** (opens Browser, pauses for approval, then clicks Star), **Write a note**, **Send a message** (approval before Send), **Delete a file** (approval before permanent deletion) and **Annotate the photo**. You get the live screen stream, streaming action loop, two-tier safety decisions, approval modal, timeline and SQLite audit trail — all locally.

> [!TIP]
> Ready for a real model? Continue to [Run the floating orb](#run-the-floating-orb) to choose a connection, or [Real desktop & local GPU](#real-desktop--local-gpu) for the full local stack.

## Run the floating orb

The Electron client is a thin HUD: floating command orb, click-through annotation overlay, settings window and capture protection. It talks to a local Python daemon, which in turn speaks `openskydive.gateway.v1` to an inference gateway. Both sides start together with the commands below, run from the repository root.

### Run modes

| Command | Screen | Decision maker |
| --- | --- | --- |
| `npm --prefix desktop run start:demo` | Simulated apps | Offline script for checking the interface |
| `npm --prefix desktop run start:virtual` | Simulated apps | Your chosen vision model, pixel-only planning enabled |
| `npm --prefix desktop run start:vision` | Your computer | Your chosen vision model, pixel-only planning enabled |
| `npm --prefix desktop run start:remote` | Your computer, shareable orb | Saved settings, including optional local shortcuts |
| `npm --prefix desktop run start:remote:vision` | Your computer, shareable orb | Saved settings, pixel-only planning |
| `npm --prefix desktop start` | Your computer | Saved settings, including optional local shortcuts |

`start:demo` uses a scripted planner — do not use it to measure model accuracy. The orb opens in the lower-right corner of the primary display without taking keyboard focus. If you switch monitors, right-click the tray icon and choose **将悬浮球移回主屏右下角**.

### Connect a model

Open **Settings → 网关与模型**. Finish or stop a task before switching providers.

| Connection | Where to configure | What to supply |
| --- | --- | --- |
| OpenAI-compatible | **Direct API → OpenAI-compatible** | Vision model ID and an optional custom `/v1` base URL |
| Claude | **Direct API → Anthropic** | Anthropic key and Messages model ID |
| Gemini | **Direct API → Google Gemini** | Gemini key and model ID |
| OpenSkydive gateway | **Gateway** | Gateway URL (for example `127.0.0.1:8780`), optional token and profile |
| Codex CLI (ChatGPT) | **Direct API → Codex CLI (ChatGPT)** | Optional image-capable model ID; see below |

- Use **Direct API** for a single vision model, or **OpenSkydive gateway** for a shared inference service. An arbitrary OpenAI-compatible HTTP endpoint (vLLM, SGLang, Ollama, LM Studio, OpenRouter, …) belongs in Direct API.
- **Test & list models** queries the provider's model list without sending a screenshot. Check that the chosen model accepts images and supports the action format. Some proxies disable model discovery, so you can enter the ID manually. Gateway **Test** checks the connection and handshake. A successful model list request only confirms connectivity.
- **Realtime** profiles enable continuous observation on a compatible gateway; for a step adapter use **Auto** or **Step**. Native vendor realtime requires the vendor endpoint or an explicit WebSocket URL.
- A gateway runs its own adapters and holds model credentials — the orb only needs the gateway URL. Local inference also needs a [separate GPU process](docs/QWEN_STREAM.md). The demo discards connection changes on exit.
- Changing a provider or base URL drops its saved key. For custom servers, set a separate key or name an environment variable with `--api-key-env MY_SERVER_KEY`. The default cloud key is only read for its default endpoint. Configure a separate transcription key for a separate STT address.

> [!WARNING]
> Normal console settings are saved in the local config file (`~/.openskydive/config.json`), including any keys you paste. Prefer environment variables for secrets. Use HTTPS or WSS outside your machine.

### Use a signed-in Codex CLI

Install a recent [Codex CLI](https://developers.openai.com/codex/cli/) on the client machine, run `codex login` with ChatGPT, and check `codex login status` in the environment that starts OpenSkydive. Try a task on synthetic pixels first:

```bash
python -m openskydive run "Open Notes and type hello" --virtual --vision-only --provider codex
```

In the orb, select **网关与模型 → 直连模型 → Codex CLI (ChatGPT)**. Leave the model ID empty for the CLI default, or specify an image-capable model available to your account. Saving a provider switch clears the previous direct HTTP key. Text tasks only; Codex is unavailable as a shared gateway.

The orb keeps a local [Codex App Server](https://developers.openai.com/codex/app-server/) running over private stdio. Each task gets a read-only, ephemeral thread that can reuse up to 12 observations before rotating. OpenSkydive sends images in memory.

> [!IMPORTANT]
> The CLI sends your task, context and screenshots to the cloud using your ChatGPT account. Starting the orb alone sends no screen to Codex.

With action streaming enabled, OpenSkydive can act on a complete, validated step from the final answer while the model generates later steps. Each step still goes through your local safety policy. A shortcut and typing can share a turn; a failed input drops the rest of the batch. The planner needs a fresh screen after an app launch and before confirming success following input. Pixel-only mode keeps one action per observation. If a stream breaks, check the screen before retrying, because earlier steps may already have run.

To try **GPT-6.3 Astra Fast**, enable **请求 Fast 加速** with a blank model ID, or pass `--codex-fast`. Fast is opt-in and [typically uses twice the credits of Standard](https://learn.chatgpt.com/docs/pricing?codex-pricing-speed=fast) for this model, depending on your plan. If Fast is unavailable for your account or model, disable it or pass `--no-codex-fast`.

```bash
python -m openskydive run "Open Notes and type hello" --virtual --vision-only --provider codex --codex-fast
```

### Controls and privacy

| Shortcut | Action |
| --- | --- |
| `Ctrl/Cmd + Shift + Space` | Toggle text input; submit another instruction mid-task to steer |
| `Ctrl/Cmd + Shift + V` | Start or stop continuous free-speech control (requires streaming ASR) |
| `Ctrl/Cmd + Shift + X` | Emergency stop |
| `Esc` twice | Emergency stop |

Before testing your real desktop, choose **Guide** for visual suggestions or **Strict** to review clicks, typing and keys. A remote model receives your screenshots and task. Close private windows first. Typed credentials and session history can persist on disk.

In a remote session, quit the existing tray app and use `start:remote` if the orb is invisible. This exposes task text and approvals to screen capture, including your vision model — keep private information out of the orb. The settings window keeps its separate capture protection where the OS supports it.

### Verify a model before using your real desktop

1. Quit the demo from the tray, then run `npm --prefix desktop run start:virtual`. Open the orb, click the gear, configure an image-capable model or gateway, and save.
2. Confirm the status bar shows **模拟桌面 · 纯视觉** (virtual desktop · pixel-only). Click **画面** to watch execution. Try `Open Notes`, then `Open Files and select expenses.csv`.
3. Check that the agent clicks the right target, stops after the action and does not type anything extra. Small models may miss, misclick or stop early.
4. Quit from the tray and run `npm --prefix desktop run start:vision` for your real desktop. Screenshots go to the configured inference service; close private windows first and choose **Guide** or **Strict**.

Pixel-only mode (`--vision-only` / 纯视觉) disables system launch APIs, control labels, simulator metadata and local fast commands, while keeping focus protection and local safety checks. Use it to measure visual planning on its own; turn it off to test local shortcut execution. The `start:remote:vision` variant reuses saved settings with a shareable orb.

## Real desktop & local GPU

### Option A — Local GPU stack

Recommended for local privacy and low latency.

**1. Start the model server** (SGLang, in WSL2 or Linux, 12 GB+ GPU):

```bash
SGLANG_HOST=127.0.0.1 SGLANG_PORT=30000 SGLANG_MEM_FRACTION=0.72 SGLANG_CONTEXT_LEN=8192 \
  bash training/serve_l2_sglang.sh /path/to/Qwen3-VL-4B-Instruct-FP8
```

For `UI-TARS-1.5-7B-AWQ`, pass its directory and set `--sglang-format ui-tars` in the next step.

**2. Start the OpenSkydive inference gateway** (VLM routing + local CPU streaming ASR):

```bash
openskydive gateway --host 127.0.0.1 --port 9999 \
  --provider sglang --base-url http://127.0.0.1:30000/v1 \
  --model local-omni --sglang-format json \
  --sglang-coord-space norm1000 --sglang-max-tokens 128 --preload
```

For high-precision clicks with the same SGLang Qwen3-VL server, set Settings `grounder_base_url` to the same `/v1` endpoint, `grounder_model` to the served model name, and `grounder_zoom_crop=true`. See [docs/BASELINE_OPTIMIZATIONS.md](docs/BASELINE_OPTIMIZATIONS.md).

**3. Launch the Electron desktop HUD** (auto-spawns the local daemon on `127.0.0.1:9998`):

```bash
npm --prefix desktop ci
npm --prefix desktop run start
```

Open **Settings**, point **Gateway URL** to `127.0.0.1:9999`, and press `Ctrl+Shift+V` to start continuous free-speech control.

#### Screen-only local worker (`qwen-stream`)

An experimental adapter runs a local Qwen3.5 or Holo-3.1 checkpoint with visual token injection, bounded action decoding and optional CUDA graph replay. Install `.[qwen-stream]` with a CUDA PyTorch build, then:

```bash
python -m openskydive gateway --provider qwen-stream --model /path/to/local/checkpoint --preload --no-stt
```

Use a full API or SGLang planner for free-form writing, complex gestures or long multi-application tasks. Details: [docs/QWEN_STREAM.md](docs/QWEN_STREAM.md).

#### Local L2 policy (≤ 500 ms target)

The compact L2 path merges a Qwen2.5-Omni LoRA adapter into a thinker-only fp16 model and serves it with vLLM (WSL2 / Linux required for CUDA vLLM). On an RTX 5060 Ti 16 GB this measured **242.8 ms average / 220.6 ms p50** per step with **18/24** virtual-desktop exact matches. Scripts and settings: [training/serve_l2_vllm.sh](training/serve_l2_vllm.sh) and [docs/LATENCY_AND_TIERS.md](docs/LATENCY_AND_TIERS.md).

### Option B — Direct cloud API

```bash
export OPENAI_API_KEY=sk-...          # or ANTHROPIC_API_KEY / GEMINI_API_KEY
python -m openskydive serve           # real desktop daemon + web console at http://127.0.0.1:9998
python -m openskydive doctor          # verify capture, input, permissions and provider
```

This path runs without the Electron orb. Any OpenAI-compatible vision endpoint works via **Settings → Base URL**; Anthropic and Google Gemini have native adapters too. macOS uses `screencapture` + `cliclick`/`osascript` (grant Screen Recording and Accessibility); Linux uses X11 with `grim`/`scrot` + `xdotool`.

### Compare the same model across screens

Start a gateway, then use one of these from the repository root. Stop the previous console before starting the next one.

```bash
python -m openskydive serve --virtual --vision-only --gateway-url 127.0.0.1:8780 --realtime --max-steps 10
python -m pip install -e ".[browser]"
python -m openskydive serve --browser https://example.org --vision-only --gateway-url 127.0.0.1:8780 --realtime --max-steps 10
```

The isolated page uses a fresh browser profile and stays on the initial origin. It needs a local Edge, Chrome or Chromium installation (or run `python -m playwright install chromium`). `--vision-only` sends screenshots, the task, user preferences and action history with delivery status; the client removes hidden window state, UI element boxes and descriptive execution receipts from the planner's input. Each input requires a new observation before the next decision. Local safety checks still run; the independent `--policy` setting controls confirmation.

## How it works

![OpenSkydive architecture: desktop client, inference gateway, models, and the five-step task loop](assets/readme/architecture.svg)

The **desktop client** owns capture, OS input and the final safety decision. The **inference gateway** turns one WebSocket contract (`openskydive.gateway.v1`) into model requests. Both can run in one process for local demos, or be split across machines.

### Task loop

1. **Capture** — frames stream at 1–30 fps; a 64×40 signature diff finds local changes, keyframes and UI-ready state in about 1–3 ms.
2. **Observe** — the planner receives the current frame, the previous frame (optional), the task, recent actions, corrections and saved memories.
3. **Plan** — three latency tiers route the step: **L1** reflex gate always on, **L2** local light policy (≤ 500 ms target), **L3** external frontier model for complex or long-horizon work.
4. **Validate** — every action is schema-checked, then passed through two-tier safety. **Tier 1** is deterministic; optional **Tier 2** is a reasoning monitor that can escalate a decision but never relax it. Sensitive actions pause for approval.
5. **Act** — validated actions execute through OS input while the stream continues, then the loop observes the result. Sessions, events, memories and token usage are written to SQLite (WAL); screen frames and audio are not stored on disk by default.

### Capability map

| Area | Highlights |
| --- | --- |
| **Desktop HUD** | Always-on-top floating orb, click-through annotation overlay, standalone settings window and capture-protected windows. Gateway mode needs only a Gateway URL — no client-side API keys. |
| **Capture & input** | Windows is first-class: DXGI capture (optional `dxcam`), `mss` and Pillow fallbacks, and Win32 `SendInput` for clicks, double-clicks, dragging, scrolling, keyboard input and app launch, plus focus/takeover guards and a `WH_MOUSE_LL` takeover hook. macOS and Linux real-desktop backends are best-effort. |
| **Streaming & voice** | The local Qwen3.5 worker accepts new frames while actions run, reuses identical image embeddings and replays bounded CUDA graphs. Optional streaming ASR lets voice interrupt an active task. |
| **Safety** | Deterministic tier-1 classifier, optional escalate-only tier-2 reasoning monitor, Guide vs Strict policies, `Esc`×2 / shortcut stop, mouse-takeover pause, approval modal and SQLite audit log. |
| **Protocols** | `openskydive.vision.v1` screen stream, `norm1000` action primitives (`actions.v2`) and `openskydive.gateway.v1` — a model-agnostic inference gateway over one client WebSocket. |
| **Evaluation** | Deterministic virtual desktop (Notes, Files, Messages, Photos, Browser), isolated browser runtime, scripted mock planner, benchmark harness and opt-in trajectory recording. |

## Models & training

OpenSkydive is also an open research stack for **omni-VLA action models** and **GUI grounding**: dataset curation, teacher distillation, LoRA/QLoRA, verifiable RL and reproducible evaluation.

### Published artifacts

| Artifact | What it is | Link |
| --- | --- | --- |
| **Omni 3B LoRA v2** | Qwen2.5-Omni-3B thinker LoRA on the virtual v2 dataset; 23/24 next-action exact and 7/8 rollout in evaluation | [rui232/openskydive-omni-3b-lora-v2](https://huggingface.co/rui232/openskydive-omni-3b-lora-v2) |
| **Omni 3B compact v2** | Compact-DSL L2 adapter served through vLLM; 18/24 virtual exact at 220 ms median | [rui232/openskydive-omni-3b-compact-v2-lora](https://huggingface.co/rui232/openskydive-omni-3b-compact-v2-lora) |
| **Omni 7B QLoRA** | 4-bit NF4 QLoRA on mixed VideoCUA + virtual data (early 1-epoch baseline) | [rui232/openskydive-omni-7b-qlora](https://huggingface.co/rui232/openskydive-omni-7b-qlora) |
| **Grounding Head v5 · 524K** | Intra-cell continuous-offset head over a frozen 3B thinker; the 4-head ensemble reaches **58/120 (48.3%)** bbox and **50/120 (41.7%)** center≤24 on stratified GroundCUA | [rui232/openskydive-grounding-head-v5-524k](https://huggingface.co/rui232/openskydive-grounding-head-v5-524k) · checkpoint in [training/results](training/results) |
| **Holo-3.1 locator (external)** | Zero-shot GUI grounding through `HoloLocator`; Holo-3.1-4B reaches **93/120 (77.5%)** bbox on strat120, 0.8B reaches 76/120 at 270 ms p50 | [Hcompany/Holo-3.1-4B](https://huggingface.co/Hcompany/Holo-3.1-4B) |

### Research snapshots

Measured on an RTX 5060 Ti 16 GB unless noted. The **strat120** benchmark uses 120 instructions over 24 unseen screenshots from 12 desktop platforms.

| Result | Accuracy | Latency | Notes |
| --- | ---: | ---: | --- |
| Compact L2 v2 (vLLM, 65K px) | 18/24 virtual exact | 220.6 ms p50 / 242.8 ms avg | Local action policy, ≤ 500 ms budget met |
| Grounding Head v5 524K + 4-head ensemble | 58/120 bbox (48.3%) · 50/120 center≤24 | 430.5 ms avg / 417.2 ms p50 | Strict bbox 46/120, median error 29.6 px, 8.37 GB peak VRAM |
| Grounding Head v5 524K single head | 51/120 bbox (42.5%) cached · 49/120 live | 421.2 ms avg | 262K single-head baseline was 38/120 |
| Holo-3.1-4B zero-shot, 1M px | 93/120 bbox (77.5%) · 88/120 strict | 775 ms p50 / 853 ms p95 | 87/120 center≤24, 8.4 px median |
| Holo-3.1-0.8B zero-shot, 1M px | 76/120 bbox (63.3%) · 73/120 strict | 270 ms p50 / 305 ms p95 | 67/120 center≤24, 14.3 px median |
| Whisper-small ASR + Holo-3.1-4B | 85/120 bbox (70.8%) | ≈ 850 ms component estimate | Voice → grounding pipeline; 4B graph 775 ms + ASR 75 ms |

These are research previews, not production guarantees. Grounding accuracy is still below what unattended operation needs; see [Current limitations](#current-limitations).

### Training pipeline

- **Data** — importers for VideoCUA, GroundCUA (87 platforms), AgentNet, ProCUA and ScreenSpot; a deterministic synthetic UI generator; teacher distillation with self-consistency voting; quality gates, deduplication and task-level splits in `training/build_mix.py`.
- **Train** — staged plan in [docs/TRAINING_PLAN.md](docs/TRAINING_PLAN.md): mid-training → SFT → verifiable RL. `train_lora.py` supports `--stage midtrain|sft|rft` and reward weighting; `train_grpo.py` implements DeepSeek-style GRPO with adaptive task sampling and dense stage rewards; `train_monitor.py` alerts on low variance, KL spikes, non-finite gradients and VRAM pressure.
- **Evaluate** — `eval_real_l2.py` (bbox/center/exact), `eval_grounding_head_live.py`, `eval_holo.py` and a 40-task verifiable desktop RL environment in `training/rl_env.py`.
- **Serve** — merged fp16 export scripts plus `serve_l2_vllm.sh` and `serve_l2_sglang.sh`. Full experiment log: [docs/V3_EXPERIMENTS.md](docs/V3_EXPERIMENTS.md).

## CLI reference

| Command | What it does |
| --- | --- |
| `openskydive demo` | Virtual desktop console with scripted planner (no API key) |
| `openskydive serve` | Real desktop daemon + web console; also supports `--virtual`, `--browser <url>`, `--gateway-url` and `--realtime` |
| `openskydive gateway --port 8780 --provider ...` | Standalone inference + streaming ASR gateway |
| `openskydive run "Write a note: hi" --demo --yes` | Headless single-task run; add `--json` for structured output |
| `openskydive bench --out benchmarks/latest.json` | Virtual desktop benchmark and latency report |
| `openskydive doctor [--demo]` | Environment, capture, permission and provider diagnostics |
| `openskydive daemon --demo --embedded-gateway` | Local client daemon for the Electron HUD |
| `openskydive version` | Print the installed version |

## Project layout

```text
openskydive/
  desktop/                      Electron floating orb HUD, click-through overlay & settings (React / Vite / TS)
  openskydive/
    agent.py                    AgentEngine: provider loop, L0 bypass, takeover/focus guards, safety
    local_commands.py           L0 deterministic command & app/window fast path
    actions.py                  Action schema & tolerant JSON parser
    grounding.py                Anchor & optional zoom-crop coordinate refinement
    grounding_head.py           GroundingHead v1–V5 + shared-backbone ensemble
    holo_grounding.py           Holo-3.1 locator integration
    safety.py / monitor.py      Two-tier safety classifier, Guide downgrade & reasoning monitor
    streaming.py                Tile-diff screen monitor, keyframe ring & UI readiness watcher
    tiers.py / compact.py       L1/L2/L3 routing & compact action DSL
    server.py / store.py        Local daemon HTTP/WS server; SQLite (WAL) audit log & sessions
    backends/                   RealRuntime, VirtualRuntime, BrowserRuntime and overlay
    client/                     GatewayClient (openskydive.gateway.v1 WS uplink/downlink)
    gateway/                    GatewayServer, SGLang / vLLM / native realtime adapters, streaming ASR
    protocol/                   openskydive.vision.v1, actions.v2, gateway.v1 wire contracts
    providers/                  OpenAI-compatible, Anthropic, Gemini, Codex, Mock & grounding head
    web/                        Built-in zero-build browser debug console
  training/                     Dataset importers, distillation, LoRA/QLoRA, GRPO, eval & serving scripts
  assets/                       Demo recordings, screenshots and README artwork
  docs/                         Architecture, safety, duplex, latency, training & teardown docs
  tests/                        pytest unit & end-to-end integration suite
```

## Documentation

| Document | Covers |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Components, wire protocol and data flow |
| [docs/SAFETY.md](docs/SAFETY.md) | Safety model, tier-1/tier-2 rules, approval flow, privacy |
| [docs/FULL_DUPLEX.md](docs/FULL_DUPLEX.md) | Full-duplex gateway, audio path, interruption semantics |
| [docs/LATENCY_AND_TIERS.md](docs/LATENCY_AND_TIERS.md) | L1/L2/L3 routing, 500 ms budget and local serving |
| [docs/QWEN_STREAM.md](docs/QWEN_STREAM.md) | Local Qwen / Holo screen-only visual gateway |
| [docs/BASELINE_OPTIMIZATIONS.md](docs/BASELINE_OPTIMIZATIONS.md) | SGLang + Qwen3-VL + SenseVoice baseline |
| [docs/OMNI_TRAINING.md](docs/OMNI_TRAINING.md) | Omni-VLA data strategy and LoRA/QLoRA experiments |
| [docs/TRAINING_PLAN.md](docs/TRAINING_PLAN.md) | Staged post-training plan: mid-training → SFT → RL |
| [docs/V3_EXPERIMENTS.md](docs/V3_EXPERIMENTS.md) | v3 real-data, GroundingHead, Holo-3.1 and audio experiments |
| [docs/DATASETS_AND_MODELS.md](docs/DATASETS_AND_MODELS.md) | Dataset and model catalog |
| [docs/REVERSE_ENGINEERING.md](docs/REVERSE_ENGINEERING.md) | Static teardown of OpenAI Skydive |
| [QUICKSTART.md](QUICKSTART.md) | 60-second tour, connection setup and isolated browser |
| [training/README.md](training/README.md) | Training, evaluation and serving commands |

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest
npm --prefix desktop run typecheck
npm --prefix desktop run build:web
```

## Current limitations

- **OS depth.** Windows is first-class (DXGI capture, `SendInput`, `WH_MOUSE_LL` takeover hook, `EnumWindows` window focus); macOS and Linux real-desktop backends are best-effort. Windows UIA accessibility-tree actions are not yet integrated.
- **Media transport.** Local streaming uses WebSocket JPEG frames + 16 kHz PCM16 audio, which is low-latency on localhost/LAN. WebRTC H.264/Opus is planned for WAN remote-desktop use.
- **Completion checks.** Delivering an input to a window does not guarantee the intended goal. Measure the final screen, extra actions and stop behavior separately. Use a small step limit and supervise new models.
- **Model accuracy.** Grounding and local action policies are research previews. The best Grounding Head ensemble scores 48.3% bbox on strat120, and the local L2 policy matches 18/24 virtual tasks. Verify on your own screens before unattended use, and prefer a frontier model or gateway for long or high-stakes tasks.

## 中文快速验证

**环境**：Python 3.10+、Node.js LTS，并在已激活的 Python 环境中运行。

```bash
git clone https://github.com/wr-web/openskydive.git
cd openskydive
python -m pip install -e .
npm --prefix desktop ci
npm --prefix desktop run start:demo   # 悬浮球演示（零密钥）
# 或：python -m openskydive demo     # 浏览器控制台 http://127.0.0.1:9998
```

1. 接入模型时建议运行 `npm --prefix desktop run start:virtual`。打开悬浮球，点击齿轮，在「网关与模型」中配置支持图像的模型或推理网关；状态栏显示「模拟桌面 · 纯视觉」后，点「画面」观察执行。
2. 依次尝试 `Open Notes` 和 `Open Files and select expenses.csv`，检查是否点对目标、操作后是否停下，以及有没有多余输入。小模型仍可能漏点、点错或提前结束；`start:demo` 使用内置脚本，不能用来衡量模型正确率。
3. 从托盘退出客户端，再用 `npm --prefix desktop run start:vision` 测试真实桌面。画面会发给已配置的推理服务，请先关闭隐私窗口，并选择 **Guide**（只读指导）或 **Strict**（严格确认）。
4. 纯视觉模式关闭系统启动接口、控件标签和本地快指令，保留焦点保护和本机安全检查。远程桌面看不到悬浮球时，先退出旧版，再使用 `start:remote` 或 `start:remote:vision`；任务和确认提示对共享、录屏及模型截图可见，请勿输入隐私信息。
5. 本机已登录 Codex CLI 时，可在「网关与模型 → 直连模型」选择「Codex CLI (ChatGPT)」，模型 ID 可留空。只支持文字指令，任务、截图和上下文会发给云端并消耗当前账号额度。

## License

[Apache-2.0](LICENSE). Contributions welcome — open an issue or a pull request.
