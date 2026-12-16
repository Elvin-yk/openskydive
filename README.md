# OpenSkydive

**An open, inspectable real-time computer-use agent for your desktop.** Stream your screen, speak or type a task, and let a vision model operate the computer — while every proposed action is checked locally and sensitive steps wait for your approval.

[![CI](https://github.com/wr-web/openskydive/actions/workflows/ci.yml/badge.svg?branch=main&style=flat-square)](https://github.com/wr-web/openskydive/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-52C41A?style=flat-square&logo=apache&logoColor=white)](LICENSE) [![Python](https://img.shields.io/badge/python-3.10%2B-1677FF?style=flat-square&logo=python&logoColor=white)](pyproject.toml) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Omni%203B%20LoRA%20v2-722ED1?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/rui232/openskydive-omni-3b-lora-v2) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Grounding%20Head%20524K-722ED1?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/rui232/openskydive-grounding-head-v5-524k) [![GitHub stars](https://img.shields.io/github/stars/wr-web/openskydive?style=flat-square&logo=github&color=1677FF)](https://github.com/wr-web/openskydive/stargazers)

> [!NOTE]
> **Developer preview.** The control loop, gateway, safety path and training stack work end to end. The local 3B policy and grounding models are research previews and still fail on many unseen real interfaces — see [Status](#status) and [Current limitations](#current-limitations).

> Independent open-source project inspired by OpenAI's Skydive. Not affiliated with, endorsed by, or sponsored by OpenAI.

[Status](#status) · [Demo](#demo) · [Quick start](#quick-start) · [How it works](#how-it-works) · [Engineering](#engineering) · [Models & training](#models--training) · [CLI](#cli-reference) · [Docs](#documentation) · [中文验证](#中文快速验证)

## Status

| Area | Current state |
| --- | --- |
| **Control loop** | Works end to end on the virtual desktop, isolated browser and Windows desktop: live screen stream, streaming actions, approval gates, stop/takeover and SQLite audit trail. |
| **Local 3B policy** | Compact v2 matches **18/24** virtual next-action records at **220 ms p50** via vLLM, but only **2/32** unseen VideoCUA actions; closed-loop rollout is **4/8**. Not yet a general desktop agent. |
| **Grounding** | GroundingHead 524K 4-head ensemble: **58/120 (48.3%)** bbox and **50/120 (41.7%)** center≤24 on strat120. Holo-3.1-4B zero-shot: **93/120 (77.5%)** bbox at **775 ms p50**. |
| **Platforms** | Windows is first-class (DXGI capture, `SendInput`, global stop/takeover). macOS and Linux real-desktop paths are best-effort; no accessibility-tree actions yet. |
| **2048 demo** | 60 model-driven key steps under a narrowed four-command setup. It proves the real-time loop, not general computer-use capability. |

## Demo

![OpenSkydive 2048 end-to-end recording: an isolated Chrome window on the left plays 2048 while the gateway streams one key command per step on the right](assets/demo-2048.gif)

*A real screen recording. Left: the 3B compact policy plays 2048 in an isolated Chrome window. Right: the gateway logs one model-issued key command per step.*

**What it does and does not show.** The policy model is the only decision maker: each step it receives a frame and returns one command (`key left`, `key right`, `key up` or `key down`), which the client validates and executes while the next frame streams in. The setup is deliberately narrowed: Playwright opens headed Chrome directly on `play2048.co`; requests outside that origin, popups and external links are blocked; scrollbars are hidden, the page is zoomed to 1.35× and prompts are auto-dismissed. With four legal commands and no cursor or icon grounding, the policy runs for 60 steps with a fairly periodic up/left/down/right sequence. It proves the **real-time loop, gateway and model-driven key streaming** work end to end — not general desktop ability.

[Watch the full-quality MP4](assets/demo-2048.mp4)

### The built-in browser console

![OpenSkydive browser console during the scripted virtual-desktop demo](assets/screenshot-demo.png)

*Actual UI of the built-in browser console during the scripted virtual-desktop demo (`python -m openskydive demo`). This is separate from the 2048 model run above; see also the [approval modal](assets/screenshot-approval.png).*

## Quick start

**Prerequisites:** Python 3.10+, Node.js LTS for the floating orb, and a shell with your Python environment activated. The desktop client also finds a `.venv` at the repository root.

```bash
git clone https://github.com/wr-web/openskydive.git
cd openskydive
python -m pip install -e .
```

| Optional extra | Install | Adds |
| --- | --- | --- |
| Development | `python -m pip install -e ".[dev]"` | `pytest` and `numpy` |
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

Enter `Write a note: hello` in the orb and press Enter. Click **画面** to inspect the simulated screen. This mode uses a scripted planner, not a model. Quit from the tray before switching targets; hiding the orb leaves its service running.

**B. Browser console**

```bash
python -m openskydive demo
# Open http://127.0.0.1:9998
```

Launches a 1280×800 virtual desktop with Notes, Files, Messages, Photos and a Browser. Built-in tasks exercise the loop: star a mock GitHub repo, write a note, send a message (approval before Send), delete a file (approval before deletion) and annotate a photo. The scripted planner drives the real engine, safety layer, streaming stream and SQLite audit log — all locally.

> [!TIP]
> Ready for a real model? Continue to [Run the floating orb](#run-the-floating-orb) or [Real desktop & local GPU](#real-desktop--local-gpu).

## Run the floating orb

The Electron client is a thin HUD: floating command orb, click-through annotation overlay, settings window and capture protection. It talks to a local Python daemon, which speaks `openskydive.gateway.v1` to an inference gateway. Both sides start together with these commands, run from the repository root.

| Command | Screen | Decision maker |
| --- | --- | --- |
| `npm --prefix desktop run start:demo` | Simulated apps | Offline script for checking the interface |
| `npm --prefix desktop run start:virtual` | Simulated apps | Your vision model, pixel-only planning enabled |
| `npm --prefix desktop run start:vision` | Your computer | Your vision model, pixel-only planning enabled |
| `npm --prefix desktop run start:remote` | Your computer, shareable orb | Saved settings, including optional local shortcuts |
| `npm --prefix desktop run start:remote:vision` | Your computer, shareable orb | Saved settings, pixel-only planning |
| `npm --prefix desktop start` | Your computer | Saved settings, including optional local shortcuts |

`start:demo` is a scripted planner — do not use it to measure model accuracy. The orb opens in the lower-right corner of the primary display without taking keyboard focus. If you switch monitors, right-click the tray icon and choose **将悬浮球移回主屏右下角**.

### Connect a model

Open **Settings → 网关与模型**. Finish or stop a task before switching providers.

| Connection | Where to configure | What to supply |
| --- | --- | --- |
| OpenAI-compatible | **Direct API → OpenAI-compatible** | Vision model ID and optional custom `/v1` base URL |
| Claude | **Direct API → Anthropic** | Anthropic key and Messages model ID |
| Gemini | **Direct API → Google Gemini** | Gemini key and model ID |
| OpenSkydive gateway | **Gateway** | Gateway URL (for example `127.0.0.1:8780`), optional token and profile |
| Codex CLI (ChatGPT) | **Direct API → Codex CLI (ChatGPT)** | Optional image-capable model ID; see below |

- **Direct API** is for one vision model; **OpenSkydive gateway** is for a shared service (the orb needs only its URL; the gateway holds model credentials). Any OpenAI-compatible endpoint belongs in Direct API, even a local vLLM/SGLang server. Local inference runs as a [separate GPU process](docs/QWEN_STREAM.md); the demo discards connection changes on exit.
- **Test & list models** queries the model list without sending a screenshot. It only confirms connectivity, so verify that the model accepts images and follows the action format. **Realtime** profiles enable continuous observation on a compatible gateway; step adapters use **Auto** or **Step**.
- Switching provider or base URL clears its saved key. For custom servers, set a separate key or pass `--api-key-env MY_SERVER_KEY`; use a separate transcription key for a separate STT address.

> [!WARNING]
> Normal console settings are saved in `~/.openskydive/config.json`, including any keys you paste. Prefer environment variables for secrets, and use HTTPS or WSS outside your machine.

### Use a signed-in Codex CLI

Install a recent [Codex CLI](https://developers.openai.com/codex/cli/), run `codex login` with ChatGPT, and check `codex login status` in the environment that starts OpenSkydive. Try it on synthetic pixels first:

```bash
python -m openskydive run "Open Notes and type hello" --virtual --vision-only --provider codex
```

In the orb, select **网关与模型 → 直连模型 → Codex CLI (ChatGPT)**. Leave the model ID empty for the CLI default, or enter an image-capable model available to your account. Saving a provider switch clears the previous direct HTTP key. Text tasks only; Codex is unavailable as a shared gateway.

The orb keeps a local [Codex App Server](https://developers.openai.com/codex/app-server/) over private stdio. Each task gets a read-only, ephemeral thread that reuses up to 12 observations before rotating; images are sent in memory.

> [!IMPORTANT]
> The CLI sends your task, context and screenshots to the cloud using your ChatGPT account. Starting the orb alone sends no screen to Codex.

With action streaming enabled, OpenSkydive acts on a complete, validated step from the final answer while the model generates later steps; every step still passes local safety checks. A failed input drops the rest of the batch. The planner needs a fresh screen after an app launch or before confirming success after input; pixel-only mode keeps one action per observation. If a stream breaks, check the screen before retrying — earlier steps may already have run.

To try **GPT-6.3 Astra Fast**, enable **请求 Fast 加速** with a blank model ID or pass `--codex-fast`. Fast is opt-in and [typically uses twice the credits of Standard](https://learn.chatgpt.com/docs/pricing?codex-pricing-speed=fast) for this model, depending on your plan; disable it or pass `--no-codex-fast` if unavailable.

```bash
python -m openskydive run "Open Notes and type hello" --virtual --vision-only --provider codex --codex-fast
```

### Controls, privacy and safe testing

| Shortcut | Action |
| --- | --- |
| `Ctrl/Cmd + Shift + Space` | Toggle text input; submit another instruction mid-task to steer |
| `Ctrl/Cmd + Shift + V` | Start or stop continuous voice input (requires streaming ASR) |
| `Ctrl/Cmd + Shift + X` | Emergency stop |
| `Esc` twice | Emergency stop |

Choose **Guide** for visual suggestions or **Strict** to review clicks, typing and keys. A remote model receives screenshots and the task; close private windows first. Typed credentials and session history can persist on disk. In a remote session, use `start:remote` if the orb is invisible — this exposes task text and approvals to screen capture, including the vision model. The settings window keeps its separate capture protection where supported.

To test a model safely: (1) run `npm --prefix desktop run start:virtual`, configure the model or gateway, and confirm the status bar shows **模拟桌面 · 纯视觉**; (2) click **画面** and try `Open Notes`, then `Open Files and select expenses.csv` — check that clicks land, the agent stops and nothing extra is typed; (3) quit from the tray and run `npm --prefix desktop run start:vision` for your real desktop.

Pixel-only mode (`--vision-only` / 纯视觉) disables system launch APIs, control labels, simulator metadata and local fast commands, while keeping focus protection and local safety checks. `start:remote:vision` reuses saved settings with a shareable orb.

## Real desktop & local GPU

### Option A — Local GPU stack

**1. Start the model server** (SGLang in WSL2 or Linux, 12 GB+ GPU):

```bash
SGLANG_HOST=127.0.0.1 SGLANG_PORT=30000 SGLANG_MEM_FRACTION=0.72 SGLANG_CONTEXT_LEN=8192 \
  bash training/serve_l2_sglang.sh /path/to/Qwen3-VL-4B-Instruct-FP8
```

For `UI-TARS-1.5-7B-AWQ`, pass its directory and set `--sglang-format ui-tars` in the next step.

**2. Start the inference gateway** (VLM routing + optional local CPU streaming ASR):

```bash
openskydive gateway --host 127.0.0.1 --port 9999 \
  --provider sglang --base-url http://127.0.0.1:30000/v1 \
  --model local-omni --sglang-format json \
  --sglang-coord-space norm1000 --sglang-max-tokens 128 --preload
```

For high-precision clicks with the same SGLang Qwen3-VL server, point Settings `grounder_base_url` at the same `/v1` endpoint, set `grounder_model` to the served model, and set `grounder_zoom_crop=true`. See [docs/BASELINE_OPTIMIZATIONS.md](docs/BASELINE_OPTIMIZATIONS.md).

**3. Launch the Electron HUD** (auto-spawns the local daemon on `127.0.0.1:9998`):

```bash
npm --prefix desktop ci
npm --prefix desktop run start
```

Open **Settings**, set **Gateway URL** to `127.0.0.1:9999`, and press `Ctrl+Shift+V` for continuous voice control.

#### Local visual worker (`qwen-stream`)

An experimental screen-only worker runs a local Qwen3.5 or Holo-3.1 checkpoint with visual token injection, bounded action decoding and optional CUDA graph replay. Install `.[qwen-stream]` with a CUDA PyTorch build, then:

```bash
python -m openskydive gateway --provider qwen-stream --model /path/to/local/checkpoint --preload --no-stt
```

Use a full API or SGLang planner for free-form writing, complex gestures or long multi-application tasks. Details: [docs/QWEN_STREAM.md](docs/QWEN_STREAM.md).

#### Local L2 policy (≤ 500 ms target)

The compact L2 path merges a Qwen2.5-Omni LoRA adapter into a thinker-only fp16 model and serves it with vLLM (WSL2 / Linux needed for CUDA vLLM). On an RTX 5060 Ti 16 GB it measured **242.8 ms average / 220.6 ms p50** per step on virtual next-action evaluation. Scripts and settings: [training/serve_l2_vllm.sh](training/serve_l2_vllm.sh), [docs/LATENCY_AND_TIERS.md](docs/LATENCY_AND_TIERS.md).

### Option B — Direct cloud API

```bash
export OPENAI_API_KEY=sk-...          # or ANTHROPIC_API_KEY / GEMINI_API_KEY
python -m openskydive serve           # real desktop daemon + web console at http://127.0.0.1:9998
python -m openskydive doctor          # verify capture, input, permissions and provider
```

This path runs without the Electron orb. Any OpenAI-compatible vision endpoint works via **Settings → Base URL**; Anthropic and Google Gemini have native adapters. macOS uses `screencapture` + `cliclick`/`osascript`; Linux uses X11 with `grim`/`scrot` + `xdotool`.

### Compare the same model across screens

Start a gateway, then run one of these from the repository root (stop the previous console first):

```bash
python -m openskydive serve --virtual --vision-only --gateway-url 127.0.0.1:8780 --realtime --max-steps 10
python -m pip install -e ".[browser]"
python -m openskydive serve --browser https://example.org --vision-only --gateway-url 127.0.0.1:8780 --realtime --max-steps 10
```

The isolated page uses a fresh browser profile and stays on the initial origin; it needs Edge, Chrome or Chromium (or `python -m playwright install chromium`). `--vision-only` hides window state, UI element boxes and execution receipts from the planner; each input still needs a new observation before the next decision, and `--policy` controls confirmation.

## How it works

![OpenSkydive architecture: desktop client, inference gateway, models, and the five-step task loop](assets/readme/architecture.svg)

The **desktop client** owns capture, OS input and the final safety decision. The **inference gateway** maps `openskydive.gateway.v1` to model requests. Both can run in one process for local demos or be split across machines.

1. **Capture** — frames stream at 1–30 fps; a 64×40 signature diff finds local changes, keyframes and UI-ready state in about 1–3 ms.
2. **Observe** — the planner receives the current frame, the previous frame (optional), the task, recent actions, corrections and saved memories.
3. **Plan** — three tiers route the step: **L1** reflex gate (always on), **L2** local light policy (≤ 500 ms target), **L3** external frontier model for complex or long-horizon work.
4. **Validate** — every action is schema-checked, then passed through two-tier safety. **Tier 1** is deterministic; optional **Tier 2** is a reasoning monitor that can escalate a decision but never relax it. Sensitive actions pause for approval.
5. **Act** — validated actions execute through OS input while the stream continues, then the loop observes the result. Sessions, events, memories and token usage are stored in SQLite; screen frames and audio are not written to disk by default.

## Engineering

| Layer | Implemented |
| --- | --- |
| **Client & runtime** | Electron orb with click-through annotation overlay, settings window, capture-protected windows, shareable remote mode and vision-only mode. Windows uses DXGI (`dxcam`) or `mss` capture and Win32 `SendInput` for clicks, drag, scroll, keys and app launch. Policy changes apply on the next action and blocked keys are shown in the orb. |
| **Streaming & routing** | `streaming.py` runs tile diff, keyframe ring and UI-ready state; real-desktop runs add a UI-settle gate that waits for a stable screen and reuses the final frame, plus a loop guard against identical repeated actions. `tiers.py` routes L1/L2/L3; `compact.py` cuts action output tokens roughly 3×. |
| **Gateway** | Persistent WebSocket `openskydive.gateway.v1` carries frames, PCM16 audio, messages, actions and resume replay. Full-duplex is implemented at the session layer: latest-frame-wins, early compact click streaming, pre-emptive cancel on interruption, real WAV audio for the local vLLM model, plus experimental native Gemini Live / OpenAI Realtime adapters. |
| **Local GPU serving** | `qwen-stream` keeps a single pending frame, caches up to two encoded observations, injects visual tokens per observation, ranks a bounded command set and decodes clicks with a constrained point prompt; optional CUDA graph replay, prefix/stateful KV modes and Holo point refinement with CPU embedding offload. Streaming ASR uses SenseVoice / Paraformer + Silero VAD with partials and semantic endpointing. |
| **Latency & baseline tuning** | Merged-thinker fp16 + vLLM brings compact L2 to ~220 ms p50. SGLang/Qwen3-VL baseline: `norm1000` contract, XGrammar-constrained JSON capped at 128 tokens, early abort once one action parses (616.7 ms → 5.9 ms in the offline test), JPEG q85 grounder crops (14× faster encoding), fuzzy anchor lookup (0.23 ms p50) and encoder preload. |
| **Codex direct path** | Reuses one local Codex App Server over stdio, creates a read-only ephemeral thread per task, rotates after 12 observations, and streams validated actions from the final answer while optional Astra Fast mode is enabled. |
| **Safety** | Deterministic tier-1 classifier, optional escalate-only tier-2 monitor, Guide/Strict policies, approval modal, `Esc`×2 or shortcut stop, mouse-takeover pause, sensitive-app detection and SQLite audit trail. |

## Models & training

OpenSkydive is also an open stack for **omni-VLA action models** and **GUI grounding**: dataset curation, teacher distillation, LoRA/QLoRA, verifiable RL and reproducible evaluation. Results below are research snapshots on one RTX 5060 Ti 16 GB unless noted.

### Published artifacts

| Artifact | What it is | Link |
| --- | --- | --- |
| **Omni 3B LoRA v2** | Qwen2.5-Omni-3B thinker LoRA on the virtual v2 dataset; 23/24 next-action exact and 7/8 rollout in evaluation | [rui232/openskydive-omni-3b-lora-v2](https://huggingface.co/rui232/openskydive-omni-3b-lora-v2) |
| **Omni 3B compact v2** | Compact-DSL L2 adapter served through vLLM; 18/24 virtual exact at 220 ms median | [rui232/openskydive-omni-3b-compact-v2-lora](https://huggingface.co/rui232/openskydive-omni-3b-compact-v2-lora) |
| **Omni 7B QLoRA** | 4-bit NF4 QLoRA on mixed VideoCUA + virtual data (early 1-epoch baseline) | [rui232/openskydive-omni-7b-qlora](https://huggingface.co/rui232/openskydive-omni-7b-qlora) |
| **Grounding Head v5 · 524K** | Intra-cell continuous-offset head over a frozen 3B thinker; the 4-head ensemble reaches **58/120 (48.3%)** bbox on strat120 | [rui232/openskydive-grounding-head-v5-524k](https://huggingface.co/rui232/openskydive-grounding-head-v5-524k) · [checkpoint](training/results/v3_grounding_head_v5_524_scale.pt) |
| **Holo-3.1 locator** | External zero-shot GUI locator integrated via `HoloLocator`; Holo-3.1-4B reaches **93/120 (77.5%)** bbox, 0.8B reaches 76/120 at 270 ms p50 | [Hcompany/Holo-3.1-4B](https://huggingface.co/Hcompany/Holo-3.1-4B) |

### Measured results

**strat120** uses 120 instructions over 24 unseen screenshots from 12 desktop platforms.

| Result | Accuracy | Latency | Notes |
| --- | ---: | ---: | --- |
| Compact L2 v2 (vLLM, 65K px) | 18/24 virtual exact | 220.6 ms p50 / 242.8 ms avg | Local action policy; 2/32 unseen VideoCUA; 4/8 rollout |
| Qwen3-VL-4B-FP8 via SGLang (1M px, compact+regex) | 14/27 VideoCUA click≤24 (51.9%) | 452 ms p50 / 651 ms p95 | Full planner baseline, no trained adapter; 0/27 at 64K px |
| Grounding Head v5 524K, 4-head ensemble | 58/120 bbox (48.3%) · 50/120 center≤24 | 430.5 ms avg / 417.2 ms p50 | Strict bbox 46/120, median error 29.6 px, 8.37 GB VRAM |
| Grounding Head v5 524K, single head | 51/120 bbox (42.5%) cached · 49/120 live | 421.2 ms avg | 262K single-head baseline was 38/120 |
| Holo-3.1-4B zero-shot, 1M px | 93/120 bbox (77.5%) · 88/120 strict | 775 ms p50 / 853 ms p95 | 87/120 center≤24, 8.4 px median |
| Holo-3.1-0.8B zero-shot, 1M px | 76/120 bbox (63.3%) · 73/120 strict | 270 ms p50 / 305 ms p95 | 67/120 center≤24, 14.3 px median |
| Whisper-small ASR + Holo-3.1-4B | 85/120 bbox (70.8%) | ≈ 850 ms component estimate | Voice → grounding pipeline; 4B graph 775 ms + ASR 75 ms |

Grounding and local policies are still below what unattended operation needs. Treat the numbers as development checkpoints, not product guarantees.

### Recent model and data work

- **GroundCUA at 87-platform scale.** 13,633 new GroundCUA records over 1,709 images (20 images × 87 platforms), combined with VideoCUA/synthetic point data and non-test GroundCUA into 18,549 training records / 3,611 images. Splits are task- or screenshot-disjoint; near-duplicate screenshots can be excluded from training.
- **GroundingHead.** A small head predicts **which visual cell** contains the target plus a **continuous intra-cell offset**, avoiding the geometric ceiling of grid-center-only output. Iterations added multi-layer features (`[-1, -13]`), instruction-token pooling, token-cell matching, 524K input resolution and a shared-backbone 4-head ensemble (one backbone pass, probability-averaged cells and weighted offsets).
- **Prefix KV feature extraction.** The visual prefix is computed once and reused for each instruction suffix, cutting 120 test features from ~38 s to 10.8 s (~3.5×) and a full 18,669-record pass from ~100 min to ~28 min, with unchanged predictions.
- **Holo-3.1 and audio grounding.** Zero-shot Holo-3.1-0.8B/4B use graph-decoded 1M-px localization; 4B scores 77.5% bbox at 775 ms p50. A Whisper-small → Holo-4B voice pipeline reaches 70.8% bbox. A native Omni audio-adapter prototype reaches 50.8% bbox end to end — below the ASR + Holo pipeline, which remains the usable voice baseline.
- **SFT and RL.** Qwen2.5-Omni 3B LoRA v2, compact v2 and a 7B QLoRA baseline are published. The staged plan is mid-training → SFT → verifiable RL; `train_grpo.py` implements DeepSeek-style GRPO with an adaptive task sampler, dense staged rewards and a live monitor for variance collapse, KL spikes and VRAM pressure. Reward-hacking, scheduler and coordinate-clamping bugs found in audit were fixed with regression tests.

### Training pipeline

- **Data** — importers for VideoCUA, GroundCUA, AgentNet, ProCUA and ScreenSpot; a deterministic synthetic UI generator (13 scenarios); teacher distillation with self-consistency voting; quality gates, deduplication and task-level splits in `training/build_mix.py`.
- **Train** — `train_lora.py` (`--stage midtrain|sft|rft`, reward weighting), `train_grpo.py`, and `training/rl_env.py` (40-task verifiable desktop curriculum).
- **Evaluate & serve** — `eval_real_l2.py`, `eval_grounding_head_live.py`, `eval_holo.py`, `serve_l2_vllm.sh`, `serve_l2_sglang.sh`. Full logs: [docs/V3_EXPERIMENTS.md](docs/V3_EXPERIMENTS.md) and [docs/TRAINING_PLAN.md](docs/TRAINING_PLAN.md).

## CLI reference

| Command | What it does |
| --- | --- |
| `openskydive demo` | Virtual desktop console with scripted planner (no API key) |
| `openskydive serve` | Real desktop daemon + web console; supports `--virtual`, `--browser <url>`, `--gateway-url`, `--realtime` |
| `openskydive gateway --port 8780 --provider ...` | Standalone inference + streaming ASR gateway |
| `openskydive run "Write a note: hi" --demo --yes` | Headless single task; add `--json` for structured output |
| `openskydive bench --out benchmarks/latest.json` | Virtual desktop benchmark and latency report |
| `openskydive doctor [--demo]` | Environment, capture, permission and provider diagnostics |
| `openskydive daemon --demo --embedded-gateway` | Local client daemon for the Electron HUD |
| `openskydive version` | Print the installed version |

## Project layout

```text
openskydive/
  desktop/                Electron orb HUD, click-through overlay & settings (React / Vite / TS)
  openskydive/
    agent.py              AgentEngine: provider loop, L0 bypass, takeover/focus guards, safety
    actions.py / compact.py / streaming.py / tiers.py
                          Action schema, compact DSL, tile-diff monitor & L1/L2/L3 routing
    grounding.py / grounding_head.py / holo_grounding.py
                          Zoom-crop refinement, GroundingHead v1–V5 + ensemble, Holo-3.1 locator
    safety.py / monitor.py / local_commands.py
                          Two-tier safety, reasoning monitor & L0 deterministic commands
    server.py / store.py  Local daemon HTTP/WS server; SQLite audit log & sessions
    backends/ client/ gateway/ protocol/ providers/ web/
                          Runtimes, gateway client, realtime adapters, wire contracts, providers, console
  training/               Dataset importers, distillation, LoRA/QLoRA, GRPO, eval & serving scripts
  assets/ docs/ tests/    Demo recordings, documentation & pytest suite
```

## Documentation

| Document | Covers |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/FULL_DUPLEX.md](docs/FULL_DUPLEX.md) | Components, wire protocol, data flow, full-duplex gateway and interruption semantics |
| [docs/SAFETY.md](docs/SAFETY.md) | Safety model, tier-1/tier-2 rules, approval flow, privacy |
| [docs/LATENCY_AND_TIERS.md](docs/LATENCY_AND_TIERS.md) · [docs/QWEN_STREAM.md](docs/QWEN_STREAM.md) | L1/L2/L3 routing, 500 ms budget, local Qwen / Holo worker |
| [docs/BASELINE_OPTIMIZATIONS.md](docs/BASELINE_OPTIMIZATIONS.md) | SGLang + Qwen3-VL + SenseVoice baseline |
| [docs/OMNI_TRAINING.md](docs/OMNI_TRAINING.md) · [docs/TRAINING_PLAN.md](docs/TRAINING_PLAN.md) | Omni-VLA training history and staged mid-training → SFT → RL plan |
| [docs/V3_EXPERIMENTS.md](docs/V3_EXPERIMENTS.md) · [docs/DATASETS_AND_MODELS.md](docs/DATASETS_AND_MODELS.md) | Grounding, Holo-3.1, audio and GRPO results; dataset/model catalog |
| [docs/REVERSE_ENGINEERING.md](docs/REVERSE_ENGINEERING.md) | Static teardown of OpenAI Skydive |
| [QUICKSTART.md](QUICKSTART.md) · [training/README.md](training/README.md) | 60-second tour and training commands |

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest
npm --prefix desktop run typecheck
npm --prefix desktop run build:web
```

## Current limitations

- **Model accuracy.** The best Grounding Head ensemble scores 48.3% bbox on strat120; the local L2 policy matches 18/24 virtual next-action records but only 2/32 unseen VideoCUA actions, with a 4/8 closed-loop rollout. Verify on your own screens before unattended use; prefer a frontier model or gateway for long or high-stakes tasks.
- **Demo scope.** The 2048 recording uses a four-command action space, a fixed page, hidden scrollbars/prompts and origin blocking. It is a loop test, not a benchmark of general computer use.
- **OS depth.** Windows is first-class; macOS and Linux real-desktop backends are best-effort. Windows UIA accessibility-tree actions are not yet integrated.
- **Media transport.** Local streaming uses WebSocket JPEG frames + 16 kHz PCM16 audio, suitable for localhost/LAN. WebRTC H.264/Opus is planned for WAN remote-desktop use.
- **Completion checks.** Delivering an input does not guarantee the goal. Measure the final screen, extra actions and stop behavior separately, and supervise new models with a small step limit.

## 中文快速验证

**环境**：Python 3.10+、Node.js LTS，并在已激活的 Python 环境中运行。仓库根目录执行：

```bash
git clone https://github.com/wr-web/openskydive.git && cd openskydive
python -m pip install -e .
npm --prefix desktop ci
npm --prefix desktop run start:demo   # 悬浮球演示（零密钥、内置脚本）
# 或：python -m openskydive demo     # 浏览器控制台 http://127.0.0.1:9998
```

1. 接入模型时运行 `npm --prefix desktop run start:virtual`，在「网关与模型」中配置支持图像的模型或推理网关；状态栏显示「模拟桌面 · 纯视觉」后点「画面」观察。依次尝试 `Open Notes`、`Open Files and select expenses.csv`，检查是否点对、操作后是否停下、有无多余输入。小模型仍可能漏点、点错或提前结束；`start:demo` 是内置脚本，不能衡量模型正确率。
2. 从托盘退出后，用 `npm --prefix desktop run start:vision` 测试真实桌面。画面会发给已配置的推理服务，请先关闭隐私窗口，并选择 **Guide**（只读指导）或 **Strict**（严格确认）。纯视觉模式关闭系统启动接口、控件标签和本地快指令，保留焦点保护和本机安全检查。
3. 远程桌面看不到悬浮球时，先退出旧版，再使用 `start:remote` / `start:remote:vision`；任务和确认提示对共享、录屏及模型截图可见，请勿输入隐私信息。
4. 已登录 Codex CLI 时，可在「网关与模型 → 直连模型」选择「Codex CLI (ChatGPT)」，模型 ID 可留空。只支持文字指令，任务、截图和上下文会发给云端并消耗当前账号额度。

## License

[Apache-2.0](LICENSE). Contributions welcome — open an issue or a pull request.
