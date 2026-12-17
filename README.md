# OpenSkydive

English | [简体中文](README.zh-CN.md)

**An open, inspectable real-time computer-use agent for your desktop.** Stream your screen, speak or type a task, and let a vision model operate the computer — while every proposed action is checked locally and sensitive steps wait for your approval.

> [!NOTE]
> **Developer preview.** The control loop, gateway, safety path and training stack work end to end. The local 3B policy and grounding models are research previews and still fail on many unseen real interfaces — see [Status](#status) and [Limitations](#limitations).

[![CI](https://github.com/wr-web/openskydive/actions/workflows/ci.yml/badge.svg?branch=main&style=flat-square)](https://github.com/wr-web/openskydive/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-52C41A?style=flat-square&logo=apache&logoColor=white)](LICENSE) [![Python](https://img.shields.io/badge/python-3.10%2B-1677FF?style=flat-square&logo=python&logoColor=white)](pyproject.toml) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Omni%203B%20LoRA%20v2-722ED1?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/rui232/openskydive-omni-3b-lora-v2) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Grounding%20Head%20524K-722ED1?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/rui232/openskydive-grounding-head-v5-524k) [![GitHub stars](https://img.shields.io/github/stars/wr-web/openskydive?style=flat-square&logo=github&color=1677FF)](https://github.com/wr-web/openskydive/stargazers)

> Independent open-source project inspired by OpenAI's Skydive. Not affiliated with, endorsed by, or sponsored by OpenAI.

[Demo](#demo) · [Status](#status) · [Quick start](#quick-start) · [Run the orb](#run-the-orb) · [Local GPU](#local-gpu) · [How it works](#how-it-works) · [Models & training](#models--training) · [CLI](#cli) · [Docs](#docs)

## Demo

**Earlier isolated-browser 2048 loop test.** A real screen recording of the earlier setup: Playwright opens headed Chrome on `play2048.co`, and the 3B compact policy sends 60 arrow-key steps in a narrowed four-command loop ([full MP4](assets/demo-2048.mp4)).

![OpenSkydive 2048 loop test: an isolated Chrome window plays 2048 while the gateway streams one key command per step](assets/demo-2048.gif)

**Floating orb on a clean Windows desktop.** The current end-to-end demo: the orb opens Chrome and 2048, sends four arrow commands, then plays 40 autonomous steps to score 104.

![OpenSkydive floating orb on a clean Windows desktop: it opens Chrome and 2048, sends four arrow commands, then plays 40 autonomous steps to score 104](assets/demo-orb-2048.gif)

*A real screen recording (shortened GIF preview; [full 3:04 MP4](assets/demo-orb-2048.mp4)). Local desktop icons were hidden and Chrome was closed before recording, leaving only the wallpaper, taskbar and the floating orb at the bottom right. Through the orb's text input we ask it to open the browser and 2048, leave the address bar (`press escape`), press up/down/left/right, then say “接下来你自己玩，用方向键一直玩到游戏结束，尽量拿高分，别老按同一个方向，不要提前结束” (now play by yourself until the game ends).*

**What it does and does not show.** Opening the browser, opening the URL and the four arrow commands use OpenSkydive's deterministic L0 fast path; the 40-step self-play phase is decided step by step by the locally served **v4 RFT-v2 Qwen2.5-Omni-3B** policy (gateway route `local-omni-4bit`, 2,359,296-pixel observations) with Holo-3.1-4B LoRA configured as the grounding refiner. The run reaches **score 104** and stops at `max_steps=40` (37 accepted actions, 3 blocked by the loop guard) rather than completing the game. The task is still narrow — one 2048 page with arrow keys only, no icon or menu navigation in the autonomous phase — so this demonstrates the floating orb, Windows input/focus handoff, L0/L2 routing and the real-time observe→act loop end to end, not general desktop autonomy.

[Full-quality MP4 (3:04)](assets/demo-orb-2048.mp4) · [Actual browser console UI](assets/screenshot-demo.png) · [Approval modal](assets/screenshot-approval.png)

## Status

| Area | Current state |
| --- | --- |
| **Control loop** | Works end to end on the virtual desktop, isolated browser and Windows desktop: live stream, streaming actions, approval gates, stop/takeover and SQLite audit trail. |
| **Local 3B policy** | Compact v2 matches **18/24** virtual next-action records at **220 ms p50** via vLLM, but only **2/32** unseen VideoCUA actions; closed-loop rollout is **4/8**. Not yet a general desktop agent. |
| **Grounding** | GroundingHead 524K 4-head ensemble: **58/120 (48.3%)** bbox, **50/120 (41.7%)** center≤24 on strat120. Holo-3.1-4B zero-shot: **93/120 (77.5%)** bbox at **775 ms p50**. |
| **Platforms & UI** | Windows is first-class; macOS and Linux real-desktop paths are best-effort. Electron orb plus a built-in browser console. |
| **2048 demo** | Floating orb on a clean Windows desktop: L0 opens the browser, URL and arrow commands; the v4 RFT-v2 local policy then plays 40 steps (37 accepted) to score 104. Narrow single-page test; not general computer use. |

## Quick start

**Prerequisites:** Python 3.10+, Node.js LTS for the floating orb, and an activated Python environment. The desktop client also finds a `.venv` at the repository root.

```bash
git clone https://github.com/wr-web/openskydive.git
cd openskydive
python -m pip install -e .
```

Optional extras: `.[dev]` (pytest), `.[browser]` (isolated browser), `.[asr]` (local streaming speech recognition), `.[qwen-stream]` (local Qwen / Holo worker); install `dxcam` separately for fast Windows DXGI capture.

**Floating orb, no API key or permissions**

```bash
npm --prefix desktop ci
npm --prefix desktop run start:demo
```

Enter `Write a note: hello` and press Enter. This mode uses a scripted planner, not a model. Quit from the tray before switching targets; hiding the orb leaves its service running.

**Browser console, no API key or permissions**

```bash
python -m openskydive demo
# Open http://127.0.0.1:9998
```

Runs a 1280×800 virtual desktop (Notes, Files, Messages, Photos, Browser) through the real engine, safety layer, streaming loop and SQLite audit log. Built-in tasks cover starring a mock repo, writing a note, sending a message (approval before Send), deleting a file (approval) and annotating a photo.

## Run the orb

The Electron client is a thin HUD: floating command orb, click-through annotation overlay, settings window and capture protection. It talks to a local Python daemon, which speaks `openskydive.gateway.v1` to an inference gateway. Run these from the repository root.

| Command | Screen | Decision maker |
| --- | --- | --- |
| `npm --prefix desktop run start:demo` | Simulated apps | Offline script for checking the interface |
| `npm --prefix desktop run start:virtual` | Simulated apps | Your vision model, pixel-only planning |
| `npm --prefix desktop run start:vision` | Your computer | Your vision model, pixel-only planning |
| `npm --prefix desktop run start:remote` | Your computer, shareable orb | Saved settings, optional local shortcuts |
| `npm --prefix desktop run start:remote:vision` | Your computer, shareable orb | Saved settings, pixel-only planning |
| `npm --prefix desktop start` | Your computer | Saved settings, optional local shortcuts |

`start:demo` uses a scripted planner — do not use it to measure model accuracy. The orb opens in the lower-right corner of the primary display without taking keyboard focus; the tray menu includes an option to move it back to the primary display.

### Models and connections

Open the orb's settings (gear icon) → **Gateway & Models**. Finish or stop a task before switching providers.

| Connection | Where to configure | What to supply |
| --- | --- | --- |
| OpenAI-compatible | **Direct API → OpenAI-compatible** | Vision model ID and optional custom `/v1` base URL |
| Claude | **Direct API → Anthropic** | Anthropic key and Messages model ID |
| Gemini | **Direct API → Google Gemini** | Gemini key and model ID |
| OpenSkydive gateway | **Gateway** | Gateway URL (for example `127.0.0.1:8780`), optional token and profile |
| Codex CLI (ChatGPT) | **Direct API → Codex CLI (ChatGPT)** | Optional image-capable model ID; see below |

- **Direct API** is for one vision model; **OpenSkydive gateway** is for a shared service (the orb only needs its URL; the gateway holds credentials). Any OpenAI-compatible endpoint belongs in Direct API, even a local vLLM/SGLang server. Local inference needs a [separate GPU process](docs/QWEN_STREAM.md).
- **Test & list models** queries the model list without sending a screenshot; it only confirms connectivity, so verify image support and action-format compatibility. **Realtime** profiles enable continuous observation; step adapters use **Auto** or **Step**.
- Switching provider or base URL clears its saved key. For custom servers, set a separate key or pass `--api-key-env MY_SERVER_KEY`.

> [!WARNING]
> Settings are saved in `~/.openskydive/config.json`, including any keys you paste. Prefer environment variables for secrets, and use HTTPS or WSS outside your machine.

### Use a signed-in Codex CLI

Install a recent [Codex CLI](https://developers.openai.com/codex/cli/), run `codex login` with ChatGPT, and check `codex login status` in the environment that starts OpenSkydive:

```bash
python -m openskydive run "Open Notes and type hello" --virtual --vision-only --provider codex
```

Select **Direct API → Codex CLI (ChatGPT)** in the orb settings. Leave the model ID empty for the CLI default or enter an image-capable model on your account. Saving a provider switch clears the previous direct HTTP key. Text tasks only; unavailable as a shared gateway.

The orb keeps a local [Codex App Server](https://developers.openai.com/codex/app-server/) over private stdio. Each task gets a read-only, ephemeral thread that reuses up to 12 observations before rotating; images stay in memory.

> [!IMPORTANT]
> The CLI sends your task, context and screenshots to the cloud using your ChatGPT account. Starting the orb alone sends no screen to Codex.

With action streaming enabled, OpenSkydive acts on a complete, validated step from the final answer while the model generates later steps; every step still passes local safety checks. A failed input drops the rest of the batch. Pixel-only mode keeps one action per observation. If a stream breaks, check the screen before retrying.

Optional **GPT-6.3 Astra Fast**: enable **Request Fast** with a blank model ID, or pass `--codex-fast`. Fast is opt-in and [typically uses twice the credits](https://learn.chatgpt.com/docs/pricing?codex-pricing-speed=fast) of Standard for this model.

### Controls and safe testing

| Shortcut | Action |
| --- | --- |
| `Ctrl/Cmd + Shift + Space` | Toggle text input; submit another instruction mid-task to steer |
| `Ctrl/Cmd + Shift + V` | Start or stop continuous voice input (requires streaming ASR) |
| `Ctrl/Cmd + Shift + X` | Emergency stop |
| `Esc` twice | Emergency stop |

Choose **Guide** for visual suggestions or **Strict** to review clicks, typing and keys. A remote model receives screenshots and the task; close private windows first. In a remote session, `start:remote` exposes task text and approvals to screen capture, including the vision model; the settings window keeps separate capture protection where supported.

1. Run `npm --prefix desktop run start:virtual`, configure a model or gateway, and confirm the status bar shows the virtual desktop in pixel-only mode.
2. Click the screen button and try `Open Notes`, then `Open Files and select expenses.csv`. Check that clicks land, the agent stops and nothing extra is typed — small models may miss, misclick or stop early.
3. Quit from the tray and run `npm --prefix desktop run start:vision` for your real desktop. Pixel-only mode disables launch APIs, control labels, simulator metadata and local fast commands while keeping focus protection and local safety checks.

## Local GPU

### Local GPU stack

**1. Start the model server** (SGLang in WSL2 or Linux, 12 GB+ GPU):

```bash
SGLANG_HOST=127.0.0.1 SGLANG_PORT=30000 SGLANG_MEM_FRACTION=0.72 SGLANG_CONTEXT_LEN=8192 \
  bash training/serve_l2_sglang.sh /path/to/Qwen3-VL-4B-Instruct-FP8
```

For `UI-TARS-1.5-7B-AWQ`, pass its directory and set `--sglang-format ui-tars` below.

**2. Start the inference gateway** (VLM routing + optional local CPU streaming ASR):

```bash
openskydive gateway --host 127.0.0.1 --port 9999 \
  --provider sglang --base-url http://127.0.0.1:30000/v1 \
  --model local-omni --sglang-format json \
  --sglang-coord-space norm1000 --sglang-max-tokens 128 --preload
```

For high-precision clicks on the same SGLang server, point `grounder_base_url` at the same `/v1` endpoint, set `grounder_model` to the served model and enable `grounder_zoom_crop` ([details](docs/BASELINE_OPTIMIZATIONS.md)).

**3. Launch the HUD** (auto-spawns the local daemon on `127.0.0.1:9998`):

```bash
npm --prefix desktop ci
npm --prefix desktop run start
```

Set **Gateway URL** to `127.0.0.1:9999` in settings; `Ctrl+Shift+V` toggles continuous voice control.

**Local workers.** `qwen-stream` is an experimental screen-only worker for local Qwen3.5 or Holo-3.1 checkpoints (install `.[qwen-stream]` with a CUDA PyTorch build):

```bash
python -m openskydive gateway --provider qwen-stream --model /path/to/local/checkpoint --preload --no-stt
```

The compact L2 path merges a Qwen2.5-Omni LoRA adapter into a thinker-only fp16 model and serves it with vLLM (WSL2/Linux): **242.8 ms average / 220.6 ms p50** per step on an RTX 5060 Ti 16 GB. Scripts: [training/serve_l2_vllm.sh](training/serve_l2_vllm.sh), [docs/LATENCY_AND_TIERS.md](docs/LATENCY_AND_TIERS.md), [docs/QWEN_STREAM.md](docs/QWEN_STREAM.md).

### Direct cloud API and isolated browser

```bash
export OPENAI_API_KEY=sk-...          # or ANTHROPIC_API_KEY / GEMINI_API_KEY
python -m openskydive serve           # real desktop daemon + web console at http://127.0.0.1:9998
python -m openskydive doctor          # verify capture, input, permissions and provider
```

This path runs without the Electron orb. Any OpenAI-compatible vision endpoint works via **Settings → Base URL**; Anthropic and Gemini have native adapters. macOS uses `screencapture` + `cliclick`/`osascript`; Linux uses X11 with `grim`/`scrot` + `xdotool`.

To compare the same model across screens, start a gateway and run one of these (stop the previous console first):

```bash
python -m openskydive serve --virtual --vision-only --gateway-url 127.0.0.1:8780 --realtime --max-steps 10
python -m pip install -e ".[browser]"
python -m openskydive serve --browser https://example.org --vision-only --gateway-url 127.0.0.1:8780 --realtime --max-steps 10
```

The isolated page uses a fresh profile and stays on the initial origin; it needs Edge, Chrome or Chromium. `--vision-only` hides window state, UI element boxes and execution receipts from the planner; each input needs a new observation before the next decision. Local safety checks still run; `--policy` controls confirmation.

## How it works

![OpenSkydive architecture: desktop client, inference gateway, models, and the five-step task loop](assets/readme/architecture.svg)

The **desktop client** owns capture, OS input and the final safety decision. The **inference gateway** maps `openskydive.gateway.v1` to model requests. Both can run in one process for local demos or be split across machines.

1. **Capture** — 1–30 fps stream; a 64×40 signature diff finds local changes, keyframes and UI-ready state in about 1–3 ms.
2. **Observe** — the planner receives the current frame, optional previous frame, task, recent actions, corrections and memories.
3. **Plan** — **L1** reflex gate (always on), **L2** local light policy (≤ 500 ms target), **L3** external frontier model for complex or long-horizon work.
4. **Validate** — schema check, then two-tier safety: deterministic **Tier 1** plus an optional escalate-only reasoning monitor (**Tier 2**). Sensitive actions pause for approval.
5. **Act** — validated actions execute through OS input while the stream continues. Sessions and events go to SQLite; frames and audio are not written to disk by default.

### Engineering highlights

| Layer | Implemented |
| --- | --- |
| **Client & runtime** | Electron orb, click-through overlay, capture-protected windows, shareable remote mode and pixel-only mode. Windows uses DXGI (`dxcam`) or `mss` capture and Win32 `SendInput` for clicks, drag, scroll, keys and app launch. Policy changes apply on the next action. |
| **Streaming & routing** | Tile diff, keyframe ring and UI-ready state; a UI-settle gate waits for a stable screen and reuses the final frame; a loop guard blocks identical repeated actions. `tiers.py` routes L1/L2/L3; `compact.py` cuts action tokens ~3×. |
| **Gateway** | Persistent WebSocket `openskydive.gateway.v1` for frames, PCM16 audio, messages, actions and resume replay. Session-level full-duplex: latest-frame-wins, early compact click streaming, pre-emptive cancel, real WAV audio for local vLLM, plus experimental native Gemini Live / OpenAI Realtime adapters. |
| **Local GPU serving** | `qwen-stream` drops stale pending frames, caches up to two encoded observations, injects visual tokens per observation, ranks a bounded command set and decodes clicks with a constrained point prompt; optional CUDA graphs, prefix/stateful KV and Holo refinement with CPU embedding offload. Streaming ASR uses SenseVoice / Paraformer + Silero VAD. |
| **Baseline tuning** | Merged fp16 + vLLM brings compact L2 to ~220 ms p50. SGLang/Qwen3-VL: `norm1000` contract, XGrammar JSON capped at 128 tokens, early abort once one action parses (616.7 → 5.9 ms in the offline test), JPEG q85 grounder crops (14× faster), fuzzy anchors (0.23 ms p50) and preload. |
| **Codex direct path** | One local Codex App Server over stdio, a read-only ephemeral thread per task, rotation after 12 observations and streaming of validated steps from the final answer. |
| **Safety** | Deterministic Tier 1, optional escalate-only Tier 2, Guide/Strict policies, approval modal, `Esc`×2 or shortcut stop, mouse-takeover pause, sensitive-app detection and SQLite audit trail. |

## Models & training

OpenSkydive is also an open stack for omni-VLA action models and GUI grounding: dataset curation, teacher distillation, LoRA/QLoRA, verifiable RL and reproducible evaluation. Results are research snapshots on an RTX 5060 Ti 16 GB unless noted; **strat120** uses 120 instructions over 24 unseen screenshots from 12 desktop platforms.

| Model / setup | Result | Link |
| --- | --- | --- |
| **Omni 3B LoRA v2** | Qwen2.5-Omni-3B thinker LoRA on virtual v2; 23/24 next-action exact, 7/8 rollout | [Hugging Face](https://huggingface.co/rui232/openskydive-omni-3b-lora-v2) |
| **Omni 3B compact v2** | Compact L2 adapter; 18/24 virtual exact at 220 ms p50; 2/32 VideoCUA; 4/8 rollout | [Hugging Face](https://huggingface.co/rui232/openskydive-omni-3b-compact-v2-lora) |
| **Omni 7B QLoRA** | 4-bit NF4 on mixed VideoCUA + virtual data; early 1-epoch baseline | [Hugging Face](https://huggingface.co/rui232/openskydive-omni-7b-qlora) |
| **Qwen3-VL-4B-FP8 via SGLang** | 14/27 VideoCUA click≤24 (51.9%) at 452 ms p50 with 1M px, compact+regex; 0/27 at 64K px | [docs/BASELINE_OPTIMIZATIONS.md](docs/BASELINE_OPTIMIZATIONS.md) |
| **Grounding Head v5 · 524K** | 4-head ensemble: 58/120 bbox (48.3%), 50/120 center≤24, 29.6 px median, 430 ms avg, 8.37 GB VRAM | [Hugging Face](https://huggingface.co/rui232/openskydive-grounding-head-v5-524k) · [checkpoint](training/results/v3_grounding_head_v5_524_scale.pt) |
| **Holo-3.1-4B zero-shot** | 1M px: 93/120 bbox (77.5%), 88/120 strict, 87/120 center≤24, 8.4 px median, 775 ms p50 | [Hcompany/Holo-3.1-4B](https://huggingface.co/Hcompany/Holo-3.1-4B) |
| **Holo-3.1-0.8B zero-shot** | 1M px: 76/120 bbox (63.3%), 270 ms p50 | [Hcompany/Holo-3.1-0.8B](https://huggingface.co/Hcompany/Holo-3.1-0.8B) |
| **Whisper-small + Holo-4B** | Voice → grounding: 85/120 bbox (70.8%), ~850 ms component estimate | [docs/V3_EXPERIMENTS.md](docs/V3_EXPERIMENTS.md) |

### Recent model and data work

- **GroundCUA at 87-platform scale.** 13,633 new GroundCUA records over 1,709 images, combined with VideoCUA/synthetic point data and non-test GroundCUA into 18,549 training records / 3,611 images, with task- or screenshot-disjoint splits.
- **GroundingHead.** Predicts a visual cell plus a continuous intra-cell offset instead of grid centers. Added multi-layer features (`[-1, -13]`), instruction-token pooling, token-cell matching, 524K input and a shared-backbone 4-head ensemble (one backbone pass, probability-averaged cells and weighted offsets).
- **Prefix KV extraction.** The visual prefix is computed once and reused for each instruction suffix: 120 test features drop from ~38 s to 10.8 s (~3.5×), and the full 18,669-record pass from ~100 min to ~28 min, with unchanged predictions.
- **Holo and audio grounding.** Graph-decoded 1M-px Holo locators; Whisper-small → Holo-4B reaches 70.8% bbox. A native Omni audio-adapter prototype reaches 50.8% bbox end to end, below the ASR + Holo pipeline.
- **SFT and RL.** Published 3B LoRA v2, compact v2 and 7B QLoRA baselines. Staged plan: mid-training → SFT → verifiable RL; GRPO includes an adaptive task sampler, dense staged rewards and a live monitor, with audit fixes for reward hacking, LR scheduling and coordinate clamping.

### Training pipeline

- **Data** — importers for VideoCUA, GroundCUA, AgentNet, ProCUA and ScreenSpot; a synthetic UI generator (13 scenarios); teacher distillation with self-consistency voting; quality gates and task-level splits in `training/build_mix.py`.
- **Train / evaluate / serve** — `train_lora.py` (`--stage midtrain|sft|rft`), `train_grpo.py`, `training/rl_env.py` (40-task curriculum), `eval_real_l2.py`, `eval_grounding_head_live.py`, `eval_holo.py`, `serve_l2_vllm.sh`, `serve_l2_sglang.sh`. Full logs: [docs/V3_EXPERIMENTS.md](docs/V3_EXPERIMENTS.md), [docs/TRAINING_PLAN.md](docs/TRAINING_PLAN.md).

## CLI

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
  desktop/          Electron orb HUD, click-through overlay & settings
  openskydive/      agent, actions, streaming, tiers, grounding, safety, server/store
                    backends/ client/ gateway/ protocol/ providers/ web/
  training/         importers, distillation, LoRA/QLoRA, GRPO, eval & serving scripts
  assets/ docs/     demo recordings, screenshots, documentation
  tests/            pytest unit & end-to-end suite
```

## Docs

| Document | Covers |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/FULL_DUPLEX.md](docs/FULL_DUPLEX.md) | Components, wire protocol, data flow, full-duplex gateway |
| [docs/SAFETY.md](docs/SAFETY.md) | Safety model, tiers, approval flow, privacy |
| [docs/LATENCY_AND_TIERS.md](docs/LATENCY_AND_TIERS.md) · [docs/QWEN_STREAM.md](docs/QWEN_STREAM.md) | L1/L2/L3 routing, 500 ms budget, local Qwen / Holo worker |
| [docs/BASELINE_OPTIMIZATIONS.md](docs/BASELINE_OPTIMIZATIONS.md) | SGLang + Qwen3-VL + SenseVoice baseline |
| [docs/OMNI_TRAINING.md](docs/OMNI_TRAINING.md) · [docs/TRAINING_PLAN.md](docs/TRAINING_PLAN.md) | Omni-VLA training and staged post-training plan |
| [docs/V3_EXPERIMENTS.md](docs/V3_EXPERIMENTS.md) · [docs/DATASETS_AND_MODELS.md](docs/DATASETS_AND_MODELS.md) | Grounding, Holo, audio, GRPO results; dataset/model catalog |
| [docs/REVERSE_ENGINEERING.md](docs/REVERSE_ENGINEERING.md) | Static teardown of OpenAI Skydive |
| [QUICKSTART.md](QUICKSTART.md) · [training/README.md](training/README.md) | 60-second tour and training commands |

## Development

```bash
python -m pip install -e ".[dev]"
python -m pytest
npm --prefix desktop run typecheck
npm --prefix desktop run build:web
```

## Limitations

- **Model accuracy.** Grounding Head ensemble: 48.3% bbox on strat120; local L2: 18/24 virtual but 2/32 unseen VideoCUA, 4/8 rollout. Verify on your own screens before unattended use and prefer a frontier model or gateway for long or high-stakes tasks.
- **Demo scope.** The clean-desktop orb recording hides desktop icons and closes Chrome before recording; opening the browser/URL/arrow commands use L0, and the 40 autonomous steps use the local v4 RFT-v2 policy on a single 2048 page with arrow keys, ending at `max_steps=40` (score 104, not a completed game). It is a loop test, not a benchmark of general computer use.
- **OS depth.** Windows is first-class; macOS/Linux real-desktop paths are best-effort. Windows UIA accessibility-tree actions are not yet integrated.
- **Media & completion.** Streaming uses WebSocket JPEG + 16 kHz PCM16 audio; WebRTC H.264/Opus is planned for WAN. Delivering an input does not guarantee the goal — measure the final screen, extra actions and stop behavior separately.

## License

[Apache-2.0](LICENSE). Contributions welcome — open an issue or a pull request.
