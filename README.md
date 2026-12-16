# OpenSkydive

**Control a computer from a floating command bar.** Type a task, watch the result,
and correct the agent while it works. Run the same control loop on a simulated
desktop, an isolated browser page or your own screen. Choose a local GPU worker,
a team gateway or a vision API.

**Developer preview from source** · [中文快速验证](#开发者快速验证) ·
[Run the orb](#run-the-floating-orb) · [Local GPU](docs/QWEN_STREAM.md) ·
[Model connections](QUICKSTART.md#choose-a-model-connection)

[![CI](https://github.com/wr-web/openskydive/actions/workflows/ci.yml/badge.svg)](https://github.com/wr-web/openskydive/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](pyproject.toml)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-openskydive--omni--3b--lora--v2-yellow)](https://huggingface.co/rui232/openskydive-omni-3b-lora-v2)
[![Grounding Head](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Grounding%20Head%20v5%20524K-orange)](https://huggingface.co/rui232/openskydive-grounding-head-v5-524k)
[![GitHub stars](https://img.shields.io/github/stars/wr-web/openskydive?style=flat&logo=github)](https://github.com/wr-web/openskydive/stargazers)

> Independent open-source project inspired by OpenAI's Skydive. Not affiliated with, endorsed by, or sponsored by OpenAI.

## Run the floating orb

Start with Python 3.10+ and a current Node.js LTS. Run these commands from
a shell with your Python environment activated. The desktop client can also
find a virtual environment named `.venv` at the repository root.

```bash
git clone https://github.com/wr-web/openskydive.git
cd openskydive
python -m pip install -e .
npm --prefix desktop ci
npm --prefix desktop run start:demo
```

Enter `Write a note: hello` in the orb and press Enter. Click **画面** to
inspect the simulated screen. The demo uses a scripted planner with no API key.
Quit from the tray before switching targets. Hiding the orb leaves its service running.

| Run from the repository root | Screen | Decision maker |
| --- | --- | --- |
| `npm --prefix desktop run start:demo` | Simulated apps | Offline script for checking the interface |
| `npm --prefix desktop run start:virtual` | Simulated apps | Your chosen vision model, with pixel-only planning enabled |
| `npm --prefix desktop run start:vision` | Your computer | Your chosen vision model, with pixel-only planning enabled |
| `npm --prefix desktop run start:remote` | Your computer with a shareable orb | Saved settings, including optional local shortcuts |
| `npm --prefix desktop run start:remote:vision` | Your computer with a shareable orb | Pixel-only planning |
| `npm --prefix desktop start` | Your computer | Saved settings, including optional local shortcuts |

In **Settings → 网关与模型**, choose a direct vision API or enter a gateway
address such as `127.0.0.1:8780`. Test the connection and save. Local inference
uses a [separate GPU process](docs/QWEN_STREAM.md). A successful model list
request only confirms connectivity. The selected model must accept images.
The demo discards connection changes on exit.

### Use a signed-in Codex CLI

Install a recent [Codex CLI](https://developers.openai.com/codex/cli/) on the
client machine. Run `codex login` with ChatGPT, then check `codex login status`
in the environment that starts OpenSkydive. Try a task on synthetic pixels first.

```sh
python -m openskydive run "Open Notes and type hello" --virtual --vision-only --provider codex
```

In the orb, select **网关与模型 → 直连模型 → Codex CLI (ChatGPT)**. Leave
the model ID empty for the CLI default or specify an image-capable model
available to your account. Saving a provider switch clears the previous direct
HTTP key. Text tasks only. Codex is unavailable as a shared gateway.

The orb keeps a local [Codex App Server](https://developers.openai.com/codex/app-server/)
running over private stdio. Each task gets a read-only, ephemeral thread that
can reuse up to 12 observations before rotating. OpenSkydive sends images in
memory. **The CLI sends your task, context and screenshots to the cloud using
your ChatGPT account.** Starting the orb alone sends no screen to Codex.

With action streaming enabled, OpenSkydive can act on a complete, validated
step from the final answer while the model generates later steps. Each step
still goes through your local safety policy. A shortcut and typing can share
a turn. A failed input drops the rest of the batch. The planner needs a fresh
screen after an app launch and before confirming success following input.
Pixel-only mode keeps one action per observation. If a stream breaks, check
the screen before retrying because earlier steps may have already run.

To try **GPT-6.3 Astra Fast**, enable **请求 Fast 加速** with a blank model ID
or pass `--codex-fast`. Fast is opt-in and [typically uses twice the credits
of Standard](https://learn.chatgpt.com/docs/pricing?codex-pricing-speed=fast)
for this model, depending on your plan. If Fast is unavailable for your
account or model, disable it or pass `--no-codex-fast`.

```sh
python -m openskydive run "Open Notes and type hello" --virtual --vision-only --provider codex --codex-fast
```

The orb opens in the lower-right corner of the primary display. In a remote
session, quit the existing tray app and use `start:remote` if the orb is
invisible. This exposes task text and approvals to screen capture, including
your vision model. Keep private information out of the orb. The settings
window keeps its separate capture protection where the OS supports it.

Press **Ctrl/Cmd + Shift + Space** to toggle text input. Submit another
instruction mid-task to steer it. **Ctrl/Cmd + Shift + X** requests an emergency
stop. Before testing your real desktop, choose **Guide** for visual suggestions
or **Strict** to review clicks, typing and keys. A remote model receives your
screenshots and task. Close private windows first. Typed credentials and
session history can persist on disk. Prefer environment variables for secrets.

## 开发者快速验证

在仓库根目录按上面命令安装。第一次建议用 `npm --prefix desktop run start:virtual`。
打开悬浮球，点击齿轮配置支持图像的模型或推理网关。确认状态栏显示「模拟桌面 · 纯视觉」，点「画面」查看执行结果。
可以先试 `Open Notes`，再试 `Open Files and select expenses.csv`。
检查是否点对目标、操作后是否停下，以及有没有多余输入。小模型仍可能漏点、点错或提前结束。

从托盘退出客户端，再用 `npm --prefix desktop run start:vision` 测试真实桌面。
画面会发给已配置的推理服务。请先关掉隐私窗口，选择只读指导或严格确认。
纯视觉模式关闭系统启动接口、控件标签和本地快指令，保留焦点保护和本机安全检查。
远程桌面看不到悬浮球时，先从托盘退出旧版，再运行 `npm --prefix desktop run start:remote`。
远程版沿用保存的设置。要单独评估纯视觉能力，可改用 `npm --prefix desktop run start:remote:vision`。
悬浮球会在主屏右下角展开，任务和确认提示对远程共享、录屏及模型截图可见，请避免输入隐私信息。
如果切换了显示器，可在托盘右键菜单选择「将悬浮球移回主屏右下角」。设置窗口保持独立的捕获保护。
需要验证系统快捷执行时，关闭纯视觉并启用本地快指令。
`start:demo` 使用内置脚本，不能用它衡量模型正确率。

本机已安装并登录 Codex CLI 时，可在「网关与模型 → 直连模型」选择
「Codex CLI (ChatGPT)」，模型 ID 可留空。只支持文字指令。任务、截图和上下文会发给云端，
消耗当前账号额度。切换后会清除原直连接口的密钥。
悬浮球复用一个常驻的 Codex App Server，每个任务独立开临时会话，每 12 轮换一次会话。
截图通过内存传递。开启流式执行后，一条完整动作通过校验和本机安全检查即可执行。
如果中途断线，先看一下哪些动作已经完成。纯视觉模式仍然每次看图只做一步。

勾选「请求 Fast 加速」并留空模型 ID，即可使用 GPT-6.3 Astra Fast。默认关闭，
该模型的 Fast 档通常消耗标准档的两倍额度，具体以[套餐说明](https://learn.chatgpt.com/docs/pricing?codex-pricing-speed=fast)为准。
例如，在空白浏览器窗口试试「在地址栏输入 2048，不要回车」。关闭本地快指令可单独测试模型规划。

### Compare the same model across screens

With a gateway already running, use one of the following from the repository
root. Stop the previous console before starting the next one.

```bash
python -m openskydive serve --virtual --vision-only --gateway-url 127.0.0.1:8780 --realtime --max-steps 10
python -m pip install -e ".[browser]"
python -m openskydive serve --browser https://example.org --vision-only --gateway-url 127.0.0.1:8780 --realtime --max-steps 10
```

The isolated page uses a fresh browser profile and stays on the initial
origin. It needs a local Edge, Chrome or Chromium installation.
`--vision-only` sends screenshots, the task, user preferences and action
history with delivery status. The client removes hidden window state, UI
element boxes and descriptive execution receipts from the planner's input.
Each input requires a new observation before the next decision. Local safety
checks still run. The independent `--policy` setting controls confirmation.

## Demo

![OpenSkydive demo: the agent opens Messages, types a message, pauses for approval before clicking Send, then sends it](assets/demo.gif)

[**▶ Watch full-quality demo (MP4)**](assets/demo.mp4) · [Virtual desktop screenshot](assets/screenshot-demo.png) · [Approval modal screenshot](assets/screenshot-approval.png)

## Architecture

OpenSkydive separates the **thin desktop client** (floating orb HUD + capture + OS input + safety) from the **inference gateway** (VLM routing + streaming speech recognition), while still supporting single-process local/demo runs.

```mermaid
flowchart LR
    subgraph Client["Thin Desktop Client (Windows first-class, macOS/Linux best-effort)"]
        HUD["Electron Floating Orb HUD<br/>Ctrl+Shift+V Free-Speech · Ctrl+Shift+Space<br/>Click-Through Overlay · Settings"]
        Daemon["Local Daemon (openskydive/server.py)<br/>DXGI 4K Capture (dxcam / mss) · BOX Resize<br/>Optional Local Shortcuts · Win32 SendInput · Focus/Takeover Guard<br/>Two-Tier Safety · SQLite (WAL)"]
    end

    subgraph Gateway["Inference Gateway (openskydive gateway)"]
        ASR["Local CPU Streaming ASR (0 VRAM)<br/>sherpa-onnx SenseVoice-Small / Paraformer<br/>+ Silero VAD (/gateway/v1/audio/stream)"]
        Adapters["Realtime VLM Adapters (/gateway/v1/ws)<br/>Qwen3.5 / Holo visual stream<br/>SGLang (Qwen3-VL / UI-TARS-1.5, XGrammar)<br/>vLLM Local Omni · OpenAI / Anthropic / Gemini"]
    end

    HUD <-->|"WS /ws + /ws/audio (16kHz PCM16)"| Daemon
    Daemon <-->|"openskydive.gateway.v1 WS + /audio/stream"| Gateway
```

## Key Features

- **Electron Floating Orb HUD & Native Overlay (`desktop/`)**:
  - Always-on-top floating orb (`Ctrl+Shift+V` continuous voice, `Ctrl+Shift+Space` text input, `Ctrl+Shift+X` emergency stop), click-through annotation overlay, standalone settings window, and capture-protected windows (`setContentProtection`) with automatic click-through passthrough.
  - Client only needs a single **Gateway URL** in gateway mode — no client-side API keys required.
- **Screen capture and input**. Windows supports DXGI capture with an optional
  `dxcam` install, plus `mss` and Pillow fallbacks. The desktop executor handles
  clicks, double-clicks, dragging, scrolling, keyboard input and application launch.
- **Streaming inference**. The local Qwen3.5 worker accepts new frames while
  actions run. It reuses identical image embeddings and can replay bounded
  CUDA graphs. Changed frames are re-encoded. The one-word policy has a limited
  action set. Use a full visual planner for free-form writing or long tasks.
- **Voice and safety**. Optional streaming ASR supports interrupting an active task.
  The client checks proposals before sending input and supports a separate
  model for additional risk review. Keep the stop shortcut within reach.
- **Reproducible experiments**. Use the virtual desktop, opt-in recording and
  [training tools](training/) to collect example trajectories and compare policies.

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
   npm ci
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
    backends/                   RealRuntime, VirtualRuntime, BrowserRuntime and overlay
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
- **Completion checks**. An input can be delivered to a window without achieving
  the intended goal. Measure the final screen, extra actions and stop behavior
  separately. Use a small step limit and supervise new models.

## License

[Apache-2.0](LICENSE). Contributions welcome — open an issue or PR.
