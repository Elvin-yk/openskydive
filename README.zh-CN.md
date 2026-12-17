# OpenSkydive

[English](README.md) | 简体中文

**开源、可检查的实时桌面电脑操作智能体。** 把屏幕流式发给视觉模型，用语音或文字下达任务，让模型操作电脑；每个动作先在本地校验，敏感步骤等待你批准。

> [!NOTE]
> **开发预览。** 控制回路、网关、安全链路和训练栈已端到端跑通；本地 3B 策略和定位模型仍是研究预览，在大量未见过的真实界面上仍会失败——见[状态](#状态)和[局限](#局限)。

[![CI](https://github.com/wr-web/openskydive/actions/workflows/ci.yml/badge.svg?branch=main&style=flat-square)](https://github.com/wr-web/openskydive/actions/workflows/ci.yml) [![License](https://img.shields.io/badge/license-Apache--2.0-52C41A?style=flat-square&logo=apache&logoColor=white)](LICENSE) [![Python](https://img.shields.io/badge/python-3.10%2B-1677FF?style=flat-square&logo=python&logoColor=white)](pyproject.toml) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Omni%203B%20LoRA%20v2-722ED1?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/rui232/openskydive-omni-3b-lora-v2) [![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Grounding%20Head%20524K-722ED1?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/rui232/openskydive-grounding-head-v5-524k) [![GitHub stars](https://img.shields.io/github/stars/wr-web/openskydive?style=flat-square&logo=github&color=1677FF)](https://github.com/wr-web/openskydive/stargazers)

> 独立开源项目，受 OpenAI Skydive 启发；与 OpenAI 无关联，未获其认可或赞助。

[演示](#演示) · [状态](#状态) · [快速开始](#快速开始) · [运行悬浮球](#运行悬浮球) · [本地 GPU](#本地-gpu) · [工作原理](#工作原理) · [模型与训练](#模型与训练) · [命令行](#命令行) · [文档](#文档)

## 演示

**之前的隔离浏览器 2048 回路测试。** 这是更早方案的真实录屏：Playwright 用有头 Chrome 打开 `play2048.co`，3B compact 策略在收窄的四命令回路里连续发送 60 步方向键（[完整 MP4](assets/demo-2048.mp4)）。

![OpenSkydive 2048 回路测试：隔离 Chrome 窗口在玩 2048，网关逐步输出按键命令](assets/demo-2048.gif)

**干净 Windows 桌面上的悬浮球。** 当前端到端演示：悬浮球打开 Chrome 和 2048，输入四个方向键，再自主玩 40 步拿到 104 分。

![OpenSkydive 悬浮球在干净 Windows 桌面上端到端玩 2048：打开浏览器和 2048，输入四个方向键，再自主玩 40 步拿到 104 分](assets/demo-orb-2048.gif)

*真实录屏（GIF 为剪短预览，[完整 3:04 MP4](assets/demo-orb-2048.mp4)）。录制前隐藏了本地桌面图标并关闭浏览器，只保留壁纸、任务栏和右下角的悬浮球。通过悬浮球的文字输入依次下达：“帮我打开浏览器吧” → “帮我打开2048的网站吧” → `press escape` 退出地址栏焦点 → “按一下上键 / 按一下下键 / 往左 / 往右” → “接下来你自己玩，用方向键一直玩到游戏结束，尽量拿高分，别老按同一个方向，不要提前结束”。*

**这个演示说明了什么、没说明什么。** 打开浏览器、打开 URL 和四条方向键走的是确定性 L0 快速路径；40 步自主阶段由本地 **v4 RFT-v2 Qwen2.5-Omni-3B** 策略逐步决策（gateway 路由 `local-omni-4bit`，2,359,296 px 画面），并配置 Holo-3.1-4B LoRA 作为坐标精修器。本轮最终得分 **104**，运行到 `max_steps=40` 结束（37 步有效、3 步被 loop guard 拦截），并未通关。任务仍然很窄——单一 2048 页面、自主阶段只用方向键，没有图标/菜单导航——它证明的是悬浮球、Windows 真实桌面输入/焦点交接、L0/L2 分层和实时观察→动作回路能端到端跑通，不代表通用桌面自主能力。

[完整画质 MP4（3:04）](assets/demo-orb-2048.mp4) · [真实浏览器控制台截图](assets/screenshot-demo.png) · [审批弹窗截图](assets/screenshot-approval.png)

## 状态

| 方面 | 当前情况 |
| --- | --- |
| **控制回路** | 虚拟桌面、隔离浏览器和 Windows 真实桌面端到端可用：实时画面流、流式动作、审批门、停止/接管和 SQLite 审计记录。 |
| **本地 3B 策略** | Compact v2 通过 vLLM 在虚拟下一步动作评测中 **18/24** 命中、**p50 220 ms**，但未见过的 VideoCUA 动作仅 **2/32**；闭环 rollout **4/8**。还不是通用桌面智能体。 |
| **定位** | GroundingHead 524K 四头集成在 strat120 上 **58/120 (48.3%)** bbox、**50/120 (41.7%)** center≤24；Holo-3.1-4B 零样本 **93/120 (77.5%)** bbox，**p50 775 ms**。 |
| **平台与界面** | Windows 为一等支持；macOS / Linux 真实桌面为尽力支持。提供 Electron 悬浮球和内置浏览器控制台。 |
| **2048 演示** | 干净 Windows 桌面上的悬浮球：L0 负责打开浏览器、URL 和方向键；随后 v4 RFT-v2 本地策略自主玩 40 步（37 步有效），得分 104。仍是单页面窄任务测试，不代表通用电脑操作能力。 |

## 快速开始

**环境**：Python 3.10+、用于悬浮球的 Node.js LTS，以及已激活的 Python 环境。桌面客户端也会自动查找仓库根目录的 `.venv`。

```bash
git clone https://github.com/wr-web/openskydive.git
cd openskydive
python -m pip install -e .
```

可选安装：`.[dev]`（pytest）、`.[browser]`（隔离浏览器）、`.[asr]`（本地流式语音识别）、`.[qwen-stream]`（本地 Qwen / Holo worker）；Windows 快速 DXGI 截屏可另装 `dxcam`。

**悬浮球演示（无需 API Key 和系统权限）**

```bash
npm --prefix desktop ci
npm --prefix desktop run start:demo
```

在悬浮球输入 `Write a note: hello` 回车。该模式使用内置脚本，不调用模型。切换目标前先从托盘退出；隐藏悬浮球时服务仍在运行。

**浏览器控制台演示（无需 API Key 和系统权限）**

```bash
python -m openskydive demo
# 打开 http://127.0.0.1:9998
```

启动 1280×800 虚拟桌面（Notes、Files、Messages、Photos、Browser），走真实引擎、安全层、流式回路和 SQLite 审计。内置任务覆盖给 mock 仓库点 Star、写笔记、发送消息（发送前审批）、删除文件（删除前审批）和给照片画圈标注。

## 运行悬浮球

Electron 客户端是薄壳 HUD：悬浮命令球、点击穿透标注层、设置窗口和捕获保护。它连接本地 Python 守护进程，再由守护进程通过 `openskydive.gateway.v1` 连接推理网关。以下命令均在仓库根目录运行。

| 命令 | 操作画面 | 决策者 |
| --- | --- | --- |
| `npm --prefix desktop run start:demo` | 模拟应用 | 离线脚本，用于检查界面 |
| `npm --prefix desktop run start:virtual` | 模拟应用 | 你配置的视觉模型，纯视觉规划 |
| `npm --prefix desktop run start:vision` | 你的电脑 | 你配置的视觉模型，纯视觉规划 |
| `npm --prefix desktop run start:remote` | 你的电脑，可共享悬浮球 | 已保存设置，含可选本地快指令 |
| `npm --prefix desktop run start:remote:vision` | 你的电脑，可共享悬浮球 | 已保存设置，纯视觉规划 |
| `npm --prefix desktop start` | 你的电脑 | 已保存设置，含可选本地快指令 |

`start:demo` 使用脚本规划，不能用它衡量模型正确率。悬浮球出现在主屏右下角，不抢占键盘焦点；切换显示器后可在托盘菜单选择「将悬浮球移回主屏右下角」。

### 模型与连接

打开悬浮球设置（齿轮图标）→「网关与模型」。切换前先结束或停止当前任务。

| 连接方式 | 配置位置 | 需要填写 |
| --- | --- | --- |
| OpenAI 兼容 | 直连模型 → OpenAI 兼容 | 支持图像的模型 ID，可选自定义 `/v1` 地址 |
| Claude | 直连模型 → Anthropic | Anthropic Key 和 Messages 模型 ID |
| Gemini | 直连模型 → Google Gemini | Gemini Key 和模型 ID |
| OpenSkydive 网关 | 网关 | 网关地址（如 `127.0.0.1:8780`）、可选 Token 和 profile |
| Codex CLI (ChatGPT) | 直连模型 → Codex CLI (ChatGPT) | 可选支持图像的模型 ID；见下文 |

- **直连模型**用于单个视觉模型；**网关**用于共享推理服务（悬浮球只需网关地址，模型凭据由网关保存）。任意 OpenAI 兼容接口（含本地 vLLM / SGLang）都填在直连模型里；本地推理需要[单独的 GPU 进程](docs/QWEN_STREAM.md)。
- 「测试连接并拉取模型」不会发送截图，只确认连通性；仍需确认模型支持图像并遵守动作格式。「实时」profile 开启连续观察，单步适配器用「自动」或「步进」。
- 切换服务商或地址会清除已保存的密钥。自定义服务可单独填 Key，或用 `--api-key-env MY_SERVER_KEY`。

> [!WARNING]
> 设置保存在 `~/.openskydive/config.json`，包括粘贴的密钥。敏感信息优先用环境变量；跨机器访问请使用 HTTPS 或 WSS。

### 使用已登录的 Codex CLI

在本机安装较新的 [Codex CLI](https://developers.openai.com/codex/cli/)，用 ChatGPT 执行 `codex login`，并在启动 OpenSkydive 的环境中确认 `codex login status`：

```bash
python -m openskydive run "Open Notes and type hello" --virtual --vision-only --provider codex
```

在悬浮球设置中选择「直连模型 → Codex CLI (ChatGPT)」。模型 ID 留空即用 CLI 默认模型，也可填账号可用的支持图像的模型。保存切换会清除之前的直连 HTTP 密钥。只支持文字任务，不能作为共享网关。

悬浮球通过私有 stdio 复用常驻的本地 [Codex App Server](https://developers.openai.com/codex/app-server/)；每个任务使用只读临时线程，最多复用 12 次观察后轮换，截图只经内存传递。

> [!IMPORTANT]
> CLI 会把任务、上下文和截图通过你的 ChatGPT 账号发到云端；仅启动悬浮球不会向 Codex 发送画面。

开启流式执行后，完整动作通过校验和本地安全检查即可在模型继续生成时执行；失败输入会丢弃该批剩余动作。纯视觉模式每次观察只做一步。流中断后先检查屏幕再重试。

可选 **GPT-6.3 Astra Fast**：模型 ID 留空并勾选「请求 Fast 加速（可选）」，或传 `--codex-fast`。Fast 为自愿开启，该模型通常消耗标准档[两倍额度](https://learn.chatgpt.com/docs/pricing?codex-pricing-speed=fast)，具体以套餐为准。

### 控制与安全测试

| 快捷键 | 作用 |
| --- | --- |
| `Ctrl/Cmd + Shift + Space` | 展开或收起文字输入；任务中再次提交可引导方向 |
| `Ctrl/Cmd + Shift + V` | 开始或停止连续语音输入（需流式 ASR） |
| `Ctrl/Cmd + Shift + X` | 紧急停止 |
| 双击 `Esc` | 紧急停止 |

真人测试真实桌面前，选择 **Guide**（只读指导）或 **Strict**（严格确认点击、输入和按键）。远程模型会收到截图和任务，请先关闭隐私窗口。远程会话看不到悬浮球时使用 `start:remote`；任务文字和审批提示会对共享、录屏及模型截图可见，设置窗口在系统支持时保持独立捕获保护。

1. 运行 `npm --prefix desktop run start:virtual`，配置模型或网关；状态栏显示「模拟桌面 · 纯视觉」后点「画面」观察。依次试 `Open Notes`、`Open Files and select expenses.csv`，检查是否点对目标、操作后是否停下、有没有多余输入——小模型仍可能漏点、点错或提前结束。
2. 从托盘退出，再用 `npm --prefix desktop run start:vision` 测试真实桌面。纯视觉模式关闭系统启动接口、控件标签、模拟器元数据和本地快指令，保留焦点保护和本机安全检查。

## 本地 GPU

### 本地 GPU 技术栈

**1. 启动模型服务**（WSL2 或 Linux，12 GB+ 显存，SGLang）：

```bash
SGLANG_HOST=127.0.0.1 SGLANG_PORT=30000 SGLANG_MEM_FRACTION=0.72 SGLANG_CONTEXT_LEN=8192 \
  bash training/serve_l2_sglang.sh /path/to/Qwen3-VL-4B-Instruct-FP8
```

使用 `UI-TARS-1.5-7B-AWQ` 时传入对应目录，并在下一步加 `--sglang-format ui-tars`。

**2. 启动推理网关**（VLM 路由 + 可选本地 CPU 流式 ASR）：

```bash
openskydive gateway --host 127.0.0.1 --port 9999 \
  --provider sglang --base-url http://127.0.0.1:30000/v1 \
  --model local-omni --sglang-format json \
  --sglang-coord-space norm1000 --sglang-max-tokens 128 --preload
```

需要高精度点击时，把 `grounder_base_url` 指向同一个 `/v1`，`grounder_model` 填服务中的模型名，并开启 `grounder_zoom_crop`（详见 [docs/BASELINE_OPTIMIZATIONS.md](docs/BASELINE_OPTIMIZATIONS.md)）。

**3. 启动悬浮球**（自动拉起 `127.0.0.1:9998` 的本地守护进程）：

```bash
npm --prefix desktop ci
npm --prefix desktop run start
```

在设置中把网关地址填为 `127.0.0.1:9999`；`Ctrl+Shift+V` 开始或停止连续语音控制。

**本地 worker。** `qwen-stream` 是实验性的纯屏幕 worker，可运行本地 Qwen3.5 或 Holo-3.1（在 CUDA PyTorch 环境中安装 `.[qwen-stream]`）：

```bash
python -m openskydive gateway --provider qwen-stream --model /path/to/local/checkpoint --preload --no-stt
```

Compact L2 路径把 Qwen2.5-Omni LoRA 合并为 thinker-only fp16 模型并用 vLLM 服务（需 WSL2 / Linux）：RTX 5060 Ti 16 GB 上每步 **平均 242.8 ms / p50 220.6 ms**。脚本见 [training/serve_l2_vllm.sh](training/serve_l2_vllm.sh)，细节见 [docs/LATENCY_AND_TIERS.md](docs/LATENCY_AND_TIERS.md) 和 [docs/QWEN_STREAM.md](docs/QWEN_STREAM.md)。

### 直连云端 API 与隔离浏览器

```bash
export OPENAI_API_KEY=sk-...          # 或 ANTHROPIC_API_KEY / GEMINI_API_KEY
python -m openskydive serve           # 真实桌面守护进程 + 控制台 http://127.0.0.1:9998
python -m openskydive doctor          # 检查截屏、输入、权限和模型配置
```

这条路径不需要 Electron 悬浮球。任意 OpenAI 兼容视觉接口都可通过「设置 → Base URL」接入；Anthropic 和 Gemini 有原生适配器。macOS 使用 `screencapture` + `cliclick`/`osascript`；Linux 使用 X11 与 `grim`/`scrot` + `xdotool`。

要在不同画面上比较同一模型，先启动网关，再运行以下命令之一（先停掉前一个控制台）：

```bash
python -m openskydive serve --virtual --vision-only --gateway-url 127.0.0.1:8780 --realtime --max-steps 10
python -m pip install -e ".[browser]"
python -m openskydive serve --browser https://example.org --vision-only --gateway-url 127.0.0.1:8780 --realtime --max-steps 10
```

隔离页面使用全新的浏览器配置并停留在初始源；需要本机 Edge、Chrome 或 Chromium。`--vision-only` 会向规划器隐藏窗口状态、控件框和执行回执；每次输入前都必须有新观察。本地安全检查照常运行，`--policy` 控制确认策略。

## 工作原理

![OpenSkydive 架构：桌面客户端、推理网关、模型与五步任务循环](assets/readme/architecture.svg)

**桌面客户端**负责截屏、系统输入和最终安全决策；**推理网关**把 `openskydive.gateway.v1` 映射到模型请求。本地演示可单进程运行，也可分布在多台机器。

1. **采集** — 1–30 fps 画面流；64×40 签名差分在约 1–3 ms 内找出局部变化、关键帧和界面就绪状态。
2. **观察** — 规划器接收当前帧、可选上一帧、任务、近期动作、用户纠正和已保存记忆。
3. **规划** — **L1** 反射门（常开）、**L2** 本地轻量策略（目标 ≤ 500 ms）、**L3** 外部大模型处理复杂或长程任务。
4. **校验** — 动作先过 schema，再过两层安全：确定性 **Tier 1** 和可选的仅升级推理监控 **Tier 2**；敏感动作暂停等待批准。
5. **执行** — 校验后的动作通过系统输入执行，同时画面流继续，随后观察结果。会话和事件写入 SQLite；默认不把画面和音频落盘。

### 工程改进

| 层 | 已实现 |
| --- | --- |
| **客户端与运行时** | Electron 悬浮球、点击穿透标注层、捕获保护窗口、可共享远程模式和纯视觉模式。Windows 支持 DXGI（`dxcam`）/ `mss` 截屏与 Win32 `SendInput` 点击、拖拽、滚轮、键盘和应用启动；输入策略变更在下一个动作生效。 |
| **流式与路由** | Tile 差分、关键帧环和界面就绪状态；真实桌面加入 UI-settle 门，等界面稳定并复用最后一帧；loop guard 阻止屏幕未变时的重复动作。`tiers.py` 做 L1/L2/L3 路由，`compact.py` 把动作 token 压缩约 3×。 |
| **网关** | 持久 WebSocket `openskydive.gateway.v1` 承载画面、PCM16 音频、消息、动作和断线续传；会话级全双工支持最新帧优先、compact 提前流式点击、打断时抢占取消、本地 vLLM 真实 WAV 音频，以及实验性的 Gemini Live / OpenAI Realtime 原生适配器。 |
| **本地 GPU 服务** | `qwen-stream` 丢弃过期待处理帧、缓存最多两张已编码观察、按观察注入视觉 token、在有限命令集中排序并用约束点提示解码点击；可选 CUDA Graph、prefix/stateful KV，以及带 CPU embedding offload 的 Holo 精修。流式 ASR 使用 SenseVoice / Paraformer + Silero VAD。 |
| **延迟与基线调优** | 合并 fp16 + vLLM 把 compact L2 降到约 220 ms p50。SGLang/Qwen3-VL：`norm1000` 坐标契约、XGrammar 约束 JSON 上限 128 token、解析出一个动作即提前中止（离线测试 616.7 → 5.9 ms）、JPEG q85 定位裁剪（编码快 14×）、模糊锚点（p50 0.23 ms）和预加载。 |
| **Codex 直连** | 复用单个本地 Codex App Server（stdio），每个任务一个只读临时线程，12 次观察后轮换，可在模型继续生成时流式执行已验证步骤。 |
| **安全** | 确定性 Tier 1、可选仅升级 Tier 2、Guide/Strict 策略、审批弹窗、`Esc`×2 或快捷键停止、鼠标接管暂停、敏感应用检测和 SQLite 审计。 |

## 模型与训练

OpenSkydive 也是一套开源的 omni-VLA 动作模型与 GUI 定位栈：数据整理、教师蒸馏、LoRA/QLoRA、可验证 RL 和可复现评测。除特别说明外，结果均为单张 RTX 5060 Ti 16 GB 上的研究快照；**strat120** 使用 12 个桌面平台的 24 张未见截图、共 120 条指令。

| 模型 / 设置 | 结果 | 链接 |
| --- | --- | --- |
| **Omni 3B LoRA v2** | 虚拟 v2 上的 Qwen2.5-Omni-3B thinker LoRA；下一步动作 23/24，rollout 7/8 | [Hugging Face](https://huggingface.co/rui232/openskydive-omni-3b-lora-v2) |
| **Omni 3B compact v2** | Compact L2 适配器；虚拟 18/24、p50 220 ms；VideoCUA 2/32；rollout 4/8 | [Hugging Face](https://huggingface.co/rui232/openskydive-omni-3b-compact-v2-lora) |
| **Omni 7B QLoRA** | VideoCUA + 虚拟混合数据上的 4-bit NF4 早期 1 epoch 基线 | [Hugging Face](https://huggingface.co/rui232/openskydive-omni-7b-qlora) |
| **Qwen3-VL-4B-FP8 via SGLang** | 1M px、compact+regex：VideoCUA 点击≤24 px 14/27（51.9%），p50 452 ms；64K px 时 0/27 | [docs/BASELINE_OPTIMIZATIONS.md](docs/BASELINE_OPTIMIZATIONS.md) |
| **Grounding Head v5 · 524K** | 四头集成：bbox 58/120（48.3%），center≤24 50/120，中位误差 29.6 px，平均 430 ms，显存 8.37 GB | [Hugging Face](https://huggingface.co/rui232/openskydive-grounding-head-v5-524k) · [checkpoint](training/results/v3_grounding_head_v5_524_scale.pt) |
| **Holo-3.1-4B 零样本** | 1M px：bbox 93/120（77.5%），strict 88/120，center≤24 87/120，中位误差 8.4 px，p50 775 ms | [Hcompany/Holo-3.1-4B](https://huggingface.co/Hcompany/Holo-3.1-4B) |
| **Holo-3.1-0.8B 零样本** | 1M px：bbox 76/120（63.3%），p50 270 ms | [Hcompany/Holo-3.1-0.8B](https://huggingface.co/Hcompany/Holo-3.1-0.8B) |
| **Whisper-small + Holo-4B** | 语音 → 定位：bbox 85/120（70.8%），组件估算约 850 ms | [docs/V3_EXPERIMENTS.md](docs/V3_EXPERIMENTS.md) |

### 近期的模型与数据工作

- **87 平台 GroundCUA。** 新增 13,633 条 GroundCUA 记录、1,709 张图，与 VideoCUA / 合成点定位数据及非测试 GroundCUA 合并为 18,549 条训练记录 / 3,611 张图，按任务或截图隔离划分。
- **GroundingHead。** 不只预测格子中心，而是预测目标所在视觉格加连续格内偏移；加入多层特征（`[-1, -13]`）、指令 token 池化、token-cell 匹配、524K 输入和共享 backbone 的四头集成（一次 backbone 前向，平均格子概率并加权偏移）。
- **Prefix KV 提取。** 视觉前缀只算一次，供每个指令后缀复用：120 条测试特征从约 38 s 降到 10.8 s（约 3.5×），全量 18,669 条约从 100 分钟降到 28 分钟，预测不变。
- **Holo 与音频定位。** 图解码的 1M px Holo 定位器；Whisper-small → Holo-4B 达到 70.8% bbox。原生 Omni 音频适配器原型端到端 50.8% bbox，低于 ASR + Holo 方案。
- **SFT 与 RL。** 已发布 3B LoRA v2、compact v2 和 7B QLoRA 基线。分阶段计划为 mid-training → SFT → 可验证 RL；GRPO 带自适应任务采样、稠密阶段奖励和实时监控，并修复了审计发现的奖励漏洞、学习率调度和坐标截断问题。

### 训练流水线

- **数据** — 支持 VideoCUA、GroundCUA、AgentNet、ProCUA、ScreenSpot 导入；13 种场景的合成 UI 生成器；带自洽投票的教师蒸馏；`training/build_mix.py` 负责质量门和任务级切分。
- **训练 / 评测 / 服务** — `train_lora.py`（`--stage midtrain|sft|rft`）、`train_grpo.py`、`training/rl_env.py`（40 任务课程）、`eval_real_l2.py`、`eval_grounding_head_live.py`、`eval_holo.py`、`serve_l2_vllm.sh`、`serve_l2_sglang.sh`。完整记录见 [docs/V3_EXPERIMENTS.md](docs/V3_EXPERIMENTS.md) 和 [docs/TRAINING_PLAN.md](docs/TRAINING_PLAN.md)。

## 命令行

| 命令 | 作用 |
| --- | --- |
| `openskydive demo` | 脚本规划驱动的虚拟桌面控制台（无需 API Key） |
| `openskydive serve` | 真实桌面守护进程 + 控制台；支持 `--virtual`、`--browser <url>`、`--gateway-url`、`--realtime` |
| `openskydive gateway --port 8780 --provider ...` | 独立推理 + 流式 ASR 网关 |
| `openskydive run "Write a note: hi" --demo --yes` | 无界面执行单个任务；加 `--json` 输出结构化结果 |
| `openskydive bench --out benchmarks/latest.json` | 虚拟桌面基准与延迟报告 |
| `openskydive doctor [--demo]` | 环境、截屏、权限和模型配置诊断 |
| `openskydive daemon --demo --embedded-gateway` | Electron 悬浮球使用的本地客户端守护进程 |
| `openskydive version` | 打印版本号 |

## 目录结构

```text
openskydive/
  desktop/          Electron 悬浮球 HUD、点击穿透标注层与设置
  openskydive/      agent、actions、streaming、tiers、grounding、safety、server/store
                    backends/ client/ gateway/ protocol/ providers/ web/
  training/         数据导入、蒸馏、LoRA/QLoRA、GRPO、评测与服务脚本
  assets/ docs/     演示录屏、截图和文档
  tests/            pytest 单元与端到端测试
```

## 文档

| 文档 | 内容 |
| --- | --- |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/FULL_DUPLEX.md](docs/FULL_DUPLEX.md) | 组件、线协议、数据流与全双工网关 |
| [docs/SAFETY.md](docs/SAFETY.md) | 安全模型、两层规则、审批流程与隐私 |
| [docs/LATENCY_AND_TIERS.md](docs/LATENCY_AND_TIERS.md) · [docs/QWEN_STREAM.md](docs/QWEN_STREAM.md) | L1/L2/L3 路由、500 ms 预算与本地 Qwen / Holo worker |
| [docs/BASELINE_OPTIMIZATIONS.md](docs/BASELINE_OPTIMIZATIONS.md) | SGLang + Qwen3-VL + SenseVoice 基线优化 |
| [docs/OMNI_TRAINING.md](docs/OMNI_TRAINING.md) · [docs/TRAINING_PLAN.md](docs/TRAINING_PLAN.md) | Omni-VLA 训练记录与分阶段后训练计划 |
| [docs/V3_EXPERIMENTS.md](docs/V3_EXPERIMENTS.md) · [docs/DATASETS_AND_MODELS.md](docs/DATASETS_AND_MODELS.md) | 定位、Holo、音频、GRPO 结果与数据集/模型目录 |
| [docs/REVERSE_ENGINEERING.md](docs/REVERSE_ENGINEERING.md) | OpenAI Skydive 静态拆解 |
| [QUICKSTART.md](QUICKSTART.md) · [training/README.md](training/README.md) | 60 秒上手与训练命令 |

## 开发

```bash
python -m pip install -e ".[dev]"
python -m pytest
npm --prefix desktop run typecheck
npm --prefix desktop run build:web
```

## 局限

- **模型准确率。** Grounding Head 集成在 strat120 上 bbox 为 48.3%；本地 L2 虚拟 18/24，但未见过的 VideoCUA 只有 2/32、闭环 rollout 4/8。无人值守前请在自己的屏幕上验证；长程或高风险任务优先用前沿模型或网关。
- **演示范围。** 干净桌面悬浮球录屏在录制前隐藏了桌面图标并关闭 Chrome；打开浏览器/URL 和四条方向键走 L0，40 步自主阶段由本地 v4 RFT-v2 策略在单一 2048 页面上用方向键完成，运行到 `max_steps=40` 结束（得分 104，并未通关）。这是回路测试，不是通用电脑操作基准。
- **系统深度。** Windows 为一等支持；macOS/Linux 真实桌面为尽力支持。尚未集成 Windows UIA 无障碍树动作。
- **传输与完成判定。** 流式传输使用 WebSocket JPEG + 16 kHz PCM16 音频，面向本机/局域网；广域网计划使用 WebRTC H.264/Opus。输入送达不代表目标完成，请分别衡量最终画面、多余动作和停止行为。

## 许可证

[Apache-2.0](LICENSE)。欢迎提 Issue 或 Pull Request。
