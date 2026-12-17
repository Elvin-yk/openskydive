# OpenSkydive macOS 本地部署手册（Agent 可直接执行版）

> **目标读者**：本机 macOS 终端或本地编程 Agent。按步骤自上而下执行，即可在本地 Mac（Apple Silicon `arm64` 或 Intel `x86_64`）上完成安装、自检、接入推理网关/云端模型，并启动 **Chrome 浏览器模式** 或 **Electron 悬浮球真实桌面模式**。

---

## 0. 架构与所有仓库清单（先看一眼，避免拉错仓库/分支）

### 0.1 代码仓库

| 仓库 | 地址 | 分支 | 用途与说明 |
| :--- | :--- | :--- | :--- |
| **主仓库（本手册默认）** | `https://github.com/Elvin-yk/openskydive.git` | **`feat/whitebox-hybrid-kv`** | 已合并上游 `main`（`242402e`：1080P/4K-safe 帧协议、Holo-3.1-4B 定位、Electron 悬浮球）+ **白盒 `Qwen3.5-4B` Unified HybridCache** + **SenseVoice(zh) 流式语音打断** + **Open-Nav Chrome 运行时** + **macOS `RealRuntime` 4 项修复**（`mss` 内存抓屏、CoreGraphics 原生滚屏、`pbcopy` 中文输入、`url:/browser/Cmd` 快捷键映射）。 |
| 上游基准仓库（参考） | `https://github.com/wr-web/openskydive.git` | `main` (`242402e`) | 上游主干（已同步合并进上面的 `feat/whitebox-hybrid-kv`，**无需单独克隆**）。 |

### 0.2 模型与权重仓库（Mac 本地**不需要**下载大模型权重）

> **重要**：所有本地 GPU 推理网关（`qwen-hybrid`、`local-omni`、`qwen-stream`、`sglang`）均依赖 **Linux + NVIDIA CUDA**，不能直接跑在 macOS 上。Mac 作为轻量客户端（仅占 `< 300 MB` 内存，零 GPU 占用）连接远端 GPU 网关或云端视觉模型即可。

| 模型 / 组件 | 来源 | 运行位置 | Mac 本地是否需要下载 |
| :--- | :--- | :--- | :--- |
| **Qwen3.5-4B**（白盒 HybridCache 主模型） | HuggingFace: `Qwen/Qwen3.5-4B` | 远端 Linux A100（如 `boden-beijing-A100-8-node-02:/data/models/Qwen3.5-4B`） | **否** |
| **SenseVoice-Small int8 + Silero VAD**（流式语音 ASR + 打断） | HF: `csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17` + GitHub `k2-fsa/sherpa-onnx` `silero_vad.onnx` | 远端网关已内置（纯 CPU 0 VRAM）；若想在 Mac 本机离线语音识别也可装 | **连远端网关时不需要**；可选安装 |
| **Omni-3B LoRA v2 / Grounding Head / Holo-3.1-4B**（上游可选模型） | HF: `rui232/openskydive-omni-3b-lora-v2`, `rui232/openskydive-grounding-head-v5-524k`, `Hcompany/Holo3-4B` | 远端 Linux NVIDIA GPU（仅研究对比用） | **否** |

---

## 1. 本地 Agent 环境检查与依赖安装

### 1.1 检查系统环境

```bash
uname -a
sw_vers
python3 --version          # 需要 Python 3.10 ~ 3.13
node --version             # 仅 Electron 悬浮球需要（建议 Node.js >= 20 LTS）
ls -d "/Applications/Google Chrome.app" 2>/dev/null || echo "Google Chrome 未安装"
which brew uv cliclick 2>&1 || true
```

### 1.2 安装系统级工具（仅真实桌面模式需要 `cliclick`）

- 若只用 **模式 1（Chrome 浏览器模式）**：只需已安装 **Google Chrome**，跳过 `cliclick`。
- 若要用 **模式 2（Electron 悬浮球 + 控制整个 macOS 真实桌面）**：安装 `cliclick`：

```bash
brew install cliclick
```

### 1.3 克隆仓库并安装 Python 虚拟环境

> Electron 悬浮球会自动查找仓库根目录的 `.venv/bin/python`，请务必把虚拟环境建在仓库根目录的 `.venv`。

```bash
TARGET_DIR="${HOME}/openskydive"
if [ -d "${TARGET_DIR}/.git" ]; then
  git -C "${TARGET_DIR}" fetch --all --prune
  git -C "${TARGET_DIR}" checkout feat/whitebox-hybrid-kv
  git -C "${TARGET_DIR}" pull --ff-only origin feat/whitebox-hybrid-kv
else
  git clone -b feat/whitebox-hybrid-kv https://github.com/Elvin-yk/openskydive.git "${TARGET_DIR}"
fi

cd "${TARGET_DIR}"

# 优先使用 uv（更快），没有 uv 则用 python3 -m venv
if command -v uv >/dev/null 2>&1; then
  uv venv --python python3 .venv
  uv pip install --python .venv/bin/python -e ".[browser,dev]"
else
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip setuptools wheel
  .venv/bin/pip install -e ".[browser,dev]"
fi

chmod +x scripts/start_macos_client.sh scripts/peer_ws_bridge.py
```

- **可选（仅当需要在 Mac 本机离线跑 CPU 流式语音 ASR 时）**：
  ```bash
  .venv/bin/pip install -e ".[asr]"
  ```
- **可选（仅当要启动 Electron 悬浮球桌面客户端时）**：
  ```bash
  npm --prefix desktop ci
  npm --prefix desktop run build:web
  ```

### 1.4 自动化安装验收（Agent 必跑）

```bash
cd "${HOME}/openskydive"
.venv/bin/python -m pytest \
  tests/test_macos_real_runtime.py \
  tests/test_browser_runtime.py \
  tests/test_resolution.py \
  tests/test_protocol_and_gateway.py
.venv/bin/python -m openskydive doctor
```

预期结果：
- 上述 `pytest` 全部 **PASS**；
- `openskydive doctor` 显示 macOS `capture: mss (fast) + screencapture fallback`（若已装 `cliclick`，`input` 显示 `cliclick + CoreGraphics/osascript + pbcopy`）。

---

## 2. 接入模型后端（4 选 1，Agent 根据本机网络条件选择）

### 路线 A（推荐，全双工白盒 HybridCache + SenseVoice 中文语音打断）：连接远端 A100 网关

当前项目已有一台常驻运行的白盒 A100 网关：`boden-beijing-A100-8-node-02`（监听 `127.0.0.1:8780`，已加载 `Qwen3.5-4B` v6：Fused Triton DeltaNet + 有界 $O(1)$ Hybrid SWA + 0.71 ms 事务回滚 + 后台推测 ViT + `SenseVoice-Small int8 zh`）。

按你本机 Mac 具备的网络通道，任选一种接入（**优先 A0 纯国内直连**）：

#### 方式 A0：纯国内 HTTPS/WSS 反向代理直连（强烈推荐，零 SSH、零 VPN、实测 RTT ~35–45 ms）
将管理员私信提供的完整 WSS 网关地址（**必须保留完整 `/gateway/v1/ws` 后缀**，客户端据此自动推导 `health` / `audio/stream` 等 4 个端点）设为环境变量即可直接启动：

```bash
export OPENSKYDIVE_GATEWAY_URL="wss://<your-domestic-gateway-host>/<gateway-path>/gateway/v1/ws"

# 1. 验证健康检查（把 wss:// 换成 https://，把 /ws 换成 /health）
curl -sS --max-time 6 -w "\nRTT=%{time_total}s\n" \
  "https://<your-domestic-gateway-host>/<gateway-path>/gateway/v1/health"

# 2. 直接启动 Mac 浏览器模式（零权限最稳）
./scripts/start_macos_client.sh browser https://www.bilibili.com
```

> **关键代理避坑（必看）**：如果本机 Mac 开启了 **Clash / Surge / Mihomo** 等代理，务必把网关域名（例如 `evomind-tech.com`）加入 **`DIRECT` 直连规则**，否则流量经海外代理绕回国内会让 RTT 从 `~40 ms` 暴涨到 `500–600 ms`！

#### 方式 A1：SSH 隧道直连（若本机有博登 VPN / VPC SSH 权限，RTT ~20–40 ms）
若本机 Mac 已连博登 VPN 且有 `node-02`（或堡垒机）SSH 权限：

```bash
# 直连示例（请按本机 ~/.ssh/config 替换实际 host 别名或 user）
ssh -N -L 127.0.0.1:8780:127.0.0.1:8780 <ssh-host-for-node-02>
```

#### 方式 A2：经 `still.fail` 站间桥接（免 VPN，适合已接入同一工作区的 Mac Station）
若本机 Mac 运行了 `still.fail` 并已注入 `STILLFAIL_PEER_HTTP` 环境变量：

```bash
cd "${HOME}/openskydive"
.venv/bin/python scripts/peer_ws_bridge.py \
  --listen-host 127.0.0.1 \
  --listen-port 8780 \
  --upstream "${STILLFAIL_PEER_HTTP}/boden-beijing-A100-8-node-02/8780"
```

> **延迟说明**：中继站间转发 RTT 约 `0.3–1.5 s`，模型侧 A100 推理本身仅 `0.2–0.7 s`；若追求极致端到端流畅度，优先选方式 A1 直连或局域网同网段 GPU 服务器。

#### 方式 A3：在自有 Linux NVIDIA GPU 服务器上自建白盒网关（备选）
若需要在一台全新的 Linux GPU 服务器（≥ 16 GB 显存）上重新拉起白盒网关：

```bash
git clone -b feat/whitebox-hybrid-kv https://github.com/Elvin-yk/openskydive.git
cd openskydive
pip install -e ".[qwen-stream,asr]"

CUDA_VISIBLE_DEVICES=0 \
OPENSKYDIVE_HYBRID_CRUISE_PIXELS=262144 \
OPENSKYDIVE_HYBRID_INSPECT_PIXELS=1048576 \
OPENSKYDIVE_HYBRID_MAX_KV_TOKENS=16384 \
OPENSKYDIVE_STT_LANGUAGE=zh \
OPENSKYDIVE_STT_ACTIVE_SILENCE_MS=480 \
python -m openskydive gateway \
  --provider qwen-hybrid \
  --model /path/to/Qwen3.5-4B \
  --stt-backend sensevoice \
  --host 127.0.0.1 \
  --port 8780 \
  --preload
```

#### 路线 A 连通性验收（必须通过）

```bash
curl -sS --max-time 6 http://127.0.0.1:8780/gateway/v1/health
```

必须返回包含 `"ok": true`、`"stt_streaming": true` 与 `"sensevoice-small-int8+silero-vad(cpu,lang=zh)"` 的 JSON。

---

### 路线 B（免 GPU、免 VPN）：直接使用本机已登录的 Codex CLI

```bash
codex login status   # 确认已登录 ChatGPT
```

启动命令见下方 Step 3.3（`./scripts/start_macos_client.sh codex`）。注意：Codex CLI 仅支持文字直连，不含远端白盒 HybridCache 和流式语音打断。

---

### 路线 C（免 GPU、免 VPN）：云端视觉 API（OpenAI / Gemini / Anthropic / 阿里百炼等）

通过环境变量传入密钥（不要把密钥写进 git 仓库）：

```bash
# 示例 1：OpenAI / 兼容接口（如阿里百炼 Qwen-VL、DeepSeek 等）
export OPENAI_API_KEY="<your-key>"
.venv/bin/python -m openskydive serve \
  --browser https://www.bilibili.com \
  --provider openai \
  --base-url "https://api.openai.com/v1" \
  --model "gpt-4o" \
  --host 127.0.0.1 --port 9998

# 示例 2：Gemini
export GEMINI_API_KEY="<your-key>"
.venv/bin/python -m openskydive serve \
  --browser https://www.bilibili.com \
  --provider gemini \
  --model "gemini-2.5-flash" \
  --host 127.0.0.1 --port 9998
```

---

### 路线 D（Apple Silicon ≥ 16 GB 统一内存，纯本地离线）

Mac 上用 `mlx-vlm` 或 `ollama` 暴露 OpenAI 兼容视觉接口，再让 OpenSkydive 直连（无白盒 HybridCache，速度取决于本地 M 芯片算力）：

```bash
# 例：使用 mlx-vlm 或 ollama 在 127.0.0.1:8080/v1 提供 Qwen2.5-VL / Qwen3-VL 服务后：
.venv/bin/python -m openskydive serve \
  --browser https://www.bilibili.com \
  --provider openai \
  --base-url "http://127.0.0.1:8080/v1" \
  --api-key "local" \
  --model "<served-model-name>" \
  --host 127.0.0.1 --port 9998
```

---

## 3. 启动 Mac 客户端（按需选一种模式）

### 3.1 模式 1：托管 Chrome 浏览器模式（最稳、免 macOS 系统权限）

适合先快速跑通语音+纯像素操控网页（B 站、小红书等），**不需要**授予「屏幕录制」或「辅助功能」权限：

```bash
cd "${HOME}/openskydive"
OPENSKYDIVE_GATEWAY_URL=http://127.0.0.1:8780 \
  ./scripts/start_macos_client.sh browser https://www.bilibili.com
```

启动后自动打开 `http://127.0.0.1:9998`：
- **语音操控**：点击顶部 **`Audio ▸`**（浏览器弹窗点「允许麦克风」），直接说「打开浏览器」「给我用浏览器打开哔哩哔哩」「哦不对」「打开小红书」「关闭我所有的 tab」即可实时体验全双工打断；
- **文字操控**：底部输入框输入如 `点击页面顶部的搜索框`、`向下滚动页面`。

> **关键环境变量说明**：脚本已自动设置 `OPENSKYDIVE_BROWSER_OPEN_NAV=1` 并省略 `--vision-only`，以允许统一模型在浏览器内自由打开/切换任意网址与多标签；若你想强制锁死单页纯像素、禁止打开新网址，可去掉 `OPENSKYDIVE_BROWSER_OPEN_NAV=1` 并追加 `--vision-only`。

---

### 3.2 模式 2：Electron 悬浮球 + 真实 macOS 桌面模式（直接操控本机真实 Chrome 与系统窗口）

#### 第一步：用户手动授予 macOS 权限（Agent 无法代点系统安全弹窗）

打开 **系统设置 → 隐私与安全性**，对 **运行命令的终端（Terminal / iTerm2 / Cursor）** 以及首次弹出的 **Electron** 勾选授权：
1. **屏幕录制（Screen Recording）** — 允许 `mss` / `screencapture` 实时截屏
2. **辅助功能（Accessibility）** — 允许 `cliclick`、CoreGraphics 滚屏与 System Events 键鼠注入
3. **麦克风（Microphone）** — 允许 Electron HUD WebAudio 16kHz 连续语音采集

> **注意**：勾选「屏幕录制」和「辅助功能」后，**必须完全退出并重开终端/Electron** 才会生效。

#### 第二步：一键启动 Electron 悬浮球

```bash
cd "${HOME}/openskydive"
OPENSKYDIVE_GATEWAY_URL=http://127.0.0.1:8780 \
  ./scripts/start_macos_client.sh desktop
```

- **默认安全建议**：首次测试真实桌面时，点击悬浮球右上角设置，把安全策略先选为 **Guide**（只读指导）或 **Strict**（每次点击/按键前弹窗确认），确认点击位置与 Retina 缩放无误后再切到 **Standard**。
- **全局快捷键**：
  - `Cmd + Shift + Space`：展开/聚焦文字输入（任务运行中可随时插话改方向）
  - `Cmd + Shift + V`：开始/停止连续流式语音输入（支持语音实时打断）
  - `Cmd + Shift + X` 或 **双击 `Esc`**：紧急停止一切操作

---

### 3.3 模式 3：零 GPU 零权限烟雾测试 & Codex CLI 启动

```bash
cd "${HOME}/openskydive"

# 1. 零权限虚拟桌面烟雾测试（验证安装无问题）
./scripts/start_macos_client.sh demo

# 2. 直连本机已登录的 Codex CLI 控浏览器
./scripts/start_macos_client.sh codex https://www.bilibili.com
```

---

## 4. 本地 Agent 自动化验收清单（执行完请逐项回报用户）

本地 Agent 部署完成后，依次确认以下 5 项并将结果回报给用户：

1. **Git 版本核对**：`git -C ~/openskydive rev-parse --abbrev-ref HEAD && git -C ~/openskydive log -1 --oneline` → 确认在 `feat/whitebox-hybrid-kv` 最新提交。
2. **核心单测全绿**：`pytest tests/test_macos_real_runtime.py tests/test_browser_runtime.py tests/test_resolution.py tests/test_protocol_and_gateway.py` → 0 failed。
3. **系统能力体检**：`.venv/bin/python -m openskydive doctor` → macOS capture/input 状态正常。
4. **网关连通性**（若走路线 A）：`curl -sS http://127.0.0.1:8780/gateway/v1/health` → `"ok": true`, `"stt_streaming": true`。
5. **端到端冒烟**：
   - 先启 `./scripts/start_macos_client.sh browser` 并确认 `curl -sf http://127.0.0.1:9998/api/health` 返回 `200`；
   - 若用户需要真实桌面模式，提醒用户手动勾选 **屏幕录制 + 辅助功能 + 麦克风** 权限后重启悬浮球。

---

## 5. 常见故障速查表

| 现象 | 原因 | 解决方法 |
| :--- | :--- | :--- |
| 真实桌面截屏一片空白/只看到桌面壁纸 | macOS 未授予「屏幕录制」权限或授权后未重启终端 | 系统设置 → 隐私与安全性 → 屏幕录制，勾选终端/Electron，**完全退出重开** |
| 点击/输入无反应或报 `cliclick is required` | 未装 `cliclick` 或未授予「辅助功能」权限 | `brew install cliclick`，并在隐私与安全性 → 辅助功能勾选终端/Electron |
| Retina 屏幕上点击偏移 2 倍 | 极少数外接多屏 DPI 比例异常 | 先用单主屏测试；或设 `OPENSKYDIVE_CAPTURE_BACKEND=screencapture` 对比排查 |
| 跨站连接 `node-02:8780` 体感慢 | 走了公网中继（RTT `1–1.5 s`）而非直连 | 优先用博登 VPN + SSH `-L` 直连（方式 A1），将 RTT 压到 `< 40 ms` |
| Chrome 模式下无法打开其他网址 | 传了 `--vision-only` 或未设 `OPENSKYDIVE_BROWSER_OPEN_NAV=1` | 直接使用 `./scripts/start_macos_client.sh browser` |
