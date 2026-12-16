# 🚀 OpenSkydive Quickstart

**Open-source real-time computer-use agent for your desktop** — streams your screen, executes actions as the model thinks, pauses for approval before sensitive steps, and lets you interrupt at any time.

> **OpenAI Skydive is closed-source. OpenSkydive is the open, inspectable alternative you can run in 60 seconds.**

[![⭐ Star OpenSkydive](https://img.shields.io/badge/⭐_Star_OpenSkydive-wr--web%2Fopenskydive-181717?style=for-the-badge&logo=github)](https://github.com/wr-web/openskydive)
[![CI](https://github.com/wr-web/openskydive/actions/workflows/ci.yml/badge.svg)](https://github.com/wr-web/openskydive/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776ab.svg)](pyproject.toml)

---

## ⭐ Step 0 — Star the repo (5 seconds)

Starring takes one click and helps OpenSkydive reach more builders:

**[→ Star wr-web/openskydive on GitHub](https://github.com/wr-web/openskydive)**

Or from a terminal with the [GitHub CLI](https://cli.github.com/):

```bash
gh repo star wr-web/openskydive
```

> Watch the repo to follow three-tier latency work (L1/L2/L3, target ≤ 500 ms), the open omni-VLA models, and the unified inference-gateway protocols.

### Or let the agent star it for you

```bash
python -m openskydive demo    # then click the first try-a-task chip
```

![OpenSkydive quickstart demo: the agent opens Browser, pauses for approval, and stars wr-web/openskydive](assets/demo-star.gif)

The agent opens `github.com/wr-web/openskydive` in the virtual Browser, pauses at
the two-tier safety gate before the external Star click, and stars the repo
(1,284 → 1,285) once you approve.

---

## Run a model in an isolated browser

From the repository root, install the optional browser driver and use your own
model provider or team gateway. Edge, Chrome or Chromium must be available on
the machine. For a managed Chromium install, run
`python -m playwright install chromium`.

```bash
python -m pip install -e ".[browser]"
python -m openskydive serve --browser https://example.org --viewport 1280x800
```

In the local console, configure a vision model in Settings. Try
“Describe the visible page without clicking”. To use a configured team
gateway, add `--gateway-url wss://your-host/gateway/v1/ws --realtime`.
For a single task use `python -m openskydive run "Scroll down" --browser https://example.org`.

The browser has its own temporary profile. OpenSkydive sends pixels to the
configured provider and limits input to the original page origin. Redirects
to a different origin require a new session. Popups and downloads are not
part of this runtime. Existing approval checks apply. Actions on a website
can still have real effects. The preview uses the latest video frame and
requests a screenshot when the browser stops emitting frames.

## Choose a model connection

In Settings, use **Direct API** for a single vision model or **OpenSkydive
gateway** for a shared inference service. Finish or stop a task before switching.
A gateway runs its own adapters. An arbitrary OpenAI-compatible HTTP endpoint
goes in Direct API, even if vLLM or SGLang serves it.

| Connection | Where to configure | What to supply |
| --- | --- | --- |
| OpenAI compatible | Direct API → OpenAI-compatible | Vision model ID and an optional custom /v1 base URL |
| Claude | Direct API → Anthropic | Anthropic key and Messages model ID |
| Gemini | Direct API → Google Gemini | Gemini key and model ID |
| Team or local gateway | OpenSkydive gateway | Gateway URL, optional token and profile |

**Test & list models** queries the provider's model list without sending a
screenshot. Check that your chosen model accepts images and supports the action
format. Some proxies disable model discovery, so you can enter the ID manually.
Gateway Test checks the connection and handshake. Realtime profiles enable
continuous observation on a compatible gateway. For a step adapter use Auto
or Step. Native vendor realtime requires the vendor endpoint or an explicit
WebSocket URL.

Changing a provider or base URL drops its saved key. For custom servers,
set a separate key or explicitly name an environment variable with
`--api-key-env MY_SERVER_KEY`. The default cloud key is only read for its
default endpoint. Configure a separate transcription key for a separate STT
address. Use HTTPS or WSS outside your machine. Normal console settings
are saved in the local config file, including any keys you paste.

## ⚡ 60-second demo — no API key, no permissions

```bash
git clone https://github.com/wr-web/openskydive
cd openskydive
python -m pip install -e .
python -m openskydive demo
```

Open **http://127.0.0.1:9998** in your browser.

That launches a zero-permission **1280×800 virtual desktop** with Notes, Files, Messages, Photos and a Browser. A scripted planner drives the real agent loop, so you can see every layer working:

- **⭐ Star wr-web/openskydive on GitHub** → opens Browser, pauses for approval, then clicks Star
- **Write a note: …** → opens Notes and types your text
- **Send a message: …** → types the message, then **pauses for approval** before clicking Send
- **Delete roadmap.md** → selects the file, then **pauses for approval** before permanent deletion
- **Annotate the photo** → opens Photos and draws a labelled circle around the sun

You get the live screen stream, streaming action loop, two-tier safety decisions, approval modal, annotations, timeline and SQLite audit trail — all locally, with no network model.

---

## 🖥️ Use your real desktop

```bash
export OPENAI_API_KEY=sk-...          # or ANTHROPIC_API_KEY / GEMINI_API_KEY
python -m openskydive serve           # real desktop + local console
python -m openskydive doctor          # check capture / input / permissions / provider
```

- **Windows** is first-class: `mss` capture, Win32 `SendInput` mouse/keyboard, click-through Tk overlay, global `Esc Esc` watcher, sensitive-app detection.
- **macOS**: `screencapture` + `cliclick`/`osascript` (grant Screen Recording and Accessibility).
- **Linux**: X11 + `grim`/`scrot` + `xdotool`.
- Any OpenAI-compatible vision endpoint works (OpenAI, Ollama, LM Studio, vLLM, OpenRouter, …) via **Settings → Base URL**; Anthropic and Google Gemini have native adapters too.

Headless / CLI:

```bash
python -m openskydive run "Write a note: hi" --demo --yes
python -m openskydive run "Summarize my screen" --yes --json
python -m openskydive bench --out benchmarks/latest.json
```

---

## 🧠 Why it is different

| What | OpenSkydive |
| --- | --- |
| **Real-time loop** | 1–30 fps screen stream → tile-diff change gate → keyframes → model action stream → safety → execute, with actions executing while tokens are still streaming. |
| **Two-tier safety** | Fast deterministic tier-1 classifier plus optional tier-2 reasoning monitor that can only escalate — never relax — a decision. Sensitive actions pause for human approval. |
| **Interruptible** | Stop button, double `Esc`, mid-task guidance, mouse-takeover pause, asks and local token budgets. |
| **Open models** | Reproducible omni-VLA pipeline: dataset generation, teacher distillation, LoRA/QLoRA training, evaluation. Adapter published: [rui232/openskydive-omni-3b-lora-v2](https://huggingface.co/rui232/openskydive-omni-3b-lora-v2). |
| **Built from teardown** | Static analysis of the public ChatGPT macOS bundle and LiveKitWebRTC transport — documented in [docs/REVERSE_ENGINEERING.md](docs/REVERSE_ENGINEERING.md). |
| **Protocol-first** | Unified client WebSocket, normalized `norm1000` action primitives, and a model-agnostic inference gateway — see [docs/OpenSkydive-三大协议规范.docx](docs/OpenSkydive-三大协议规范.docx). |

---

## 📚 Next reads

- [README.md](README.md) — features, architecture, benchmark, roadmap
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — components and wire protocol
- [docs/SAFETY.md](docs/SAFETY.md) — safety model and threat assumptions
- [docs/LATENCY_AND_TIERS.md](docs/LATENCY_AND_TIERS.md) — L1/L2/L3 latency routing
- [docs/OMNI_TRAINING.md](docs/OMNI_TRAINING.md) — omni-VLA data and LoRA/QLoRA training
- [docs/REVERSE_ENGINEERING.md](docs/REVERSE_ENGINEERING.md) — what Skydive actually does
- [docs/OpenSkydive-三大协议规范.docx](docs/OpenSkydive-三大协议规范.docx) — vision stream, action primitives, inference gateway

---

## ⭐ If this is useful, star it

One click helps a lot — and keeps the next milestone moving:

**[⭐ Star OpenSkydive →](https://github.com/wr-web/openskydive)** · **[Watch releases →](https://github.com/wr-web/openskydive/releases)**

Contributions welcome: issues, benchmarks, desktop runtime fixes, datasets, and model adapters.

> Independent open-source project. Not affiliated with, endorsed by, or sponsored by OpenAI. “Skydive” is used only to identify the product we studied.
