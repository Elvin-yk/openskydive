# Omni / VLA-style model & data strategy

Skydive's speed and interruptibility come from a **real-time omni model** on the
server side: a continuous screen-video stream + microphone/system-audio stream
go in, and action commands stream back and are executed immediately. An
open-source rival therefore needs more than a prompt around a VLM — it needs
the right **data**, **action representation**, **temporal context**, and a
**streaming runtime**.

This document records the model/data architecture we are building in
OpenSkydive, what is implemented and measured, and the roadmap toward frontier
VLA/omni techniques.

---

## 1. What frontier VLA / omni / GUI-agent work teaches us

| Family | Representative work | Key ideas we borrow |
| --- | --- | --- |
| **VLA (Vision-Language-Action)** | RT-2, OpenVLA, Octo, π0 / π0.5, GR00T | Unified action tokens / discretized coordinate bins; action **chunking** (predict k future actions per observation); temporal observation context; large diverse trajectory datasets; closed-loop evaluation; flow-matching / diffusion action heads for continuous actions. |
| **Omni LLMs** | Qwen2.5-Omni / Qwen3-Omni, Gemini Live, GPT realtime | **Early-fusion** audio + vision encoders into one LM; duplex streaming (listen while acting); incremental token output; interruption events that cancel in-flight generation; low-latency chunked audio/video encoding. |
| **GUI / computer-use agents** | Skydive (GPT‑6.1 Terra harness), Claude computer use, UI-TARS, AguVis, OpenCUA, OSWorld agents | Screenshot + instruction → grounded click/type/key actions; coordinate grounding loss; accessibility tree/tool hybrid; trajectory SFT then RL with environment verifiers; memory/task state; always-on safety monitor. |

Design implications for OpenSkydive:

1. **Action space is part of the architecture.** Free-form pixel coordinates in
   JSON work but are sample-inefficient. Discretized/normalized coordinates,
   explicit action tokens, and **action chunks** materially change accuracy and
   latency.
2. **Temporal context matters.** A single screenshot cannot tell whether a click
   worked; a previous frame (or streaming video) can. Our dataset v2 and engine
   now support two-frame temporal input.
3. **Chunking reduces model calls.** Predicting two consecutive actions when
   deterministic (as Skydive does with batched `computer.commands`) halves the
   round-trips for routine steps while keeping safety checks per action.
4. **Data diversity & verifier-driven training.** Synthetic expert trajectories
   are cheap but narrow; teacher distillation + public datasets + closed-loop
   rejection sampling/RL are needed for robustness.
5. **Streaming runtime is the latency lever.** Token-streamed actions executed
   while generation continues (already implemented), audio+video input hooks
   (implemented at the WebSocket/engine boundary), and a duplex realtime model
   session (roadmap) are what make interruption feel instant.

---

## 2. OpenSkydive model architecture (current experiment)

- **Base model**: `Qwen/Qwen2.5-Omni-3B` (Thinker: Whisper-style audio encoder +
  SigLIP-style vision encoder + Qwen2.5 LM; ~12 GB bf16 checkpoint).
- **Adaptation**: LoRA (`r=16`, `alpha=32`, dropout 0.05) on the thinker LM
  attention/MLP projections (`q,k,v,o,gate,up,down`), audio/vision towers frozen,
  bf16, gradient checkpointing, response-only loss masking (prompt + media tokens
  masked with `-100`).
- **Inputs**: system prompt (action schema) + user turn:
  - current 1280×800 desktop screenshot;
  - optional previous screenshot (`prev_image`, temporal context) — v2 dataset;
  - optional spoken instruction WAV (English/Zira or Chinese/Huihui) — omni
    audio-conditioned records;
  - optional recent-history text.
- **Outputs**:
  - single action JSON: `{"thought":…, "message":…, "action":{…}}`;
  - batched action chunk (VLA-style): `{"thought":…, "message":"", "actions":[{…},{…}]}`
    — supported both by the training data/scripts and by the runtime
    (`actions.parse_plans` + `AgentEngine` execute each action sequentially with
    per-action safety checks);
  - **VLA action-token codec** (`openskydive/action_codec.py`): every action can
    be encoded as special tokens (`<|act_click|>`, `<|act_type|>`, …) with
    coordinates quantized into 0–999 bins (`<|x_076|>`) plus chunk framing
    (`<|chunk_bos|> … <|act_sep|> … <|chunk_eos|>`). Round-trip tested; provides
    the canonical vocabulary for future action-token / action-head training.
- **Runtime companions**:
  - token streaming + incremental JSON-object parsing (actions execute before the
    model finishes generating);
  - two-frame temporal context toggle in Settings (`temporal_context`);
  - PCM16 microphone streaming over WebSocket to an optional realtime session
    hook;
  - deterministic tier-1 safety + optional tier-2 reasoning monitor outside the
    model (so the learned policy never bypasses safety).
- **Scale-up to ~11B**: `Qwen/Qwen2.5-Omni-7B` (5.07B thinker + audio/vision
  towers ≈ 11B total, 22.4 GB bf16 checkpoint) trained with 4-bit NF4 QLoRA
  (`--load-in-4bit`, double quant, bf16 compute, `prepare_model_for_kbit_training`
  + gradient checkpointing) in `training/train_lora.py` / `evaluate_omni.py`.
  A smoke step on the RTX 5060 Ti 16 GB peaked at 12.9 GB VRAM with 40.4M
  trainable params.
- **Low-latency L2 variant**: `--compact` trains the compact command DSL
  (`openskydive/compact.py`; ~3× fewer target tokens than JSON) for a ≤500 ms
  end-to-end target; `--swa-window N --swa-global-every G` configures hybrid
  sliding-window attention layers MiMo-style (layer 0 + every G+1-th layer
  global, rest sliding). See [LATENCY_AND_TIERS.md](LATENCY_AND_TIERS.md) for
  the L1/L2/L3 routing and Xiaomi MiMo / DeepSeek MLA-DSA references.

### Streaming Video-to-Action architecture

The reference design splits realtime computer use into two visual models with
different latency budgets, fed by an always-on cheap screen-diff front-end:

```
Desktop Capture 30-60 FPS (server frame loop supports 1-30 FPS)
   -> screen diff / local-change + keyframe detection       [streaming.py: ScreenDiffDetector]
       -> fast visual model 0.5-1B: UI changed? button usable? page ready?
          [FastUICheckHook slot + deterministic UI state machine; heuristic fallback]
       -> streaming vision model 4-11B: understand task, history text memory,
          predict next actions                                  [Qwen2.5-Omni-3B / 7B + agent.py]
   -> action validation & scheduling (parse_plans -> TwoTierSafety -> confirm/execute)
   -> Mouse / Keyboard (VirtualRuntime / RealRuntime)
```

| Stage | Status in OpenSkydive |
| --- | --- |
| Desktop capture + diff / local-change / keyframes | Implemented: `openskydive/streaming.py`, wired into `server.frame_loop`; 64×40 grayscale signature, 16×10 tile grid, connected change regions, keyframe on first/large/periodic, bounded 3-keyframe memory ring; `/api/status` + frame payloads expose `streaming` and `perf.diff_ms`. |
| Fast UI check (0.5-1B) | Interface implemented: `apply_fast_ui_hook` lets a small VLM override `ui_ready` / `ui_state` / `reason`; the deterministic state machine (`initial → changing → settling → ready`, stability counter) is the always-on fallback. A dedicated 0.5–1B checkpoint is not trained yet. |
| Streaming vision-action policy (4-11B) | 3B LoRA (bf16) and 7B QLoRA (4-bit NF4) on `Qwen2.5-Omni`: streaming action JSON + 2-action chunks, two-frame temporal context, optional audio WAV instruction, recent text history + persistent memory in the system prompt. |
| Action validation & scheduling | Incremental JSON parser executes actions while tokens stream; per-action two-tier safety; `ask`/confirm/stop/budget/mouse-takeover interrupts. |
| Mouse / keyboard | VirtualDesktop demo runtime + Windows real runtime (SendInput, mss, overlay, Esc×2). |

---

## 3. Data engine

### 3.1 Virtual expert trajectories (deterministic, Apache-2.0)

`training/generate_virtual_dataset.py` drives the virtual desktop with the
scripted expert planner and records observations + targets:

| Dataset | Records | Contents | Size |
| --- | --- | --- | --- |
| `training/data/virtual` (v1) | 131 train / 49 eval | 48 tasks (EN/ZH), 39 unique 1280×800 JPEG frames, 16 synthesized WAVs (60 audio records) | ~5.5 MB |
| `training/data/virtual_v2` | 227 train / 85 eval | v1 + `prev_image` temporal pairs (157 train) + 2-action chunk records (96 train) | ~5.6 MB |
| `training/data/videocua_sample` | 245 train / 54 eval (incl. chunks; 179 single + 120 chunks) | 4 ServiceNow **VideoCUA** apps (59 tasks, 178 unique frames, ~13 MB; MIT) converted from real 30/60 fps recordings + cursor/keyboard logs | ~13 MB |

Generated with:

```bash
python training/generate_virtual_dataset.py                      # v1
python training/generate_virtual_dataset.py --out training/data/virtual_v2 --prev-frame --chunks
python training/import_videocua.py --raw-dir <extracted_videocua> --out training/data/videocua_sample \
  --max-actions-per-task 20 --chunks                              # or --fetch-apps "OnlyOffice Forms,GrassGIS,PDFedit,KDevelop"
python training/merge_datasets.py training/data/virtual_v2 training/data/videocua_sample --out training/data/mixed_omni_vla
```

The dataset JSONL schema is documented in [training/README.md](../training/README.md);
validate the committed datasets with:

```bash
python training/check_dataset.py training/data/virtual training/data/virtual_v2 training/data/videocua_sample
# all valid: disjoint train/eval task IDs, deduped frames, valid actions/coordinates/labels
```

### 3.2 Teacher distillation & open datasets

- `training/distill_teacher.py` labels additional tasks/frames with any
  OpenSkydive provider (OpenAI-compatible endpoint, Anthropic, Gemini) into the
  same schema, validating outputs with the action parser. If a local/remote
  GPT‑6.3 Astra endpoint is available, pass it via `TEACHER_BASE_URL` /
  `TEACHER_API_KEY` / `--model`; otherwise Gemini 4 / Claude 5.5 (via
  Antigravity) or open vision models can be used for teacher labels.
  (This machine has no script-callable GPT‑6.3 Astra endpoint configured; local
  `agy` exposes Gemini 4 / Claude 5.5, and ZCode exposes DeepSeek models.)
- **VideoCUA** (ServiceNow, Hugging Face `ServiceNow/VideoCUA`, MIT license,
  CUA-Suite / arXiv:2603.24440): ~10K human-demonstrated desktop tasks across 87
  professional apps, 30/60 fps screen recordings + `action_log.json`
  (CLICK / DRAG_TO / SCROLL / TYPING / PRESS / HOTKEY, GroundCUA element IDs,
  ~26 GB in 87 per-app ZIPs). `training/import_videocua.py` downloads selected
  app ZIPs on demand (`--fetch-apps`), samples the frame before each executable
  action with OpenCV, rescales coordinates to resized 1280-wide frames, skips
  hover/`MOVE_TO` noise, pairs mouse-down/drag, maps termination to `done`,
  adds `prev_image` + history + optional 2-action chunks and builds task-level
  train/eval splits. The committed 4-app sample has 59 tasks → 299 records
  (245 train / 54 eval) and validates with `check_dataset.py`.
  `training/merge_datasets.py` merges it with the virtual dataset (472 train /
  139 eval; balanced 256/48 subset for the 7B QLoRA run).
- **CUA-Suite / ecosystem datasets & models** (full catalog, licenses, importer
  commands and watcher policy: [DATASETS_AND_MODELS.md](DATASETS_AND_MODELS.md)):
  - **GroundCUA** (ServiceNow, MIT, arXiv:2511.07332): 3.56M+ human-verified
    element annotations over 56K screenshots and 87 apps — *where to click*.
    `training/import_groundcua.py` converts bbox annotations into click
    grounding records (center point + label + instruction templates, scaled bbox
    kept). Associated model: **GroundNext-7B-V0** (Qwen2.5-VL-7B, Apache-2.0;
    52.9% ScreenSpot-Pro, 67.7% OSWorld-G; GroundNext-3B in the paper).
  - **NightWatch-Data** (Apache-2.0, arXiv:2611.28947): 16,205 desktop decision
    points (+7,316 settledness, 50,040 SynthWeb) — *when to click / wait /
    cancel*. `training/import_nightwatch.py` exports decision records and derives
    `wait`/`continue`/`cancel` + `wait`/`wake`/`interrupt`/`void` via
    `openskydive.streaming.watcher_decision`. Associated model:
    **NightWatch-0.8B** (0.85B Decision 3.0 on Qwen3.5-0.8B, Apache-2.0) — fits
    the fast 0.5–1B watcher slot and returns question-bank probabilities via the
    `FastUICheckHook` `{"watcher": ...}` output.
  - **AgentNet** (xlangai, MIT, OpenCUA arXiv:2508.09123, 22.6K desktop tasks
    across Win/macOS/Ubuntu, avg 18.6 steps): multi-step planning with long CoT.
    `training/import_agent_trajectories.py --format agentnet` maps normalized
    PyAutoGUI commands to OpenSkydive actions. Associated models:
    **OpenCUA-7B/32B/72B**.
  - **ProCUA-SFT** (NVIDIA, CC BY 4.0, arXiv:2606.17321; 93,566 trajectories ≈
    3.1M step samples): large-scale synthetic SFT; UI-TARS-7B fine-tuned on it
    reports 45.0% OSWorld (+18.7 pp). Converted by
    `training/import_agent_trajectories.py --format procua`.
  - Recommended mixture: **VideoCUA (temporal interaction) + GroundCUA (click
    grounding) + NightWatch-Data (wait/continue/cancel decisions)**; AgentNet and
    ProCUA-SFT add multi-step planning and scale. NightWatch data supervises the
    watcher model rather than action SFT; GroundCUA/AgentNet/ProCUA trajectories
    join the omni-VLA action mixture.
- Other open datasets (via `training/import_public_dataset.py` with per-dataset
  field mapping): OSWorld/OSWorld 2.x, GUI-World, AITW, Mind2Web,
  ShowUI/OS-Atlas grounding data, ShareGPT‑4o/LLaVA‑OneVision instruction data.
  Respect each dataset's license and attribution (VideoCUA and GroundCUA are
  MIT; AgentNet MIT; NightWatch Apache-2.0; ProCUA-SFT CC BY 4.0).
- Planned data improvements: randomized layouts/window positions for grounding
  generalization, multi-app tasks, error-recovery/denial trajectories,
  anchor/no-op negatives, scaled audio variants, and teacher-labelled samples.

---

## 4. Experiments & results

Training/evaluation harness: `training/train_lora.py`,
`training/evaluate_omni.py`. Metrics:

- **next-action exact match** on held-out single-action eval records (greedy
  decoding; functional action fields compared, labels ignored for clicks);
- **closed-loop task success** on the 13 held-out tasks: fresh `VirtualDesktop`,
  up to 8 model calls per task, success = goal state reached (note text, sent
  message, deleted file, drawn annotation); `--audio-rollout` uses WAV
  instructions for tasks that have them;
- runtime benchmark (`python -m openskydive bench`): 5/5 tasks, p50 ≈ 170–210 ms
  / p95 ≈ 230–260 ms with the scripted planner (zero step delay; machine-load
  dependent; latest report in `benchmarks/latest.json`).

### Local v2 run (Qwen2.5-Omni-3B LoRA, temporal two-frame + action chunks)

Run on a single local NVIDIA RTX 5060 Ti 16 GB (torch 2.11 cu128, bf16).
`--image-max-pixels 262144` caps the vision encoder so bf16 + LoRA peaks at
~13.4 GB VRAM.

```bash
python training/train_lora.py --data training/data/virtual_v2 --include-chunks \
  --output training/outputs/qwen25-omni-3b-lora-v2 --epochs 2 --grad-accum 8 --lr 1e-4 \
  --image-max-pixels 262144
```

Training summary (`training/results/v2_lora_train_summary.json`): 227 train
records (96 chunk, 157 with `prev_image`), 56 optimizer steps in 993 s (16.5 min),
trainable params 29.9 M / 4.74 B (0.63%), loss 1.224 → 0.068 (mean 0.331), max
VRAM 13.44 GB.

Evaluation reproduces with `--audio-rollout --prev-frame --rollout-steps 6
--max-tasks 8 --image-max-pixels 262144`, evaluating the first 8 of the 13
held-out tasks (results in `training/results/v2_local_eval_base.json` and
`v2_local_eval_lora.json`):

```bash
python training/evaluate_omni.py --data training/data/virtual_v2 --prev-frame \
  --rollout-steps 6 --max-tasks 8 --audio-rollout --image-max-pixels 262144 \
  --out training/results/v2_local_eval_base.json
python training/evaluate_omni.py --data training/data/virtual_v2 --prev-frame \
  --rollout-steps 6 --max-tasks 8 --audio-rollout --image-max-pixels 262144 \
  --adapter training/outputs/qwen25-omni-3b-lora-v2 \
  --out training/results/v2_local_eval_lora.json
```

| Model | Next-action exact | Parsed JSON | Avg latency | Closed-loop success (8 tasks, ≤6 steps) |
| --- | --- | --- | --- | --- |
| Qwen2.5-Omni-3B base | 2/24 (8.3%) | 12/24 (50%) | 4.39 s | 0/8 (0%) |
| + v2 LoRA adapter | **23/24 (95.8%)** | **24/24 (100%)** | 8.52 s | **7/8 (87.5%)** |

The single closed-loop miss (t009, audio instruction) typed “Meet the team at
9:30 in the morning.” instead of the requested “nine thirty” and then stopped
with `done`; every other task finished in 3–5 model calls. Latency is on-device
bf16 generation with no batching or inference server (not a real-time claim).

The v2 adapter, model card, Qwen Research License and result JSONs are published
on Hugging Face as
[`rui232/openskydive-omni-3b-lora-v2`](https://huggingface.co/rui232/openskydive-omni-3b-lora-v2)
(non-commercial research/evaluation only; upload with `training/push_to_hf.py`).

### Kaggle T4 experiment (fp16, r=32, 3 epochs) — completed

The same v2 omni-VLA recipe ran on Kaggle on a single Tesla T4 (16 GB; T4×2 is
two separate cards, not 32 GB):

- Kernel: `https://www.kaggle.com/code/r0gerth4t/openskydive-omni-v2-fp16-lora`
  (private), dataset `r0gerth4t/openskydive-omni-bundle`.
- Config: `--dtype fp16 --lora-r 32 --lora-alpha 64 --epochs 3 --include-chunks
  --image-max-pixels 262144`, GradScaler enabled. Kaggle torch 2.11.0+cu130,
  transformers 5.20.2, peft 0.21.2; preinstalled `torchao` 0.10 was uninstalled
  because current PEFT requires ≥ 0.16 when torchao is present.
- Training: 227 records, 3 epochs, 85 optimizer steps, 59.87M trainable params
  (1.251%), loss 1.2347 → 0.0083 (mean 0.1591), 2855.5 s (47.6 min), max VRAM
  13.83 GB (`training/results/v2_kaggle_train_summary.json`).
- Evaluation (`training/results/v2_kaggle_eval_base.json` /
  `v2_kaggle_eval_lora.json`, same 24-record / 8-task subset):

  | Model (T4 fp16) | Next-action exact | Parsed JSON | Avg latency | Closed-loop (8 tasks, ≤6 steps) |
  | --- | --- | --- | --- | --- |
  | Qwen2.5-Omni-3B base | 1/24 (4.2%) | 12/24 (50%) | 5.63 s | 0/8 (0%) |
  | + v2 LoRA (r=32, 3 epochs) | **23/24 (95.8%)** | **24/24 (100%)** | 10.30 s | **7/8 (87.5%)** |

  This independently replicates the local RTX 5060 Ti result (23/24, 7/8) on
  T4/fp16. The 246 MB `v2_kaggle_lora_adapter.zip` output was downloaded and
  kept outside the repo; the JSON results are committed. GPU weekly quota before
  launch was 26.91 h remaining (T4 runtime ~57 min including eval).

### Colab note

An earlier Colab L4 session (`omni-lora-1215`) was started for the v1 baseline
(131 records, single frame) and passed environment/processor sanity checks
(L4 23 GB, torch 2.14.1+cu130, verified prompt/full token-prefix alignment),
but the ephemeral session was reclaimed before results could be retrieved
(~1.41 compute units consumed; no active session remained). Local v2 above
supersedes it; `training/colab_sanity.py` / `training/colab_run_all.py` remain
for reruns.

### Baseline v1 run (single frame + audio, 131 train records)

<!-- RESULTS:BASELINE -->
Not completed: the Colab L4 session ended before outputs were retrieved and the
local v2 run supersedes it, exercising the same base model and LoRA recipe with
the richer v2 supervision. Colab L4 bundle scripts remain in
`training/colab_*.py`.
<!-- /RESULTS:BASELINE -->

---

## 5. Toward VLA / frontier-level capability: roadmap

| Layer | Current (v0.1) | Next |
| --- | --- | --- |
| **Action representation** | JSON action tokens, pixel coordinates, optional 2-action chunks; `action_codec.py` implements special action tokens + 0–999 coordinate bins + chunk framing | Wire action tokens into the training targets and a dedicated action head / weighted action-token loss; optional flow-matching/diffusion head for continuous cursor trajectories |
| **Observation** | Model-free tile-diff/keyframe/UI-ready monitor (`streaming.py`) wired into the 1–30 fps server frame loop with a 0.5–1B fast-check hook; single frame or two-frame temporal context; audio WAV instructions | Train the 0.5–1B fast UI-check model on streamed frames; feed keyframe sequences + audio chunks through a duplex realtime adapter (Gemini Live / OpenAI Realtime / local omni server), visual-token compression, region-of-interest crops for high-res screens |
| **Policy learning** | Supervised LoRA SFT on deterministic expert + teacher distillation hooks | Rejection-sampling/RL from the virtual desktop verifier, DAgger-style recovery data, preference data for ask/refuse, co-training with open GUI/robot datasets |
| **Runtime** | Streaming token parse + immediate execution, per-action safety, Stop/Esc×2/takeover, budget stop | Speculative action chunks with per-action safety gates, server-side realtime session, WebRTC H.264/Opus transport, native Windows UIA/AX grounding |
| **Safety** | Deterministic tier‑1 + optional tier‑2 reasoning monitor, sensitive-app regex | Parallel safety probe on streaming tokens/actions, ML safety classifier trained on labelled trajectories, biometric approval |

### Hardware & compute notes

- Local GPU: NVIDIA RTX 5060 Ti 16 GB — the v2 LoRA train and base/LoRA
  evaluations above ran here (torch 2.11 cu128, bf16, `--image-max-pixels
  262144`, peak 13.44 GB VRAM).
- Cloud: Google Colab L4 24 GB (~2.73 CU/hr) and Kaggle T4×2 (16 GB each) are
  optional alternatives when a 16 GB card is unavailable; `training/colab_*.py`
  bundle the scripts for those hosts. Kaggle T4 uses `--dtype fp16`; local
  RTX 5060 Ti runs bf16.
- A 3B student is a feasibility/measurement vehicle, not a claim of parity with
  GPT‑6.1 Terra. Parity requires a larger base model (or frontier API),
  orders-of-magnitude more diverse trajectories, and closed-loop RL.
