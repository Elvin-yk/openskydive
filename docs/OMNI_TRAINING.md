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
    per-action safety checks).
- **Runtime companions**:
  - token streaming + incremental JSON-object parsing (actions execute before the
    model finishes generating);
  - two-frame temporal context toggle in Settings (`temporal_context`);
  - PCM16 microphone streaming over WebSocket to an optional realtime session
    hook;
  - deterministic tier-1 safety + optional tier-2 reasoning monitor outside the
    model (so the learned policy never bypasses safety).

---

## 3. Data engine

### 3.1 Virtual expert trajectories (deterministic, Apache-2.0)

`training/generate_virtual_dataset.py` drives the virtual desktop with the
scripted expert planner and records observations + targets:

| Dataset | Records | Contents | Size |
| --- | --- | --- | --- |
| `training/data/virtual` (v1) | 131 train / 49 eval | 48 tasks (EN/ZH), 39 unique 1280×800 JPEG frames, 16 synthesized WAVs (60 audio records) | ~5.5 MB |
| `training/data/virtual_v2` | 227 train / 85 eval | v1 + `prev_image` temporal pairs (157 train) + 2-action chunk records (96 train) | ~5.6 MB |

Generated with:

```bash
python training/generate_virtual_dataset.py                      # v1
python training/generate_virtual_dataset.py --out training/data/virtual_v2 --prev-frame --chunks
```

The dataset JSONL schema is documented in [training/README.md](../training/README.md).

### 3.2 Teacher distillation & open datasets

- `training/distill_teacher.py` labels additional tasks/frames with any
  OpenSkydive provider (OpenAI-compatible endpoint, Anthropic, Gemini) into the
  same schema, validating outputs with the action parser. If a local/remote
  GPT‑6.3 Astra endpoint is available, pass it via `TEACHER_BASE_URL` /
  `TEACHER_API_KEY` / `--model`; otherwise Gemini 4 / Claude 5.5 (via
  Antigravity) or open vision models can be used for teacher labels.
  (This machine has no script-callable GPT‑6.3 Astra endpoint configured; local
  `agy` exposes Gemini 4 / Claude 5.5, and ZCode exposes DeepSeek models.)
- Open datasets to mix in (write a small adapter to the same JSONL schema):
  OSWorld/OSWorld 2.x trajectories, GUI-World, AITW, Mind2Web, ShowUI/OS-Atlas
  grounding data, ShareGPT‑4o/LLaVA‑OneVision instruction data.
- Planned data improvements: randomized layouts/window positions for grounding
  generalization, multi-app tasks, error-recovery/denial trajectories,
  anchor/no-op negatives, scaled audio variants, and teacher-labelled samples.

---

## 4. Experiments & results

Training/evaluation harness: `training/train_lora.py`,
`training/evaluate_omni.py`. Metrics:

- **next-action exact match** on held-out single-action eval records (greedy
  decoding; functional action fields compared, labels ignored for clicks);
- **closed-loop task success** on the 12 held-out tasks: fresh `VirtualDesktop`,
  up to 8 model calls per task, success = goal state reached (note text, sent
  message, deleted file, drawn annotation); `--audio-rollout` uses WAV
  instructions for tasks that have them;
- runtime benchmark (`python -m openskydive bench`): 5/5 tasks, p50 ~204 ms with
  the scripted planner (zero step delay).

### Baseline v1 run (Qwen2.5-Omni-3B LoRA, single frame + audio, 131 train records)

<!-- RESULTS:BASELINE -->
_Pending completion of the Colab L4 run; numbers will be filled from
`training/results/*.json`._
<!-- /RESULTS:BASELINE -->

### v2 (temporal two-frame + action chunks) — planned

```bash
python training/train_lora.py --data training/data/virtual_v2 --include-chunks \
  --output training/outputs/qwen25-omni-3b-lora-v2 --epochs 3 --grad-accum 8 --lr 1e-4
python training/evaluate_omni.py --data training/data/virtual_v2 --prev-frame \
  --adapter training/outputs/qwen25-omni-3b-lora-v2 --audio-rollout
```

Hypotheses: temporal frames improve verification/recovery after actions;
chunked targets reduce model calls per task; audio-conditioned success tracks
text-conditioned success as audio share increases.

---

## 5. Toward VLA / frontier-level capability: roadmap

| Layer | Current (v0.1) | Next |
| --- | --- | --- |
| **Action representation** | JSON action tokens, pixel coordinates, optional 2-action chunks | Normalized 0–999 coordinate bins, dedicated action tokens (`<|click|>`, `<|type|>`, …), weighted action-token loss, optional flow-matching/diffusion action head for continuous cursor trajectories |
| **Observation** | Single frame (default) or two-frame temporal context; audio WAV instructions | Streaming frames (1–4 fps) + audio chunks via a duplex realtime adapter (Gemini Live / OpenAI Realtime / local omni server), visual-token compression, region-of-interest crops for high-res screens |
| **Policy learning** | Supervised LoRA SFT on deterministic expert + teacher distillation hooks | Rejection-sampling/RL from the virtual desktop verifier, DAgger-style recovery data, preference data for ask/refuse, co-training with open GUI/robot datasets |
| **Runtime** | Streaming token parse + immediate execution, per-action safety, Stop/Esc×2/takeover, budget stop | Speculative action chunks with per-action safety gates, server-side realtime session, WebRTC H.264/Opus transport, native Windows UIA/AX grounding |
| **Safety** | Deterministic tier‑1 + optional tier‑2 reasoning monitor, sensitive-app regex | Parallel safety probe on streaming tokens/actions, ML safety classifier trained on labelled trajectories, biometric approval |

### Hardware & compute notes

- Local GPU: NVIDIA RTX 5060 Ti 16 GB (validated: torch 2.11 cu128, CUDA works).
- Cloud: Google Colab L4 24 GB (~2.73 CU/hr), used for the Qwen2.5-Omni-3B LoRA
  experiment; Kaggle T4×2 (16 GB each) is an alternative for ≤16 GB jobs.
- A 3B student is a feasibility/measurement vehicle, not a claim of parity with
  GPT‑6.1 Terra. Parity requires a larger base model (or frontier API),
  orders-of-magnitude more diverse trajectories, and closed-loop RL.
