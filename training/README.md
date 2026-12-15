# OpenSkydive training & distillation

This folder turns Skydive-style computer-use capability into an open training
pipeline for **omni models** (screen frame + spoken instruction → next action).

## 1. Expert trajectory dataset (virtual desktop)

```bash
python training/generate_virtual_dataset.py --out training/data/virtual
```

- 48 instruction tasks over the virtual desktop (Notes, Messages, Files, Photos)
  in English and Chinese, split by task into **train (131 records)** and
  **eval (49 records)**; 39 deduplicated 1280×800 JPEG frames; 16 synthesized
  WAV instructions (60 audio-conditioned records) via Windows SAPI voices
  (`Microsoft Zira Desktop`, `Microsoft Huihui Desktop`).
- Record schema (JSONL):

  ```json
  {
    "id": "t000-s1", "task_id": "t000", "split": "train",
    "category": "notes", "lang": "en", "modality": "audio",
    "task": "Write a note: ...", "instruction": "Write a note: ...",
    "image": "images/630fc4b7d555f3a7.jpg", "audio": "audio/01e86e12cfb6.wav",
    "history": ["click Notes app icon -> ok: Opened Notes."],
    "target": {"thought": "...", "message": "", "action": {"type": "click", "x": 76, "y": 124, "label": "Notes app icon"}},
    "step": 1, "screen_size": [1280, 800]
  }
  ```

Audio synthesis is optional; on non-Windows hosts the script emits text-only
records. The virtual expert uses the scripted `MockProvider` planner, so labels
are deterministic and cheap to scale.

### VLA-style v2 dataset (temporal frames + action chunks)

```bash
python training/generate_virtual_dataset.py --out training/data/virtual_v2 --prev-frame --chunks
```

Adds:

- `prev_image` — the observation before the current frame (temporal context;
  the model sees *previous frame → current frame*);
- `target_kind: "chunk"` records — 2-action chunks encoded as
  `{"thought": "...", "message": "", "actions": [action1, action2]}`, matching
  action-chunking used by VLA policies and the runtime's `parse_plans()`.

v2 contains 227 train / 85 eval records (131 single + 96 chunk in train;
157 train records carry `prev_image`). Train with `--include-chunks` and
evaluate temporal rollouts with `--prev-frame`.

## 2. Teacher distillation (optional)

Use a stronger vision model to label additional screenshots/tasks:

```bash
# OpenAI-compatible teacher (OpenAI, Gemini, OpenRouter, local vLLM...)
export TEACHER_BASE_URL=https://api.openai.com/v1 TEACHER_API_KEY=sk-...
python training/distill_teacher.py --teacher openai --model gpt-6.3-astra --tasks training/data/virtual/tasks.jsonl --out training/data/distilled

# Antigravity CLI teacher (Gemini 4 / Claude 5.5) for a small curated subset
python training/distill_teacher.py --teacher agy --model gemini-4-carbon-high --limit 20 --out training/data/distilled
```

`distill_teacher.py` stores the teacher's action JSON alongside the prompt
record, filters malformed labels with `openskydive.actions.parse_plan`, and
writes the same JSONL schema so `train_lora.py` can mix teacher + expert data.
Only use teachers in ways permitted by their terms of service.

### Open datasets you can mix in

Convert public computer-use / GUI-agent trajectories to the same schema
(`task`, `image`, optional `audio`, `history`, `target`):

- **OSWorld / OSWorld 2.x** trajectories and screenshots (desktop workflows)
- **ShareGPT‑4o / LLaVA‑OneVision / GUI-World** multimodal instruction data
- **AITW / Mind2Web / WebArena** (web-oriented; useful for click/type grounding)
- **ShowUI / OS-Atlas / UGround** grounding data (element coordinates)

Write a small adapter that maps each dataset row to
`{"task","image","history":[],"target":{"action":{...}}}` and concatenate JSONL
files; the training script does not care about provenance.

## 3. LoRA fine-tuning (Qwen2.5‑Omni‑3B)

Requirements: a CUDA GPU with ≥16 GB VRAM (tested on RTX 5060 Ti 16 GB),
Python 3.12, PyTorch cu128, `transformers>=4.51`, `peft`, `accelerate`,
`qwen-omni-utils`, `soundfile`. Checkpoints download from Hugging Face.

```bash
cd training
uv venv .venv-train --python 3.12
uv pip install --python .venv-train/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu128 torch torchvision
uv pip install --python .venv-train/Scripts/python.exe "transformers>=4.51" peft accelerate qwen-omni-utils soundfile pillow
cd ..
training/.venv-train/Scripts/python.exe training/train_lora.py \
  --model Qwen/Qwen2.5-Omni-3B \
  --data training/data/virtual \
  --output training/outputs/qwen25-omni-3b-lora \
  --epochs 3 --grad-accum 8 --lr 1e-4
```

- Trains only LoRA adapters (attention + MLP projections of the thinker's
  language model; audio/vision towers frozen) with response-only loss masking,
  bf16, gradient checkpointing, cosine schedule.
- Add `--include-chunks` to train on batched action-chunk records too;
  `build_messages()` automatically adds `prev_image` and the chunk prompt when
  the record carries them.
- On Linux/macOS use `.venv-train/bin/python` instead.
- For Colab/Kaggle, mount Drive for the output directory and reuse this script;
  pick L4/A100 (24 GB+) if a 16 GB card runs out of memory with long audio.
- Add `--max-steps 5` for a quick smoke test before a full run.

## 4. Evaluation

```bash
# base model
training/.venv-train/Scripts/python.exe training/evaluate_omni.py --tag base
# fine-tuned adapter
training/.venv-train/Scripts/python.exe training/evaluate_omni.py \
  --adapter training/outputs/qwen25-omni-3b-lora --tag lora --audio-rollout
```

Metrics written to `training/results/eval_<tag>.json`:

- **next-action exact match** on held-out trajectory records (greedy decoding,
  normalized action equality);
- **closed-loop task success** on held-out tasks: the model observes rendered
  frames, acts on a fresh `VirtualDesktop` for up to 8 steps, and succeeds when
  the desktop state matches the task's goal (note text, sent message, deleted
  file, drawn annotation). Audio-conditioned tasks can be evaluated with
  `--audio-rollout`.

Results are summarised in [docs/OMNI_TRAINING.md](../docs/OMNI_TRAINING.md).
