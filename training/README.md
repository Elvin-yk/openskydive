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
are deterministic and cheap to scale. Run `python training/check_dataset.py
training/data/virtual training/data/virtual_v2` to validate schema, media,
coordinates, labels and train/eval task-ID disjointness.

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
# Rows in eval.jsonl already carry expert targets, so pass --relabel to overwrite them.
export TEACHER_BASE_URL=https://api.openai.com/v1 TEACHER_API_KEY=sk-...
python training/distill_teacher.py --teacher openai --model gpt-6.3-astra \
    --tasks training/data/virtual/eval.jsonl --relabel --limit 20 --out training/data/distilled

# Gemini / Anthropic teachers use the same flags with --teacher gemini|anthropic
python training/distill_teacher.py --teacher gemini --model gemini-2.5-flash \
    --tasks training/data/virtual/eval.jsonl --relabel --limit 20 --out training/data/distilled

# Generic CLI teacher: runs the command template once per sample
python training/distill_teacher.py --teacher command \
  --command 'agy -p {prompt} --model gemini-4-carbon-high --mode plan' \
  --tasks training/data/virtual/eval.jsonl --relabel --limit 20 --out training/data/distilled --timeout 180
```

Without `--relabel`, `distill_teacher.py` only labels targetless rows (e.g. a
`{"task","image"}` JSONL exported from an open dataset).

`distill_teacher.py` stores the teacher's action JSON alongside the prompt
record, filters malformed labels with `openskydive.actions.parse_plan`, and
writes the same JSONL schema so `train_lora.py` can mix teacher + expert data.

For `--teacher command`, the template is tokenized and executed without a shell
(quoted paths are supported). Placeholders `{prompt}`, `{task}`, `{history}`,
`{image}` / `{image_path}`, `{step}`, `{width}`, `{height}`, `{screen_size}` are
substituted per sample; `{prompt}` contains the task, history, screen size and
absolute screenshot path plus the action schema. If no placeholder is present
the prompt is appended as the final argument. The first valid OpenSkydive
action JSON object in stdout is parsed; non-zero exit, timeouts (`--timeout`,
default 120 s) and unparseable output are reported per row and counted in
`meta.json`. A tiny local wrapper script can be used as a deterministic fake
teacher without external API calls. Only use teachers in ways permitted by
their terms of service.

### Importing public datasets

`training/import_public_dataset.py` is a best-effort adapter that converts
public computer-use / GUI trajectory rows into OpenSkydive's JSONL schema
(`train.jsonl` / `eval.jsonl` + `meta.json`, images in `images/`):

```bash
# Local JSONL with flexible field mapping (field paths may be dotted / comma-separated)
python training/import_public_dataset.py raw.jsonl --out training/data/imported \
  --task-field task --image-field image --action-field action \
  --history-field history --split-field split --base-dir raw_assets \
  --resize 1280 --limit 1000

# Optional Hugging Face dataset (lazy import; requires `pip install datasets`)
python training/import_public_dataset.py --hf-dataset <owner/name> \
  --hf-config <config> --hf-split train,validation --out training/data/imported

# Offline smoke test in a temp directory
python training/import_public_dataset.py --self-test
```

- Common action shapes are normalized through `openskydive.actions`: e.g.
  `{"action":"click","x":..,"y":..}`, `{"type":"CLICK","coords":[x,y]}`,
  click/type/key/drag/scroll/finish aliases, chunks (`actions` lists), and
  optional `--coord-range 0-1` / `0-1000` for normalized coordinates. Pixel
  coordinates are assumed by default.
- Images are deduped and written as JPEGs (max width 1280 by default; `--resize 0`
  disables downscaling); target coordinates are scaled when images are
  resized. Use `--no-copy-images` to reference original absolute paths instead.
- Invalid rows are skipped and summarized in `meta.json` (`skipped`,
  `skip_reasons`, `skipped_examples`). Click labels are synthesized as
  `"ui element"` when the source has none. Imported records are text-only
  (`audio: null`).
- The converter finishes by running `training/check_dataset.py`'s
  `check_dataset()` and printing the report/errors; a non-zero exit means
  validation found schema/media/coordinate problems.

Open dataset sources to consider (schemas vary, so expect per-dataset field
mapping or preprocessing):

- **OSWorld / OSWorld 2.x** desktop task trajectories and screenshots
- **GUI-World** multimodal GUI instruction/action data
- **AITW** (Android in the wild) mobile GUI trajectories
- **Mind2Web** web-agent trajectories
- **ShowUI / OS-Atlas** GUI grounding data (element coordinates)

Only download and use data under its own license and terms; check each
dataset's license before mixing it into training and respect attribution or
usage restrictions. The adapter does not grant any rights to third-party data.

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
- On a 16 GB card (e.g. RTX 5060 Ti) pass `--image-max-pixels 262144` (caps the
  vision encoder to ~512 px longest edge; Qwen2.5-Omni-3B bf16 + LoRA peaks at
  ~13.4 GB VRAM). Pass the same value to `evaluate_omni.py` for consistency.
- On T4 GPUs without fast bf16, pass `--dtype fp16` (GradScaler enabled); on
  Kaggle remove the preinstalled `torchao` 0.10 (`pip uninstall -y torchao`)
  because current PEFT requires torchao ≥ 0.16 if present.
- On Windows, `train_lora.py` sets `USE_HUB_KERNELS=NO` automatically because
  `triton`/liger-kernels are unavailable there.
- On Linux/macOS use `.venv-train/bin/python` instead.
- For Colab/Kaggle, mount Drive for the output directory and reuse this script;
  pick L4/A100 (24 GB+) if a 16 GB card runs out of memory with long audio.
- Add `--max-steps 5` for a quick smoke test before a full run.

Reference v2 run (RTX 5060 Ti 16 GB): 227 train records, 2 epochs, 56 optimizer
steps, LoRA r=16/α=32 (29.9M trainable params, 0.631%), bf16, loss 1.22 → 0.068,
16.5 min, 13.44 GB peak VRAM.

## 4. Evaluation

```bash
# base model on the v2 held-out split (subset for fast iteration)
training/.venv-train/Scripts/python.exe training/evaluate_omni.py \
  --model Qwen/Qwen2.5-Omni-3B --data training/data/virtual_v2 \
  --prev-frame --audio-rollout --max-new-tokens 96 --max-records 24 \
  --max-tasks 8 --rollout-steps 6 --image-max-pixels 262144 --dtype bf16 \
  --out training/results/v2_local_eval_base.json

# fine-tuned v2 adapter on the same subset
training/.venv-train/Scripts/python.exe training/evaluate_omni.py \
  --model Qwen/Qwen2.5-Omni-3B --data training/data/virtual_v2 \
  --prev-frame --audio-rollout --max-new-tokens 96 --max-records 24 \
  --max-tasks 8 --rollout-steps 6 --image-max-pixels 262144 --dtype bf16 \
  --adapter training/outputs/qwen25-omni-3b-lora-v2 \
  --out training/results/v2_local_eval_lora.json
```

The v2 eval split has 49 single-action records (plus 36 chunk records) over 13
held-out tasks; omit `--max-records/--max-tasks` for the full split. Use
`--dtype fp16` on T4.

Metrics written to `training/results/eval_<tag>.json`:

- **next-action exact match** on held-out trajectory records (greedy decoding,
  normalized action equality);
- **closed-loop task success** on held-out tasks: the model observes rendered
  frames, acts on a fresh `VirtualDesktop` for up to 8 steps, and succeeds when
  the desktop state matches the task's goal (note text, sent message, deleted
  file, drawn annotation). Audio-conditioned tasks can be evaluated with
  `--audio-rollout`.

Results are summarised in [docs/OMNI_TRAINING.md](../docs/OMNI_TRAINING.md).

## 5. Publishing the adapter to Hugging Face

`training/push_to_hf.py` stages the LoRA adapter with a model card
(`training/hf_model_card.md`), the base-model license (`LICENSE`), `NOTICE`, and
the v2 result JSONs (`results/`), rewrites `base_model_name_or_path` to
`Qwen/Qwen2.5-Omni-3B`, then uploads the folder to the Hub.

```bash
# preview the staged upload folder (no login / no network)
python training/push_to_hf.py --repo <hf-user>/openskydive-omni-3b-lora-v2 --dry-run

# authenticate once (device flow), then upload
hf auth login
python training/push_to_hf.py --repo <hf-user>/openskydive-omni-3b-lora-v2
```

The base model `Qwen2.5-Omni-3B` is released under the **Qwen Research License**
(non-commercial research/evaluation only), so the adapter repository carries
that license plus the required “Improved using Qwen” attribution — do not
publish it as Apache-2.0.

Published v2 adapter:
[`rui232/openskydive-omni-3b-lora-v2`](https://huggingface.co/rui232/openskydive-omni-3b-lora-v2).
