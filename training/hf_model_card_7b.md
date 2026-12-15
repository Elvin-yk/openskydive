---
license: other
license_name: qwen-research
license_link: LICENSE
base_model: Qwen/Qwen2.5-Omni-7B
base_model_relation: adapter
library_name: peft
pipeline_tag: text-generation
language:
- en
- zh
tags:
- lora
- qlora
- peft
- computer-use
- gui-agent
- qwen2.5-omni
- openskydive
---

# OpenSkydive Omni-7B QLoRA (~11B total)

**Improved using Qwen.** This repository hosts a 4-bit QLoRA adapter for
[`Qwen/Qwen2.5-Omni-7B`](https://huggingface.co/Qwen/Qwen2.5-Omni-7B) trained as
an omni-VLA computer-use policy for the
[OpenSkydive](https://github.com/wr-web/openskydive) agent.

- **Model repo:** [`{repo_id}`](https://huggingface.co/{repo_id})
- **Scale:** Qwen2.5-Omni-7B thinker + audio/vision towers ≈ **11B total
  parameters** (5.07B thinker parameters in LoRA); fits a 16 GB GPU with 4-bit
  NF4 loading (peak 13.6 GB during training).
- **Adapter:** QLoRA `r=16`, `alpha=32`, dropout `0.05` on thinker LM
  attention/MLP projections (`q, k, v, o, gate, up, down`); audio/vision towers
  frozen; **40.37M trainable params** (0.797% of thinker).
- **Training code & data:** [wr-web/openskydive](https://github.com/wr-web/openskydive)
  (`training/`, Apache-2.0).

## What it does

Input: desktop screenshot (optionally the previous screenshot for two-frame
temporal context), optional spoken instruction WAV, task text and recent history.
Output: one JSON action object (`click`, `double_click`, `right_click`, `move`,
`drag`, `scroll`, `type`, `key`, `wait`, `annotate`, `ask`, `done`) or a batched
two-action chunk `{"actions":[...]}` — the same schema as the earlier 3B adapter.

## Training

- **Data (`training/data/mixed_7b`):** balanced 256-record training mixture
  (128 virtual-desktop v2 records + 128 real **VideoCUA** ServiceNow desktop
  demonstration records; 104 two-action chunks; 165 temporal `prev_image`
  records), 48 held-out eval records. VideoCUA is MIT-licensed; cite CUA-Suite
  (arXiv:2603.24440) when publishing results trained on it.
- **Hyperparameters:** QLoRA 4-bit NF4 (double quant, bf16 compute), 1 epoch,
  grad accumulation 8, lr 1e-4 cosine, 32 optimizer steps, response-only loss
  masking, `--image-max-pixels 262144`, gradient checkpointing, LoRA r=16/α=32.
- **Outcome:** loss 1.5803 → 0.3111 (mean 0.5156), 1000 s on one NVIDIA RTX
  5060 Ti 16 GB, peak VRAM 13.6 GB. Summary:
  [`results/7b_qlora_train_summary.json`](results/7b_qlora_train_summary.json).
- Evaluation JSONs on the virtual-desktop held-out subset and VideoCUA 32-record
  held-out set are added to `results/` as they complete; see
  [docs/OMNI_TRAINING.md](https://github.com/wr-web/openskydive/blob/main/docs/OMNI_TRAINING.md).

## Usage (4-bit QLoRA inference)

```python
import torch
from peft import PeftModel
from transformers import BitsAndBytesConfig, Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

base_id = "Qwen/Qwen2.5-Omni-7B"
adapter_id = "{repo_id}"

processor = Qwen2_5OmniProcessor.from_pretrained(base_id)
if hasattr(processor, "image_processor"):
    processor.image_processor.max_pixels = 262144  # match training

quant = BitsAndBytesConfig(
    load_in_4bit=True, bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16,
)
base = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
    base_id, quantization_config=quant, torch_dtype=torch.bfloat16,
    attn_implementation="sdpa", device_map={"": 0}, low_cpu_mem_usage=True,
)
model = PeftModel.from_pretrained(base, adapter_id).eval()
```

Or with the OpenSkydive evaluation script:

```bash
python training/evaluate_omni.py --model Qwen/Qwen2.5-Omni-7B \
  --adapter <local_adapter_dir> --load-in-4bit --dtype bf16 \
  --data training/data/virtual_v2 --prev-frame --audio-rollout \
  --max-records 24 --max-tasks 8 --rollout-steps 6 --image-max-pixels 262144
```

For latency-focused small-model deployment see the compact-DSL L2 adapter
(`rui232/openskydive-omni-3b-compact-lora`) and
[docs/LATENCY_AND_TIERS.md](https://github.com/wr-web/openskydive/blob/main/docs/LATENCY_AND_TIERS.md).

## Limitations

- **Small research artifact:** 256 training records; VideoCUA subset is four
  apps (59 tasks). Not a general-purpose computer-use model and not evaluated on
  OSWorld/RGB real desktops beyond the small VideoCUA sample.
- **QLoRA:** adapter requires the 4-bit base model (or a merged bf16 model);
  latency on-device is seconds per step with naive `transformers.generate` — not
  a real-time/500 ms claim. Use the compact L2 adapter + serving stack for the
  latency path.
- **No safety training:** safety is enforced by OpenSkydive's tiered classifier
  and optional reasoning monitor, not by this model.
- **License:** derivative of Qwen2.5-Omni-7B under the Qwen Research License
  Agreement (non-commercial research/evaluation only; see `LICENSE`/`NOTICE`).
  Commercial use requires a separate license from Alibaba Cloud.

OpenSkydive is an independent open-source project, not affiliated with or
endorsed by OpenAI or Alibaba Cloud.
