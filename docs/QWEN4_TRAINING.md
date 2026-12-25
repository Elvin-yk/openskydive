# Qwen4-35B-A3B training architecture (Stage-3 v3)

OpenSkydive's next-architecture base is **`Qwen/Qwen4-35B-A3B`** (Apache-2.0,
FP8 checkpoint `Qwen/Qwen4-35B-A3B-FP8`).  The training stack now detects and
handles Qwen4 natively; see `_scratch/stage3_v3/plan_review/ARCHITECTURE_PLAN.md`
for the full reviewed design and community-informed rationale.

## What the trainer supports today

- **Model family**: `detect_model_family` / `resolve_model_classes` recognize
  `qwen4_moe` / `Qwen4MoeForConditionalGeneration`; model and processor load
  with `--trust-remote-code` (official `Qwen4Tokenizer` / `Qwen4VLProcessor`;
  depends on `tiktoken` + `xgrammar`).  vLLM 0.35 cannot serve Qwen4; use
  **SGLang 1.0.1** for inference/rollouts.
- **Chat template**: Qwen4 requests use `reasoning_effort="off"`,
  `preserve_thinking=false`, `enable_thinking=false` so the model does not
  train/serve empty hidden-thinking blocks.  The explicit short `think:` prefix
  in compact_v2 remains the only CoT target.
- **Skill LoRA targets** (`training/qwen4_arch.py`):
  - 30 Gated DeltaNet layers: `linear_attn.in_proj_qkv`, `in_proj_z`, `out_proj`
  - 10 Qwen Sparse Attention layers: `self_attn.q_proj/k_proj/v_proj/o_proj`
  - 40 shared expert MLPs: `mlp.shared_expert.gate_proj/up_proj/down_proj`
  - frozen: vision tower, QSA indexer, router/gate, `shared_expert_gate`,
    Gated Residual (`*hyper_connection*`), PLE/Engram (`*.ple.*`),
    `embed_tokens`, `lm_head`, routed experts (`mlp.experts.*`).
  - `validate_qwen4_lora_coverage` and a parameter-budget equality check fail
    closed if coverage is incomplete or PEFT injects an adapter outside the
    allowed projections.  `--vision-lora` is rejected for Qwen4.
- **Confidence head**: `ResponseConfidenceHead(2048→512→1)` uses the existing
  final-norm/lm-head hidden capture; verified on a tiny Qwen4 model.
- **MTP**: `qwen4_mtp_weight_audit` / `qwen4_mtp_audit_from_dir` inspect
  `mtp.*` checkpoint keys (1-layer ~2B MTP1 exists).  Hugging Face
  `Qwen4MoeForConditionalGeneration` ignores `^mtp\.` and its decoder layers
  operate on a `hc_count × hidden` stream, so the generic `MTPStack` is
  **fail-closed** for Qwen4; Stage S2b adds a dedicated HC-stream Qwen4 MTP
  adapter (and first validates SGLang NEXTN MTP1 serving).
- **Optional Stage-2c upgrade helpers** (not enabled by default):
  - `qwen4_expert_lora_options()` → PEFT `target_parameters=["gate_up_proj","down_proj"]`
    for fused routed experts (memory/merge-risk; verify adapter vs merged logits).
  - `qwen4_full_gdn_lora_targets()` → adds `in_proj_a` / `in_proj_b`.

## Recommended S2a configuration (after S0 memory measurement)

Community Qwen4 recipes and our single-PRO-6000 target point to FP8 base +
attention/GDN/shared-expert LoRA:

```bash
# SGLang serving (verified; use Linux/InstaBox GPU host):
sglang serve --model-path /data/models/Qwen4-35B-A3B-FP8 \
  --served-model-name qwen4-35b-a3b --host 127.0.0.1 --port 8000 \
  --trust-remote-code --reasoning-parser qwen4 \
  --context-length 8192 --mem-fraction-static 0.88

# SFT (example; run only after S0 materializes the Qwen4 SFT JSONL):
python training/train_omni_v2.py \
  --model /data/models/Qwen4-35B-A3B-FP8 \
  --stage sft --output-format compact \
  --data /data/qwen4_d0/sft_train.jsonl --output /data/runs/qwen4_s2a \
  --trust-remote-code --gradient-checkpointing \
  --dtype bf16 --lora-r 32 --lora-alpha 64 --lora-dropout 0.0 \
  --lr 2e-4 --lr-schedule cosine --warmup-ratio 0.05 \
  --grad-accum 8 --image-max-pixels 921600 --seed 20261224
```

- FP8 base (~60.2GB) + LoRA fits 96GB (community PRO6000: FP8 ~57GB vs BF16
  ~84GB with r16/seq1024/experts LoRA; loss gap ~0.005).
- Start seq 1024/2048, scale to 4096; micro-batch 1 + gradient accumulation;
  never use FP16 (Qwen4 Gated RMSNorm overflow risk).
- If memory is tight at seq 4096, S0 will add PLE/Engram CPU offload (community:
  saves ~38GB VRAM at ~41GB host RAM; our 144GB-RAM InstaBox host fits).
- `lora_target_modules="all-linear"` must **not** be used: it wrongly targets
  the QSA indexer projection.

## Deployment artifacts for reuse

- InstaBox snapshot: `openskydive-eval-holo4-qwen4-fp8-20261224` (Qwen4-FP8 and
  Holo4-FP8 weights, vLLM/SGLang environments, eval subsets/results).
- The `qwen4` gateway provider/desktop preset is documented in
  [QWEN4_INTEGRATION.md](QWEN4_INTEGRATION.md) and
  [QWEN4_CLIENT.md](QWEN4_CLIENT.md).

## Tests

`tests/test_qwen4_training.py` covers family detection/class resolution,
LoRA target coverage and exclusions, PEFT parameter budget and forward/backward,
thinking-off template kwargs, confidence hidden capture, and MTP weight audit.
`tests/test_qwen4_gateway.py` / `test_qwen4_client.py` cover the gateway/client
side.
