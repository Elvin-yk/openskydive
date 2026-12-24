# Switch the next-architecture base model to Qwen4-35B-A3B

- **Date:** 2026-12-24
- **Status:** Accepted

## Context and evidence

The next-architecture training base and its client preset were previously
targeted at `Hcompany/Holo4-35B-A3B`. The training plan, gateway adapter and
desktop preset were updated to Qwen4 after the user selected
`Qwen/Qwen4-35B-A3B` as the stronger base model.

A 583-row InstaBox zero-shot comparison (RTX PRO 6000, FP8, greedy,
non-thinking, same prompts; gc73 73, OSWorld-G100 100, VideoCUA-120 120,
holo_history_val 240, multistep 30, drawing 10, vector 10) showed:

- Qwen4 was stronger on action selection and format compliance: multistep
  action-type accuracy 76.67% vs 60.0%, joint 36.67% vs 23.33%, VideoCUA-120
  43.33% vs 38.33%, and valid JSON on grounding 95-100% vs 14-73%.
- Holo4 was stronger on raw grounding: gc73 hit@24px 67.12% vs 46.58%,
  OSWorld-G bbox hit 85.0% vs 79.0%, holo_history_val 43.75% vs 38.33%.
- Qwen4 occasionally emitted list or fraction coordinate values; Holo4 often
  emitted malformed JSON syntax. Both need explicit protocol/grounding SFT.

The public Qwen4-FP8 checkpoint is ~60.2 GB and
`Qwen4MoeForConditionalGeneration` (`qwen4_moe`): 40 layers (30 Gated DeltaNet +
10 Qwen Sparse Attention), hidden 2048, 27-layer vision tower, 1M native
context, a 20B n-gram PLE embedding, and a pre-trained 1-layer MTP head in
`mtp.*` that the Hugging Face loader ignores. SGLang 1.0.1 serves it with
`--trust-remote-code --reasoning-parser qwen4`; vLLM 0.35.0 falls back and
fails on `Qwen4VLProcessor`. Qwen4's tokenizer/processor requires
`trust_remote_code` (tiktoken/xgrammar), and it thinks by default, so requests
must disable thinking explicitly (`enable_thinking=false`,
`reasoning_effort="off"`, `preserve_thinking=false`).

## Decision and trade-offs

- Make **Qwen4-35B-A3B** the primary next-architecture training and client
  target. Keep the legacy `holo4` provider/preset and docs as an experimental
  compatibility path and rollback/teacher option.
- Add the additive `qwen4` provider, `Qwen4Adapter`, CLI route,
  `gateway_profile=qwen4` A/step profile, desktop preset/panel/HUD readiness
  pill, and fail-closed capability reporting (no audio/CrossLink, no MTP
  decoder, no calibrated confidence head yet).
- Adapt the training stack additively: Qwen4 family detection and class
  resolution; official Qwen4 tokenizer/processor with thinking disabled;
  explicit Skill LoRA targets (30 Gated DeltaNet projections, 10 Qwen Sparse
  Attention projections, 40 shared-expert MLPs); Qwen4 coverage and
  parameter-budget fail-closed checks; vision LoRA rejected for Qwen4; Qwen4
  metadata/MTP weight audit; generic MTP training fail-closed until an
  HC-stream Qwen4 MTP adapter exists.
- Default the SFT recipe to the FP8 checkpoint with explicit targets and no
  `all-linear`/`lora_target_linear` (which mis-targets the QSA indexer).
  Production uses SGLang 1.0.1; vLLM requires a Qwen4/indexer-capable build.
- Trade-offs: Qwen4's raw grounding gap vs Holo4 must be closed by SFT and
  eval-gated checkpoints; FP8 base + LoRA memory must be verified on the
  single 96 GB PRO 6000 in S0. Legacy Holo4 remains available, so rollback is
  configuration-only.

## Migration and rollback

Existing providers, saved settings and protocol behavior are unchanged.
New clients can select `--provider qwen4` or the **A · Qwen4 网关** desktop
preset; legacy `holo4` settings remain readable. To roll back, select
`--provider holo4` / the legacy Holo4 preset or revert the Qwen4 provider,
adapter, presets and training-family additions. No wire protocol version or
action schema changes. Acceptance criteria are the new Qwen4 training and
gateway/client regression tests, the maintenance-contract doc/route checks,
and S0/S1 holdout-gated comparison against the Holo4 grounding reference.
