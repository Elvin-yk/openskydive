# TLive-Omni-9B + OpenSkydive protocol v2 training plan (2026-12-22)

Status: current plan for the 300 GPU-hour RTX PRO 6000 allocation. It supersedes
the historical Qwen2.5-Omni recipe in [OMNI_TRAINING.md](OMNI_TRAINING.md) and
[TRAINING_PLAN.md](TRAINING_PLAN.md) for new OpenSkydive policy/MTP work.

## 0. Frozen decisions

1. **Student base:** `TLive-Omni-9B` (best zero-shot open omni base in the
   2026-12-21 Kaggle comparison).
2. **Action protocol:** `openskydive.model_output.v2` / `openskydive.actions.v3`
   (40 action types, canonical `norm1000` integers `0..1000`). The client runtime
   executes all 40 canonical actions. First-party training targets use canonical
   `actions.v3`; legacy `actions.v2` data is converted from source pixels during
   the data build.
3. **MTP is mandatory:** every first-party model declares `max_actions: 3` (or
   more), trains with 3-action chunk losses, and emits a 3-action window unless
   the task is shorter/terminal. The wire format is a single `action` or an
   `actions` sequence with one response-level `confidence` scalar in `[0, 100]`.
4. **MTP construction:** TLive-Omni-9B has **no reusable pretrained MTP layer**.
   Its MTP modules are built after post-training with a staged
   freeze/copy/fine-tune sequence (§2).
5. **Confidence:** one scalar per inference, calibrated **independently per
   output length** (`len(actions)` = 1, 2, 3, ...). One shared threshold is not
   valid across lengths (§3).
6. **Data:** only clean splits with verified zero eval overlap may be used
   (§1). Historical metrics on contaminated splits are not clean holdout results.

## 1. Data baseline and anti-leakage gate (2026-12-22 audit)

Audit artifacts live in the temporary work tree
`C:/Users/lucien/AppData/Local/Temp/openskydive_v3/`:

- `clean_eval_overlap.py`, `analyze/eval_leakage_cleanup_video_osworld_2026-12-22.md`,
  `analyze/eval_leakage_video_osworld_2026-12-22.json`
- `data/mopd_clean/rebuild_mopd_clean.py`, `data/mopd_clean/cleanup_report.json`,
  `analyze/mopd_leakage_cleanup_2026-12-22.md`

### 1.1 VideoCUA / v6_real

Root cause: `data/v6_real/holo_history_val.jsonl` (240 records) was sampled from
the same pool as `train_structured.jsonl`; the dev120 benchmark is a 120-record
subset of that val240 pool. Training files therefore contained eval screenshots,
ids, task prefixes, and task texts.

Clean files (same directory as originals; original files untouched) remove any
row matching `holo_history_val` (which covers dev120) on **any** of four
dimensions: image SHA-256, record id, base task id (after stripping `-sN` /
`-chunkN` suffixes), or normalized task text (everything from
`\nPrevious actions` onward stripped).

| Clean training file | Input | Removed | Remaining | Overlap with dev120 / val240 after |
|---|---:|---:|---:|---|
| `data/v6_real/train_structured.clean.jsonl` | 29,496 | 728 | 28,768 | 0/0/0/0 both |
| `data/v6_real/train_all_holdout.clean.jsonl` | 29,346 | 718 | 28,628 | 0/0/0/0 both |
| `data/v6_real/train_structured_single.clean.jsonl` | 21,017 | 230 | 20,787 | 0/0/0/0 both |
| `data/v6_real/holo_history_train.clean.jsonl` | 2,040 | 1 | 2,039 | 0/0/0/0 both |

Zero-overlap dimensions are image SHA-256 / id / base task id / normalized task
text. `train_structured_single` previously had 0 image overlap but 77/77 task
text and base-id overlap; those 230 rows are now removed.

### 1.2 OSWorld-G

`OSWorld-G.json` has 564 tasks over 251 unique screenshots. The dev100 subset
uses 84 unique screenshots. Of the remaining 464 tasks, **135 tasks share
screenshots with dev100** and are excluded. Clean output:
`data/osworld_g/clean/osworld_g_train_clean.jsonl` = **329 tasks / 167 unique
images**, zero image/id overlap with dev100; `excluded_overlap.jsonl` = 135;
`dev100_source.jsonl` = 100.

### 1.3 MOPD teacher/student data

Original `teacher_multistep/train.jsonl` had 3 exact duplicates in
`eval_multistep.jsonl` (`videocua_Blender_47333-s2`, `videocua_Blender_47342-s2`,
`videocua_Blender_47342-s3`); `teacher_policy` had 6 image/prev/id overlaps with
eval sets (47 flagged rows); student prompts had 27 flagged rows (2 image-sharing).

Clean rebuilt dataset: `data/mopd_clean/` (same layout as `data/mopd/`).
Counts: teacher_grounding 560, teacher_multistep 240, teacher_policy 800,
student_pilot_train 300, student_pilot_dir/train.jsonl 300; evaluation copies
unchanged (40/40/40/120/60, byte-identical). Strict verification: zero image
SHA-256, image path, id, base task id, and non-grounding task-text overlap with
every eval file; all image paths resolve; pairwise training split image hashes
are disjoint. Informational only: grounding instruction-template text strings
still repeat across distinct images (e.g. "Click the button labeled ..."), but
images/ids/base ids are disjoint.

### 1.4 Evaluation hierarchy and hygiene rules

| Set | Role | Can tune on it? | Blind? |
|---|---|---|---|
| VideoCUA dev120 (`ombench/videocua120.jsonl`) | development benchmark | yes (selection) | no |
| VideoCUA val240 (`data/v6_real/holo_history_val.jsonl`) | held-out dev (dev120 subset of it) | model selection only | no |
| gc73 / OSWorld-G dev100 | development sets | yes (selection) | no |
| OSWorld-G clean train pool (329 tasks) | future training source (disjoint from dev100) | n/a | held out from eval |
| Blind test | new untouched tasks/screenshots captured after S7 freeze | **no** | yes |

Rules for every data build (train, teacher, synthetic, RL prompts):

1. Drop by image SHA-256, id, base task id, and normalized task text against
   all frozen eval manifests **before** sampling/teacher labeling.
2. Never use `ombench/videocua120.jsonl` or OSWorld-G dev100 screenshots or
   task texts in training, teachers, calibration, or prompt mining.
3. Never mix a screenshot into training that appears in any held-out split;
   `holo_history_val` is held out in full (240), not just its 120 dev subset.
4. Record counts and overlap-zero proofs in the run's data manifest; fail the
   run if any overlap is non-zero.
5. Historical runs trained on the original `train_structured.jsonl` /
   `train_all_holdout.jsonl` / original MOPD teacher files are contaminated for
   VideoCUA dev metrics; treat their dev scores as development-only and
   re-baseline clean before comparing new checkpoints.

## 2. TLive-Omni-9B MTP: staged freeze/copy/fine-tune after post-training

### 2.1 Official base audit

- `TLive-Omni-9B` `config.json` declares `mtp_num_hidden_layers = 1`.
- Its weight index has 1,285 parameter keys; **none** contain `mtp` or `nextn`
  parameters. A config declaration does not provide reusable MTP weights.

Therefore MTP is **not** trained from pretraining scratch and is **not** reused
from a hidden pretrained MTP head. It is constructed from the post-trained base
with sequential freezing, copying, and fine-tuning:

| Stage | Freeze | Copy/initialize | Fine-tune only | Output |
|---|---|---|---|---|
| M1 | all base params | MTP layer 1 from post-trained base final decoder layer (+ MTP projection/norm/shared embed & lm head) | MTP layer 1 | 1 MTP layer |
| M2 | base + MTP1 | clone MTP1 weights into MTP2 | MTP layer 2 | 2 MTP layers |
| M3 (default for MiMo parity) | base + MTP1 + MTP2 | clone MTP2 weights into MTP3 | MTP layer 3 | 3 MTP layers |

This matches the instruction "freeze parameters after post-training, copy the
first MTP and fine-tune, then freeze and copy the second MTP and fine-tune".
The default target is 3 MTP layers for MiMo-style speculative decoding; if a
2-layer target is chosen, stop after M2. Stage schedule and real trainable
modules are in [`training/mtp_stages.py`](../training/mtp_stages.py):
`StagedMTPModule` fuses `[RMSNorm_h(h_t^(k-1)), RMSNorm_e(emb(x_{t+k}))]` through
`eh_proj(2d -> d)`, a cloned full-attention decoder block, final norm, and the
shared `lm_head`, predicting `x_{t+1+k}`; `MTPStack` discovers Qwen3.5/TLive
paths (`thinker.model.layers`, `model.language_model.layers`, etc.) and selects
the last full-attention (`self_attn`) layer, not Gated-DeltaNet/`linear_attn`;
`mtp_chunk_loss` performs per-depth shifted chunk alignment (layer 1:
`emb(x_{t+1}) -> x_{t+2}`). The PyTorch stage tests (`tests/test_mtp_stages.py`)
verify base layers receive no gradient, the active MTP `eh_proj`/decoder
gradients flow, and cloned weights match before fine-tuning:

```python
from training.mtp_stages import MTPStack, run_mtp_stage, staged_mtp_schedule
stack = MTPStack.from_base(base_model, num_layers=3)
for stage in staged_mtp_schedule(3):
    record = run_mtp_stage(stack, stage)  # freeze base -> copy -> train only target
```

MTP loss weight follows MiMo-7B §2.2: `0.3` for the early token budget and
`0.1` after the switch (`10.3T` tokens in MiMo; scaled to half our budget when
our budget is smaller — `mtp_loss_weight` / `scaled_switch_tokens` helpers).
Every stage logs trainable parameter count, loss, grad norm, VRAM and token
progress per step and flushes logs to disk. MTP layers are frozen once built
and remain fixed through later teacher/MOPD/RL phases; they are used as draft
layers for speculative decoding and RL rollout acceleration.

### 2.2 MTP target format and chunk loss

Use both frames, task, history and the requested output mode for input
deduplication. A `low_level_ink` request explicitly asks for the three
phases of one pen gesture. A normal three-action request predicts successive
actions. Evaluate stroke direction with ordered endpoint error alongside
Chamfer distance. MTP teacher-forced token accuracy is a diagnostic.
Measure decoding speed separately with an actual speculative decoder.

For video review, `meta.canvas_box_px` is the unpadded canvas estimate on the
original observation in full-frame pixels, with right and bottom edges excluded.
`meta.canvas_filter_box_px` records the padded change-frame filter separately.
`meta.outside_canvas_point_indices` lists zero-based indices in
`meta.pixel.points`. An empty list means all sampled points fell within
the estimate. A null value means no rectangle or path was available.
Inspect the original frames before deciding whether to keep a border stroke.
The quality audit samples the path at equal distances. It quarantines a
stroke when most of its length lies outside all three estimated document
positions, allowing one detector cell for rounding. It also checks whether
most of a path follows a moving document edge. The removal log records
the boxes, estimated outside fraction and moving edge when applicable.
An absent estimate or a clean geometry check confers no approval.

Each line of `train.jsonl` is one example. For instance, with a screenshot,
an optional earlier screenshot, recent actions and the instruction “Draw a
horizontal line”, a possible single target is
`{"type":"ink","tool":"pen","points":[[100,200],[300,200]]}`.
The mixer emits `target.action` (or `target.actions` for a sequence),
`compact_v2` (`pen 100,200 300,200` here) and `action_tokens`. The default
trainer learns the tokens. All three representations encode the same
answer. The 0–1000 coordinates refer to the whole observation. Intermediate
frames in `meta.obs_images` support review and isolation, never the prompt.

New video exports identify preceding actions in `meta.history_ids` and
sequence members in `meta.member_single_ids`. The mixer respects
`meta.chunk_policy_applied` even when extraction deliberately produced no
sequence. Keep rejected and pending decisions on the source rows until
filtering. Use an independent, populated `--frozen-eval` when the video
export has no held-out tasks. A successful mix still requires release
review. After approval, run `training/verify_v2_release.py --spec <spec>`.
The real-model trainer expects `release_manifest.json` beside the data or
an explicit `--release-manifest <path>`. Startup rechecks the package and
the exact train file. Only `mock-tiny` can omit the manifest for smoke tests.

- Canonical 3-action chunk target: `<|chunk_bos|> a1 <|act_sep|> a2 <|act_sep|> a3 <|chunk_eos|>`
  (shorter 1–2 action chunks only for short/terminal tasks).
- One response-level confidence scalar per inference, shared for the chunk;
  no per-action or per-token confidence array.
- Main loss + `λ_mtp * MTP_loss`; log both separately until the first-60h gate.
- All first-party evaluation reports 3-action chunk metrics alongside single
  action metrics.

## 3. Confidence: one scalar per inference, independent calibration per length

### 3.1 Why a single threshold fails

A response-level confidence estimates **joint** success of the whole response
(the single action or all actions in the chunk). If every step has conditional
success 0.95:

| Actions in response | Joint success (0.95^n) |
|---:|---:|
| 1 | 0.9500 |
| 2 | 0.9025 |
| 3 | **0.857375** |

Using the same L1→L2 threshold for all lengths sends many 3-action responses to
L2 even when every step is as reliable as a single-action response. Conversely,
a threshold tuned on 3-action chunks would be too permissive for single actions.

### 3.2 Calibration policy

1. Keep the model's **single scalar** `confidence ∈ [0, 100]` per response; do
   not add per-action confidence arrays or extra heads per token.
2. Interpret the scalar as `P(complete response succeeds)`.
   Keep extraction scores and minimum per-step scores for data inspection.
   Leave synthetic multi-step windows without a joint label until verified.
   Train the action loss independently when confidence supervision is absent.
3. Maintain a **separate reliability table for every output length**
   `n_actions = 1..max_actions` (up to 8; default window 3). Fit each length
   independently (isotonic/PAVA regression on labeled success outcomes from
   closed-loop rollouts, with per-length Brier/ECE reported). Never share one
   threshold across lengths.
4. Protocol v2's single scalar is the **joint** whole-response success
   estimate (`raw_semantics="joint"`, default). Do not raise `c/100` to `n`
   again in a fallback: with no length table, apply the length-1 table on the
   joint scale, or use `c/100` directly. Legacy `raw_semantics="per_step"`
   tables are converted once via `(c/100)^n`. Clamp values to `[0, 1]`.
5. L1→L2 routing compares **equivalent per-step quality** against a shared
   `target_per_step` (default 0.90): target joint success for length `n` is
   `target_joint(n) = target_per_step ** n` (or explicit per-length joint
   targets via `target_by_length`). Equivalently compare
   `calibrated_per_step(c, n) = calibrated_joint(c, n) ** (1/n)` with
   `target_per_step`. For target 0.90 under joint semantics the raw thresholds
   are `t_1 = 90`, `t_2 = 81`, `t_3 = 72.9` (lower for longer chunks because
   the raw scalar is already joint); under explicit per-step semantics they are
   `90 / 90 / 90`. The obsolete `90 / 94.87 / 96.55` conversion is removed.
   For example, 95% per-step (joint 0.95 for 1 action, 0.857375 for 3 actions)
   stays on L1 for both lengths at target 0.90 / 0.95.
6. Calibration data must come from held-out rollouts, not dev120/training; the
   final blind test never contributes to fitting. Re-fit after MOPD/RL and when
   output-length distribution or decoding changes.
   Pass a separate `--calibration-jsonl` or `--calibration-data` input to
   `training/eval_omni_v2.py --fit-calibrator`. Precomputed records need an
   observed score, `n_actions` and explicit success. Include stable IDs and
   frame hashes so the evaluator can detect overlaps. Anonymous rollout
   records require independent provenance checks. Fitting rows are excluded
   from reported evaluation metrics. With only a fitting set, the report has
   zero evaluation samples. Without an explicit outcome, offline evaluation
   scores the entire predicted sequence including its length.
7. Implementation: [`openskydive/confidence.py`](../openskydive/confidence.py)
   (`LengthCalibrator`, `decide_route`, JSON save/load); protocol client
   policy is documented in [client-compat-v2.md](protocols/client-compat-v2.md).

## 4. 300 GPU-hour training plan (RTX PRO 6000)

Budget rebalanced to fund staged MTP from reserve without changing the 300h
total:

| Stage | Hours | Goal | Gate / evidence |
|---|---:|---|---|
| S0 | 10 | Clean-split rebuild + audits, frozen eval manifests, eval harness, logging/dashboard, 3-action target builder (canonical v3 from source pixels), confidence head interface | Zero overlap on all manifests; every remote job logs per-step loss/metrics/progress/VRAM to disk |
| S1 | 15 | TLive-Omni-9B deployment/latency parity on PRO6000/vLLM or SGLang; verify client runtime executes all 40 v2 actions end-to-end on virtual + real Windows | README/runbook reproduces baseline; action-format A/B setup; p50/p95 latency and VRAM recorded |
| S2 | 35 | Base post-training SFT on clean data: canonical v3 targets, 3-action chunks, single response confidence scalar (single-action head scheduled here per review), offline RLCD-lite contrastive data in SFT mixture; format A/B JSON/compact/action_tokens | First-60h gate (S0+S1+S2): beats TLive base on clean dev120/val240/gc73/OSWorld-G dev100 without regressions; confidence head calibrated on val rollouts; 3-action chunk metrics reported |
| S2b | 25 | Staged MTP construction on post-trained base: M1 (init from base last decoder layer, freeze base, fine-tune M1), freeze; M2 clone/fine-tune; freeze; M3 clone/fine-tune; λ_mtp 0.3→0.1 schedule | Each stage logs per-step loss/steps/VRAM; MTP acceptance/speculative speedup measured; main-model dev metrics unchanged; chunk loss improves |
| S3 | 10 | Confidence upgrade + per-length calibration: collect closed-loop success labels by `len(actions)` on held-out tasks; fit per-length isotonic tables; verify independent thresholds/Brier/ECE; integrate client calibration table | Calibration table per length; 3-action vs 1-action threshold separation demonstrated; routing simulation matches target joint success |
| S4 | 70 | Two same-origin domain teachers on clean data: grounding teacher (clean GroundCUA) + multistep/policy teacher (clean v6/mixed/OSWorld-G clean, zero eval overlap); domain eval sets disjoint | Teacher eval on its held-out 40/domain; teacher train files verified zero eval overlap; teacher outputs canonical v3 + 3-action chunks |
| S5 | 40 | MOPD distillation from two teachers into TLive-Omni-9B student on clean MOPD data; MTP layers fixed; single response confidence scalar; routed reverse-KL/MOPD loss | Student beats S2 on clean dev sets and 3-action chunk success; no eval leakage in student prompts; per-length confidence calibration re-fit |
| S6 | 35 | RLCD/hard-case closed-loop rollouts (clean unseen prompts), failure mining, offline contrastive/GRPO-lite with reward verification; collect per-length success labels for recalibration | Closed-loop success gain without degenerate loops; calibration refreshed; no blind test use |
| S7 | 25 | Blind test on untouched tasks/screenshots; final per-length confidence/calibration report; latency/throughput with 3 MTP layers; artifact push | Human/verifier double-check; report single-action and 3-action metrics, MTP speedup, threshold table by length |
| Reserve | 35 | Extra teacher tokens / re-runs after gate failures | Only spent after documenting why |

Every remote job (Kaggle/Colab/PRO6000) must stream **per-step** loss/lr/grad
norm/tokens/elapsed/VRAM and progress to a flushed log file, persist checkpoints
and logs, and fetch logs back before releasing the instance. Status-only
reporting is not acceptable.

## 5. Deliverables and artifacts

- Clean training manifests and audits (paths in §1); data build scripts must
  fail on any eval overlap.
- SFT checkpoint + 3-action MTP layers (1→2→3 staged records).
- Per-length confidence calibration JSON + evaluation report (Brier/ECE/thresholds
  per `n_actions`).
- Client runtime: `openskydive.model_output.v2` / `actions.v3` action execution
  for all 40 actions (overlay/ink/canvas engine, stateful low-level ink, held
  inputs, control requests) and v2 client compatibility parser.
- Blind evaluation report with separate metrics for single-action and 3-action
  responses and explicit confirmation that blind data was not used for tuning.
