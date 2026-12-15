# OpenSkydive v3 experiments (real data, grounding, GRPO)

Date: 2026-12-15 (3B experiments + 8B QLoRA rounds). Hardware: **NVIDIA RTX 5060 Ti 16 GB**, Windows host + WSL2
Debian; vLLM 0.35.0 serving merged fp16 Thinker checkpoints; training in
`training/.venv-train` (torch 2.11.0+cu128, bf16, Qwen2.5-Omni-3B). Serving
config unless noted: `dtype=float16`, `max_pixels=65536`, `min_pixels=4096`,
`max_model_len=2048`, `max_num_seqs=2`, greedy `temperature=0`.

Raw/processed datasets and large checkpoints were kept outside the repo in a
local experiment directory; only summaries and sample-bearing result JSONs are
archived in [`training/results/v3_*`](../training/results/).

## 1. Real datasets acquired and imported

| Dataset | Source | Raw | Imported train / eval | Notes |
| --- | --- | --- | --- | --- |
| VideoCUA (27 train apps) | ServiceNow/VideoCUA, MIT | 31 app archives, ~3.7 GB downloaded; 2383 tasks raw | **11,994 / 1,975** records (8,272 single + 5,911 chunk, 8,246 frames before cleaning) | Real human desktop recordings + action logs, 1280-wide frames, prev-frame + 2-action chunks; 36 train / 6 eval records overlapping the 4 sample-eval apps removed to keep unseen-app eval clean |
| GroundCUA | ServiceNow/GroundCUA, MIT | 12 platforms × 40 screenshots = 480 real screenshots (incl. 2880×1800 / 1920×1080 originals) | **3,307 / 528** single-click grounding records | bbox center targets, up to 8 labeled elements/image, resized to ≤1280 with coordinates rescaled |
| Virtual v2 stabilizer | this repo | 227 train / 85 eval | 207 kept after duplicate filtering | small synthetic stabilizer; 10% target weight |
| Teacher distilled sample | Claude Sonnet 5.5 via `agy` + `distill_teacher.py` | 16 real GroundCUA screenshots | 16 records | 16/16 labeled; single-vote low model bbox hit **12/16 (75%)**; 4 low-model failures re-labeled by medium gave 0/4 on those hard tiles (tiny sample) |
| Teacher distilled (GPT-6.3-Astra max) | Codex CLI (`gpt-6.3-astra`, reasoning `max`) via `training/codex_teacher.py` + `distill_teacher` prompt | 414 real GroundCUA screenshots (train split, 12 platforms × up to 37 images) | **164 verified / 195 labelled** (84.1% bbox hit ±4 px) | **partial run**: Codex/ChatGPT usage limit reached at 195/414 (217 tasks pending, resumable; reset 22:02); center-distance p50 **4.1 px**, mean latency **16.2 s**/sample, 2 hard failures; verified clicks only in `distilled.jsonl`; cross-platform sample committed at `training/data/distilled_astra_sample`, full data outside repo; summary `training/results/v3_teacher_astra_validation.json`. VideoCUA pilot (14 labelled, 2 verified drag tasks) hit the same limit and is excluded |

Curated mixtures built with `training/build_mix.py`:

| Mix | Train records | Source split (achieved) | Composition |
| --- | ---: | --- | --- |
| `mixed_v3_pilot` (first mix) | 3,000 | VideoCUA 64.0%, GroundCUA 29.1%, virtual 6.9% | 7 VideoCUA apps, 12 GroundCUA platforms, 1,242 eval, 889 chunks, 1,416 prev-frame |
| `mixed_v3_midtrain_pilot` | 1,200 | GroundCUA ~60%, VideoCUA ~30%, virtual ~10% | grounding-heavy stage-0 mix |
| `mixed_groundcua_focus` | 1,000 | GroundCUA 90%, virtual 10% | 476 images, 42 chunks, 67 prev-frame |
| `mixed_v3_full` (clean) | 3,000 | VideoCUA 52.1%, GroundCUA 40.5%, virtual 6.9%, distilled 0.5% | 27 VideoCUA apps, 12 GroundCUA platforms, 2,560 eval, 3,908 images; ready for the next longer SFT run |

## 2. Evaluation suites

- **Real grounding** — stratified GroundCUA eval (`groundcua_eval_strat120.jsonl`,
  10 records/platform × 12 platforms = 120); metric: click inside annotated bbox
  (±4 px margin), plus click within 24 px of bbox center; `eval_real_l2.py`.
- **Unseen real apps** — committed `training/data/videocua_sample` eval split
  (4 apps excluded from all training imports; 32 single-action records); metric:
  exact action and click hit within 24 px.
- **Virtual regression** — `virtual_v2`, 24 held-out single-action records.
- **Verifiable RL environment** — 24 held-out tasks (seed=99, 4/category across
  notes/message/delete/open_app/annotate/star); greedy rollouts through
  `collect_rollouts.py --policy provider --temperature 0`, scoring success and
  shaped reward.

## 3. Results

| Model / experiment | GroundCUA strat120 bbox hit | GroundCUA click ≤24 px | VideoCUA unseen exact | VideoCUA unseen click hit | virtual_v2 exact | RL eval success / avg reward | GroundCUA avg / p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Baseline compact-v2 @65k** | 2/120 (1.7%) | 1/120 (0.8%) | 2/32 (6.3%) | 0/27 (0%) | 18/24 (75%) | 5/24 (20.8%) / 0.046 | 203 / 249 ms |
| **Baseline compact-v2 @262k** (resolution ablation) | 2/120 (1.7%) | 4/120 (3.3%) | 1/32 (3.1%) | 0/27 (0%) | — | — | 252 / 368 ms |
| **Mixed v3 SFT pilot** (compact-v2 base, 800 rec, 100 steps, lr 5e-5) | 3/120 (2.5%) | 2/120 (1.7%) | 2/32 (6.3%) | 0/27 (0%) | 14/24 (58.3%) | 5/24 (20.8%) / 0.141 | 245 / 312 ms |
| **GRPO pilot** (from SFT pilot, G=4 × 2 tasks × 4 iters, verifiable rewards) | 3/120 (2.5%) | 2/120 (1.7%) | 2/32 (6.3%) | 0/27 (0%) | 14/24 (58.3%) | 5/24 (20.8%) / 0.144 | 255 / 312 ms |
| **GroundCUA-focused SFT** (compact-v2 base, 800 rec, 90% GroundCUA, 100 steps, lr 1e-4) | **4/120 (3.3%)** | 2/120 (1.7%) | 2/32 (6.3%) | 0/27 (0%) | **18/24 (75%)** | — | 243 / 318 ms |
| **GroundCUA-focused SFT @262k** (compact-v2 base, 400 rec, 90% GroundCUA, 50 steps, lr 1e-4, 262144 px) | **8/120 (6.7%)** | **6/120 (5.0%)** | — | — | — | — | 259 / 354 ms |
| **Coordinate-focused SFT @262k** (`--drop-click-labels`, compact-v2 base, 400 rec, 50 steps, lr 1e-4) | 7/120 (5.8%) | 7/120 (5.8%) | 1/32 (3.1%) | 0/27 (0%) | 18/24 (75%) | — | 221 / 312 ms |
| Scripted oracle on RL env (sanity ceiling) | — | — | — | — | — | **24/24 (100%)** / 1.227 | — |

Training summaries:

- SFT pilot: loss 1.376 → 1.272 (mean 1.135), 100 optimizer steps, 599 s,
  peak VRAM 11.67 GB (`v3_sft_pilot_summary.json`).
- GRPO pilot: 32 rollouts, 4 successes (12.5%), 103 update turns, 4 optimizer
  steps, 303 s, peak VRAM 10.61 GB, parse rate 100%; per-iteration rollout
  success 50%/0%/0%/0%, KL 0 → 0.0007, ratio mean 1.0, per-iteration reward std
  0.647/0.106/0.032/0.019 (`v3_grpo_pilot_summary.json`).
- GroundCUA-focused SFT: loss 1.978 → 0.919 (mean 0.999), 100 steps, 560 s,
  peak VRAM 11.63 GB; training-subset grounding check only **4/58 (6.9%)**
  (`v3_groundcua_focus_summary.json`, `v3_eval_groundcua_focus_traincheck.json`).
- GroundCUA-focused SFT @262k: loss 2.268 → 0.994 (mean 1.017), 50 steps,
  468 s, peak VRAM 12.93 GB; training-subset grounding check **5/58 (8.6%)**
  (`v3_groundcua_focus_262k_summary.json`).
- Coordinate-focused SFT @262k (`--drop-click-labels`): loss 1.525 → 1.105
  (mean 1.121), 50 steps, 482 s, peak VRAM 12.91 GB; training-subset check
  4/58 (6.9%). Grounding bbox 7/120 (5.8%), click ≤24 px 7/120 (5.8%),
  virtual 18/24, VideoCUA unseen 1/32; latency 221 ms avg / 312 ms p95
  (`v3_groundcua_focus_coord262k_summary.json`).

## 4. Findings

1. **Resolution alone is not the bottleneck, but resolution + grounding
   training compounds.** Serving compact-v2 at 262k pixels without grounding
   training did not improve GroundCUA bbox hits (2/120 both) and raised latency
   (p95 249 → 368 ms). Training the grounding-focused adapter at 262k pixels
   (400 records, 50 steps) then doubled eval bbox hits from 4/120 (3.3%) to
   8/120 (6.7%) and click<=24px hits 2/120 → 6/120, at avg 259 ms / p95 354 ms.
   The model still has a large grounding gap. Label dropping (`--drop-click-labels`) did not raise bbox hits (7/120 vs 8/120) but shortened output/latency (221 vs 259 ms avg), so the label-copy shortcut is not the primary ceiling; limited 3B visual-grounding capacity, data scale/epochs and visual-token resolution are the likely bottlenecks. Next: 7B QLoRA / GroundNext grounding path, more grounding records/epochs, and coordinate-token/action-token loss.
2. **Strong label-copy shortcut in compact grounding SFT.** (`train_lora.py
   --drop-click-labels` was added for follow-up coordinate-focused experiments.) GroundCUA-focused
   SFT learned to emit the correct label text (e.g. `click 1266 16 minimize`,
   `click 1266 66 delete`) while coordinates collapsed toward the right edge
   (x≈1266) and stayed off target; bbox hits on its own training subset were
   only 6.9%. Next grounding experiments should mask/drop label tokens during
   grounding pretraining, upweight coordinate tokens, add normalized coordinate
   bins/action-token loss, and/or use higher-capacity 7B / GroundNext grounding;
   multi-resolution/crop zoom may then matter once the shortcut is removed.
3. **Mixed SFT pilot caused virtual forgetting** (18/24 → 14/24); GroundCUA-focus
   (90% grounding + 10% virtual) restored virtual to 18/24 while doubling real
   grounding hits vs baseline (2 → 4 / 120). Virtual replay (10%+) is required.
4. **GRPO is stable and trains** — DeepSeek-style group-relative advantages with
   one-turn gradient accumulation, adapter-disabled reference and k3 KL ran on
   16 GB (10.6 GB peak) without the multimodal checkpoint failure seen in DPO.
   In only 4 iterations it matched SFT on held-out RL success (5/24) with
   slightly higher shaped reward (0.144 vs 0.141); real-benchmark metrics are
   unchanged at this tiny RL budget. The verifiable env is solvable (oracle
   24/24), leaving large headroom for longer GRPO/larger task groups.
5. **Teacher distillation quality**: a single low-effort Claude Sonnet 5.5 vote
   hit 12/16 (75%) GroundCUA bboxes; GPT-6.3-Astra at `max` reasoning via
   `training/codex_teacher.py` hit **164/195 (84.1%, ±4 px)** across all 12
   platforms with p50 center error **4.1 px** (~16 s/sample). Still imperfect:
   production mixtures should apply bbox/OCR verification (this run keeps only
   verified clicks in `distilled.jsonl`), consider `--votes 3
   --vote-threshold 0.67`, and keep teacher data at ≤20–25%.

## 5. What to run next (from this evidence)

- Fix grounding objective: coordinate-focused/label-masked grounding pretraining
  (or action-token coordinate loss), then re-run the GroundCUA-focus ablation;
  evaluate zero-shot on unseen apps/4K-sourced screenshots.
- Longer SFT on `mixed_v3_full` (clean 12K VideoCUA + 3.3K GroundCUA pool) with
  virtual replay ≥10% and a held-out app split; use the 7B QLoRA path if 3B
  grounding plateaus.
- Longer GRPO (e.g. 20–50 iterations, larger task batches, curriculum from
  easy open-app/notes to multi-step message/delete/star) on the repaired SFT
  policy; integrate real-desktop verifiers later.
- Build a real 4K/1080p/DPI eval harness from actual Windows desktop tasks (the
  canonical model-frame/coordinate rescaling is implemented and tested in
  `tests/test_resolution.py`).


## 6. 8B-class Qwen2.5-Omni-7B experiments

Hardware constraint: the merged Qwen2.5-Omni-7B thinker checkpoint is 17 GB
fp16, exceeding the 16 GB GPU. vLLM serves it with dynamic FP8 quantization
(`--quantization fp8`, 10.23 GB weights + 3.44 GB KV cache); training uses
4-bit QLoRA (11.2 GB peak VRAM at 65k pixels).

| Round | Data / steps | GroundCUA strat120 bbox | GroundCUA click≤24px | VideoCUA unseen exact | virtual_v2 exact | RL eval success / reward | GroundCUA latency avg / p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8B R1 | 400 rec / 50 steps, lr 5e-5, clean `mixed_v3_full` (7% virtual) | 7/120 (5.8%) | 4/120 (3.3%) | 2/32 (6.3%) | 8/24 (33.3%) | 5/24 / 0.1699 | 294 / 361 ms |
| 8B R2 | +640 rec / 80 steps, lr 3e-5, rebalanced 43.4% VideoCUA / 38% GroundCUA / 17.2% virtual / 1.3% teacher | 5/120 (4.2%) | 4/120 (3.3%) | 2/32 (6.3%) | **14/24 (58.3%)** | 5/24 / **0.1749** | 296 / 353 ms |

Findings: 8B R2 restored virtual behavior (8/24 → 14/24) via replay and
slightly raised RL shaped reward, but real grounding stayed at 4–6% and did not
beat the best 3B grounding run (8/120 = 6.7% bbox at 262k). The 8B model is
also slower (p50 ~280–300 ms vs ~220 ms for 3B compact) and requires FP8 serving
on 16 GB. Under the current 400–640 sample budget, model scale alone is not the
lever; grounding objective/data/resolution need to be solved first.
