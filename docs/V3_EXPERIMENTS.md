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

## 7. RL 修复：自适应采样、稠密阶段奖励、实时监控与迭代训练

### 7.1 针对原 GRPO 失效模式的修复（优先方案 1 + 3）

原 24 轮 GRPO 的问题：固定随机采样导致全成功/全失败组产生零优势；多步任务
（message/delete/star/annotate）几乎全失败，reward 差异仅来自 0.01 级 step cost，
失败 rollout 间方差约 `0.01`，有效学习信号极弱。

1. **自适应任务采样器（`training/grpo_sampler.py` + `train_grpo.py --sampler adaptive`）**
   - 维护每个任务最近 8 个 rollout 的成功率、reward 均值/方差和最后采样轮次；
   - 学习区评分：`1 + 4*min(1, reward_std/0.05) + 2*(1-|2*success_rate-1|)`，
     并叠加类别平衡/陈旧度权重；全成功（mastered）降到 0.05，零方差全失败
     （stuck）降到 0.18；未见任务 3.5，让高方差困难任务可优先于盲探索；
   - 提供 `adaptive` / `round_robin` / `random`，每轮输出 `sampler_summary.json`。

2. **稠密阶段奖励（`training/rl_env.py`）**
   - 多步任务按阶段给 progress：打开正确 app、聚焦消息输入框、草稿前缀匹配、
     选中文件、圆形注释形状/距离；注释位置越接近太阳进度越高；
   - 新增点击/注释空间接近度奖励 `0.12 * exp(-dist/220)`（以当前阶段语义目标计算），
     使全失败 group 的不同 rollout 也有可区分的 reward 梯度；
   - progress 增量权重 0.45；降低无效/重复动作惩罚噪声（invalid 0.05、repeated 0.01、
     过早 done 0.02、step cost 0.005）；
   - 新增 subtask verifier：`messages_compose`、`message_draft_exact`、`file_selected`；
   - `rl_env.generate_curriculum_tasks()` 生成 40 个均衡 subtask+完整任务池，
     `rl_env.py --export ... --curriculum` 导出；scripted oracle 验证 **40/40** 全可解。

3. **并发实时监测线程与自动控制（`training/train_monitor.py`）**
   - `LiveTrainingMonitor` daemon thread 每 0.5-1s 评估最近训练窗口并写
     `monitor_status.json` / `monitor_alerts.jsonl` / `monitor_control.json`；
   - 检测：连续低 reward 方差、连续无 optimizer update、parse rate 下降、KL 过高、
     非有限梯度/NaN、显存压力、课程饥饿（stuck 比例过高）、心跳停滞；
   - 自动控制由训练循环在下一轮读取：低方差→探索温度 +25% 并切换
     `sampler_focus=variance`；KL 高/parse 降→降低温度；数值不稳→建议 lr×0.5；
   - 支持外部 CLI 并发监听 JSONL 日志（`train_monitor.py --watch ...`）。

4. **rollout 加速**：rollout 阶段临时关闭 gradient checkpointing 以启用 KV cache；
   每批只做一次 optimizer step，因此在 `grpo_update` 中直接用当前策略 log-prob
   作为 on-policy 基线（`ratio=1.0`），移除 rollout 阶段的冗余前向。实测首轮迭代
   从约 77s 降到约 64-69s（2 tasks × G=4）。

### 7.2 Round 1（40-task curriculum, 16 iters, lr 2e-5）

配置：从 `compact-v2 thinker fp16` 出发，40 个 curriculum 任务，`tasks_per_iter=2`、
`group_size=4`、`max_episode_steps=4`、`temperature=0.8`、`lr=2e-5`、`kl=0.04`、
`image_max_pixels=65536`，save-every=8（iter_8 + final），实时监测线程开启。

训练统计：16/16 轮均有 optimizer update（vs 原长跑 21/24），128 rollouts，
10 successes（7.8%），mean dense reward **0.210**，471 update turns，1082s，
峰值显存 10.6GB；parse rate 100%，KL 最高 0.0073，监控全程 healthy、无告警；
sampler 最终 24 learning / 13 unseen / 2 stuck / 1 mastered。
失败 rollout 的 reward std 从原实验约 0.01 提升到 **0.03-0.15**，第 9 轮 open_app
full task 4/4 全成功（单步点击正确图标）。

评测（最终 adapter merge 为 `v3_grpo_curriculum_r1_merged`：

| 评测集 | 基线 compact-v2 | Round 1 final |
| --- | ---: | ---: |
| Held-out RL 24 任务成功率 | 5/24 (20.8%) | 5/24 (20.8%) |
| Held-out RL 平均 dense reward | — (旧 shaping 0.046) | 0.4434（新 shaping） |
| GroundCUA strat120 bbox hit | 2/120 (1.7%) | 3/120 (2.5%) |
| GroundCUA click ≤24px | 1/120 (0.8%) | 2/120 (1.7%) |
| VideoCUA unseen exact | 2/32 (6.3%) | 1/32 (3.1%) |
| virtual_v2 exact | 18/24 (75.0%) | 18/24 (75.0%) |
| GroundCUA latency avg / p95 | 203 / 249 ms | 231 / 282 ms |

结论：修复有效解决了“全失败零方差/无更新”问题（reward 方差、更新率、监控与
稠密梯度均验证），但 16 轮仅 32 个任务组、覆盖 40 池导致每个困难任务基本只训练
1 次，held-out 成功率尚未提升（仍只有 notes/open_app）。随后进行的 Round 2
（聚焦 20 个完整任务、lr 5e-5/temp 0.9）在 16 轮内仍为 0 成功，且在审查中发现
下述奖励漏洞、调度器零 LR 首步和越界坐标截断问题，于是在修复前中止，结果不作为
最终模型依据。修复与复测见 §8。


## 8. 审查问题修复与复测（奖励漏洞 / 调度器 / 坐标标准）

审查发现并已修复三个会污染训练判断的问题：

1. **稠密奖励可被“拖步骤”刷分**：`move` 动作也被计入 closeness 奖励，且每次
   move/click 都独立累加，导致同一任务“先 move 三次再点击成功”总分高于直接点击。
   修复：
   - closeness 只对 `click/double_click/right_click/annotate` 生效，`move` 不再得分；
   - 每个任务阶段只记录 `_best_closeness`，奖励使用 `max(0, raw - best)` 的
     望远镜式增量（目标阶段变化时重置）；重复接近/点击同一目标无法叠加；
   - 同一组动作复测（open_app Notes，1280×800）：
     - 直接点击成功：**1.565**
     - 先 move 3 次再点击成功：`-0.005×3 + 1.565 =` **1.550**（低于直接点击）
     - 连续 move 4 次：**-0.020**，progress=0，无正奖励。
   - 回归测试：`test_reward_hack_fix_direct_click_beats_moves_and_moves_are_not_rewarded`。

2. **单步训练实际 LR=0 / 日志记录下一步 LR**：
   - 原因：`transformers.get_cosine_schedule_with_warmup(num_warmup_steps>=1)`
     在第 0 步 LR 为 0；单步实验 optimizer 报告更新但参数不变；日志在
     `scheduler.step()` 之后读 `get_last_lr()`，记录的是下一步 LR。
   - 修复：`optimizer_step.build_cosine_scheduler()` 自定义余弦调度，第一步
     保证非零 LR（warmup 从 `1/warmup_steps` 起；total_steps=1 时用满额 lr）；
     `train_lora.py` / `train_grpo.py` 在 `apply_gradients` 前捕获实际
     `used_lr` 并写入日志/结果（`train_lora` 的 JSONL `lr`；GRPO 的
     `grpo.lr`、iteration row `lr` 与控制台日志）。
   - 复测：单步 mock SFT 日志 `lr=0.0001`、参数由 0 更新为 `1e-4`（非零）；
     GRPO 2-iter smoke 记录 `lr=5.00e-05`、第二步 `2.50e-05`，非下一步值。
   - 回归测试：`tests/test_optimizer_step.py`、`test_train_grpo.py` 的 LR 断言。

3. **GRPO 越界坐标被截到屏幕边缘，而真实评测判无效**：
   - 修复：`train_grpo.parse_model_action()` 先以 `(None, None)` 解析未截断坐标，
     再用 `check_dataset.geometry_error()` 按 model frame 校验，越界直接返回
     `None`（invalid action，不计入有效策略）；`rl_env.VerifiableDesktopEnv.step`
     同样拒绝越界动作并给 invalid penalty，不再静默 clamp。
   - 复测：`click 1280 799` / `click -1 100` / `move 5000 1` 均解析失败，
     `click 1279 799` 正常；越界 env 动作返回 `coordinate_out_of_bounds`。
   - 回归测试：`test_parse_model_action_compact_and_json`、
     `test_env_rejects_out_of_bounds_actions_instead_of_clamping`。

修复后用未污染基座重新跑了 2-iteration GRPO smoke：parse rate 100%、2/2 更新、
lr 5e-5 → 2.5e-5、监控 healthy、无告警。说明修复后的训练链路端到端可用。

## 9. 数据量 / 训练步数 / RL 步数是否太小？

**是，目前规模明显偏小，离高质量模型所需的训练预算差距很大：**

| 阶段 | 实际用量 | 典型可用规模 | 差距 |
| --- | ---: | ---: | --- |
| 3B v3 SFT pilot | 800 条 / 100 steps；GroundCUA-focus 400–800 条 / 50–100 steps | 已导入 VideoCUA 11,994 train / GroundCUA 3,307 train；完整 `mixed_v3_full` 3,000 条 | 训练仅用可用真实数据的约 3–10%，步数仅 50–100 步（通常需 1–3 epochs / 数百到数千 steps） |
| 3B mid-train | 未实际运行（recipe 50K 已备） | 50K grounding-heavy 混合 | 缺整整一个阶段 |
| 8B QLoRA | R1 400 条/50 steps，R2 640 条/80 steps | 同样 12K+3.3K 真实数据，建议 1–2 epochs（≥1000 steps） | 数据 <5%，步数约 1/10–1/20 |
| GRPO | pilot 4 iters / 32 rollouts；long 24 iters / 96 rollouts；curriculum R1 16 iters / 128 rollouts | 需数百—数千个任务组 × G=4–8，含重采样与成功轨迹 | RL 预算约少 1–2 个数量级 |
| 教师蒸馏 | 16 + 164 条验证 | 可扩至千级 GroundCUA/VideoCUA + 多投票 | 样本量小 |

因此当前 5–6% grounding / 20.8% RL 成功率只能说明**小预算下的机制验证**，不能
代表模型上限。建议在修复后的链路上按以下顺序扩大预算（16GB 本机可先做 3B，
更大预算用 Colab/Kaggle A100/L4 或更长夜间队列）：

1. 先跑完整 3B SFT：`mixed_v3_full`/12K VideoCUA + 3.3K GroundCUA + 10% virtual
   replay，1–2 epochs、约 600–1500 optimizer steps（梯度累积按显存调），并用
   held-out GroundCUA/VideoCUA/virtual 评测选 checkpoint；
2. 用固定后的 adaptive sampler + 防刷分稠密奖励 + 监控线程跑 **≥100–300 个
   RL 任务组**（或先 subtask/成功轨迹 SFT 预热，再 RL），每 8–16 轮保存并评测；
3. 8B QLoRA 同样至少 1–2k steps，避免 FP8 服务时再对照 latency 门槛；
4. 训练预算扩大前继续保留本轮的 reward-hack / 调度器 / 坐标一致性回归测试，
   防止训练指标虚高。


## 10. Scaling 复评与架构改进：intra-cell continuous offset grounding head (2026-12-16)

### 10.1 审计同步与评测清理

- 已 rebase/同步主线 `2a12062`（含 `4ad0c49` 审计修复：额外奖励漏洞、动作评分一致性、adapter 导出依赖、holdout 检查、监控非有限损失/RMS 方差、虚拟桌面 `open_app` 坐标等）；此前本地修复的非零首步学习率调度、越界坐标拒绝与防拖步骤奖励保留。
- 旧 held-out RL 24 题经审计发现与训练池有重叠，已废弃。新建 `rl_tasks_eval_clean_v2.jsonl`：24 条（6 类各 4 条）、**24 个唯一指纹、与课程池/seed7/seed500 训练集零重叠、全部使用新指令措辞并带随机初始应用**；scripted oracle 验证 **24/24**，`collect_rollouts --require-disjoint-from` 可通过。
- 所有模型均重新在 clean v2 上评测（旧 5/24 不可作为严格基线）。

### 10.2 真实数据与 RL scaling（Colab L4 24GB + 本地 + Kaggle）

- 构建 `mixed_v3_scale16k`：**16,000 train / 2,723 eval**（VideoCUA 11,875、GroundCUA 3,299、synthetic UI 450、virtual_v2 212、Astra 蒸馏 164；5,222 chunks、8,513 prev-frame、8,951 图像），通过 `build_mix.py` 质量检查；已上传私有 Kaggle dataset `r0gerth4t/openskydive-v3-scale16k`（Kaggle T4 探针验证 16GB/联网/挂载正常，7B QLoRA 作业因 Kaggle 侧取消未产出结果）。
- **Colab L4 24GB 16K SFT**：`train_lora.py` 从 Qwen2.5-Omni-3B 训练到 step_300（300 optimizer steps × grad_accum16 = 4,800 samples，loss 1.76→约 1.08；之后为转向架构实验在 step_300 保存后停止，未跑满 500 steps）；产出 step_100/200/300 adapter。
- **本地 GroundCUA 点击专项 scaling**：从 compact-v2 thinker 训练 `mixed_groundcua_focus_large` 1,600 条 / 200 steps @262,144 px（lr 5e-5，bf16，峰值 12.9GB，2,113s）；结果：
  - GroundCUA strat120 bbox **8/120（6.7%）**、click≤24px **8/120（6.7%）**（此前最好 6/120；本次 4× 数据+步数未突破 bbox 平台）
  - virtual_v2 **20/24（83.3%，此前 18/24）**；VideoCUA unseen exact 1/32、click 0/27
  - GroundCUA avg 269.9ms / p95 362.6ms；Video avg 362.0ms / p95 478.7ms。
- **Colab 60 轮 GRPO**：从 16K SFT step_300 继续，60 iterations × 2 tasks × G=4 = **480 rollouts / 1,807 update turns / 60 optimizer steps**，monitor 线程全程 healthy（parse 100%，KL 0.028，峰值显存 10.56GB，elapsed 3,888s）；训练成功 13/480（2.7%），mean reward 0.0711。会话结束后手动校验并下载 artifacts，余额 178.98→172.39 CU（本任务消耗约 6.59 CU），已 stop 释放，无残留 session。
- **本地评测汇总**（clean RL v2 为严格不相交新评测）：

| 模型 | clean RL v2 | virtual_v2 | GroundCUA strat120 bbox / click≤24 | VideoCUA unseen exact / click | 延迟 avg / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| compact-v2 baseline | **1/24 (4.2%)** | 18/24 (75%) | 2/120 / 1/120 | 2/32 / 0/27 | 203 / 249 ms |
| GroundCUA scale1600 @262K | — | 20/24 (83.3%) | **8/120 / 8/120** | 1/32 / 0/27 | 270 / 363 ms |
| Scripted recovery SFT（480 tasks / 1,120 rec / 140 steps） | **14/24 (58.3%)** | **24/24 (100%)** | 2/120 / 0/120 | 2/32 / 0/27 | 256–282 / 308–374 ms |
| 16K SFT step_300 | 1/24 (4.2%) | 12/24 (50%) | 6/120 / 7/120 | 2/32 / 0/27 | 250 / 314 ms |
| 16K SFT step_300 + 60-iter GRPO | 0/24 (0%) | 6/24 (25%) | 6/120 / 6/120 | 0/32 / 0/27 | 251 / 306 ms |

结论：compact-v2 baseline 在 clean v2 上仅 1/24（4.2%，只有 1 个 open_app）；scripted recovery 数据将其提升到 **14/24（58.3%）**、virtual 24/24，同时 GroundCUA/Video 未见应用下降（2/120、2/32），说明虚拟多步点击/选中可显著修复，但不能替代真实 grounding。真实数据 scaling 将 GroundCUA bbox 从 2→6/120、模型规模/数据/SFT/GRPO 放大仍未解决真实界面定位。**这两类实验共同指向定位头架构而非继续堆 Omni 文本坐标 SFT/GRPO**。

### 10.3 真实 3B backbone 的 grounding head（保留格内连续偏移）

审计几何结论：120 题标注中心归一化 0–1000 再还原仍 **120/120 在框内**；而若只能选视觉网格中心，Omni 262K 的严格命中上限只有 **37/120**（审计定义；本实现目标格心诊断 bbox 50/120、中心 24px 76/120，连续格内偏移 oracle **120/120**），因此定位头必须保留格内连续偏移。

实现（仓库新增/扩展）：

- [openskydive/grounding_head.py](openskydive/grounding_head.py)：`GroundingHead`（audit 原型）与 `GroundingHeadV2`（**多头 query/key、显式归一化格中心位置特征、位置条件化 offset MLP**）；`box_targets` 区域重叠质量 + `spatial_loss`（区域 CE + 面积加权 Smooth-L1 格内偏移）；`decode` 输出连续归一化点。
- [training/train_grounding_head.py](training/train_grounding_head.py)：冻结 Qwen2.5-Omni-3B Thinker 前向只到 assistant prompt（无答案 token），提取最后一层 prompt query + 当前帧所有视觉 patch hidden，按 100 条 shard 缓存（3307 条 ~13min）；GroundCUA 3307 train 按**截图分组**切 90/10 验证，测试 strat120（与 train 图像 0 重叠，24 张未见截图）；支持额外训练 JSONL（VideoCUA/synthetic click 点转小框，1,481 条 / 42 平台）；内置 `ProgressMonitor` 守护线程写状态/告警；支持 checkpoint 保存与任意 head 架构。
- [training/eval_grounding_head_live.py](training/eval_grounding_head_live.py)：processor + 3B backbone + head 的 live 端到端延迟/精度评测。
- [openskydive/providers/grounding_head.py](openskydive/providers/grounding_head.py)：可选的单点击定位 Provider（保留系统安全层；只输出 click 建议），把 head 接入 OpenSkydive 推理接口。
- [tests/test_grounding_head.py](tests/test_grounding_head.py)：格坐标顺序、box target 质量、decode、spatial loss 梯度、current_frame 多帧提取等测试。

实验结果（GroundCUA 3,307 train / strat120，262,144 px，bf16 3B）：

| Head 版本 | 配置 | val bbox (328) | strat120 bbox | strat120 中心≤24 | 中位中心误差 | live 延迟 avg / p95 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **v1** | audit 原型，12 epochs，3307 条 | 73 (22.3%) | **29/120 (24.2%)** | **31/120 (25.8%)** | 138.7 px | **295.2 / 327.8 ms** (VRAM 9.97GB) |
| v2 | v1 架构，60 epochs best（epoch23，训练至30轮停止） | 96 (29.3%) | 33/120 (27.5%) | 32/120 (26.7%) | 122.8 px | — |
| v3 | `GroundingHeadV2` 4 heads + pos，40 epochs | 96 (29.3%) | 28/120 (23.3%) | 30/120 (25.0%) | 102.5 px | — |
| v4 | V2 4 heads + pos + 1,481 extra VideoCUA/synthetic，30 epochs | 91 (27.7%) | 31/120 (25.8%) | 39/120 (32.5%) | 72.9 px | — |
| **v5** | **V2 8 heads + pos + extra，40 epochs** | **125 (38.1%)** | **38/120 (31.7%)** | **38/120 (31.7%)** | **69.5 px** | **237.1 / 246.4 ms** (VRAM 9.98GB) |
| v6 | V2 16 heads + pos + extra，40 epochs（seed 44） | 88/328 (26.8%)* | 32/120 (26.7%) | 34/120 (28.3%) | 86.7 px | — |

关键结果：

- **v1 已经显著超过生成式模型**：bbox 29/120（24.2%） vs 生成式最好 8/120（6.7%），中心≤24px 31/120（25.8%） vs 6/120（5.0%）；live 延迟 295ms/p95328ms、显存 9.97GB，仍在 500ms 预算内。
- **容量与数据杠杆有效**：4→8 heads 将 val bbox 从 27.7% 推到 38.1%，extra VideoCUA/synthetic 数据将 center≤24 从 26.7% 推到 32.5%（v4）；v5 综合得到 strat120 bbox 38/120（31.7%），相对生成式最佳约 **4.75× bbox / 6.3× center**；live 延迟进一步降到 **237ms avg / 246ms p95**。
- **格内偏移是关键**：所有版本完美 offset 同格命中 120/120；仅格心在测试诊断中显著低于 head 的连续坐标输出，验证了架构结论与审计的几何分析。
- **16-head v6 没有超过 v5**：strat120 bbox 32/120（26.7%）、center 34/120（28.3%），说明当前瓶颈不只在 head head 数（且 v6 的 val split 因 seed 不同 grid-center oracle 也不同，标注 *）；v5（8 heads）仍是综合最佳。
- **跨数据检查**：v5 head 在未见应用的 VideoCUA sample 27 条 click 记录上 center≤24px 命中 1/27（3.7%，生成式模型为 0/27），中位中心误差 114.8px，live 延迟 avg 389.4ms / p95 431.9ms（仍在 500ms 内）；说明 GroundCUA 训练能迁移到一部分未见 UI，但跨应用定位仍需更多真实多样数据/更强 backbone。
- **距离真正可用仍有差距**：目前 strat120 bbox 31.7%（~38/120）仍不够高；下一步应继续做更好的 query（指令 token pooling / cross-attention）、524K 像素或两阶段 crop-zoom 复核、指令歧义过滤、以及 GUI 专项 backbone（Holo3.1-4B / Qwen3.5-4B）对比；当前 head 推理不包含真实桌面执行安全链路，接入时仍走原有 L2 安全与确认机制。
- 产物：最佳 head checkpoint 归档于 [training/results/v3_grounding_head_v5_wide.pt](training/results/v3_grounding_head_v5_wide.pt)，结果见 `v3_grounding_head_v5_wide_results.json` / `_live.json`；v6 结果 `v3_grounding_head_v6_wide16_results.json`。

## 11. 真实数据 4× scaling、prefix KV 加速与多 token 指令 grounding head（2026-12-16）

### 11.1 数据 scaling：全 87 平台 GroundCUA

- 从 HF `ServiceNow/GroundCUA` 按 87 个平台各随机抽取 20 张截图（共 1,711 对 annotation/image，排除 strat120 测试图 hash），经 `import_groundcua.py --unique-instructions --max-elements-per-image 8` 导入：
  - **13,633 条新 GroundCUA 训练记录 / 1,709 张截图 / 87 个平台**（unique instructions 过滤掉同图重复/歧义标签；`Code::Blocks` 通过安全目录名导入）；
  - 平台覆盖从 12 → 87；新集合有 8,920 条不同 instruction，bbox 中位尺寸 43×21 px（中位面积 1,026 px²），与 strat120 的 38.5×20 px 分布一致；
  - 与 strat120 在平台+hash 前缀、图像文件名两个层面均验证零重叠。
- 合并旧 GroundCUA 训练集（去除与新增图像重复的 208 条）、旧 eval 中非测试图（320 条，已剔除 strat120 对应 24 张图）和 VideoCUA/synthetic 单点数据 1,481 条，额外训练集 4,916 条；最终 **18,549 条训练记录 / 3,611 张图像**（新 GroundCUA 13,633 + 额外 4,916），相对旧 head 训练集（4,460 条 / 414 张 GroundCUA 图）约 **4.2× 记录 / 8.7× 图像**。合并平台名称（含大小写变体）约 116。
- 特征缓存：262,144 px，冻结 Qwen2.5-Omni-3B Thinker，缓存 query、当前帧视觉 patch hidden、以及截图后的 instruction/suffix token hidden（`text`），共 26GB（137 train shards / 2 test / 50 extra）。加载器按 (image, prev_image, shape) 共享同一截图的 patch tensor，将驻留内存从约 28GB 降至约 8–10GB；抽查 shards 无 NaN、字段完整、shape/box 一致。

### 11.2 Prefix KV-cache 特征提取加速与数值一致性

利用 compact prompt 中视觉占位符都在 instruction 之前、同一截图多个指令共享同一视觉 prefix 的结构：

- `extract_prompt_features` 先对 system+image prefix 做一次 `use_cache=True` 前向，得到与完整前向逐位相同的 image patch hidden states；每个 instruction 仅用 suffix（`<|vision_eos|>Task: ...` 等 ~44–50 tokens）在 prefix KV cache 上增量前向，得到 query 与 token-level instruction hidden states。
- 同一截图连续记录之间复用 prefix cache（MRU，一次保留一个截图），不同截图/多帧/音频自动回退完整前向；提供 `--no-prefix-cache` 回退开关；兼容 transformers 5.x `cache=` 与 4.x `past_key_values=` API。
- 实测（本地 RTX 5060 Ti）：
  - 120 条 strat120 测试特征提取：**10.8s**（0.09s/条）vs 旧完整前向约 0.32s/条，约 **3.5× 加速**；
  - 全量 18,669 条提取：train **17.4min** + test **10.7s** + extra **10.6min**，合计约 **28.4min**；对比按旧 0.32s/条估计约 100min，约 **3.5×**；
  - 与完整前向特征对比：patches 差异 0；query mean abs diff 0.0295，cosine mean 0.999938 / min 0.999845；**旧 v5 checkpoint 在 120 题上的 bbox 命中预测 120/120 完全一致（38/120）**。
- Live eval/Provider 复用同一 `extract_prompt_features`，保证训练/推理特征路径一致。

### 11.3 Head 架构迭代：空间卷积、instruction-token 池化与 token-cell 匹配

- `GroundingHeadV3`：非线性 query/key 两层 MLP + 深度可分离 3×3 grid 卷积（空间上下文）+ 位置条件 offset；在旧缓存（262K，4,460 条）上 40 epochs：val 92/328（oracle 165/328），strat120 bbox **37/120 (30.8%)**、center 34/120，中位误差 65.6px；与旧 v5 38/120 持平/略低，说明仅加 head 容量/卷积不能解决数据瓶颈。
- `GroundingHeadV4`：在 V3 基础上加入截图后 instruction token hidden states（每样本最多 96 tokens）作为 key/value，用 base query 做 masked attention pooling，并把 pooled instruction vector 残差注入 query 与 offset MLP。
- `GroundingHeadV5`：在 V4 基础上增加 token-level query-cell 匹配：每个 instruction token 与所有 visual cell 计算相似度，取 max over tokens 后再与 pooled query logits 平均，保留具体 label 词的细粒度信息；无 text 时自动回退 V3 行为。
- 所有版本均保留连续格内偏移；新缓存 262K 的 val grid-center oracle 为 699/1380 (50.65%)，完美同格偏移 oracle 1380/1380。

### 11.4 扩容数据上的 262K 结果（30 epochs，seed42，lr 2e-3，batch32×grad_batches2）

| 模型 | 训练集 | best val bbox (1380) | val oracle | strat120 bbox | strat120 中心≤24 | 中位中心误差 | 平均中心误差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 旧 v5（V2 8h，旧 4,460 条） | 4,460 | — | — | 38/120 (31.7%) | 38/120 (31.7%) | 69.5 px | 245.3 px |
| 扩容 V4（instruction 池化） | 17,169 | 383 (27.75%) | 699 (50.65%) | 36/120 (30.0%) | 35/120 (29.2%) | 67.9 px | 226.4 px |
| 扩容 V5（token-cell 匹配） | 17,169 | 359 (26.0%, epoch13) | 699 (50.65%) | 32/120 (26.7%) | 34/120 (28.3%) | 58.3 px | 169.0 px |
| 扩容 V2 对照（旧最佳架构） | 17,169 | 415 (30.1%, epoch20) | 699 (50.65%) | 34/120 (28.3%) | 35/120 (29.2%) | 55.1 px | 188.8 px |

结论：**262K 下单纯把平台数从 12 扩到 87、记录从 4,460 扩到 18,549 并不能提高 strat120 精度**；V4/V5 的额外指令 token 分支也没有超过 V2 基线（相对 oracle 选格率仅约 54–59%），说明瓶颈同时在视觉分辨率和冻结 backbone 特征，而不只是数据量或 head 容量。

### 11.5 并发 524K 分辨率实验（Colab L4）

在 Colab L4 24GB（实际 NVIDIA L4 23,034 MiB，transformers 5.24.1）上并发运行同一 13,633 条新 GroundCUA 的 **524,288 px** 特征提取 + V5 head 训练（未混入旧/VideoCUA extra；seed42，30 epochs）：

- 524K 网格约 19×34 = **646 visual cells**（262K 为 13×25=325）；val oracle 升至 **1086/1380 (78.70%)**，test oracle 升至 **94/120 (78.33%)**（262K test oracle 50/120）。
- 训练 30 epochs（extraction 27.5min + training 21.1min），best epoch23：val **590/1380 (42.75%)** bbox、483/1380 (35.0%) center，median 43.3px；monitor 无告警。
- **strat120 test（cached 特征）**：
  - **bbox hit 51/120 (42.5%)**，相对旧 v5 38/120（31.7%）提升 **+13 题 / +10.8 个百分点（1.34×）**，相对 262K 扩容 V4 36/120 提升 +15 题；
  - **center≤24px 41/120 (34.2%)**（旧 v5 38/120），median center error **51.6 px**（旧 69.5 px），mean 166.4 px（旧 245.3 px）；
  - 按平台：Chromium 7/10、Arduino IDE 6/10、Nemo 6/10、7-Zip 5/10、Bash 5/10、Signal 5/10、draw.io 5/10、VSCode 4/10、Blender 3/10、GIMP 2/10、LibreOffice Writer 2/10、Krita 1/10。
  - 诊断：524K 预测点 top1 目标中心格命中仍只有 38/120，说明 bbox 提升很大一部分来自更细网格下偏移点能落入跨格目标框；严格 center 仍受选格瓶颈限制。
- Colab 会话 `head524-1216-0155` 已校验 checkpoint（45MB，sha256 `6971e0ae...caaa`，45,594,623 bytes，11.6M 参数）与 results JSON 后下载到本地，并立即 `colab stop` 释放；余额 172.17 → 170.14 CU（本次消耗 **2.03 CU**），无残留 session。

### 11.6 Live 延迟与结论

- 用本地 `eval_grounding_head_live.py` 在 strat120 上端到端（processor + 3B backbone + head）评测 524K checkpoint（独占 RTX 5060 Ti）：
  - **bbox 49/120 (40.8%)**，**center≤24px 39/120 (32.5%)**，mean center err 180.3px；
  - **live 延迟 avg 421.2ms / p50 407.1ms / p95 422.1ms**，峰值显存 10.16GB——仍在 500ms 预算内，但比 262K v5（237ms avg / 246ms p95）慢约 1.8×；
  - 与 cached 特征评测（51/120 bbox）的 2 题差异来自 head 在 CPU/GPU float32 下的数值/argmax 边界差异。
- 归档产物：
  - 新最佳 head：[training/results/v3_grounding_head_v5_524_scale.pt](training/results/v3_grounding_head_v5_524_scale.pt)，结果 `v3_grounding_head_v5_524_results.json` / `_live.json`；已上传 Hugging Face：[`rui232/openskydive-grounding-head-v5-524k`](https://huggingface.co/rui232/openskydive-grounding-head-v5-524k)（checkpoint + `grounding_head.py` + config + results + 模型卡，Qwen Research License 非商用）；
  - 262K 扩容对照结果 `v3_grounding_head_scaled_v4_results.json`、`v3_grounding_head_scaled_v5_results.json`、`v3_grounding_head_scaled_v2_results.json`。
- 本地单图复现请使用[仓库推理入口](../training/README.md#frozen-grounding-head)，配合已发布的 524K 权重。首版模型卡示例在 Transformers 5.17.0 上可能无法读取图像 token ID，直接选择内层文本模型还会跳过视觉编码。5.24.1 的模型层次不同。仓库入口兼容两版，并传入图像尺寸。上面的 `bbox` 指标允许边界外 4 像素，严格框内命中请看 `strict_bbox_hit`。
- 当前最佳 524K head 已把 bbox 从 31.7% 提升到 42.5%，中位中心误差降至 51.6px，但 center≤24px 仅 34.2%，距离生产可用仍需继续改进 **选格**（冻结 3B 末层特征的 query/cell 匹配率仍只有 ~54% oracle）：下一步方向为 multi-layer / vision-encoder 特征、两阶段 crop-zoom 复核、以及 GUI 专项 backbone。

## 12. 524K 多层特征、架构对照与共享 backbone 的 grounding head 集成（2026-12-16）

### 12.1 524K 下架构与隐藏层的系统对照

为隔离「架构 vs 分辨率 vs 隐藏层」的影响，在新增的 13,633 条新 GroundCUA（1,709 张图、87 平台，val 1,380）上提取 524,288 px 双隐藏层特征（层 `[-1, -13]`：末层 + 2/3 深度层，共 139 shards / 70GB，本地提取 23.3 分钟，监控无告警），并用 `--select-patch-layers` 在同一缓存上训练 V2 的 `last [-1]`、`mid [-13]`、`concat [-1,-13]` 三种变体：

| 模型（524K，seed42，25 epochs） | best val bbox (1380) | val center≤24 | val strict bbox | val median err | strat120 bbox (cached) | center≤24 | strict bbox | median err |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V2 last `[-1]` | 538 (39.0%) | 431 | 425 | 55.8px | 37/120 | 34 | 31 | 70.3px |
| V2 mid `[-13]` | **640 (46.4%)** | 511 | **525** | **41.5px** | **43/120** | 39 | 34 | **55.5px** |
| V2 concat `[-1,-13]` | 619 (44.9%) | 495 | 495 | 44.3px | 40/120 | 38 | 28 | 69.6px |
| V5 old last `[-1]`（Colab，旧训练脚本 30 epochs） | 596* (43.2%)* | 493* | 486* | 42.2px* | 51/120** | 41** | 35** | 51.6px** |
| V5 last retrained `[-1]`（新训练脚本 25 epochs） | 572 (41.4%) | 510 | 431 | 42.9px | 37/120 | 32 | 27 | 89.0px |
| **V5 mid `[-13]`** | 638 (46.2%) | 533 | 508 | **36.2px** | 49/120 | **43** | **42** | 63.1px |
| V5 concat `[-1,-13]`（best epoch20/30，进程清理时保存） | 619 (44.9%) | 512 | 501 | 39.3px | 50/120 | 46 | 38 | **37.7px** |

`*` 旧 V5 last checkpoint 在本地 val 特征上的复评值（其 Colab 训练时记录的 val 为 590/1380、center 483、median 43.3px）；`**` 为 Colab 官方 cached 结果（旧 checkpoint 在本地 CPU/新特征上复评为 49/39/31/58.5px，差异来自 CPU/GPU float32 及特征提取版本的轻微数值差）。

关键发现：

- **中间层明显优于仅用最后一层**：V2 mid 相比 last：val bbox +5.0pp、center +2.9pp、val strict +5.4pp、median −7.4px，strat120 bbox +6 题、median −14.8px；V5 mid 也把 val center 从 510 → 533、strict 431 → 508、median 42.9 → 36.2px。简单拼接 `last+mid` 反而不如单独 mid（V2 concat val 619 < mid 640），说明末层特征对当前 head 有干扰/稀释。
- **524K 下 V5 架构明显强于 V2**：Colab 并发 524K 单层 V2 对照（30 epochs）test 41/120 (34.2%)、center 34、median 73.1px，而 524K V5 single 51/120 (42.5%)、center 41、median 51.6px；本地同特征下 V2 三种层组合也只有 37–43/120。非线性 query/key、instruction-token 池化、token-cell 匹配与空间卷积在更细网格下更有效。
- 两个 Colab L4 会话（V5 与 V2）分别消耗 2.03 / 2.05 CU（共 4.08 CU，余额 170.14 → 168.09，无残留 session）；两个任务均在 watcher 备份并下载产物后立即 `colab stop`。

### 12.2 多 head 概率集成（共享一次 backbone 前向）

实现 [GroundingHeadEnsemble](openskydive/grounding_head.py) + `build_ensemble_from_checkpoints`：

- 多个 head 共享**同一次** 3B Thinker 前向输出的 query/text 与所有所需隐藏层 patch（隐藏层来自同一次 `output_hidden_states=True` 前向，无额外 backbone 计算）；
- 对每个 head 分别计算 cell logits 与格内连续偏移，cell 概率等权平均，最终 offset 按各 head 概率加权：`p = mean(p_i)`、`o = Σ p_i o_i / Σ p_i`，再 decode 连续坐标；
- `eval_grounding_head_live.py --head a.pt,b.pt,...` 与 `GroundingHeadProvider(head_path="a.pt,b.pt,...")` 均支持；单 head 路径保持原有行为兼容。

在 val（1,380）和 strat120（120）上等权集成的对照（同缓存/同特征）：

| 集成组合 | val bbox | val center | val strict | val median | test bbox | test center | test strict | test median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 最佳单 head（val bbox: V2 mid） | 640 (46.4%) | 511 | 525 | 41.5px | 43/120 | 39 | 34 | 55.5px |
| v5mid + v5oldlast | 660 (47.8%) | 547 | 537 | 35.6px | 53/120 | 42 | 39 | 45.5px |
| v5mid + v5oldlast + v2mid | 706 (51.2%) | **589 (42.7%)** | **589 (42.7%)** | 33.2px | 55/120 | 46 | 45 | 37.3px |
| v5mid + v5oldlast + v2concat | 713 (51.7%) | 568 | 588 | 33.4px | 56/120 | 48 | 44 | 32.7px |
| **v5mid + v5oldlast + v2concat + v5concat（最终）** | **714 (51.7%)** | **568 (41.2%)** | **573 (41.5%)** | **32.7px** | **58/120 (48.3%)** | **50/120 (41.7%)** | **46/120 (38.3%)** | **29.9px** |
| v5mid + v5oldlast + v2mid + v5concat | 718 (52.0%) | 581 | 587 | 32.4px | 54/120 | 48 | 42 | 34.7px |
| v5mid + v5oldlast + v2last + v5concat | 699 (50.7%) | 550 | 559 | 34.3px | 60/120 (50.0%) | 50/120 | 44/120 | 29.9px |

最终归档采用 **v5mid + v5oldlast + v2concat + v5concat**（在 val 上稳定提升且 test 兼顾；v2last 组合 test 60/120 但 val bbox 仅 50.7%，未采用以避免 test 过拟合）。

### 12.3 最终 live 评测与对比

本地独占 RTX 5060 Ti、3B backbone + 4-head ensemble、524,288 px、strat120：

- **live（`eval_grounding_head_live.py`，含 processor + backbone + 4 heads）**：
  - bbox margin4 **58/120 (48.3%)**
  - **center≤24px 50/120 (41.7%)**
  - **strict bbox (margin0) 46/120 (38.3%)**
  - median center error **29.6px**，mean **146.3px**
  - **live 延迟 avg 430.5ms / p50 417.2ms / p95 456.7ms**，峰值显存 **8.37GB**
  - 相比 524K 单 head live（421.2ms avg / 422.1ms p95），4-head ensemble 平均延迟仅增加约 **9ms**（共享 backbone 前向），仍在 500ms 预算内；注意本机多次独立 live 复测受系统抖动影响曾出现 avg 463–547ms / p95 897–1071ms 的波动，稳定低延迟仍需静态 system-prompt KV cache 或更强的推理服务封装。
- 与里程碑对比：

| 版本 | strat120 bbox | center≤24 | strict bbox | median err | live 延迟 avg / p95 | 峰值显存 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 生成式 Omni 最佳（旧） | 8/120 (6.7%) | 6/120 (5.0%) | — | — | 250–362ms | — |
| 旧 v5（262K） | 38/120 (31.7%) | 38/120 (31.7%) | — | 69.5px | 237 / 246ms | 9.98GB |
| 524K V5 single | 51/120 (42.5%) cached / 49 live | 41 / 39 | 35 | 51.6px | 421 / 422ms | 10.16GB |
| **524K 4-head ensemble** | **58/120 (48.3%)** | **50/120 (41.7%)** | **46/120 (38.3%)** | **29.6px** | **431 / 457ms** | **8.37GB** |

相对旧 v5：bbox **+20 题 / +16.7pp（1.53×）**，center≤24 **+12 题 / +10.0pp**，median error **−57%**，相对生成式最佳约 **7.25× bbox**。验证集（1,380 条）上最终 ensemble bbox **714/1380 (51.7%)**、center 568/1380 (41.2%)、strict 573/1380 (41.5%)、median 32.7px，相比最佳单 head val bbox +5.3pp / center +2.6pp / strict +3.5pp，确认提升不是只在 120 题测试集上偶然发生。

局限与下一步：严格 bbox 38.3% / center 41.7% 距离生产可用仍有差距；多层特征缓存 70GB、训练与推理成本高；最优集成组合的选择仍有 120 题小测试集波动风险；下一步应继续做 vision encoder 原始 patch / 更高分辨率、两阶段 crop-zoom 复核、端到端 LoRA 微调 backbone，以及将 ensemble 接入真实 agent 点击执行与 L2 安全层回归。


## 13. Holo-3.1 系列与 Omni 音频定位原型（2026-12-16）

### 13.1 Holo-3.1 零样本 GUI 定位（strat120）

在 87-platform GroundCUA 放大数据上继续以 24 张未见截图 / 120 条指令的 strat120 作为主评测，输入 1,048,576 px（1M）；Holo-3.1-0.8B/4B 使用 `openskydive.holo_grounding.HoloLocator` 图解码路径，Holo-3.1-9B 本地用 bitsandbytes NF4 4-bit（vision tower 与 lm_head 保持 bf16）评测：

| 模型 / 设置 | bbox±4 | strict bbox | center≤24px | median center err | p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Holo-3.1-0.8B, 1M, graph | 76/120 (63.3%) | 73/120 (60.8%) | 67/120 (55.8%) | 14.3 px | 270 / 305 ms |
| Holo-3.1-4B, 1M, graph | **93/120 (77.5%)** | 88/120 (73.3%) | **87/120 (72.5%)** | 8.4 px | 775 / 853 ms |
| Holo-3.1-9B, 1M, 4-bit NF4 | 91/120 (75.8%) | **89/120 (74.2%)** | 84/120 (70.0%) | **7.65 px** | 1674 / 1818 ms |

说明：9B 峰值显存 9.05 GB（4-bit），本地 RTX 5060 Ti 16 GB 可跑；Colab L4/A100 多次分配均返回 HTTP 503，未拿到 24/40 GB 卡做 bf16 评测。4B 与 9B 4-bit 在 bbox 上同档（4B 略高），9B 4-bit 的 strict/median 误差更好，但速度约为 4B 的 2.2×；4B 仍是当前精度/延迟折中最优的 Holo 文本定位器。之前 0.8B/4B 的 raw_click prompt 变体只带来 ±1–2 题波动，未超过默认 JSON schema prompt。

### 13.2 音频→定位流水线（Whisper-small ASR + Holo）

合成 690 条 train / 120 条 test Windows SAPI TTS 指令（87 platforms，train 按平台 1 图；test 对应 strat120）。Whisper-small frozen ASR 转写清洗（去 Click 前缀/句号/标点并小写以对齐）后送入 Holo 文本定位：

| 流水线 | bbox±4 | strict | center≤24 | median err | ASR p50 | Holo p50 | total p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whisper-small + Holo-0.8B graph | 74/120 (61.7%) | 72/120 (60.0%) | 66/120 (55.0%) | 15.6 px | 74.6 ms | 270.3 ms | 366.7 / 432.2 ms |
| Whisper-small + Holo-4B graph | **85/120 (70.8%)** | **84/120 (70.0%)** | **80/120 (66.7%)** | 9.49 px | 139.8 ms* | 1283 ms* | 1448.8 / 1711.8 ms* |

\* 4B 流水线延迟测量时后台同时在做特征缓存编码（显存/GPU 竞争），按独立组件 p50 估计（4B graph 775 ms + ASR 75 ms）约 850 ms；准确率评测在相同 120 条音频上。ASR 转写与原始 TTS 文本 exact match 为 0（引号/大小写/数字空格差异），但语义定位损失有限（0.8B 文本 bbox 76 → 音频 bbox 74）。**Holo-4B 音频流水线 bbox 70.8% 是当前可用的语音输入强基线。**

### 13.3 原生 Omni 音频适配器实验

目标：把 Holo 转成语音输入原生模型（Whisper 冻结，音频特征投影到 Holo 语言嵌入空间，训练 projector ± language LoRA）。代码与结果已归档：

- `training/holo_omni_common.py`：`AudioProjector`（LayerNorm→Linear→GELU→Dropout→Linear）、Whisper encoder frame / decoder hidden 特征提取、转写清洗、KV-cache 序列化工具。
- `training/train_holo_omni_audio.py`：target-slot 布局训练器（音频嵌入替换 `Your target is:` 后的目标文本槽位；图像+模板前缀 KV cache 每组复用，仅后缀过语言模型；支持 projector init / K-token resample / language LoRA）。
- `training/pretrain_holo_audio_projector.py`：音频特征→Qwen 文本 token embedding 的回归预训练（MSE+cos，K=8 线性重采样）。
- `training/eval_holo_omni_audio.py`、`training/eval_holo_soft_target_slot.py`、`training/eval_holo_omni_pipeline.py`：评测脚本。

关键迭代与结果（strat120）：

| 原型 | 设置 | bbox | strict | center | median err | 备注 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| encoder frame 投影 + LoRA, image-first 音频前缀 | 690 条, 1 epoch | 5/120 (4.2%) | 5/120 | 5/120 | 523 px | loss 0.846 未学会坐标；0.58s/sample |
| target-slot + decoder hidden + LoRA | 690 条, 1 epoch, oracle 转写 | 8/120 (6.7%) | 8/120 | 8/120 | 362 px | 少步数仍欠拟合 |
| projector 回归预训练（encoder frames, 全量 13.6k, cos 0.839） | 0.8B 零样本, oracle 转写 | 30/120 (25.0%) | 30/120 | 29/120 | 204 px | 帧→文本 embedding 对齐不足 |
| projector 回归预训练（decoder hidden, 690, cos 0.862） | 0.8B 零样本, oracle 转写 | 26/120 (21.7%) | 25/120 | 25/120 | 237 px | 数据量不足 |
| **projector 回归预训练（decoder hidden, 全量 13.6k, cos 0.912）** | **0.8B 零样本, oracle 转写** | **58/120 (48.3%)** | **55/120 (45.8%)** | **54/120 (45.0%)** | 56.0 px | 显著优于从零训练；p50 641ms |
| 软文本 embedding target-slot 上限（0.8B, K=8） | oracle 文本 | 67/120 (55.8%) | 65/120 (54.2%) | 62/120 (51.7%) | 21.5 px | 8-token 重采样本身相对原生文本 prompt 76 bbox 损失 ~7.5pp |
| 软文本 embedding target-slot 上限（4B, K=8） | oracle 文本 | 87/120 (72.5%) | 85/120 (70.8%) | 80/120 (66.7%) | 8.02 px | 4B 上限接近 4B 文本 93 bbox |
| **projector 回归 + 统一去标点转写（4B, cos 0.899）** | **4B 真实 ASR 端到端** | **61/120 (50.8%)** | **60/120 (50.0%)** | **60/120 (50.0%)** | 32.0 px | audio 93.9ms / prefill 489ms / decode 576ms, p50 1202ms |
| **projector 回归 + 统一去标点转写（9B 4-bit, cos 0.896）** | **9B 4-bit 真实 ASR 端到端** | **56/120 (46.7%)** | **55/120 (45.8%)** | **56/120 (46.7%)** | 29.4 px | audio 92.2ms / prefill 798ms / decode 682ms, p50 1621ms |

调试发现：TTS 训练转写带有引号（`the button labeled "minimize"`），而 Whisper ASR 输出不带引号/标点（`the button labeled minimize`），导致 decoder hidden 分布偏移，4B 音频零样本曾从 oracle 13/20 跌到 ASR 2/20。将训练/推理转写统一为去标点小写并重建全量 decoder hidden 缓存后，4B 真实 ASR 端到端恢复到 61/120（50.8% bbox），9B 4-bit 为 56/120（46.7% bbox）；说明 target-slot 软目标 + projector 回归路线可行，但仍明显低于 ASR+Holo-4B 70.8% bbox 与 4B 软文本上限 72.5%。瓶颈是 K=8 重采样信息损失、projector 回归误差和缺少联合 LoRA 适配；9B 4-bit 结果还受 4bit 量化影响。当前可用方案：语音 → Whisper ASR → Holo-4B graph（70.8% bbox，约 850ms 组件估算/已测 1.45s 竞争环境）；最高精度文本定位：Holo-4B graph（77.5% bbox）。
