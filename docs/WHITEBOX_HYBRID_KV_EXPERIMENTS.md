# White-Box Cross-Frame HybridCache & Activation-Gated Linux CUA Experiments

This document summarizes the 4-stage white-box PyTorch experiments implemented on branch `feat/whitebox-hybrid-kv` and executed on `boden-beijing-A100-8-node-02` (`NVIDIA A100-SXM4-80GB`, `torch==2.14.0+cu130`, `transformers==5.24.1`, pure-pixel zero-DOM / zero-oracle headless Chromium).

---

## 1. Motivation & Honest Gap Diagnosis

Prior work (`openskydive` upstream & `MySky` arm demo) stopped short of true white-box long-horizon visual KV streaming:
- `local_omni.py` (`Qwen2.5-Omni-3B + compact-v2-lora`): supports `DynamicCache` across turns, but suffers **exposure-bias self-copy collapse** (`0/12` hits on a moving target — repeating Turn 1's coordinates verbatim until forced rebase) and eager decode overhead (`~337–360 ms`, `~2.9 Hz`).
- `qwen_stream_model.py` (`Holo-3.1-0.8B` / `Qwen3.5-4B` / `Qwen3.5-9B`): achieves high single-frame CUDA Graph speed (`8.22 Hz` / `4.10 Hz` / `3.29 Hz` full click; `27.4 Hz` / `14.4 Hz` / `11.7 Hz` action-only), but **does not maintain cross-frame visual KV state** (`stateful` clones the prompt prefix via `copy.deepcopy`, making it *slower* than `stateless` at `578 ms` vs `506 ms` on 4B). Consequently, **all single-frame baselines fail multi-step workflows (`two_step_modal`: `0/4` pass)**.

---

## 2. Architecture Implemented (`openskydive/gateway/qwen_hybrid_kv.py`)

We directly manipulate Qwen3.5's **3:1 hybrid attention architecture** in PyTorch (`24` Gated DeltaNet `linear_attention` layers + `8` `full_attention` layers):
1. **Cross-Frame Append-Only `HybridCache` (`DynamicCache(config=lang.config)`)**:
   - **75% Gated DeltaNet layers**: updated strictly in-place with **$O(1)$ constant GPU memory** (`conv_states` + `recurrent_states`, `49.5 MB` flat across 60 frames).
   - **25% Full-Attention layers**: append-only KV tensors (`DynamicLayer`, `7.68 MB/frame` — 4× smaller than pure full-attention).
   - **Exact Cross-Frame 3D M-RoPE**: constructs 4-row `position_ids = [text_1d; T; H; W]` with monotonically advancing `pos_cursor` matching `Qwen3_5Model.get_rope_index` bit-for-bit.
   - **Fused Single-Pass Deferred Commit (`queue_action_commit`)**: merges the previous turn's canonical close (`<action><|im_end|>\n`) into the next frame's forward pass, eliminating an entire redundant 24-layer dispatch (`~57 ms` saved per frame).
   - **Clean Semantic Action Commit**: commits only clean visual UI target descriptions (`Click: <element>`) without raw coordinate suffixes, eliminating multi-turn coordinate copy-bias.
2. **White-Box Internal Activation Telemetry & Gating**:
   - Pre-LLM ViT patch cosine similarity & localized max-patch L2 drift (`vis_cos_sim`, `vis_max_patch_l2`).
   - Exact DeltaNet vs Full-Attention GPU tensor memory + DeltaNet Frobenius norm (`||S||_F`).
   - **Intrinsic `<SILENT>` / `Wait` 0-token Early Exit**: skips target/coordinate decoding completely when `Wait` probability crosses threshold, committing canonical `Wait` (`[NOOP]`).
   - **Uncertainty- & No-Effect-Triggered Dynamic High-Res `inspect` (`262K -> 1M px`)**: triggers high-res grounding only when coordinate-digit Shannon entropy is high on dense UIs or when `vis_cos_sim > 0.995` indicates the previous click had no visual effect.
3. **First-Class Gateway Provider (`--provider qwen-hybrid`)**:
   - Registered in `openskydive/gateway/qwen_hybrid_adapter.py`, `openskydive/config.py`, `openskydive/gateway/adapters.py`, and `openskydive/cli.py`.

---

## 3. Experimental Results (A100-SXM4-80GB)

### Stage 1: `local_omni.py` Baseline (`Qwen2.5-Omni-3B + compact-v2-lora`, 12 moving frames)
| Mode | Steady p50 (ms) | Rate (Hz) | Hits / 12 | Peak VRAM | Notes |
|---|---:|---:|---:|---:|---|
| `stateless` | 350.27 | 2.86 | 0/12 | 9450 MB | Eager Python decode bottleneck |
| `prefix` | 343.42 | 2.91 | 1/12 | 9389 MB | System prompt KV reuse only |
| `stateful` (`max_turns=4`) | 360.17 | 2.81 | 0/12 | 9451 MB | Rebase spikes @ turn 5, 9 (`376.5 ms`) |
| `stateful` (`max_turns=16`) | 336.69 | 2.97 | 0/12 | 9414 MB | Self-copy collapse (`click 96 115` ×12); `DynamicCache.crop()` cancel rollback 100% exact (`563 -> 563`) |

### Stage 2: Upstream `qwen_stream_model.py` (`auto` CUDA Graphs vs Zero-Oracle Chromium)
| Model | `auto` Action-Only | `auto` Full Click | `stateful` (no graph) | VRAM | Chromium CUA (262K) | Chromium CUA (1M) |
|---|---:|---:|---:|---:|---:|---:|
| `Holo-3.1-0.8B` | 36.47 ms (`27.42 Hz`) | 121.69 ms (`8.22 Hz`) | 415.66 ms | 1320 MB | 1/4 (`dynamic_track_5` ✅) | — |
| `Qwen3.5-4B` | 69.68 ms (`14.35 Hz`) | 244.15 ms (`4.10 Hz`) | 577.98 ms | 7855 MB | 2/4 (`click_submit`, `dense_toolbar` ✅) | 3/4 (+`dynamic_track_5` ✅) |
| `Qwen3.5-9B` | 85.59 ms (`11.68 Hz`) | 304.31 ms (`3.29 Hz`) | 572.06 ms | 14401 MB | 2/4 (`click_submit`, `dynamic_track_5` ✅) | — |

*(All 4 single-frame Stage 2 runs failed `two_step_modal` after opening the modal due to zero cross-frame memory.)*

### Stage 3: Strict Numerical Equivalence & 60-Frame Stream Scaling (Ours)
| Model | FP32 `pos_diff` | FP32 Hidden Max Diff | FP32 Cosine | 60F Steady Latency (Hz) | F1–10 → F51–60 | DeltaNet Mem (24L) | Full-Attn KV (8L) | Speedup vs Stateless @ F20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen3.5-4B` | **0** | `7.8e-5` | **0.9999999** | **84.96 ms (`11.77 Hz`)** | 83.89 → 86.19 ms | **49.5 → 49.5 MB ($O(1)$)** | 12.3 → 465.6 MB (`7.68 MB/f`) | **7.67×** (`649.7 → 84.7 ms`) |
| `Qwen3.5-9B` | **0** | `6.3e-5` | **1.0000000** | **88.33 ms (`11.32 Hz`)** | 87.13 → 89.75 ms | **49.5 → 49.5 MB ($O(1)$)** | 12.3 → 465.6 MB (`7.68 MB/f`) | **8.86×** (`783.5 → 88.4 ms`) |

- DeltaNet recurrent state norm remains bounded across all 60 frames (`14,899` tokens): `8.02 → 8.53` (4B) and `13.43 → 14.17` (9B).

### Stage 4: Zero-Oracle Real Chromium CUA Ablation (5 Tasks, Pure Pixels)
| Model & Mode | `click_submit` | `two_step_modal` | `dynamic_track_5` | `dense_toolbar` | `delayed_button_wait` | Total | Wait Step p50 |
|---|---|---|---|---|---|---:|---:|
| `Qwen3.5-4B` HybridKV (cruise only) | ✅ (1 step) | ✅ (2 steps) | ❌ (2/5 hits) | ❌ | ✅ (3 steps) | **3/5** | 560.6 ms |
| `Qwen3.5-4B` HybridKV + Gate + Inspect | ✅ (1 step) | ✅ (3 steps) | ❌ (2/5 hits) | ✅ (**rescued by 1M inspect**) | ✅ (4 steps, 3 `<SILENT>`) | **4/5** | **90.5 ms (6.2×)** |
| `Qwen3.5-9B` HybridKV (cruise only) | ✅ (1 step) | ✅ (2 steps) | ✅ (**5/5 hits in 5 steps**) | ❌ | ✅ (3 steps) | **4/5** | 582.6 ms |
| `Qwen3.5-9B` HybridKV + Gate + Inspect | ✅ (1 step) | ✅ (2 steps) | ✅ (**5/5 hits in 5 steps**) | ❌ (missed by 22px) | ✅ (4 steps, 3 `<SILENT>`) | **4/5** | **95.1 ms (6.1×)** |

![Stage 3 HybridCache Scaling](../experiments/whitebox/results/fig1_hybrid_kv_scaling.png)
![Stage 4 Zero-Oracle CUA Ablation](../experiments/whitebox/results/fig2_cua_ablation_telemetry.png)

---

## 4. Reproducing & Running Live Remote Linux Browser CUA

### On Remote A100 Server (`boden-beijing-A100-8-node-02`)
```bash
cd ~/mysky/openskydive-whitebox
source scripts/whitebox_env.sh
CUDA_VISIBLE_DEVICES=0 python -m openskydive gateway \
  --provider qwen-hybrid --model /data/models/Qwen3.5-4B \
  --host 127.0.0.1 --port 8780 --preload --no-stt
```

### On Local Linux Host (`boden-4090-single`)
```bash
cd ~/mysky/openskydive-whitebox
./scripts/start_b4090_cua.sh "http://127.0.0.1:8788/"
# Or point --browser at any URL, e.g. ./scripts/start_b4090_cua.sh "https://example.com"
```
- Bridge port `127.0.0.1:8781` -> `$STILLFAIL_PEER_HTTP/boden-beijing-A100-8-node-02/8780` (`~91 ms` P2P RTT).
- Local Linux Browser CUA Web Console: `http://0.0.0.0:8790` (isolated from port `8765`).

### Verified Live E2E Run (`boden-4090-single` Chrome -> `node-02:8780` Qwen3.5-4B `qwen-hybrid`)
```text
· [HybridKV F1 | seq=443 tok  | DeltaNet=49.5MB FullKV=13.8MB | ViT_cos=None    | inspect=True  | 1636ms] Click '右上角的蓝色「Open Settings」按钮' -> (900, 50)
✓ [1] click (864, 27) — Sent click to the page. Observed frame 10.
· [HybridKV F2 | seq=750 tok  | DeltaNet=49.5MB FullKV=23.4MB | ViT_cos=0.6299  | inspect=True  | 1358ms] Click '弹窗右下角的绿色「Confirm Save」按钮' -> (660, 592)
✓ [2] click (634, 319) — Sent click to the page. Observed frame 15.
· [HybridKV F3 | seq=1057 tok | DeltaNet=49.5MB FullKV=33.0MB | ViT_cos=0.63043 | inspect=False |   92ms] Done (p=1.00)
✓ [3] done — Task complete.
```
