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

---

## 5. Stage 5 & Stage 6: Full-Duplex Voice + Real Multi-Tab Linux Chrome 150 CUA

Built on 6 real human `.m4a` voice recordings (`打开浏览器`, `给我用浏览器打开哔哩哔哩`, `哦不对`, `给我浏览器打开小红书`, `关闭我所有的 tab`, `关闭浏览器`), processed via `experiments/whitebox/voice_audio_studio.py` (`-50 dB` silence trim preserving trailing syllables, 5 tempos `0.85x / 1.00x / 1.15x / 1.30x / 1.40x`, zero-pause single-breath compound splice `5.79 s`, and 6 multi-turn 16 kHz PCM16 scenarios `S1`–`S6`).

### Stage 5 (`node-02`): Native Streaming ASR vs End-to-End Audio Tower (`Qwen2.5-Omni-3B`)
| Pipeline | Barge-In (`哦不对`) Recall | Segmentation Fidelity | Normal Cmd Acc | Zero-Pause Self-Correction (`S3`) | Compute / Latency | Honest Limitation |
|---|---:|---:|---:|---:|---|---|
| **`openskydive` SenseVoice-Small int8 + Silero VAD + `Qwen3.5-4B` HybridKV** | **5/5 (100%)** (`683–926 ms` from onset / `~130–170 ms` post-syllable) | **87%** (`5–8` finals vs `4–7` expected) | **86%** (offline `lang=auto`) | **PASS (100%, zero Bilibili leak)** | CPU `RTF 0.13–0.22` (`0 MiB` VRAM) + GPU `147–206 ms` (`DeltaNet=49.5 MB` $O(1)$) | Under `lang=auto`, sped-up `1.15x–1.3x` isolated `哔哩哔哩` drifts to Japanese katakana (`ルベル`/`ぐるブル`) |
| `openskydive` Streaming Paraformer ZH-EN + Silero VAD + `Qwen3.5-4B` HybridKV | 3/5 (60%) | 50% (over-splits into `9–15` fragments) | 30.6% | FAIL (leaked `open_bilibili`) | CPU `RTF 0.04–0.06` (`0 MiB` VRAM) | Aggressive VAD endpointing fragments natural Chinese pauses |
| `Qwen2.5-Omni-3B` Native Audio Tower (Zero ASR, Offline) | **0/4 (0%)** (mapped all `哦不对` -> `CLOSE_BROWSER`) | N/A (offline clip-level) | **19/20 (95%)** across `0.85x–1.40x` | **PASS (100%, `OPEN_URL xiaohongshu`)** | GPU `505.8 ms` p50/clip | Cannot stream 32 ms frames for mid-utterance barge-in; misses isolated `哦不对` |

### Stage 6 (`boden-4090-single` Real Chrome 150 ↔ `node-02:8780` GPU 0): 6 Scenarios × 3 Live Repeats = 18 Trials
Live real-time 32 ms PCM16 streaming over `/gateway/v1/audio/stream` + live 1280×800 Chrome 150 screenshots over `/gateway/v1/ws` (zero hardcoded site regexes, zero DOM/oracle).

| Scenario (Tempo & Test Focus) | v1 Baseline (`lang=auto`, no cancel sync) | **v2 Fixed (`lang=zh` + HybridKV cancel sync)** | v2 Step E2E p50 | v2 Barge-In Abort Latency | Notes |
|---|---:|---:|---:|---:|---|
| `S1` Canonical barge-in (`1.00x`) | 3/3 (100%) | **3/3 (100%)** | 569.6 ms | **29.0 ms** | Aborted `bilibili.com` mid-flight → loaded Xiaohongshu → closed tabs & Chrome |
| `S2` Fast rapid barge-in (`1.30x`) | 3/3 (100%) | **3/3 (100%)** | 637.2 ms | **14.9 ms** | `lang=zh` eliminated Japanese `ルベル` drift & caught mid-flight Bilibili abort |
| `S3` Zero-pause single-breath self-correction (`1.00x` spliced) | 3/3 (100%) | **3/3 (100%)** | 384.9 ms | N/A | Ignored retracted Bilibili completely (`0` leak) → directly opened Xiaohongshu |
| `S4` Slow reverse barge-in + dual-site multi-tab (`0.85x`) | **0/3 (0%)** | **3/3 (100%)** | 854.4 ms | **53.1 ms** | Post-inference barge-in sync into HybridCache fixed stale-commit `DONE` bug; opened Bilibili + Xiaohongshu (2 tabs) → closed all 2 tabs & Chrome |
| `S5` Extreme double barge-in (`1.40x`) | 3/3 (100%) | **3/3 (100%)** | 1119.3 ms | **44.4 ms** | Aborted BOTH `bilibili.com` and `xiaohongshu.com/explore` back-to-back at `1.4x` speed |
| `S6` Edge closed-state guard + recovery (`1.15x`) | 2/3 (66.7%) | **1/3 (33.3%)** | 406.7 ms | N/A | Zero Japanese drift (`ぐるブル` gone); remaining 2 misses caused by 330 ms VAD splitting the 400 ms mid-sentence pause in the raw clip, leaving 3-syllable `哔哔哩` |
| **Overall (18 Live Chrome Trials)** | **14/18 (77.8%)** | **16/18 (88.9%)** | **~662 ms** | **14.9–53.1 ms** | **15/15 (100%) across `S1`–`S5` (all barge-in, splice, and multi-tab flows)** |

![Stage 5 & Stage 6 Full-Duplex Voice Benchmark](../experiments/whitebox/results/fig3_voice_fullduplex_bench.png)
![Stage 6 Real Google Chrome 150 Visual Proof](../experiments/whitebox/results/fig4_live_chrome_voice_strip.png)

### Starting the Live Voice-Enabled White-Box Gateway (`node-02:8780`)
```bash
cd ~/mysky/openskydive-whitebox
source scripts/whitebox_env.sh
CUDA_VISIBLE_DEVICES=0 OPENSKYDIVE_STT_LANGUAGE=zh OPENSKYDIVE_STT_ACTIVE_SILENCE_MS=480 \
  python -m openskydive gateway \
  --provider qwen-hybrid --model /data/models/Qwen3.5-4B \
  --stt-backend sensevoice --host 127.0.0.1 --port 8780 --preload
```

---

## 6. Stage 7: Unified Scheme A Live Deployment (`boden-4090-single:8790` ↔ `node-02:8780`)

Closes the remaining architectural gaps cleanly with **0 MiB GPU usage on `boden-4090-single`** and strict isolation from port `8765`, `MySky-r1lite`, and `DISPLAY=:1`:

1. **Unified Action Space in One Live HybridCache (`openskydive/gateway/qwen_hybrid_adapter.py`)**: Merged browser lifecycle (`OPEN_BROWSER`, `OPEN_URL <url>`, `CLOSE_TABS`, `CLOSE_BROWSER`), pure-pixel grounding (`CLICK <target>` with automatic `262K -> 1M px` dynamic inspect, `TYPE`, `SCROLL`, `KEY`, `<SILENT>/WAIT`, `DONE`), and full-duplex barge-in cache sync into one single `_step_unified_sync` session.
2. **Multi-Tab Open-Navigation `BrowserRuntime` (`openskydive/backends/browser.py`)**: Opt-in `OPENSKYDIVE_BROWSER_OPEN_NAV=1` supports open-domain HTTP(S) multi-tab navigation, mid-flight navigation cancellation on barge-in (`cancel_inflight_navigation()`), and clean browser open/close status frames while keeping strict default confinement (`tests/test_browser_runtime.py`: `13/13 passed`).
3. **Native `/ws/audio` Live SenseVoice Console (`openskydive/web/app.js`, `index.html`)**: Wired the Web Console microphone directly to `/ws/audio` (`node-02` `SenseVoice(zh, active_silence_ms=480) + Silero VAD` with 16 kHz resampling & instant Chinese barge-in) plus an `Audio ▸` live 32ms file-streaming button that works even over plain HTTP LAN/Tailscale IPs.
4. **Live End-to-End Verification (`experiments/whitebox/bench_stage7_unified_scheme_a.py`)**:
   - **Single-Session Cross-Mode E2E (`F1`–`F8`, constant `DeltaNet=49.5 MB` $O(1)$)**:
     - `F1–F3`: Pure-pixel clicks on `two_step_modal` (`CLICK 'Open Settings'` → `CLICK 'Confirm Save'` → `DONE` in `137 ms`; verified green `SETTINGS SAVED` on screen).
     - `F4–F8` (same live HybridCache via `/ws/audio` voice streaming): opened `https://www.bilibili.com/` (Tab 2) → in-page `SCROLL DOWN` → opened `https://www.xiaohongshu.com` (Tab 3) → `CLOSE_TABS` (closed all 3 tabs) → `CLOSE_BROWSER` (cleanly closed Chrome).
   - **Stage 6 v3 Targeted Re-Test (`active_silence_ms=480`, 3 repeats each)**:
     - `S1_canonical_bargein_1.0x`: **`3/3 (100%)`** (`bilibili.com` aborted mid-flight every trial)
     - `S4_slow_tempo_double_site_multitab_0.85x`: **`3/3 (100%)`** (`xiaohongshu.com/explore` aborted mid-flight every trial + dual-site multi-tab)
     - `S6_edge_closed_recovery_1.15x`: **`3/3 (100%)`** (fixed from `1/3` -> **`3/3`**, bringing all 6 scenarios `S1`–`S6` to **`100%`**!)

![Stage 7 Live Scheme A Web Console & Unified HybridCache Proof](../experiments/whitebox/results/fig5_scheme_a_unified_live.png)

---

## 7. Stage 8: Real-Time Core Upgrades & Pure-Domestic Low-Latency CUA (`bench_stage8_realtime_upgrades.py`)

Five targeted real-time upgrades implemented and benchmarked on `boden-beijing-A100-8-node-02` (`Qwen3.5-4B`, `flash-linear-attention==0.6.1`, zero-oracle Chromium):

1. **Fused Triton DeltaNet + `causal_conv1d_update` (`openskydive/gateway/qwen_hybrid_kv.py`)**:
   - Installed `flash-linear-attention==0.6.1` (`fla_gated_delta=True`) and monkey-patched `modeling_qwen3_5.causal_conv1d_update` to `fla`'s Triton kernel (`triton_conv1d_update=True`), while keeping cuDNN `F.conv1d` for `causal_conv1d_fn` (measured faster than Triton on short 250-token chunks due to zero `(B,D,L)↔(B,L,D)` transpose overhead).
   - Steady-state 60-frame latency dropped from Stage 3 **`84.96 ms (11.77 Hz)` → `69.48 ms (14.39 Hz)`** (unbounded) and **`68.11 ms (14.68 Hz)`** with Hybrid SWA.
2. **True $O(1)$ Bounded Hybrid SWA (`swa_full_kv_tokens=3072`, 200-Frame Endurance)**:
   - Keeps all 24 DeltaNet layers completely untouched (`49.5 MB` continuous recurrent memory, `||S||_F: 8.116 → 8.977`) while pinning the system prompt prefix (`[0 : sink_end]`) and keeping the most recent `3072` tokens on the 8 Full-Attention KV layers (with smooth `189` in-place compactions and monotonically advancing 3D M-RoPE `pos_cursor` — zero rebase latency spikes!).
   - Across **200 continuous frames (`49,440` cumulative tokens)**: Full-Attn KV caps strictly at **`96.0 MB` ($O(1)$)** vs `1,550 MB` projected unbounded (**16.1× memory reduction**), with flat frame time **`67.67 → 69.37 ms`** (`early → late`).
3. **Microsecond Bit-Exact Transactional HybridCache Rollback (`snapshot_session` / `rollback_session`)**:
   - Clones the 24 tiny DeltaNet states (`49.5 MB`) and records Full-Attn `seq_len` before each turn (`0.928 ms`); on mid-flight voice barge-in or cancel, restores DeltaNet states in-place and crops the 8 Full-Attn KV layers back (`0.71 ms`, `seq 634 → 890 → 634`).
   - Verified against an untouched twin session: **`max_abs_diff = 0.00e+00`, `cosine = 1.0000000`, `bit_exact = True`**.
4. **Speculative Background ViT Pre-Encoding + Always-On Static-Frame ViT Cache Reuse**:
   - Overlaps `visual()` (~11.4 ms) with inter-frame arrival on a background thread (`OPENSKYDIVE_HYBRID_SPECULATIVE_VIT=1`), pushing steady latency to **`57.63 ms (17.35 Hz)`** (**1.47× faster than Stage 3**, zero drift across 200 frames: `57.50 → 57.75 ms`).
   - Pixel-identical frames reuse the cached ViT embeddings at `0 ms` ViT cost with **0% accuracy loss**.
5. **Honest Finding on Zero-Shot RGB-Tile Patch-Delta Sparse Injection (`OPENSKYDIVE_HYBRID_PATCH_DELTA`)**:
   - RGB spatial tile diff eliminated ViT global-attention bleed (`220 → 27.4` visual tokens = **`8.03×` visual token reduction**; `49,440 → 11,111` total tokens over 200F).
   - However, on **zero-shot pretrained `Qwen3.5-4B`**, sparse non-rectangular grids degraded zero-oracle Chromium CUA from **`4/5 → 2/5`** (`dense_toolbar` & `delayed_button_wait` collapsed into excessive `<SILENT>` waits), while dense `fused_swa_dense` matched Stage 4 **`4/5`** (`delayed_button_wait` Wait step down from **`90.5 ms → 70.6 ms`**). Therefore `OPENSKYDIVE_HYBRID_PATCH_DELTA=0` (dense + static-frame ViT reuse) is the production default, keeping `=1` opt-in for future sparse-frame SFT experiments.
6. **Sample-Clock & Fast Barge-In Streaming ASR (`openskydive/gateway/streaming_asr.py`)**:
   - Deterministic audio-sample clock + incomplete-prefix guard (`"给我用浏览器打开。"` no longer splits early) + `60 ms` instant barge-in finalization: `open_browser`, `oh_no` (`reason=barge_in`), and `open_xhs` all finalize with **`+0 ms` post-speech tail** (`67–100 ms` CPU compute).

| Configuration (Qwen3.5-4B, A100) | Steady p50 (ms) | Rate (Hz) | 200F Full-Attn KV | 200F DeltaNet | Visual Tok/F | Zero-Oracle CUA |
|---|---:|---:|---:|---:|---:|---:|
| Stage 3 Baseline (PyTorch fallback, unbounded) | 84.96 | 11.77 | 1,550 MB (proj.) | 49.5 MB | 220 | 4/5 (`Wait 90.5 ms`) |
| Stage 8 Fused Triton (unbounded, 60F) | 69.48 | 14.39 | 465.6 MB (@60F) | 49.5 MB | 220 | — |
| **Stage 8 Fused Triton + Hybrid SWA 3072 (Default)** | **68.11** | **14.68** | **96.0 MB ($O(1)$, 16.1×)** | **49.5 MB ($O(1)$)** | 220 | **4/5 (`Wait 70.6 ms`)** |
| **Stage 8 + Speculative ViT (Default Live)** | **57.63** | **17.35 (1.47×)** | **96.0 MB ($O(1)$)** | **49.5 MB ($O(1)$)** | 220 / 27.4* | 4/5 (dense) / 2/5* (sparse opt-in) |

![Stage 8 Real-Time Upgrades Benchmark](../experiments/whitebox/results/fig6_stage8_realtime_upgrades.png)
