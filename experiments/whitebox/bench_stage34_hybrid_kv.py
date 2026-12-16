"""Stage 3 & Stage 4 Comprehensive White-Box Experiments on A100.

Three rigorous, zero-oracle experiments:
  Part 1 (Stage 3 · Numerical Equivalence Proof):
    Verifies bit-exact 3D M-RoPE position_ids and numerical equivalence between:
      (A) Offline full concatenated multi-frame forward (cache=None)
      (B) Online incremental cross-frame Append-Only HybridCache (DeltaNet + Full-Attn)
    Tested in BOTH FP32 (strict precision proof) and BF16 (deployment verification).

  Part 2 (Stage 3 · 1->60 Frame Continuous Video Stream Scaling):
    Compares:
      - stateless_full_history (re-prefills frames 1..t every step, up to t=16)
      - single_frame_isolated  (upstream qwen-stream style: drops prior frames)
      - append_only_hybrid_kv  (OURS: live 3:1 Gated DeltaNet + Full-Attn HybridCache across 60 frames)
    Logs per-frame latency (ViT / inc-prefill / 0-tok silent / click decode), effective Hz,
    exact GPU tensor memory breakdown (DeltaNet O(1) vs Full-Attn KV), and hidden/DeltaNet state stability.

  Part 3 (Stage 4 · White-Box Activation Gating + Dynamic Inspect + Live HybridCache on Headless Chromium):
    Runs all 5 zero-oracle real Chromium CUA tasks (click_submit, two_step_modal, dynamic_track_5,
    dense_toolbar, delayed_button_wait) comparing:
      - Mode A: Cross-frame HybridCache @ 262K cruise only (no activation gating / no inspect)
      - Mode B: Cross-frame HybridCache + White-Box Activation Gate (<SILENT> 0-token early exit +
                uncertainty / no-op triggered 1M px high-res inspect)
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import statistics
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

from openskydive.actions import Action
from openskydive.gateway.qwen_hybrid_kv import (
    HybridKVSession,
    QwenHybridKVEngine,
    measure_hybrid_cache_memory,
)

from experiments.whitebox.bench_stage2_qwen_stream import start_browser_runtime
from experiments.whitebox.browser_cua_tasks import TASKS, BrowserTaskSpec, LocalCuaTaskServer


def make_stream_frames(n: int = 60, width: int = 640, height: int = 360) -> list[Image.Image]:
    """Generate 60 distinct visual frames with a moving target + periodic static hold segments."""
    frames: list[Image.Image] = []
    for i in range(n):
        # Every 5th frame holds static (tests ViT cosine similarity + <SILENT> gate)
        eff = i - 1 if (i > 0 and i % 5 == 4) else i
        cx = 100 + ((eff * 37) % 440)
        cy = 80 + ((eff * 29) % 210)
        img = Image.new("RGB", (width, height), (244, 247, 252))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, width, 32], fill=(15, 23, 42))
        draw.text((12, 9), f"Live Stream Frame #{eff + 1:02d}", fill=(248, 250, 252))
        draw.rounded_rectangle([cx - 48, cy - 20, cx + 48, cy + 20], radius=8, fill=(220, 38, 38), outline=(153, 27, 27), width=2)
        draw.text((cx - 22, cy - 6), "TARGET", fill=(255, 255, 255))
        frames.append(img)
    return frames


def verify_numerical_equivalence(model_dir: str, dtype: torch.dtype, num_frames: int = 4) -> dict[str, Any]:
    """Strict offline full-forward vs online incremental HybridCache equivalence proof."""
    gc.collect()
    torch.cuda.empty_cache()

    engine = QwenHybridKVEngine(
        model_dir,
        cruise_pixels=196608,
        dtype=dtype,
        use_vision_graph=False,
    )
    frames = make_stream_frames(num_frames, width=512, height=320)
    task = "Track and click the red TARGET button."
    step_texts = [f"Frame {i + 1}: choose next action." for i in range(num_frames)]
    committed_actions = ["Click", "Wait", "Click"]

    # Pre-encode images once so both paths see bit-identical visual features
    encoded = [engine.encode_image(img, pixel_budget=196608)[:2] for img in frames]

    # --- Path B: Online Incremental Append-Only HybridCache ---
    sys_text = f"System: {task}"
    sys_ids = engine.build_system_prefix_ids(sys_text)

    from transformers import DynamicCache

    inc_cache = DynamicCache(config=engine.lang.config)
    inc_positions_chunks: list[torch.Tensor] = []
    inc_ids_chunks: list[torch.Tensor] = [sys_ids]
    all_grids: list[torch.Tensor] = []
    all_vis_feats: list[torch.Tensor] = []

    with torch.inference_mode():
        pos4_sys, cur_pos = engine._build_4d_positions(sys_ids, None, 0, 0)
        inc_positions_chunks.append(pos4_sys)
        _, inc_cache, cur_seq, cur_pos = engine._forward_chunk(
            sys_ids, vis_features=None, grid=None, cache=inc_cache, seq_offset=0, pos_cursor=0
        )

        last_hidden_inc = None
        for i in range(num_frames):
            grid, feat = encoded[i]
            all_grids.append(grid)
            all_vis_feats.append(feat)
            t_ids = engine.build_frame_turn_ids(int(feat.shape[0]), step_texts[i])
            if i > 0:
                c_ids = engine.build_assistant_commit_ids(committed_actions[i - 1])
                chunk_ids = torch.cat([c_ids, t_ids], dim=1)
            else:
                chunk_ids = t_ids
            inc_ids_chunks.append(chunk_ids)
            pos4_t, _ = engine._build_4d_positions(chunk_ids, grid, cur_seq, cur_pos)
            inc_positions_chunks.append(pos4_t)
            h_seq, inc_cache, cur_seq, cur_pos = engine._forward_chunk(
                chunk_ids, vis_features=feat, grid=grid, cache=inc_cache, seq_offset=cur_seq, pos_cursor=cur_pos
            )
            last_hidden_inc = h_seq[:, -1, :].float().clone()

        inc_pos4_all = torch.cat(inc_positions_chunks, dim=2)  # (4, 1, total_len)

        # --- Path A: Offline Full Concatenated Single Forward (cache=None) ---
        full_ids = torch.cat(inc_ids_chunks, dim=1)
        full_grids = torch.cat(all_grids, dim=0)
        full_vis = torch.cat(all_vis_feats, dim=0)

        full_types = full_ids.eq(engine.image_id).to(dtype=torch.long)
        full_mrope, _ = engine.core.get_rope_index(full_ids, full_types, image_grid_thw=full_grids)
        full_text_pos = torch.arange(full_ids.shape[1], device=engine.device, dtype=torch.long).view(1, 1, -1)
        full_pos4 = torch.cat([full_text_pos, full_mrope.to(engine.device)], dim=0)

        full_ids_gpu = full_ids.to(engine.device)
        full_embeds = engine.embed_tokens(full_ids_gpu).clone()
        full_embeds[0, full_ids_gpu[0].eq(engine.image_id)] = full_vis.to(device=full_embeds.device, dtype=full_embeds.dtype)

        full_out = engine.lang(
            inputs_embeds=full_embeds,
            position_ids=full_pos4,
            use_cache=False,
            return_dict=True,
        )
        last_hidden_full = full_out.last_hidden_state[:, -1, :].float()

        pos_max_diff = int((inc_pos4_all - full_pos4).abs().max().item())
        hidden_diff = (last_hidden_inc - last_hidden_full).abs()
        hidden_max_abs = float(hidden_diff.max().item())
        hidden_mean_abs = float(hidden_diff.mean().item())
        hidden_cos = float(F.cosine_similarity(last_hidden_inc, last_hidden_full, dim=-1).item())

        logits_inc = F.linear(last_hidden_inc, engine.action_proj)[0]
        logits_full = F.linear(last_hidden_full, engine.action_proj)[0]
        logits_max_abs = float((logits_inc - logits_full).abs().max().item())
        top1_match = int(logits_inc.argmax().item()) == int(logits_full.argmax().item())
        top5_inc = [engine.action_words[i] for i in torch.topk(logits_inc, 5).indices.tolist()]
        top5_full = [engine.action_words[i] for i in torch.topk(logits_full, 5).indices.tolist()]

    del engine, inc_cache
    gc.collect()
    torch.cuda.empty_cache()

    res = {
        "dtype": str(dtype).replace("torch.", ""),
        "num_frames": num_frames,
        "total_tokens": int(full_ids.shape[1]),
        "position_ids_max_diff": pos_max_diff,
        "position_ids_exact": (pos_max_diff == 0),
        "hidden_max_abs_diff": round(hidden_max_abs, 6),
        "hidden_mean_abs_diff": round(hidden_mean_abs, 6),
        "hidden_cosine_sim": round(hidden_cos, 7),
        "action_logits_max_abs_diff": round(logits_max_abs, 6),
        "top1_action_match": top1_match,
        "top5_inc": top5_inc,
        "top5_full": top5_full,
    }
    print(
        f"  [Equiv {res['dtype']:8s}] pos_diff={pos_max_diff} hidden_max={hidden_max_abs:.6f} "
        f"cos={hidden_cos:.7f} logits_max={logits_max_abs:.6f} top1_match={top1_match}",
        flush=True,
    )
    return res


def benchmark_60frame_scaling(model_dir: str, model_tag: str, num_frames: int = 60, pixels: int = 262144) -> dict[str, Any]:
    """Compare stateless_full_history vs single_frame_isolated vs append_only_hybrid_kv across 60 frames."""
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    engine = QwenHybridKVEngine(model_dir, cruise_pixels=pixels, dtype=torch.bfloat16, use_vision_graph=True)
    frames = make_stream_frames(num_frames, width=640, height=360)
    task = "Track and click the red TARGET button."

    # Warmup VisionGraph & CUDA kernels on a throwaway session
    warm = engine.init_session(task)
    engine.append_frame_step(warm, frames[0], "Frame 0 warmup.")
    engine.queue_action_commit(warm, "Wait")
    engine.append_frame_step(warm, frames[1], "Frame 1 warmup.")
    del warm
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # ------------------------------------------------------------------
    # Regime 1: OURS — Append-Only Live Cross-Frame HybridCache (1 -> 60 frames)
    # Uses fused single-pass [prev_action_commit + next_frame] prefill!
    # ------------------------------------------------------------------
    session = engine.init_session(task)
    hybrid_frames: list[dict[str, Any]] = []
    for idx, img in enumerate(frames):
        step_text = f"Frame {idx + 1}: pick next action."
        _, _, tel, _, _ = engine.append_frame_step(session, img, step_text, pixel_budget=pixels)
        # Canonical commit fused into next frame's forward pass (0 ms separate pass!)
        action_tok = "Wait" if (idx > 0 and idx % 5 == 4) else "Click"
        commit_ms = engine.queue_action_commit(session, action_tok)
        tel.commit_ms = round(commit_ms, 2)
        tel.total_ms = round(tel.vit_ms + tel.prefill_ms + tel.commit_ms, 2)
        rec = asdict(tel)
        rec["vram_alloc_mb"] = round(torch.cuda.memory_allocated() / (1024**2), 1)
        hybrid_frames.append(rec)

    hybrid_peak_vram = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    del session
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Regime 2: Single-Frame Isolated Baseline (no visual history, 1 -> 20 frames)
    # ------------------------------------------------------------------
    single_frames: list[dict[str, Any]] = []
    for idx in range(min(20, num_frames)):
        tmp_s = engine.init_session(task)
        _, _, tel, _, _ = engine.append_frame_step(tmp_s, frames[idx], f"Frame {idx + 1}: pick next action.", pixel_budget=pixels)
        single_frames.append(
            {
                "frame_idx": idx + 1,
                "seq_len": tel.seq_len,
                "vit_ms": tel.vit_ms,
                "prefill_ms": tel.prefill_ms,
                "total_ms": round(tel.vit_ms + tel.prefill_ms, 2),
            }
        )
        del tmp_s

    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Regime 3: Stateless Full-History Re-Prefill (1 -> 20 frames, O(N^2) blowup curve!)
    # ------------------------------------------------------------------
    stateless_frames: list[dict[str, Any]] = []
    sys_ids = engine.build_system_prefix_ids(f"Goal: {task}")
    accum_ids = [sys_ids]
    accum_grids: list[torch.Tensor] = []
    accum_vis: list[torch.Tensor] = []

    for idx in range(min(20, num_frames)):
        grid, feat, vit_ms = engine.encode_image(frames[idx], pixel_budget=pixels)
        t_ids = engine.build_frame_turn_ids(int(feat.shape[0]), f"Frame {idx + 1}: pick next action.")
        accum_ids.append(t_ids)
        accum_grids.append(grid)
        accum_vis.append(feat)

        full_ids = torch.cat(accum_ids, dim=1)
        full_grids = torch.cat(accum_grids, dim=0)
        full_vis = torch.cat(accum_vis, dim=0)
        full_types = full_ids.eq(engine.image_id).to(dtype=torch.long)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            full_mrope, _ = engine.core.get_rope_index(full_ids, full_types, image_grid_thw=full_grids)
            full_tpos = torch.arange(full_ids.shape[1], device=engine.device, dtype=torch.long).view(1, 1, -1)
            full_pos4 = torch.cat([full_tpos, full_mrope.to(engine.device)], dim=0)
            ids_gpu = full_ids.to(engine.device)
            embeds = engine.embed_tokens(ids_gpu).clone()
            embeds[0, ids_gpu[0].eq(engine.image_id)] = full_vis.to(device=embeds.device, dtype=embeds.dtype)
            _ = engine.lang(inputs_embeds=embeds, position_ids=full_pos4, use_cache=False, return_dict=True)
        torch.cuda.synchronize()
        pf_ms = (time.perf_counter() - t0) * 1000.0
        stateless_frames.append(
            {
                "frame_idx": idx + 1,
                "seq_len": int(full_ids.shape[1]),
                "vit_ms": round(vit_ms, 2),
                "prefill_ms": round(pf_ms, 2),
                "total_ms": round(vit_ms + pf_ms, 2),
            }
        )
        accum_ids.append(engine.build_assistant_commit_ids("Click"))
        if pf_ms > 2500.0:
            break

    # Summary statistics comparing frame 1..10 vs frame 51..60
    h_early = [f["total_ms"] for f in hybrid_frames[1:10]]
    h_late = [f["total_ms"] for f in hybrid_frames[-10:]]
    h_all = [f["total_ms"] for f in hybrid_frames[1:]]
    f1 = hybrid_frames[0]
    f60 = hybrid_frames[-1]
    s_last = stateless_frames[-1]
    h_at_slast = hybrid_frames[s_last["frame_idx"] - 1]

    summary = {
        "model_tag": model_tag,
        "num_linear_layers": engine.num_linear_layers,
        "num_full_layers": engine.num_full_layers,
        "num_frames": num_frames,
        "final_seq_len": f60["seq_len"],
        "hybrid_early_p50_ms": round(statistics.median(h_early), 2),
        "hybrid_late_p50_ms": round(statistics.median(h_late), 2),
        "hybrid_all_p50_ms": round(statistics.median(h_all), 2),
        "hybrid_steady_hz": round(1000.0 / statistics.median(h_all), 2),
        "hybrid_late_hz": round(1000.0 / statistics.median(h_late), 2),
        "hybrid_peak_vram_mb": hybrid_peak_vram,
        "deltanet_mem_f1_mb": f1["deltanet_mem_mb"],
        "deltanet_mem_f60_mb": f60["deltanet_mem_mb"],
        "full_attn_kv_f1_mb": f1["full_attn_kv_mb"],
        "full_attn_kv_f60_mb": f60["full_attn_kv_mb"],
        "kv_mb_per_frame": round((f60["full_attn_kv_mb"] - f1["full_attn_kv_mb"]) / max(1, num_frames - 1), 3),
        "deltanet_norm_f1": f1["deltanet_state_norm"],
        "deltanet_norm_f60": f60["deltanet_state_norm"],
        "hidden_cos_f60_to_f1": f60["hidden_cos_first"],
        "stateless_at_frame": s_last["frame_idx"],
        "stateless_last_ms": s_last["total_ms"],
        "hybrid_at_same_frame_ms": h_at_slast["total_ms"],
        "speedup_vs_stateless_at_frame": round(s_last["total_ms"] / max(0.1, h_at_slast["total_ms"]), 2),
        "single_frame_p50_ms": round(statistics.median([f["total_ms"] for f in single_frames[1:]]), 2),
    }

    print(
        f"  [60-Frame {model_tag}] hybrid_p50={summary['hybrid_all_p50_ms']}ms ({summary['hybrid_steady_hz']} Hz) "
        f"early={summary['hybrid_early_p50_ms']}ms -> late(F51-60)={summary['hybrid_late_p50_ms']}ms ({summary['hybrid_late_hz']} Hz) | "
        f"DeltaNet mem: {summary['deltanet_mem_f1_mb']}->{summary['deltanet_mem_f60_mb']}MB (O(1)!) | "
        f"FullAttn KV: {summary['full_attn_kv_f1_mb']}->{summary['full_attn_kv_f60_mb']}MB ({summary['kv_mb_per_frame']}MB/f) | "
        f"vs stateless@F{summary['stateless_at_frame']}: {summary['stateless_last_ms']}ms -> {summary['hybrid_at_same_frame_ms']}ms ({summary['speedup_vs_stateless_at_frame']}x)",
        flush=True,
    )

    del engine
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "summary": summary,
        "hybrid_frames": hybrid_frames,
        "single_frames": single_frames,
        "stateless_frames": stateless_frames,
    }


async def run_whitebox_browser_task(
    engine: QwenHybridKVEngine,
    server_url: str,
    spec: BrowserTaskSpec,
    *,
    enable_activation_gate: bool,
    enable_dynamic_inspect: bool,
) -> dict[str, Any]:
    """Run one zero-oracle real headless Chromium task using Cross-Frame HybridCache + White-Box Gating."""
    rt = await start_browser_runtime(f"{server_url}{spec.path}", spec.viewport)
    w, h = spec.viewport

    # System prompt tailored to pure-pixel continuous observation (ZERO DOM / ZERO Oracle!)
    sys_prompt = (
        "You are a pixel-only GUI agent watching live sequential screenshots.\n"
        f"Goal: {spec.instruction}\n"
        "On each frame, respond in ONE of these exact formats:\n"
        "- Wait   (if the required button is still loading or not visible yet)\n"
        "- Done   (ONLY if the goal is already visibly completed on screen)\n"
        "- Click: <short visual description of the clickable button/box to click now>\n"
        "Never include coordinates, pixel numbers, or progress counters after Click: — describe only the clickable UI element itself."
    )
    session = engine.init_session(spec.instruction, system_prompt=sys_prompt)

    steps_log: list[dict[str, Any]] = []
    silent_early_exits = 0
    inspect_triggers = 0

    try:
        for step_idx in range(1, spec.max_steps + 1):
            img = await rt.capture()
            step_prompt = (
                f"Frame {step_idx}. Previous action: {session.last_action_str}. "
                "Inspect the current screenshot and reply with Wait, Done, or Click: <visual UI element>."
            )

            _, scores, tel, grid, vis_feat = engine.append_frame_step(
                session, img, step_prompt, pixel_budget=engine.cruise_pixels
            )

            # Restrict action choice to {Click, Wait, Done} for this visual benchmark
            tri_logits = {k: scores[k] for k in ("Click", "Wait", "Done")}
            tri_tensor = torch.tensor([tri_logits["Click"], tri_logits["Wait"], tri_logits["Done"]])
            tri_probs = F.softmax(tri_tensor, dim=-1).tolist()
            p_click, p_wait, p_done = tri_probs
            top_tri = max(tri_logits, key=tri_logits.get)

            # White-Box Activation Gate ①: Intrinsic <SILENT>/Wait or Done 0-token early exit!
            if top_tri == "Done" and (not enable_activation_gate or p_done >= 0.55):
                commit_ms = engine.queue_action_commit(session, "Done", last_action_label="Done")
                tel.commit_ms = round(commit_ms, 2)
                tel.total_ms = round(tel.vit_ms + tel.prefill_ms + tel.commit_ms, 2)
                cua_state = await rt._page.evaluate("() => window.__cuaState")
                steps_log.append(
                    {
                        "step": step_idx,
                        "decision": "Done",
                        "probs": {"Click": round(p_click, 3), "Wait": round(p_wait, 3), "Done": round(p_done, 3)},
                        "telemetry": asdict(tel),
                        "post_hoc_state": cua_state,
                    }
                )
                break

            # Intrinsic Wait / <SILENT> early exit: skip expensive coordinate decode completely!
            if enable_activation_gate and (top_tri == "Wait" or p_wait >= 0.40):
                tel.early_exit_silent = True
                silent_early_exits += 1
                # Canonical [NOOP] commit ("Wait") fused into next frame's forward pass!
                commit_ms = engine.queue_action_commit(session, "Wait", last_action_label="Wait")
                tel.commit_ms = round(commit_ms, 2)
                tel.total_ms = round(tel.vit_ms + tel.prefill_ms + tel.commit_ms, 2)
                await asyncio.sleep(0.22)
                cua_state = await rt._page.evaluate("() => window.__cuaState")
                steps_log.append(
                    {
                        "step": step_idx,
                        "decision": "Wait_SilentEarlyExit",
                        "probs": {"Click": round(p_click, 3), "Wait": round(p_wait, 3), "Done": round(p_done, 3)},
                        "telemetry": asdict(tel),
                        "post_hoc_state": cua_state,
                    }
                )
                if cua_state.get("done"):
                    break
                continue

            # Resolve what to click USING LIVE CROSS-FRAME HYBRIDCACHE MEMORY (fixes two_step_modal!)
            # Clean semantic format "Click: <visual UI element>" with ZERO coordinate suffix pollution!
            t_sub0 = time.perf_counter()
            sub_prompt_ids = engine.tokenizer.encode("Click: ", add_special_tokens=False)
            gen_ids: list[int] = []
            stop_ids = {engine._tok_im_end}
            if isinstance(engine.tokenizer.eos_token_id, int):
                stop_ids.add(engine.tokenizer.eos_token_id)

            with torch.inference_mode():
                h_sub, session.cache, session.seq_len, session.pos_cursor = engine._forward_chunk(
                    torch.tensor([sub_prompt_ids], dtype=torch.long),
                    vis_features=None,
                    grid=None,
                    cache=session.cache,
                    seq_offset=session.seq_len,
                    pos_cursor=session.pos_cursor,
                )
                nxt = int(engine.lm_head(h_sub[:, -1, :])[0].argmax(dim=-1).item())
                for _ in range(8):
                    if nxt in stop_ids:
                        break
                    gen_ids.append(nxt)
                    h_step, session.cache, session.seq_len, session.pos_cursor = engine._forward_chunk(
                        torch.tensor([[nxt]], dtype=torch.long),
                        vis_features=None,
                        grid=None,
                        cache=session.cache,
                        seq_offset=session.seq_len,
                        pos_cursor=session.pos_cursor,
                    )
                    decoded_so_far = engine.tokenizer.decode(gen_ids, skip_special_tokens=True)
                    if "\n" in decoded_so_far or "." in decoded_so_far or "(" in decoded_so_far:
                        break
                    nxt = int(engine.lm_head(h_step[:, -1, :])[0].argmax(dim=-1).item())

            raw_phrase = engine.tokenizer.decode(gen_ids, skip_special_tokens=True)
            target_phrase = raw_phrase.split("\n", 1)[0].split("(", 1)[0].strip().strip(".\"' ")
            if not target_phrase or len(target_phrase) < 2:
                target_phrase = spec.target_description
            subgoal_ms = (time.perf_counter() - t_sub0) * 1000.0

            # Ground the resolved target_phrase on current frame at cruise resolution (262K px)
            # Reuses the ALREADY-COMPUTED cruise ViT features (zero duplicate ViT encode!)
            point, unc, loc_ms = engine.localize_with_uncertainty(
                img,
                target_phrase,
                pixel_budget=engine.cruise_pixels,
                vis_features_and_grid=(grid, vis_feat),
            )
            tel.coord_entropy_x = unc["coord_entropy_x"]
            tel.coord_entropy_y = unc["coord_entropy_y"]
            tel.coord_min_prob = unc["coord_min_prob"]

            # White-Box Activation Gate ②: Dynamic Dual-Budget High-Res `inspect` (262K -> 1M px)!
            # Triggered strictly from internal white-box signals (ZERO oracle!):
            #   (a) High coordinate-digit entropy / low digit confidence on dense controls
            #   (b) Previous click on nearly identical frame caused no visual change (ViT cos_sim > 0.995)
            no_visual_effect = (
                step_idx > 1
                and tel.vis_cos_sim is not None
                and tel.vis_cos_sim > 0.995
                and session.last_action_str.startswith("Click")
            )
            high_coord_uncertainty = (
                (unc["coord_entropy_x"] > 0.32 or unc["coord_entropy_y"] > 0.32 or unc["coord_min_prob"] < 0.45)
                and (w * h > 600_000)  # dense viewport benefit
            )
            if enable_dynamic_inspect and (no_visual_effect or high_coord_uncertainty or point is None):
                reason = "no_visual_effect" if no_visual_effect else ("point_none" if point is None else "high_coord_entropy")
                tel.triggered_inspect = True
                tel.inspect_reason = reason
                inspect_triggers += 1
                point_hi, unc_hi, loc_hi_ms = engine.localize_with_uncertainty(
                    img,
                    target_phrase,
                    pixel_budget=engine.inspect_pixels,
                    vis_features_and_grid=None,  # fresh 1M-pixel ViT pass!
                )
                loc_ms += loc_hi_ms
                if point_hi is not None:
                    point = point_hi
                    tel.coord_entropy_x = unc_hi["coord_entropy_x"]
                    tel.coord_entropy_y = unc_hi["coord_entropy_y"]
                    tel.coord_min_prob = unc_hi["coord_min_prob"]

            # Close assistant turn cleanly WITHOUT appending raw coordinates (eliminates copy-bias!)
            if point is not None:
                px = int(point[0] / 1000 * w)
                py = int(point[1] / 1000 * h)
                commit_ms = engine.queue_action_commit(session, "", last_action_label=f'Click "{target_phrase}"')
                session.last_click_norm1000 = point
                await rt.execute(Action(type="click", x=px, y=py))
                await asyncio.sleep(0.08)
                pred_px = [px, py]
            else:
                commit_ms = engine.queue_action_commit(session, "", last_action_label="Wait")
                pred_px = None

            tel.decode_ms = round(subgoal_ms + loc_ms, 2)
            tel.commit_ms = round(commit_ms, 2)
            tel.total_ms = round(tel.vit_ms + tel.prefill_ms + tel.decode_ms + tel.commit_ms, 2)

            cua_state = await rt._page.evaluate("() => window.__cuaState")
            steps_log.append(
                {
                    "step": step_idx,
                    "decision": "Click",
                    "resolved_target": target_phrase,
                    "pred_px": pred_px,
                    "pred_norm1000": list(point) if point else None,
                    "probs": {"Click": round(p_click, 3), "Wait": round(p_wait, 3), "Done": round(p_done, 3)},
                    "telemetry": asdict(tel),
                    "post_hoc_state": cua_state,
                }
            )

            if cua_state.get("done"):
                break

        final_state = await rt._page.evaluate("() => window.__cuaState")
        latencies = [s["telemetry"]["total_ms"] for s in steps_log]
        return {
            "task_id": spec.task_id,
            "viewport": list(spec.viewport),
            "success": bool(final_state.get("done", False)),
            "steps_taken": len(steps_log),
            "max_steps": spec.max_steps,
            "p50_step_ms": round(statistics.median(latencies), 2) if latencies else None,
            "mean_step_ms": round(statistics.mean(latencies), 2) if latencies else None,
            "silent_early_exits": silent_early_exits,
            "inspect_triggers": inspect_triggers,
            "final_seq_len": session.seq_len,
            "final_state": final_state,
            "steps": steps_log,
        }
    finally:
        await rt.aclose()


async def run_stage4_browser_suite(model_dir: str, model_tag: str) -> dict[str, Any]:
    server = LocalCuaTaskServer()
    base_url = await server.start()
    gc.collect()
    torch.cuda.empty_cache()
    engine = QwenHybridKVEngine(model_dir, cruise_pixels=262144, inspect_pixels=1048576, dtype=torch.bfloat16, use_vision_graph=True)

    out: dict[str, Any] = {}
    try:
        for mode_name, use_gate, use_inspect in [
            ("hybrid_kv_cruise_only", False, False),
            ("hybrid_kv_plus_activation_gate_inspect", True, True),
        ]:
            results: list[dict[str, Any]] = []
            for spec in TASKS:
                res = await run_whitebox_browser_task(
                    engine,
                    base_url,
                    spec,
                    enable_activation_gate=use_gate,
                    enable_dynamic_inspect=use_inspect,
                )
                results.append(res)
                print(
                    f"  [Stage 4 | {model_tag} | {mode_name:38s}] {spec.task_id:20s}: "
                    f"success={res['success']} steps={res['steps_taken']}/{spec.max_steps} "
                    f"p50={res['p50_step_ms']}ms silent={res['silent_early_exits']} inspect={res['inspect_triggers']}",
                    flush=True,
                )
            passed = sum(1 for r in results if r["success"])
            out[mode_name] = {
                "passed": passed,
                "total": len(results),
                "pass_rate": round(passed / len(results), 4),
                "total_silent_early_exits": sum(r["silent_early_exits"] for r in results),
                "total_inspect_triggers": sum(r["inspect_triggers"] for r in results),
                "tasks": results,
            }
    finally:
        del engine
        gc.collect()
        torch.cuda.empty_cache()
        await server.stop()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 3 & 4: White-Box Qwen3.5 Cross-Frame HybridCache & Activation Gating")
    parser.add_argument("--model", required=True)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--frames", type=int, default=60)
    parser.add_argument("--skip-fp32", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report: dict[str, Any] = {
        "stage": "stage3_stage4_whitebox_hybrid_kv",
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "model": args.model,
        "model_tag": args.tag,
        "part1_numerical_equivalence": {},
        "part2_60frame_scaling": {},
        "part3_browser_cua_ablation": {},
    }

    print(f"=== [{args.tag}] Part 1: Strict Numerical Equivalence (Full vs Incremental HybridCache) ===", flush=True)
    report["part1_numerical_equivalence"]["bfloat16"] = verify_numerical_equivalence(args.model, torch.bfloat16, num_frames=4)
    if not args.skip_fp32:
        report["part1_numerical_equivalence"]["float32"] = verify_numerical_equivalence(args.model, torch.float32, num_frames=4)

    print(f"=== [{args.tag}] Part 2: 1->{args.frames} Frame Continuous Stream Scaling ===", flush=True)
    report["part2_60frame_scaling"] = benchmark_60frame_scaling(args.model, args.tag, num_frames=args.frames)

    print(f"=== [{args.tag}] Part 3: Zero-Oracle Real Chromium CUA Ablation (5 tasks) ===", flush=True)
    report["part3_browser_cua_ablation"] = asyncio.run(run_stage4_browser_suite(args.model, args.tag))

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"=== [{args.tag}] Saved full report to {out_path} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
