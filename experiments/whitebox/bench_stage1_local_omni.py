"""Stage 1 Benchmark: Local Qwen2.5-Omni-3B + compact-v2-lora DynamicCache ablation.

Compares four strictly controlled KV regimes on identical 12-frame pure-pixel sequences:
  1. stateless         : full system + 2-frame prefill every turn
  2. prefix            : shared system prefix KV cloned every turn + 2-frame prefill
  3. stateful_default  : cross-turn live DynamicCache with upstream max_kv_turns=4 (exposes Turn 5/9 rebase spikes)
  4. stateful_norebase : cross-turn live DynamicCache with max_kv_turns=16 (continuous 1->12 turn scaling)

Also verifies mid-generation cancellation + DynamicCache.crop() transactional rollback.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageDraw

from openskydive.compact import parse_compact_commands
from openskydive.gateway.local_omni import (
    TurnCancelledError,
    _LocalOmniRuntime,
    _SessionKVState,
)


def make_moving_target_frames(
    num_frames: int = 12,
    width: int = 640,
    height: int = 360,
) -> list[dict[str, Any]]:
    """Generate a deterministic pure-pixel UI sequence with a moving SUBMIT button."""
    positions = [
        (110, 90), (260, 90), (430, 90), (520, 140),
        (460, 250), (310, 260), (140, 250), (95, 175),
        (220, 170), (380, 170), (500, 95), (320, 190),
    ]
    frames: list[dict[str, Any]] = []
    bw, bh = 112, 42
    for idx in range(num_frames):
        cx, cy = positions[idx % len(positions)]
        x0, y0 = cx - bw // 2, cy - bh // 2
        x1, y1 = cx + bw // 2, cy + bh // 2

        img = Image.new("RGB", (width, height), (245, 247, 251))
        draw = ImageDraw.Draw(img)
        # Top window chrome bar
        draw.rectangle([0, 0, width, 34], fill=(30, 41, 59))
        draw.text((14, 10), f"MySky Whitebox Benchmark  |  Step {idx + 1}", fill=(226, 232, 240))
        # Distractor neutral panels & buttons
        draw.rounded_rectangle([24, 52, width - 24, height - 20], radius=10, fill=(255, 255, 255), outline=(203, 213, 225), width=2)
        for dx, dy, label in [(90, 312, "Cancel"), (550, 312, "Help")]:
            draw.rounded_rectangle([dx - 44, dy - 14, dx + 44, dy + 14], radius=6, fill=(226, 232, 240), outline=(148, 163, 184))
            draw.text((dx - 20, dy - 6), label, fill=(51, 65, 85))
        # Primary blue target button
        draw.rounded_rectangle([x0, y0, x1, y1], radius=8, fill=(37, 99, 235), outline=(29, 78, 216), width=2)
        draw.text((cx - 24, cy - 6), "SUBMIT", fill=(255, 255, 255))

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88)
        frames.append(
            {
                "frame_idx": idx + 1,
                "jpeg": buf.getvalue(),
                "width": width,
                "height": height,
                "target_center_px": [cx, cy],
                "target_bbox_px": [x0, y0, x1, y1],
            }
        )
    return frames


def evaluate_prediction(raw_text: str, frame_info: dict[str, Any]) -> dict[str, Any]:
    w, h = frame_info["width"], frame_info["height"]
    cx, cy = frame_info["target_center_px"]
    x0, y0, x1, y1 = frame_info["target_bbox_px"]
    try:
        actions = parse_compact_commands(raw_text, w, h)
    except Exception as exc:
        return {"parsed": False, "error": str(exc), "hit_bbox": False, "dist_px": None, "action_type": None}

    if not actions:
        return {"parsed": False, "error": "empty", "hit_bbox": False, "dist_px": None, "action_type": None}

    first = actions[0]
    atype = first.type
    px = getattr(first, "x", None)
    py = getattr(first, "y", None)
    if px is None or py is None:
        return {"parsed": True, "action_type": atype, "pred_px": None, "hit_bbox": False, "dist_px": None}

    dist = math.hypot(px - cx, py - cy)
    hit = (x0 <= px <= x1) and (y0 <= py <= y1)
    return {
        "parsed": True,
        "action_type": atype,
        "pred_px": [int(px), int(py)],
        "hit_bbox": bool(hit),
        "dist_px": round(dist, 2),
    }


def run_mode(
    runtime: _LocalOmniRuntime,
    mode_name: str,
    kv_mode: str,
    max_kv_turns: int,
    frames: list[dict[str, Any]],
) -> dict[str, Any]:
    runtime.kv_mode = kv_mode
    runtime.max_kv_turns = max_kv_turns
    if kv_mode in {"stateful", "prefix"} and runtime._system_prefix_kv is None:
        runtime._precompute_system_prefix_kv()

    session = _SessionKVState()
    task = "Click the blue SUBMIT button."

    # 1 warmup turn on a separate disposable session so CUDA allocator & SDPA kernels are warm
    warmup_session = _SessionKVState()
    runtime.generate(
        task=task,
        screen_size=(frames[0]["width"], frames[0]["height"]),
        curr_jpeg=frames[0]["jpeg"],
        prev_jpeg=None,
        history_lines=[],
        user_messages=[],
        instructions="",
        session_state=warmup_session,
    )
    warmup_session.release()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    turns: list[dict[str, Any]] = []
    history_lines: list[str] = []
    prev_jpeg: bytes | None = None

    for f in frames:
        pre_rebases = session.rebase_count
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        raw_text, in_tok, out_tok, inner_ms = runtime.generate(
            task=task,
            screen_size=(f["width"], f["height"]),
            curr_jpeg=f["jpeg"],
            prev_jpeg=prev_jpeg,
            history_lines=history_lines,
            user_messages=[],
            instructions="",
            session_state=session,
        )
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - t0) * 1000.0

        kv_len = int(session.kv.get_seq_length()) if session.kv is not None else 0
        vram_alloc_mb = torch.cuda.memory_allocated() / (1024**2)
        vram_peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
        rebased = session.rebase_count > pre_rebases
        eval_res = evaluate_prediction(raw_text, f)

        rec = {
            "turn": f["frame_idx"],
            "in_tokens": in_tok,
            "out_tokens": out_tok,
            "kv_seq_len": kv_len,
            "rebased": rebased,
            "wall_ms": round(wall_ms, 2),
            "inner_ms": round(inner_ms, 2),
            "vram_alloc_mb": round(vram_alloc_mb, 1),
            "vram_peak_mb": round(vram_peak_mb, 1),
            "raw_text": raw_text,
            "eval": eval_res,
        }
        turns.append(rec)
        history_lines.append(f"{raw_text.splitlines()[0] if raw_text else 'wait'} -> ok")
        prev_jpeg = f["jpeg"]

    latencies = [t["wall_ms"] for t in turns]
    steady_latencies = [t["wall_ms"] for t in turns[1:]]  # exclude turn 1 cold init
    hits = sum(1 for t in turns if t["eval"]["hit_bbox"])
    dists = [t["eval"]["dist_px"] for t in turns if t["eval"]["dist_px"] is not None]

    session.release()
    torch.cuda.empty_cache()

    return {
        "mode_name": mode_name,
        "kv_mode": kv_mode,
        "max_kv_turns": max_kv_turns,
        "summary": {
            "num_turns": len(turns),
            "p50_wall_ms": round(statistics.median(latencies), 2),
            "mean_wall_ms": round(statistics.mean(latencies), 2),
            "steady_p50_ms": round(statistics.median(steady_latencies), 2),
            "steady_mean_ms": round(statistics.mean(steady_latencies), 2),
            "steady_hz": round(1000.0 / statistics.mean(steady_latencies), 2),
            "min_wall_ms": round(min(latencies), 2),
            "max_wall_ms": round(max(latencies), 2),
            "max_kv_seq_len": max(t["kv_seq_len"] for t in turns),
            "rebase_turns": [t["turn"] for t in turns if t["rebased"]],
            "peak_vram_mb": round(max(t["vram_peak_mb"] for t in turns), 1),
            "bbox_hits": hits,
            "bbox_hit_rate": round(hits / len(turns), 4),
            "median_dist_px": round(statistics.median(dists), 2) if dists else None,
        },
        "turns": turns,
    }


def verify_cancel_rollback(runtime: _LocalOmniRuntime, frames: list[dict[str, Any]]) -> dict[str, Any]:
    """Verify sub-50ms mid-generation cancellation and exact DynamicCache.crop() rollback."""
    runtime.kv_mode = "stateful"
    runtime.max_kv_turns = 16
    session = _SessionKVState()
    task = "Click the blue SUBMIT button."

    # Commit Turn 1 cleanly
    runtime.generate(
        task=task,
        screen_size=(frames[0]["width"], frames[0]["height"]),
        curr_jpeg=frames[0]["jpeg"],
        prev_jpeg=None,
        history_lines=[],
        user_messages=[],
        instructions="",
        session_state=session,
    )
    pre_kv_len = int(session.kv.get_seq_length())
    pre_pos_cursor = int(session.pos_cursor)
    pre_turns = int(session.turns_in_kv)

    # Trigger cancellation on first token via a background timer after prefill begins
    cancel_ev = threading.Event()
    orig_decode = runtime._decode_incremental

    def cancelling_decode(*args: Any, **kwargs: Any):
        # Set cancel right as decode starts (simulates mid-turn barge-in after prefill appended to kv)
        cancel_ev.set()
        return orig_decode(*args, **kwargs)

    runtime._decode_incremental = cancelling_decode  # type: ignore[method-assign]
    cancelled_ok = False
    t_c0 = time.perf_counter()
    try:
        runtime.generate(
            task=task,
            screen_size=(frames[1]["width"], frames[1]["height"]),
            curr_jpeg=frames[1]["jpeg"],
            prev_jpeg=frames[0]["jpeg"],
            history_lines=["c 110 90 -> ok"],
            user_messages=[],
            instructions="",
            session_state=session,
            cancel_event=cancel_ev,
        )
    except TurnCancelledError:
        cancelled_ok = True
    finally:
        runtime._decode_incremental = orig_decode  # type: ignore[method-assign]
    cancel_ms = (time.perf_counter() - t_c0) * 1000.0

    post_cancel_kv_len = int(session.kv.get_seq_length())
    post_cancel_pos = int(session.pos_cursor)
    post_cancel_turns = int(session.turns_in_kv)

    # Confirm next clean turn succeeds on the rolled-back cache
    raw_after, _, _, after_ms = runtime.generate(
        task=task,
        screen_size=(frames[2]["width"], frames[2]["height"]),
        curr_jpeg=frames[2]["jpeg"],
        prev_jpeg=frames[0]["jpeg"],
        history_lines=["c 110 90 -> ok"],
        user_messages=[],
        instructions="",
        session_state=session,
    )
    post_recovery_kv_len = int(session.kv.get_seq_length())
    session.release()

    return {
        "cancelled_raised": cancelled_ok,
        "cancel_roundtrip_ms": round(cancel_ms, 2),
        "pre_kv_len": pre_kv_len,
        "post_cancel_kv_len": post_cancel_kv_len,
        "exact_kv_rollback": (post_cancel_kv_len == pre_kv_len),
        "pre_pos_cursor": pre_pos_cursor,
        "post_cancel_pos_cursor": post_cancel_pos,
        "exact_pos_rollback": (post_cancel_pos == pre_pos_cursor),
        "turns_unchanged": (post_cancel_turns == pre_turns),
        "recovery_ok": bool(raw_after.strip()),
        "recovery_raw_text": raw_after,
        "recovery_ms": round(after_ms, 2),
        "post_recovery_kv_len": post_recovery_kv_len,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 1: Local Qwen2.5-Omni-3B DynamicCache benchmark")
    parser.add_argument("--model", default="/data/models/Qwen2.5-Omni-3B")
    parser.add_argument("--adapter", default="/data/models/openskydive-omni-3b-compact-v2-lora")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--max-pixels", type=int, default=262144)
    parser.add_argument("--output", default="results/stage1_local_omni.json")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    frames = make_moving_target_frames(num_frames=args.frames)
    t_load0 = time.perf_counter()
    runtime = _LocalOmniRuntime(
        model_id=args.model,
        adapter_id=args.adapter,
        load_in_4bit=False,
        dtype_name="bf16",
        device="cuda",
        image_max_pixels=args.max_pixels,
        max_new_tokens=32,
        compact=True,
        kv_mode="stateful",
        max_kv_turns=4,
        max_kv_tokens=8192,
    )
    runtime.ensure_loaded()
    load_s = time.perf_counter() - t_load0

    results = {
        "stage": "stage1_local_omni",
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "model": args.model,
        "adapter": args.adapter,
        "dtype": "bf16_merged_lora",
        "max_pixels": args.max_pixels,
        "load_time_s": round(load_s, 2),
        "system_prefix_tokens": runtime._system_prefix_len,
        "modes": {},
    }

    for mode_name, kv_mode, max_turns in [
        ("stateless", "stateless", 4),
        ("prefix", "prefix", 4),
        ("stateful_default_4", "stateful", 4),
        ("stateful_norebase_16", "stateful", 16),
    ]:
        print(f"[Stage 1] Running mode={mode_name} (kv_mode={kv_mode}, max_kv_turns={max_turns}) ...", flush=True)
        res = run_mode(runtime, mode_name, kv_mode, max_turns, frames)
        results["modes"][mode_name] = res
        s = res["summary"]
        print(
            f"  -> steady_p50={s['steady_p50_ms']}ms ({s['steady_hz']} Hz), "
            f"max_kv={s['max_kv_seq_len']}, rebases={s['rebase_turns']}, "
            f"vram_peak={s['peak_vram_mb']}MB, hits={s['bbox_hits']}/{s['num_turns']} (med_err={s['median_dist_px']}px)",
            flush=True,
        )

    print("[Stage 1] Verifying mid-generation cancel + DynamicCache.crop() rollback ...", flush=True)
    rollback = verify_cancel_rollback(runtime, frames)
    results["cancel_rollback"] = rollback
    print(f"  -> {json.dumps(rollback, ensure_ascii=False)}", flush=True)

    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print(f"[Stage 1] Saved report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
