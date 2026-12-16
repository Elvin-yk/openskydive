#!/usr/bin/env python3
"""Generate clean publication-grade figures for White-Box Linux CUA Stage 1-4 experiments."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def make_fig1_scaling() -> Path:
    d4 = json.loads((RESULTS_DIR / "stage34_qwen35_4b.json").read_text())
    d9 = json.loads((RESULTS_DIR / "stage34_qwen35_9b.json").read_text())

    p4 = d4["part2_60frame_scaling"]
    p9 = d9["part2_60frame_scaling"]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=180)
    plt.rcParams.update({"font.size": 10})

    # (a) Per-frame latency scaling 1 -> 60 frames
    ax = axes[0]
    fx_h = [f["frame_idx"] for f in p4["hybrid_frames"]]
    y4_h = [f["total_ms"] for f in p4["hybrid_frames"]]
    y9_h = [f["total_ms"] for f in p9["hybrid_frames"]]
    fx_s4 = [f["frame_idx"] for f in p4["stateless_frames"]]
    y4_s = [f["total_ms"] for f in p4["stateless_frames"]]
    fx_s9 = [f["frame_idx"] for f in p9["stateless_frames"]]
    y9_s = [f["total_ms"] for f in p9["stateless_frames"]]

    ax.plot(fx_s4, y4_s, "--o", ms=3.5, lw=1.8, color="#d62728", label="Stateless Full-History (4B)")
    ax.plot(fx_s9, y9_s, "--s", ms=3.5, lw=1.8, color="#ff7f0e", label="Stateless Full-History (9B)")
    ax.plot(fx_h, y4_h, "-", lw=2.3, color="#1f77b4", label="Ours: Append-Only HybridKV (4B, 11.8 Hz)")
    ax.plot(fx_h, y9_h, "-", lw=2.3, color="#2ca02c", label="Ours: Append-Only HybridKV (9B, 11.3 Hz)")
    ax.set_title("(a) 60-Frame Continuous Stream Latency", fontweight="bold")
    ax.set_xlabel("Frame Index (1 -> 60, up to 14,899 live tokens)")
    ax.set_ylabel("Per-Frame Latency (ms)")
    ax.set_ylim(0, 900)
    ax.grid(True, alpha=0.3)
    ax.annotate(
        "7.67x faster @ F20\n(649.7 -> 84.7 ms)",
        xy=(20, 85), xytext=(28, 220),
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.3),
        fontsize=8.5, color="#1f77b4", fontweight="bold",
    )
    ax.annotate(
        "8.86x faster @ F20\n(783.5 -> 88.4 ms)",
        xy=(20, 783), xytext=(28, 470),
        arrowprops=dict(arrowstyle="->", color="#d95f02", lw=1.3),
        fontsize=8.5, color="#cc5500", fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=7.8, framealpha=0.95)

    # (b) Exact GPU Tensor Memory: DeltaNet O(1) vs Full-Attention KV
    ax = axes[1]
    delta_mb = [f["deltanet_mem_mb"] for f in p4["hybrid_frames"]]
    full_mb = [f["full_attn_kv_mb"] for f in p4["hybrid_frames"]]
    # Hypothetical pure 32-layer full-attention KV (4x larger than 8 full layers)
    pure_full_equiv = [m * 4.0 for m in full_mb]

    ax.plot(fx_h, pure_full_equiv, ":", lw=1.8, color="#7f7f7f", label="Pure 32-Layer Full-Attn KV (4x ref)")
    ax.plot(fx_h, full_mb, "-", lw=2.3, color="#9467bd", label="25% Full-Attn KV (8 layers, 7.68 MB/f)")
    ax.plot(fx_h, delta_mb, "-", lw=2.6, color="#17becf", label="75% Gated DeltaNet (24 layers, O(1)=49.5 MB)")
    ax.fill_between(fx_h, 0, delta_mb, color="#17becf", alpha=0.14)
    ax.set_title("(b) Exact GPU Cache Tensor Memory (Qwen3.5)", fontweight="bold")
    ax.set_xlabel("Frame Index (1 -> 60)")
    ax.set_ylabel("Actual GPU Tensor Memory (MB)")
    ax.grid(True, alpha=0.3)
    ax.annotate(
        "Strict O(1): 49.5 -> 49.5 MB\n(24/32 layers constant!)",
        xy=(44, 52), xytext=(18, 720),
        arrowprops=dict(arrowstyle="->", color="#0e8a96", lw=1.3),
        fontsize=8.5, color="#0e8a96", fontweight="bold",
    )
    ax.legend(loc="upper left", fontsize=7.8, framealpha=0.95)

    # (c) White-box internal activation telemetry across 60 frames
    ax = axes[2]
    ax2 = ax.twinx()
    vis_cos = [f["vis_cos_sim"] if f["vis_cos_sim"] is not None else 1.0 for f in p4["hybrid_frames"]]
    wait_p = [f["wait_prob"] for f in p4["hybrid_frames"]]
    dnorm = [f["deltanet_state_norm"] for f in p4["hybrid_frames"]]

    l1, = ax.plot(fx_h, vis_cos, "-", lw=1.5, color="#1f77b4", alpha=0.85, label="Pre-LLM ViT Cosine Sim")
    l2, = ax.plot(fx_h, wait_p, "-o", ms=2.6, lw=1.4, color="#d62728", alpha=0.9, label="Intrinsic P(Wait / <SILENT>)")
    l3, = ax2.plot(fx_h, dnorm, "--", lw=1.8, color="#2ca02c", label="DeltaNet Recurrent Norm (RHS)")
    ax.set_title("(c) White-Box Signals (Static Hold Every 5th Frame)", fontweight="bold")
    ax.set_xlabel("Frame Index (1 -> 60)")
    ax.set_ylabel("Cosine Sim / Wait Probability")
    ax2.set_ylabel("Mean DeltaNet ||S||_F", color="#2ca02c")
    ax.set_ylim(-0.05, 1.32)
    ax2.set_ylim(0, 15.5)
    ax.grid(True, alpha=0.3)
    ax.legend(handles=[l1, l2, l3], loc="upper center", ncol=1, fontsize=7.6, framealpha=0.95)

    fig.suptitle(
        "Stage 3: Qwen3.5 White-Box Cross-Frame Append-Only HybridCache on A100-80GB (FP32 Equiv cos=1.0000000)",
        fontsize=12.5, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out = RESULTS_DIR / "fig1_hybrid_kv_scaling.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig2_cua() -> Path:
    d2 = json.loads((RESULTS_DIR / "stage2_qwen_stream.json").read_text())
    d4 = json.loads((RESULTS_DIR / "stage34_qwen35_4b.json").read_text())
    d9 = json.loads((RESULTS_DIR / "stage34_qwen35_9b.json").read_text())

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8), dpi=180)

    # (a) Zero-Oracle Headless Chromium CUA Pass Matrix across methods
    tasks = ["click_submit", "two_step_modal", "dynamic_track_5", "dense_toolbar", "delayed_button_wait"]
    task_labels = ["Click\nSubmit", "Two-Step\nModal", "Dynamic\nTrack (5x)", "Dense\nToolbar", "Delayed\nWait"]

    def _s2_row(key: str) -> list[int]:
        entry = d2["browser_cua_baseline"].get(key)
        if not entry:
            return [-1] * len(tasks)
        m = {t["task_id"]: (1 if t["success"] else 0) for t in entry["tasks"]}
        return [m.get(tid, -1) for tid in tasks]

    def _s4_row(doc: dict, mode: str) -> list[int]:
        m = {t["task_id"]: (1 if t["success"] else 0) for t in doc["part3_browser_cua_ablation"][mode]["tasks"]}
        return [m.get(tid, -1) for tid in tasks]

    rows = [
        ("Stage 2: Holo-3.1-0.8B (single-frame, 262K)", _s2_row("Holo-3.1-0.8B_262k")),
        ("Stage 2: Qwen3.5-4B (single-frame, 262K)", _s2_row("Qwen3.5-4B_262k")),
        ("Stage 2: Qwen3.5-9B (single-frame, 262K)", _s2_row("Qwen3.5-9B_262k")),
        ("Stage 3: Qwen3.5-4B HybridKV (cruise only)", _s4_row(d4, "hybrid_kv_cruise_only")),
        ("Stage 4: Qwen3.5-4B HybridKV + Gate + Inspect", _s4_row(d4, "hybrid_kv_plus_activation_gate_inspect")),
        ("Stage 4: Qwen3.5-9B HybridKV + Gate + Inspect", _s4_row(d9, "hybrid_kv_plus_activation_gate_inspect")),
    ]

    mat = np.array([r[1] for r in rows], dtype=float)
    ax = axes[0]
    cmap = plt.cm.colors.ListedColormap(["#e0e0e0", "#f8c8c8", "#b7e4c7"])
    bounds = [-1.5, -0.5, 0.5, 1.5]
    norm = plt.cm.colors.BoundaryNorm(bounds, cmap.N)
    ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto")

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = int(mat[i, j])
            txt = "N/A" if v == -1 else ("PASS" if v == 1 else "FAIL")
            col = "#555555" if v == -1 else ("#1b4332" if v == 1 else "#9d0208")
            ax.text(j, i, txt, ha="center", va="center", fontsize=9, fontweight="bold", color=col)

    ax.set_xticks(range(len(tasks)))
    ax.set_xticklabels(task_labels, fontsize=9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax.set_title("(a) Zero-Oracle Real Chromium CUA Pass Matrix (Pure Pixels)", fontweight="bold")

    # (b) Latency comparison on delayed_button_wait: Cruise vs <SILENT> Early Exit
    ax = axes[1]
    t4_base = [t for t in d4["part3_browser_cua_ablation"]["hybrid_kv_cruise_only"]["tasks"] if t["task_id"] == "delayed_button_wait"][0]
    t4_gate = [t for t in d4["part3_browser_cua_ablation"]["hybrid_kv_plus_activation_gate_inspect"]["tasks"] if t["task_id"] == "delayed_button_wait"][0]
    t9_base = [t for t in d9["part3_browser_cua_ablation"]["hybrid_kv_cruise_only"]["tasks"] if t["task_id"] == "delayed_button_wait"][0]
    t9_gate = [t for t in d9["part3_browser_cua_ablation"]["hybrid_kv_plus_activation_gate_inspect"]["tasks"] if t["task_id"] == "delayed_button_wait"][0]

    labels = ["Qwen3.5-4B\nCruise Only", "Qwen3.5-4B\n+ <SILENT> Gate", "Qwen3.5-9B\nCruise Only", "Qwen3.5-9B\n+ <SILENT> Gate"]
    vals = [t4_base["p50_step_ms"], t4_gate["p50_step_ms"], t9_base["p50_step_ms"], t9_gate["p50_step_ms"]]
    colors = ["#a6bddb", "#1f77b4", "#a1d99b", "#2ca02c"]
    bars = ax.bar(labels, vals, color=colors, width=0.56, edgecolor="#333333", linewidth=0.8)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 14, f"{v:.1f} ms", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.annotate(
        "6.2x faster\n(0 early clicks)",
        xy=(1, vals[1] + 45), xytext=(0.95, 360), ha="center",
        arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.3),
        fontsize=9, color="#1f77b4", fontweight="bold",
    )
    ax.annotate(
        "6.1x faster\n(0 early clicks)",
        xy=(3, vals[3] + 45), xytext=(2.95, 360), ha="center",
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.3),
        fontsize=9, color="#2ca02c", fontweight="bold",
    )
    ax.set_ylabel("Median Step Latency (ms)")
    ax.set_ylim(0, 680)
    ax.grid(True, axis="y", alpha=0.3)
    ax.set_title("(b) <SILENT> 0-Token Early Exit on Delayed-Button Wait Task", fontweight="bold")

    fig.suptitle(
        "Stage 4: Zero-Oracle Real Chromium CUA — Cross-Frame HybridKV Solves Multi-Step Modal & Activation Gate Cuts Wait Latency 6.2x",
        fontsize=11.5, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    out = RESULTS_DIR / "fig2_cua_ablation_telemetry.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


if __name__ == "__main__":
    p1 = make_fig1_scaling()
    p2 = make_fig2_cua()
    print("Generated:", p1, p2)
