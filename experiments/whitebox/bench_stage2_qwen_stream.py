"""Stage 2 Benchmark: Upstream QwenStreamModel (single-frame + bounded CUDA Graph)
and Zero-Oracle Playwright Headless Chromium CUA baseline.

Evaluates:
  Part A: Upstream QwenStreamModel latency/VRAM across kv_mode in {stateless, prefix, stateful, auto}
          on Qwen3.5-4B, Qwen3.5-9B, and Holo-3.1-0.8B.
  Part B: Pure-pixel real headless Chromium CUA closed-loop benchmark (zero DOM, zero text oracle)
          on 4 interactive web apps (click_submit, two_step_modal, dynamic_track_5, dense_toolbar).
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from PIL import Image

from openskydive.actions import Action
from openskydive.backends.browser import BrowserRuntime
from openskydive.gateway.qwen_policy import DEFAULT_WORDS
from openskydive.gateway.qwen_stream_model import PromptCache, QwenStreamModel

from experiments.whitebox.browser_cua_tasks import TASKS, BrowserTaskSpec, LocalCuaTaskServer


async def start_browser_runtime(url: str, size: tuple[int, int]) -> BrowserRuntime:
    """Start BrowserRuntime; gracefully retry without setuid sandbox if kernel restricts unprivileged userns."""
    rt = BrowserRuntime(url, size)
    try:
        await rt.start()
        return rt
    except Exception:
        await rt.aclose()
        from playwright.async_api import async_playwright

        rt = BrowserRuntime(url, size)
        rt._driver = await async_playwright().start()
        rt._browser = await rt._driver.chromium.launch(headless=True, chromium_sandbox=False)
        rt.browser_name = "chromium-nosandbox"
        w, h = rt.size
        rt._page = page = await rt._browser.new_page(
            viewport={"width": w, "height": h},
            color_scheme="light",
            device_scale_factor=1,
            accept_downloads=False,
        )
        page.on("framenavigated", rt._navigation)
        page.on("popup", rt._dismiss_popup)
        await page.goto(url, wait_until="domcontentloaded", timeout=45000)
        rt._check()
        rt._session = await page.context.new_cdp_session(page)
        rt._session.on("Page.screencastFrame", rt._frame)
        await rt._session.send(
            "Page.startScreencast",
            {"format": "jpeg", "quality": 90, "maxWidth": w, "maxHeight": h, "everyNthFrame": 1},
        )
        await rt.capture()
        return rt


def benchmark_upstream_kv_modes(
    model_path: str,
    model_tag: str,
    sample_images: list[Image.Image],
    pixels: int = 262144,
) -> dict[str, Any]:
    """Benchmark upstream QwenStreamModel across stateless/prefix/stateful/auto modes."""
    modes_out: dict[str, Any] = {}
    prompt = "Task: Click the green Publish button to publish the release.\nName the next action. Answer with one word."
    target = "the green Publish button"

    for kv_mode in ("stateless", "prefix", "stateful", "auto"):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        t_load0 = time.perf_counter()
        model = QwenStreamModel(model_path, DEFAULT_WORDS, pixels=pixels, kv_mode=kv_mode)
        torch.cuda.synchronize()
        load_s = time.perf_counter() - t_load0

        session = PromptCache()
        # 2 warmup passes (captures CUDA graphs in auto mode)
        for w_idx in range(2):
            blk = model.encode(sample_images[w_idx % len(sample_images)], session)
            model.scores(blk, session, prompt)
            model.point(blk, target)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        encode_ms_list: list[float] = []
        score_ms_list: list[float] = []
        point_ms_list: list[float] = []
        total_ms_list: list[float] = []
        vis_tokens = 0
        pred_action = ""
        pred_point: tuple[int, int] | None = None

        for i in range(10):
            img = sample_images[i % len(sample_images)]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            blk = model.encode(img, session)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            scores, _ = model.scores(blk, session, prompt)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            pt, _, _ = model.point(blk, target)
            torch.cuda.synchronize()
            t3 = time.perf_counter()

            encode_ms_list.append((t1 - t0) * 1000.0)
            score_ms_list.append((t2 - t1) * 1000.0)
            point_ms_list.append((t3 - t2) * 1000.0)
            total_ms_list.append((t3 - t0) * 1000.0)
            vis_tokens = len(blk.features)
            pred_action = max(scores, key=scores.get)
            pred_point = pt

        peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
        graphs_active = model.graphs is not None
        decoder_graph_active = model.decoder is not None and getattr(model.decoder, "graph", None) is not None
        prefill_windows = list(model.graphs.windows.keys()) if model.graphs is not None else []

        modes_out[kv_mode] = {
            "load_time_s": round(load_s, 2),
            "visual_tokens": vis_tokens,
            "graphs_active": graphs_active,
            "decoder_graph_active": decoder_graph_active,
            "prefill_graph_windows": prefill_windows,
            "encode_p50_ms": round(statistics.median(encode_ms_list), 2),
            "score_p50_ms": round(statistics.median(score_ms_list), 2),
            "point_p50_ms": round(statistics.median(point_ms_list), 2),
            "total_click_p50_ms": round(statistics.median(total_ms_list), 2),
            "action_only_p50_ms": round(statistics.median([e + s for e, s in zip(encode_ms_list, score_ms_list)]), 2),
            "click_hz": round(1000.0 / statistics.median(total_ms_list), 2),
            "action_only_hz": round(1000.0 / statistics.median([e + s for e, s in zip(encode_ms_list, score_ms_list)]), 2),
            "peak_vram_mb": round(peak_mb, 1),
            "sample_action": pred_action,
            "sample_point_norm1000": list(pred_point) if pred_point else None,
        }
        print(
            f"  [{model_tag} | {kv_mode:9s}] enc={modes_out[kv_mode]['encode_p50_ms']}ms "
            f"score={modes_out[kv_mode]['score_p50_ms']}ms point={modes_out[kv_mode]['point_p50_ms']}ms "
            f"total={modes_out[kv_mode]['total_click_p50_ms']}ms ({modes_out[kv_mode]['click_hz']} Hz) "
            f"graphs={graphs_active}/{decoder_graph_active} vram={modes_out[kv_mode]['peak_vram_mb']}MB",
            flush=True,
        )

        del model, session
        gc.collect()
        torch.cuda.empty_cache()

    return modes_out


async def run_browser_cua_task(
    model: QwenStreamModel,
    server_url: str,
    spec: BrowserTaskSpec,
) -> dict[str, Any]:
    """Run one pure-pixel closed-loop task on real headless Chromium via BrowserRuntime."""
    rt = await start_browser_runtime(f"{server_url}{spec.path}", spec.viewport)
    session = PromptCache()
    steps_log: list[dict[str, Any]] = []
    history: list[str] = []
    w, h = spec.viewport

    try:
        for step_idx in range(1, spec.max_steps + 1):
            img = await rt.capture()
            prompt = f"Task: {spec.instruction}"
            if history:
                prompt += "\nPrevious: " + ", ".join(history[-4:])
            prompt += "\nName the next action. Answer with one word."

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            blk = model.encode(img, session)
            scores, in_tok = model.scores(blk, session, prompt)
            top_word = max(scores, key=scores.get)

            action_dict: dict[str, Any]
            exec_ok = True
            pred_px: list[int] | None = None
            if top_word == "Done":
                action_dict = {"type": "done"}
                torch.cuda.synchronize()
                step_ms = (time.perf_counter() - t0) * 1000.0
            elif top_word == "Wait":
                action_dict = {"type": "wait", "duration_ms": 120}
                torch.cuda.synchronize()
                step_ms = (time.perf_counter() - t0) * 1000.0
                await asyncio.sleep(0.12)
            else:
                # For click-driven visual tasks, localize target directly from pure pixels
                point, _, _ = model.point(blk, spec.target_description)
                torch.cuda.synchronize()
                step_ms = (time.perf_counter() - t0) * 1000.0
                if point is not None:
                    px = int(point[0] / 1000 * w)
                    py = int(point[1] / 1000 * h)
                    pred_px = [px, py]
                    action_dict = {"type": "click", "x": px, "y": py, "norm1000": list(point)}
                    res = await rt.execute(Action(type="click", x=px, y=py))
                    exec_ok = res.ok
                    await asyncio.sleep(0.08)
                else:
                    action_dict = {"type": "click_failed"}
                    exec_ok = False

            # Post-hoc ground-truth check (NEVER fed back to the model!)
            cua_state = await rt._page.evaluate("() => window.__cuaState")
            steps_log.append(
                {
                    "step": step_idx,
                    "top_word": top_word,
                    "action": action_dict,
                    "pred_px": pred_px,
                    "exec_ok": exec_ok,
                    "step_ms": round(step_ms, 2),
                    "in_tokens": in_tok,
                    "post_hoc_state": cua_state,
                }
            )
            history.append(top_word)

            if cua_state.get("done"):
                break
            if top_word == "Done":
                break

        final_state = await rt._page.evaluate("() => window.__cuaState")
        latencies = [s["step_ms"] for s in steps_log]
        return {
            "task_id": spec.task_id,
            "viewport": list(spec.viewport),
            "success": bool(final_state.get("done", False)),
            "steps_taken": len(steps_log),
            "max_steps": spec.max_steps,
            "p50_step_ms": round(statistics.median(latencies), 2) if latencies else None,
            "mean_step_ms": round(statistics.mean(latencies), 2) if latencies else None,
            "final_state": final_state,
            "steps": steps_log,
        }
    finally:
        await rt.aclose()


async def run_all_browser_tasks(
    model_path: str,
    model_tag: str,
    pixels: int,
    kv_mode: str = "auto",
) -> dict[str, Any]:
    server = LocalCuaTaskServer()
    base_url = await server.start()
    gc.collect()
    torch.cuda.empty_cache()
    model = QwenStreamModel(model_path, DEFAULT_WORDS, pixels=pixels, kv_mode=kv_mode)
    try:
        task_results: list[dict[str, Any]] = []
        for spec in TASKS:
            res = await run_browser_cua_task(model, base_url, spec)
            task_results.append(res)
            print(
                f"  [Browser CUA | {model_tag} px={pixels}] {spec.task_id:16s}: "
                f"success={res['success']} steps={res['steps_taken']}/{spec.max_steps} "
                f"p50={res['p50_step_ms']}ms final={res['final_state']}",
                flush=True,
            )
        passed = sum(1 for r in task_results if r["success"])
        return {
            "model": model_path,
            "model_tag": model_tag,
            "pixels": pixels,
            "kv_mode": kv_mode,
            "passed": passed,
            "total": len(task_results),
            "pass_rate": round(passed / len(task_results), 4),
            "tasks": task_results,
        }
    finally:
        del model
        gc.collect()
        torch.cuda.empty_cache()
        await server.stop()


async def capture_sample_browser_frames() -> list[Image.Image]:
    """Capture 4 genuine Chromium screenshots from our task suite for Part A latency tests."""
    server = LocalCuaTaskServer()
    base_url = await server.start()
    images: list[Image.Image] = []
    try:
        for spec in TASKS[:3]:
            rt = await start_browser_runtime(f"{base_url}{spec.path}", (960, 540))
            try:
                images.append(await rt.capture())
            finally:
                await rt.aclose()
    finally:
        await server.stop()
    return images


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage 2: Upstream QwenStreamModel + Headless Browser CUA Baseline")
    parser.add_argument("--pixels", type=int, default=262144)
    parser.add_argument("--output", default="results/stage2_qwen_stream.json")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("[Stage 2] Capturing genuine headless Chromium sample frames ...", flush=True)
    sample_images = asyncio.run(capture_sample_browser_frames())

    models = [
        ("Holo-3.1-0.8B", "/data/models/Holo-3.1-0.8B"),
        ("Qwen3.5-4B", "/data/models/Qwen3.5-4B"),
        ("Qwen3.5-9B", "/data/models/Qwen3.5-9B"),
    ]

    report: dict[str, Any] = {
        "stage": "stage2_qwen_stream_baseline",
        "gpu": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "pixels": args.pixels,
        "kv_mode_ablation": {},
        "browser_cua_baseline": {},
    }

    print("[Stage 2 · Part A] Benchmarking upstream QwenStreamModel KV modes ...", flush=True)
    for tag, path in models:
        report["kv_mode_ablation"][tag] = benchmark_upstream_kv_modes(path, tag, sample_images, pixels=args.pixels)

    print("[Stage 2 · Part B] Running Zero-Oracle Headless Chromium CUA tasks ...", flush=True)
    for tag, path in models:
        report["browser_cua_baseline"][f"{tag}_262k"] = asyncio.run(
            run_all_browser_tasks(path, tag, pixels=262144, kv_mode="auto")
        )
    # Also test Qwen3.5-4B at high-res 1M pixels to establish dense-toolbar precision upper bound
    report["browser_cua_baseline"]["Qwen3.5-4B_1m"] = asyncio.run(
        run_all_browser_tasks("/data/models/Qwen3.5-4B", "Qwen3.5-4B", pixels=1048576, kv_mode="auto")
    )

    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"[Stage 2] Saved report to {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
