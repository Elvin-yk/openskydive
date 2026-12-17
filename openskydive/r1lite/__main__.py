"""CLI entry point for OpenSkydive White-Box Qwen3.5 HybridCache × Galaxea R1 Lite Console."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys

from aiohttp import web

from .env import DEFAULT_R1LITE_LAB_XML, R1LiteSimConfig, R1LiteTabletopEnv
from .orchestrator import QwenR1LiteOrchestrator
from .qwen_planner import MockQwenR1LitePlanner, QwenR1LitePlanner
from .voice_bridge import R1LiteVoiceEngine
from .web_server import R1LiteWebRuntime, create_r1lite_app


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="openskydive r1lite",
        description="Galaxea R1 Lite real-time pure-vision manipulation powered by White-Box Qwen3.5 HybridCache.",
    )
    p.add_argument("--model", default="/data/models/Qwen3.5-4B", help="Local Qwen3.5 checkpoint directory")
    p.add_argument("--mock", action="store_true", help="Use deterministic mock planner (no GPU required)")
    p.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    p.add_argument("--port", type=int, default=8768, help="Bind port (default 8768)")
    p.add_argument("--xml", default=str(DEFAULT_R1LITE_LAB_XML), help="MuJoCo scene XML path")
    p.add_argument("--camera", default="behind_cam", help="Initial display camera name")
    p.add_argument("--web-fps", type=float, default=30.0, help="Web canvas streaming FPS (5-30)")
    p.add_argument("--jpeg-quality", type=int, default=80, help="JPEG quality for canvas stream")
    p.add_argument("--cruise-pixels", type=int, default=262144, help="Cruise vision resolution (default 262144)")
    p.add_argument("--inspect-pixels", type=int, default=1048576, help="High-res inspect resolution (default 1048576)")
    p.add_argument("--max-kv-tokens", type=int, default=16384, help="Full-attention SWA compaction budget")
    p.add_argument("--stt-lang", default="zh", help="SenseVoice language (default zh)")
    p.add_argument("--active-silence-ms", type=int, default=480, help="Active speech endpointing silence (ms)")
    p.add_argument("--preload", action="store_true", help="Preload Qwen3.5 weights onto GPU before serving")
    p.add_argument("--auto-start", action="store_true", help="Start cleaning immediately upon launch")
    return p


async def run_r1lite_server(args: argparse.Namespace) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = R1LiteSimConfig(
        xml_path=args.xml,
        camera_name=args.camera,
        render_fps=args.web_fps,
    )
    env = R1LiteTabletopEnv(cfg)

    if args.mock:
        planner = MockQwenR1LitePlanner()
    else:
        planner = QwenR1LitePlanner(
            args.model,
            cruise_pixels=args.cruise_pixels,
            inspect_pixels=args.inspect_pixels,
            max_kv_tokens=args.max_kv_tokens,
        )
        if args.preload:
            print(f"Preloading white-box Qwen3.5 HybridCache from {args.model}...", flush=True)
            await asyncio.to_thread(planner.preload)

    voice = R1LiteVoiceEngine(language=args.stt_lang, active_silence_ms=args.active_silence_ms)
    orch = QwenR1LiteOrchestrator(env, planner)
    runtime = R1LiteWebRuntime(
        env,
        orch,
        voice,
        web_fps=args.web_fps,
        jpeg_quality=args.jpeg_quality,
        auto_start=args.auto_start,
    )
    app = create_r1lite_app(runtime)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, args.host, args.port)
    await site.start()

    print(
        f"OpenSkydive Qwen3.5 White-Box R1 Lite Console listening on http://{args.host}:{args.port}\n"
        f"  planner : {planner.telemetry.model_name} (pure_vision=True, cruise={args.cruise_pixels}px, inspect={args.inspect_pixels}px)\n"
        f"  voice   : {voice.backend_name} (available={voice.available})\n"
        f"  camera  : {env.camera_name} (planner overhead={env.config.planner_camera_name})",
        flush=True,
    )
    try:
        await asyncio.Event().wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await runner.cleanup()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return asyncio.run(run_r1lite_server(args))
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
