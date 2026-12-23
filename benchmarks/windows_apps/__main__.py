"""List Windows application trials, check their fixtures, or explicitly run A."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import sys
import wave
from pathlib import Path
from urllib.parse import urlsplit

from openskydive.config import Settings, normalize_gateway_url

from benchmarks.continuous_smoke import load_pcm, loopback
from benchmarks.run_info import revision
from benchmarks.voice_replay import whisper_endpoint
from . import CASES, Case, cases_sha256
from .extended import EXTENDED
from .native import SetupInterrupted
from .runner import fixture, initial_problem, run_case
from .score import summarize
from .speech import inspect_audio, summarize_speech


def endpoint(value: str) -> str:
    if not value or any(ch.isspace() or ch in "\\?#" for ch in value):
        raise argparse.ArgumentTypeError("Expected a loopback address without credentials or parameters")
    parsed = urlsplit(normalize_gateway_url(loopback(value)))
    if parsed.port == 0:
        raise argparse.ArgumentTypeError("Invalid port")
    return value


def options(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list", action="store_true", help="List public instructions without opening applications (default)")
    mode.add_argument("--check-fixtures", action="store_true", help="Open fresh fixtures and check initial state only")
    mode.add_argument("--check-speech", action="store_true", help="Replay speech to loopback ASR without any application")
    parser.add_argument("--hud", action="store_true",
                        help="Check unsent drafts with --check-speech or submit once to fixtures with --isolated")
    mode.add_argument("--live", action="store_true", help="Authorize capture and application input in an isolated session")
    mode.add_argument("--isolated", action="store_true",
                      help="Run on fixture-owned Win32 controls and headless pages without live desktop input")
    tasks = parser.add_mutually_exclusive_group()
    tasks.add_argument("--case", action="append", choices=[case.id for case in EXTENDED], help="Repeat to select cases")
    tasks.add_argument("--all", action="store_true", help="Select the original ten fixtures")
    tasks.add_argument("--extended", action="store_true", help="Select all fifty fixtures including the original ten")
    route = parser.add_mutually_exclusive_group()
    route.add_argument("--gateway", type=endpoint, help="Local A Step gateway")
    route.add_argument("--direct", type=endpoint, help="Local OpenAI-compatible vision API base URL")
    parser.add_argument("--model", help="Served model name for Direct")
    parser.add_argument("--speech-dir", type=Path, help="Add a matched ASR trial per case using <case-id>.wav")
    parser.add_argument("--asr", type=endpoint, help="Independent loopback ASR")
    parser.add_argument("--asr-mode", choices=("stream", "whisper"), default="stream",
                        help="Streaming ASR or one complete WAV to a local Whisper-compatible endpoint")
    parser.add_argument("--asr-language", choices=("zh", "en"), default="",
                        help="One explicit file language hint for the whole run. Omit for automatic detection.")
    parser.add_argument("--local-controls", action="store_true",
                        help="Compare local UIA checks on native cases only. No control sharing.")
    parser.add_argument("--browser-form-checks", action="store_true",
                        help="Check exact labels and post-input state on isolated form cases only")
    parser.add_argument("--local-shortcuts", action="store_true",
                        help="Add L0 proposals to --isolated --local-controls. No approvals or global input.")
    parser.add_argument("--out", type=Path, help="Write JSON to a new file")
    args = parser.parse_args(argv)
    if args.hud and not (args.check_speech or args.isolated):
        parser.error("--hud requires --check-speech or --isolated")
    if args.asr_language and args.asr_mode != "whisper":
        parser.error("--asr-language requires --asr-mode whisper")
    if args.asr_mode == "whisper":
        if not (args.check_speech or args.isolated) or not args.asr:
            parser.error("--asr-mode whisper requires --check-speech or --isolated and an explicit HTTP --asr endpoint")
        try:
            whisper_endpoint(args.asr)
        except ValueError:
            parser.error("Whisper needs a local HTTP(S) endpoint")
    if args.case and len(set(args.case)) != len(args.case):
        parser.error("Select each case once")
    suite = EXTENDED if args.extended or args.case else CASES
    cases = [case for case in suite if not args.case or case.id in args.case]
    if args.isolated and sys.platform != "win32":
        parser.error("--isolated requires Windows")
    if args.hud and args.isolated:
        from benchmarks.hud_replay import DESKTOP

        if not (DESKTOP / "dist" / "hud.html").is_file():
            parser.error("Build the HUD first with npm --prefix desktop run build:web")
    if args.local_shortcuts and not (args.isolated and args.local_controls):
        parser.error("--local-shortcuts requires --isolated and --local-controls")
    if args.local_controls and (not (args.live or args.isolated) or any(case.app == "browser" for case in cases)):
        parser.error("--local-controls requires --live or --isolated and explicit native --case selections")
    if args.browser_form_checks and (not args.isolated or any(c.app != "browser" for c in cases)):
        parser.error("--browser-form-checks requires --isolated and explicit browser --case selections")
    if args.check_speech:
        if not (args.all or args.extended or args.case) or not (args.speech_dir and args.asr):
            parser.error("Select tasks and supply --speech-dir and --asr for --check-speech")
        if args.gateway or args.direct or args.model:
            parser.error("--check-speech cannot send a model request")
    if args.live or args.isolated or args.check_fixtures:
        if not args.all and not args.case and not args.extended:
            parser.error("Choose --case, --all or --extended before opening applications")
        if sys.platform != "win32" and any(c.app != "browser" for c in cases):
            parser.error("Native trials require Windows")
    if args.live or args.isolated:
        if not (args.gateway or args.direct):
            parser.error("Select --gateway or --direct explicitly")
        if bool(args.direct) != bool(args.model and args.model.strip()):
            parser.error("Use --model with --direct only")
        if args.direct and urlsplit(args.direct).scheme not in {"http", "https"}:
            parser.error("Direct needs an HTTP(S) API base URL")
        if bool(args.speech_dir) != bool(args.asr):
            parser.error("Use --speech-dir with --asr")
    elif not args.check_speech and any((args.gateway, args.direct, args.model, args.speech_dir, args.asr)):
        parser.error("Inference options require --live or --isolated")
    recordings = {}
    if args.speech_dir:
        for case in cases:
            try:
                recordings[case.id] = load_pcm(args.speech_dir / f"{case.id}.wav", clip=False)
            except (OSError, ValueError, wave.Error, EOFError):
                parser.error(f"Missing or invalid {case.id}.wav. Supply complete mono PCM16 at 16 kHz")
    return args, cases, recordings


def connection(args, speech: bool) -> Settings:
    # Never load the operator's saved provider, API keys, memories or recordings.
    return Settings(
        provider="openai", base_url=args.direct or "", model=args.model or "", api_key="local",
        gateway_url=args.gateway or "", gateway_profile="step",
        gateway_token=os.getenv("OPENSKYDIVE_GATEWAY_TOKEN", "") if args.gateway else "",
        openai_tool_calling=False, openai_json_format="norm1000",
        voice_input=args.asr_mode if speech else "off", stt_base_url=args.asr if speech else "",
        voice_lang=args.asr_language if speech else "",
        voice_auto_send=not args.hud, stt_api_key=os.getenv("OPENSKYDIVE_ASR_TOKEN", "") if speech and args.hud else "",
        policy="balanced", local_fast_commands=args.local_shortcuts, local_macros=args.local_shortcuts,
        auto_overlay=False, vision_only=not (args.local_controls or args.browser_form_checks),
        grounding_anchor=True, windows_uia_actions=args.local_shortcuts, share_controls=False,
        memory_enabled=False, monitor="off", max_steps=6, record_trajectory=False,
    )


async def evaluate(args, cases: list[Case], recordings: dict, *, checkpoint=None, desktop=None) -> tuple[dict, bool]:
    if args.isolated != bool(desktop) or (args.isolated and (args.live or args.check_fixtures or args.check_speech)):
        raise ValueError("Expected a dedicated desktop for isolated trials only")
    if not args.live and not args.isolated and not args.check_fixtures and not args.check_speech:
        return {"mode": "list", "cases": [
            {"id": c.id, "app": c.app, "instruction": c.prompt} for c in cases
        ]}, True

    rows = []
    report = {
        "mode": "isolated" if args.isolated else "live" if args.live else "check-fixtures",
        **revision(), "os": [platform.system(), platform.version()], "python": platform.python_version(),
        "cases_sha256": cases_sha256(cases),
        "planned": len(cases) + len(recordings), "trials": rows,
    }
    if args.asr_language:
        report["asr_language"] = args.asr_language
    if args.check_speech:
        report.update(mode="check-speech", planned=len(cases), asr_mode=args.asr_mode)
        inspect = inspect_audio
        if args.hud:
            from .speech import inspect_draft

            inspect = inspect_draft
            report.update(mode="check-hud-speech", sample_rate=48000, block_samples=2048, physical_microphone=False)
        for case in cases:
            if checkpoint:
                checkpoint({**report, "in_progress": {"case": case.id, "input": "asr"}})
            kwargs = {"mode": "whisper", "language": args.asr_language} if args.asr_mode == "whisper" else {}
            rows.append(await inspect(case, recordings[case.id], args.asr, **kwargs))
        report["summary"] = summarize_speech(rows)
        return report, all(row["agreement"] == "exact" for row in rows)
    if args.live or args.isolated:
        settings = connection(args, False)
        if args.hud:
            report.update(hud=True, effect_origin="submit", sample_rate=48000,
                          block_samples=2048, physical_microphone=False, voice_auto_send=False)
        if recordings:
            report["asr_mode"] = args.asr_mode
        report.update(route="step" if args.gateway else "direct", policy=settings.policy,
                      vision_only=settings.vision_only, max_steps=settings.max_steps,
                      local_fast_commands=settings.local_fast_commands, local_controls=args.local_controls)
        if args.local_shortcuts:
            report.update(local_macros=settings.local_macros, windows_uia_actions=settings.windows_uia_actions)
        if args.browser_form_checks:
            report["browser_form_checks"] = True
        if args.direct:
            report["direct_model_sha256"] = hashlib.sha256(settings.model.encode()).hexdigest()
    for index, case in enumerate(cases):
        sources = [None, recordings[case.id]] if recordings else [None]
        if index % 2:
            sources.reverse()
        for pcm in sources:
            if checkpoint:
                source = "fixture" if args.check_fixtures else "keyboard" if pcm is None else "asr"
                checkpoint({**report, "in_progress": {"case": case.id, "input": source}})
            if args.check_fixtures:
                try:
                    async with fixture(case) as surface:
                        problem = await initial_problem(surface, case)
                except SetupInterrupted as exc:
                    problem = str(exc)
                    report["aborted"] = True
                except Exception:
                    problem = "fixture_unavailable"
                rows.append({"case": case.id, "app": case.app, "ready": problem is None, "setup_error": problem})
                if report.get("aborted"):
                    break
                continue
            private = {"private_desktop": desktop} if args.isolated else {}
            if args.hud:
                private["hud"] = True
            if args.browser_form_checks:
                private["browser_form_checks"] = True
            if args.local_shortcuts:
                private["local_shortcuts"] = True
            row = await run_case(case, connection(args, pcm is not None), pcm,
                                 local_controls=args.local_controls, **private)
            rows.append(row)
            if (row["failure"] in {"interrupted", "focus", "takeover", "missed_stop"}
                    or row.get("setup_error") in {"foreground_unavailable", "input_activity"}
                    or row["takeovers"] or row["missed_stops"]):
                report["aborted"] = True
                break
        if report.get("aborted"):
            break
    if args.check_fixtures:
        return report, all(r["ready"] for r in rows)
    report["summary"] = summarize(rows)
    return report, len(rows) == report["planned"] and all(r["passed"] for r in rows)


async def write_report(args, cases, recordings, *, desktop=None) -> bool:
    if not args.out:
        report, passed = await evaluate(args, cases, recordings, desktop=desktop)
        output = sys.stdout
        formatted = json.dumps(report, ensure_ascii=False, indent=2)
        if hasattr(output, "buffer") and not output.isatty():
            output.buffer.write((formatted + "\n").encode("utf-8"))
        else:
            print(formatted, file=output)
    else:
        try:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            output = args.out.open("x", encoding="utf-8")
        except OSError:
            raise SystemExit("Choose a new, writable report path.") from None
        with output:
            def save(report):
                # Keep completed trials if the operator interrupts a long batch.
                output.seek(0)
                print(json.dumps(report, ensure_ascii=False, indent=2), file=output)
                output.truncate()
                output.flush()

            report, passed = await evaluate(args, cases, recordings, checkpoint=save, desktop=desktop)
            save(report)
    return passed


def main(argv=None) -> int:
    args, cases, recordings = options(argv)
    if args.isolated:
        from benchmarks.windows_private import run_isolated
        from .isolated import run_batch

        passed = run_isolated(run_batch, args, cases, recordings, timeout=30 + 80 * (len(cases) + len(recordings)))
    else:
        passed = asyncio.run(write_report(args, cases, recordings))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
