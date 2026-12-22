"""List Windows application trials, check their fixtures, or explicitly run A."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import platform
import subprocess
import sys
import wave
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlsplit

from openskydive.config import Settings, normalize_gateway_url

from benchmarks.continuous_smoke import load_pcm, loopback
from . import CASES, Case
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
    mode.add_argument("--live", action="store_true", help="Authorize capture and application input in an isolated session")
    tasks = parser.add_mutually_exclusive_group()
    tasks.add_argument("--case", action="append", choices=[case.id for case in EXTENDED], help="Repeat to select cases")
    tasks.add_argument("--all", action="store_true", help="Select the original ten fixtures")
    tasks.add_argument("--extended", action="store_true", help="Select all fifty fixtures including the original ten")
    route = parser.add_mutually_exclusive_group()
    route.add_argument("--gateway", type=endpoint, help="Local A Step gateway")
    route.add_argument("--direct", type=endpoint, help="Local OpenAI-compatible vision API base URL")
    parser.add_argument("--model", help="Served model name for Direct")
    parser.add_argument("--speech-dir", type=Path, help="Add a matched ASR trial per case using <case-id>.wav")
    parser.add_argument("--asr", type=endpoint, help="Independent loopback streaming ASR")
    parser.add_argument("--local-controls", action="store_true",
                        help="Compare local UIA assistance on native cases only. No control sharing or UIA actions.")
    parser.add_argument("--out", type=Path, help="Write JSON to a new file")
    args = parser.parse_args(argv)
    if args.case and len(set(args.case)) != len(args.case):
        parser.error("Select each case once")
    suite = EXTENDED if args.extended or args.case else CASES
    cases = [case for case in suite if not args.case or case.id in args.case]
    if args.local_controls and (not args.live or any(case.app == "browser" for case in cases)):
        parser.error("--local-controls requires --live and explicit native --case selections")
    if args.check_speech:
        if not (args.all or args.extended or args.case) or not (args.speech_dir and args.asr):
            parser.error("Select tasks and supply --speech-dir and --asr for --check-speech")
        if args.gateway or args.direct or args.model:
            parser.error("--check-speech cannot send a model request")
    if args.live or args.check_fixtures:
        if not args.all and not args.case and not args.extended:
            parser.error("Choose --case, --all or --extended before opening applications")
        if sys.platform != "win32" and any(c.app != "browser" for c in cases):
            parser.error("Native trials require Windows")
    if args.live:
        if not (args.gateway or args.direct):
            parser.error("Select --gateway or --direct explicitly")
        if bool(args.direct) != bool(args.model and args.model.strip()):
            parser.error("Use --model with --direct only")
        if args.direct and urlsplit(args.direct).scheme not in {"http", "https"}:
            parser.error("Direct needs an HTTP(S) API base URL")
        if bool(args.speech_dir) != bool(args.asr):
            parser.error("Use --speech-dir with --asr")
    elif not args.check_speech and any((args.gateway, args.direct, args.model, args.speech_dir, args.asr)):
        parser.error("Inference options require --live")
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
        voice_input="stream" if speech else "off", stt_base_url=args.asr if speech else "",
        policy="balanced", local_fast_commands=False, auto_overlay=False, vision_only=not args.local_controls,
        grounding_anchor=True, windows_uia_actions=False, share_controls=False,
        memory_enabled=False, monitor="off", max_steps=6, record_trajectory=False,
    )


def revision() -> dict:
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=Path(__file__).parent, timeout=3,
                                       stderr=subprocess.DEVNULL, text=True).strip()

    try:
        return {"revision": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"revision": None, "dirty": None}


async def evaluate(args, cases: list[Case], recordings: dict, *, checkpoint=None) -> tuple[dict, bool]:
    if not args.live and not args.check_fixtures and not args.check_speech:
        return {"mode": "list", "cases": [
            {"id": c.id, "app": c.app, "instruction": c.prompt} for c in cases
        ]}, True

    rows = []
    report = {
        "mode": "live" if args.live else "check-fixtures",
        **revision(), "os": [platform.system(), platform.version()], "python": platform.python_version(),
        "cases_sha256": hashlib.sha256(json.dumps([asdict(c) for c in cases], sort_keys=True).encode()).hexdigest(),
        "planned": len(cases) + len(recordings), "trials": rows,
    }
    if args.check_speech:
        report.update(mode="check-speech", planned=len(cases))
        for case in cases:
            if checkpoint:
                checkpoint({**report, "in_progress": {"case": case.id, "input": "asr"}})
            rows.append(await inspect_audio(case, recordings[case.id], args.asr))
        report["summary"] = summarize_speech(rows)
        return report, all(row["agreement"] == "exact" for row in rows)
    if args.live:
        settings = connection(args, False)
        report.update(route="step" if args.gateway else "direct", policy=settings.policy,
                      vision_only=settings.vision_only, max_steps=settings.max_steps,
                      local_fast_commands=settings.local_fast_commands, local_controls=args.local_controls)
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
            row = await run_case(case, connection(args, pcm is not None), pcm, local_controls=args.local_controls)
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


def main(argv=None) -> int:
    args, cases, recordings = options(argv)
    if not args.out:
        report, passed = asyncio.run(evaluate(args, cases, recordings))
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

            report, passed = asyncio.run(evaluate(args, cases, recordings, checkpoint=save))
            save(report)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
