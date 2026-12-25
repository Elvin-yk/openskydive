"""Command line entry point for OpenSkydive."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import webbrowser
from pathlib import Path
from typing import Any

from . import __version__
from .backends import create_runtime, runtime_capabilities
from .backends.base import close_runtime
from .certificates import use_system_roots
from .config import DIRECT_PROVIDERS, POLICIES, PROVIDER_DEFAULTS, Settings, db_path, default_home, load_settings, save_settings
from .diagnostics import start_log
from .routing import resolve_connection
from .store import Store


def _add_common_provider_args(p: argparse.ArgumentParser, *, gateway: bool = False) -> None:
    choices = tuple(PROVIDER_DEFAULTS) if gateway else DIRECT_PROVIDERS
    p.add_argument("--provider", choices=choices, help="Model provider (Codex CLI is direct only, local GPU models require a gateway)")
    p.add_argument("--model", help="Model name (overrides saved settings for this run)")
    p.add_argument("--base-url", help="Provider base URL (OpenAI-compatible servers, proxies...)")
    p.add_argument("--api-key", help="Provider API key override for this run (prefer env vars)")
    p.add_argument("--api-key-env", help="Read a key from this variable, including for custom endpoints")
    p.add_argument(
        "--policy", choices=list(POLICIES),
        help="Safety confirmation policy ('off' is UNSAFE: disables all safety guards)",
    )
    p.add_argument("--fps", type=int, help="Screen stream frames per second (1-30)")


def _apply_overrides(settings: Settings, args: argparse.Namespace) -> None:
    options = ("provider", "model", "base_url", "api_key", "api_key_env", "policy", "fps", "l2_base_url", "codex_fast")
    patch = {k: getattr(args, k) for k in options if getattr(args, k, None) is not None}
    # An explicit direct endpoint wins over a previously saved gateway.
    if any(k in patch for k in ("provider", "base_url")) and not getattr(args, "gateway_url", None):
        patch["gateway_url"] = ""
        patch["gateway_profile"] = "auto"
        patch["realtime"] = False
        if settings.voice_input in {"gateway", "clip"}:
            patch["voice_input"] = "off"
    settings.update(patch)


def _add_browser_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--browser", metavar="URL", help="Control an isolated browser page via screenshots and input")
    p.add_argument("--browser-form-checks", action="store_true",
                   help="With --browser and A, check named plain text fields and checkboxes locally")
    p.add_argument("--viewport", default="1280x800", metavar="WIDTHxHEIGHT", help="Isolated browser size")


async def _runtime_for(args: argparse.Namespace, settings: Settings, mode: str):
    check_forms = getattr(args, "browser_form_checks", False)
    if check_forms and (not getattr(args, "browser", None) or settings.vision_only
                        or resolve_connection(settings).mode != "step"):
        raise ValueError("--browser-form-checks requires --browser and A without --vision-only.")
    if getattr(args, "codex_fast", False) and (args.demo or not settings.codex_fast):
        raise ValueError("--codex-fast requires the direct Codex CLI provider.")
    if getattr(args, "provider", None) == "codex" and (args.demo or settings.gateway_url):
        raise ValueError("Codex CLI is direct only. Omit --demo and --gateway-url.")
    if settings.direct_codex and any(getattr(args, k, None) for k in (
        "base_url", "api_key", "api_key_env", "l2_base_url", "l2_model", "realtime",
    )):
        raise ValueError("Codex CLI uses its own login. Omit HTTP, tier and realtime overrides.")
    if not settings.gateway_url and settings.provider not in DIRECT_PROVIDERS:
        raise ValueError(f"{settings.provider} requires 'openskydive gateway' and a client --gateway-url")
    if getattr(args, "virtual", False):
        if args.demo or getattr(args, "browser", None):
            raise ValueError("--virtual is a separate capture target from --browser and --demo")
        if settings.provider == "mock" and not settings.gateway_url:
            raise ValueError("Use --demo for the scripted model. --virtual needs a vision provider or gateway.")
        return create_runtime("virtual")
    if getattr(args, "browser", None) is None:
        return create_runtime(mode)
    if args.demo or (settings.provider == "mock" and not settings.gateway_url):
        raise ValueError("Choose a vision model or a gateway for --browser. The scripted demo is virtual only.")
    from .backends.browser import BrowserRuntime, viewport

    return await BrowserRuntime(args.browser, viewport(args.viewport), form_checks=check_forms).start()


def _client_profile(args: argparse.Namespace, settings: Settings) -> None:
    """Use the same one-run overrides for daemon, serve and run."""
    requested = (getattr(args, "profile", None) or "").strip()
    if requested in {"holo4", "qwen4", "native-realtime", "continuous"} and not settings.gateway_url:
        raise ValueError(f"--profile {requested} requires a gateway URL.")
    if requested in {"step", "holo4", "qwen4"} and getattr(args, "realtime", False):
        raise ValueError(f"--profile {requested} and --realtime cannot be combined.")
    if requested:
        previous = settings.gateway_profile
        settings.gateway_profile = requested
        if requested in {"step", "holo4", "qwen4"}:
            settings.realtime = settings.temporal_context = False
        elif requested == "native-realtime":
            settings.realtime = settings.temporal_context = True
        if requested == "continuous":
            settings.realtime = True
            settings.temporal_context = previous == "continuous" and settings.temporal_context
            route = resolve_connection(settings)
            if route.problem:
                raise ValueError(f"{route.problem} Check the voice input in Settings.")
    if getattr(args, "realtime", False):
        if settings.gateway_profile in {"step", "holo4", "qwen4"}:
            settings.gateway_profile = "auto"
        settings.realtime = True
        if settings.gateway_profile != "continuous":
            settings.temporal_context = True


def _client_overrides(args: argparse.Namespace, settings: Settings) -> None:
    if args.demo:
        if getattr(args, "vision_only", False):
            raise ValueError("Use --virtual --vision-only to test a real model on the simulated desktop.")
        settings.vision_only = False
        settings.gateway_url = ""
        settings.gateway_token = ""
        settings.l2_base_url = ""
        settings.grounder_base_url = ""
        return
    if getattr(args, "vision_only", False):
        settings.vision_only = True
    gateway = getattr(args, "gateway_url", None)
    if gateway:
        settings.gateway_url = gateway
        settings.gateway_token = os.environ.get("OPENSKYDIVE_GATEWAY_TOKEN", "")
    _client_profile(args, settings)
    if getattr(args, "max_steps", None) is not None:
        if not 1 <= args.max_steps <= 200:
            raise ValueError("--max-steps must be between 1 and 200")
        settings.max_steps = args.max_steps
    settings.normalize()
    if gateway and not settings.gateway_url:
        raise ValueError("Invalid gateway URL")


def _add_control_args(p: argparse.ArgumentParser) -> None:
    _add_browser_args(p)
    p.add_argument(
        "--codex-fast", action=argparse.BooleanOptionalAction, default=None,
        help="Request priority service with direct Codex CLI. This may increase usage.",
    )
    p.add_argument("--virtual", action="store_true", help="Run the selected model on the isolated simulated desktop")
    p.add_argument("--vision-only", action="store_true", help="Plan from pixels without shortcuts, UI labels or open_app")


def _add_client_args(p: argparse.ArgumentParser) -> None:
    _add_control_args(p)
    p.add_argument("--gateway-url", help="Inference gateway. Token via OPENSKYDIVE_GATEWAY_TOKEN")
    p.add_argument("--profile", help="Override the gateway profile, e.g. step, continuous or native-realtime")
    p.add_argument("--realtime", action="store_true", help="Enable continuous observation with a realtime gateway")
    p.add_argument("--max-steps", type=int, help="Task step budget (1–200)")


async def _run_server(args: argparse.Namespace) -> int:
    from aiohttp import web

    from .server import create_app

    settings = load_settings()
    demo = bool(getattr(args, "demo", False))
    if demo:
        settings.provider = "mock"
        settings.cursor_speed = 0
        settings.step_delay_ms = 120
    _apply_overrides(settings, args)
    if getattr(args, "l2_model", None):
        settings.l2_model = args.l2_model.strip()
    if getattr(args, "l2_format", None):
        settings.l2_format = args.l2_format.strip()
    if getattr(args, "l2_compact_thought", False):
        settings.l2_compact_thought = True
    settings.normalize()
    if args.demo:
        settings.provider = "mock"
    mode = "virtual" if (demo or settings.provider == "mock") else "real"
    try:
        _client_overrides(args, settings)
        runtime = await _runtime_for(args, settings, mode)
        mode = runtime.mode
    except Exception as exc:  # noqa: BLE001
        print(f"error: could not initialize the {mode} desktop runtime: {exc}", file=sys.stderr)
        if mode == "real" and not getattr(args, "browser", None):
            print("tip: run `openskydive demo` to try OpenSkydive on the virtual demo desktop.", file=sys.stderr)
        return 2
    store = Store(db_path())
    store.mark_stale_running()
    app = create_app(settings, runtime=runtime, store=store, persist_settings=not demo)
    host = args.host
    port = args.port
    shown_host = "127.0.0.1" if host in {"0.0.0.0", "::", ""} else host
    if ":" in shown_host and not shown_host.startswith("["):
        shown_host = f"[{shown_host}]"
    url = f"http://{shown_host}:{port}"
    loopback = host in {"127.0.0.1", "localhost", "::1"}
    if not loopback:
        print(
            f"warning: binding to {host} exposes unauthenticated desktop control to other machines on the network.",
            file=sys.stderr,
        )
    print(
        "\n".join(
            [
                "",
                f"  OpenSkydive {__version__}",
                f"  console : {url}",
                f"  desktop : {mode}" + (" (virtual demo desktop)" if mode == "virtual" else " (isolated page)" if mode == "browser" else " (live screen)"),
                f"  provider: {settings.provider} · {settings.effective_model}",
                f"  safety  : {settings.policy} policy",
                *(["  WARNING : policy 'off' disables ALL safety guards; desktop actions run without confirmation."]
                  if not settings.safety_guards_enabled else []),
                "",
                "  Stop a task with the Stop button, Esc twice, or moving the mouse (real desktop).",
                "  Press Ctrl+C to quit.",
                "",
            ]
        )
    )
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    try:
        await site.start()
    except OSError as exc:
        print(f"error: could not bind {host}:{port}: {exc}", file=sys.stderr)
        await runner.cleanup()
        return 2
    if not args.no_open and os.environ.get("OPENSKYDIVE_NO_BROWSER") != "1":
        try:
            webbrowser.open(url)
        except Exception:  # noqa: BLE001
            pass
    try:
        await asyncio.Event().wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await runner.cleanup()
    return 0


async def _run_headless(args: argparse.Namespace) -> int:
    from .agent import AgentEngine
    from .providers.factory import create_provider

    settings = load_settings()
    if args.demo:
        settings.provider = "mock"
        settings.cursor_speed = 0
    _apply_overrides(settings, args)
    if getattr(args, "l2_model", None):
        settings.l2_model = args.l2_model.strip()
    if getattr(args, "l2_format", None):
        settings.l2_format = args.l2_format.strip()
    if getattr(args, "l2_compact_thought", False):
        settings.l2_compact_thought = True
    settings.normalize()
    if settings.provider == "mock":
        settings.cursor_speed = 0
    mode = "virtual" if (args.demo or settings.provider == "mock") else "real"
    try:
        _client_overrides(args, settings)
        runtime = await _runtime_for(args, settings, mode)
        mode = runtime.mode
    except Exception as exc:  # noqa: BLE001
        print(f"error: could not initialize the {mode} desktop runtime: {exc}", file=sys.stderr)
        return 2
    store = Store(db_path())
    settings.step_delay_ms = min(settings.step_delay_ms, 50)

    seen: list[dict[str, Any]] = []
    interactive = sys.stdin.isatty() and not args.yes and not args.json

    async def on_event(event: dict[str, Any]) -> None:
        seen.append(event)
        etype = event["type"]
        data = event["data"]
        if args.json:
            return
        if etype == "tier" and data.get("tier") == "L0":
            print("  · Selected L0 local shortcut")
        elif etype == "observation" and data.get("path_start"):
            print(f"  · Selected planner · {data['planner']}")
        elif etype == "model_proposal":
            print(f"  · {data['planner']} proposed {data['kind']} · Checking locally")
        elif etype == "thought":
            print(f"  · {data.get('text', '')}")
        elif etype == "message":
            print(f"  💬 {data.get('text', '')}")
        elif etype == "action":
            mark = "✓" if data.get("ok") else "✗"
            print(f"  {mark} [{data.get('step')}] {data.get('describe')} — {data.get('detail', '')}")
        elif etype == "confirm_request":
            print(f"\n  ⚠ approval needed: {data.get('describe')}\n    reason: {data.get('reason')}")
        elif etype == "done":
            print(f"  ✅ done: {data.get('text', '')}")
        elif etype == "stopped":
            print(f"  ■ stopped ({data.get('reason')})")
        elif etype == "error":
            print(f"  ! error: {data.get('message')}" + (f" ({data.get('hint')})" if data.get("hint") else ""))
        elif etype == "ask":
            print(f"  ❓ {data.get('text', '')}")

    engine = AgentEngine(settings, runtime, store, broadcaster=on_event)

    # Approval handling: interactive prompt via a background task watching events.
    async def approval_watcher() -> None:
        handled: set[str] = set()
        while True:
            await asyncio.sleep(0.05)
            for ev in list(seen):
                if ev["type"] != "confirm_request":
                    continue
                rid = ev["data"].get("request_id", "")
                if rid in handled:
                    continue
                handled.add(rid)
                if ev["data"].get("category") == "voice_text":
                    # The headless CLI cannot present the editable transcript.
                    approved = False
                elif args.yes and engine.can_auto_confirm(rid):
                    approved = True
                elif interactive and not args.json:
                    prompt = f"  Approve this action? [y/N] "
                    try:
                        answer = await asyncio.to_thread(input, prompt)
                    except EOFError:
                        answer = ""
                    approved = answer.strip().lower() in {"y", "yes"}
                else:
                    approved = False
                engine.resolve_confirmation(approved, rid)

    watcher = asyncio.create_task(approval_watcher())
    try:
        try:
            result = await engine.run_task(args.task)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    finally:
        if watcher:
            watcher.cancel()
            try:
                await watcher
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        try:
            await engine.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            await close_runtime(runtime)
        except Exception:  # noqa: BLE001
            pass
        store.close()
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"\n  session {result['session_id']}: {result['status']} · {result['steps']} steps · {result['input_tokens']}+{result['output_tokens']} tokens")
    return 0 if result["status"] == "done" else 1


def _cmd_doctor(args: argparse.Namespace) -> int:
    settings = load_settings()
    caps = runtime_capabilities("virtual" if args.demo else "real")
    print(f"OpenSkydive {__version__} · Python {caps['python']} · {caps['platform']}")
    print("\nRuntime:")
    real = caps.get("real_desktop", {})
    if args.demo:
        print("  virtual demo desktop: available (run `openskydive demo`)")
    else:
        print(f"  real desktop available : {real.get('available')}")
        print(f"  screen capture         : {real.get('capture')}")
        print(f"  input injection        : {real.get('input')}")
        print(f"  overlay                : {real.get('overlay')}")
        if real.get("session"):
            print(f"  display session        : {real['session']}")
        for name, granted in real.get("permissions", {}).items():
            state = "unknown" if granted is None else "granted" if granted else "denied"
            print(f"  {name:<23}: {state}")
        for note in real.get("notes", []):
            print(f"  note                   : {note}")
    print("\nModel provider:")
    print(f"  provider        : {settings.provider} ({settings.defaults.get('label', '')})")
    print(f"  model           : {settings.effective_model}")
    print(f"  base url        : {settings.effective_base_url or '(none)'}")
    if settings.direct_codex:
        print("  account         : check with `codex login status`")
        print(f"  request Fast    : {settings.codex_fast}")
    else:
        env = settings.effective_api_key_env
        key_ok = bool(settings.effective_api_key)
        print(f"  api key         : {'configured' if key_ok else 'MISSING'}" + (f" (from env {env})" if env and os.environ.get(env) else ""))
        if not key_ok and settings.provider != "mock":
            print(f"  hint            : export {env or 'OPENAI_API_KEY'}=... or paste a key in the web console Settings")
    print("\nSafety:")
    print(f"  policy          : {settings.policy}")
    if not settings.safety_guards_enabled:
        print("  warning         : policy 'off' disables ALL safety guards (unsafe).")
    print(f"  reasoning monitor: {settings.monitor}")
    print("\nStorage:")
    print(f"  data directory  : {Path(db_path()).parent}")
    print(f"  database        : {db_path()}")
    print("\nDemo (no API key needed): openskydive demo")
    return 0


async def _run_bench(args: argparse.Namespace) -> int:
    from .bench import format_summary, run_benchmark

    settings = Settings(provider="mock", step_delay_ms=0, cursor_speed=0)
    if args.provider and args.provider != "mock":
        settings = load_settings()
        settings.provider = args.provider
        if args.model:
            settings.model = args.model
        if args.base_url:
            settings.base_url = args.base_url
        settings.step_delay_ms = 0
        settings.cursor_speed = 0
        settings.normalize()
    summary = await run_benchmark(repeat=args.repeat, settings=settings)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    else:
        print(format_summary(summary))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        if not args.json:
            print(f"\nwritten to {out}")
    return 0 if summary["successes"] == summary["runs"] else 1


def _connectable_host(host: str) -> str:
    h = (host or "127.0.0.1").strip()
    if h in {"", "0.0.0.0"}:
        return "127.0.0.1"
    if h == "::":
        return "[::1]"
    if ":" in h and not h.startswith("["):
        return f"[{h}]"
    return h


async def _run_gateway(args: argparse.Namespace) -> int:
    from aiohttp import web
    from .gateway import AdapterRegistry, build_default_registry, create_gateway_app
    from .gateway.adapters import GatewayAdapterOptions, resolve_sglang_format
    from .gateway.stt import GatewaySTT

    speech_only = getattr(args, "stt_only", False)
    provider = getattr(args, "provider", None)
    requested_format = getattr(args, "sglang_format", None)
    if requested_format == "holo" and provider != "sglang":
        print("error: --sglang-format holo requires --provider sglang", file=sys.stderr)
        return 2
    sglang_format = resolve_sglang_format(requested_format)

    def uses_holo(name: str | None) -> bool:
        return name == "vllm" or (name == "sglang" and sglang_format == "holo")

    def uses_holo4(name: str | None) -> bool:
        return name == "holo4"

    def uses_qwen4(name: str | None) -> bool:
        return name == "qwen4"

    # A local visual deployment must not inherit a saved cloud endpoint or keys.
    settings = Settings() if (
        speech_only or uses_holo(provider) or uses_holo4(provider) or uses_qwen4(provider)
    ) else load_settings()
    if args.demo and not getattr(args, "provider", None):
        settings.provider = "mock"
    _apply_overrides(settings, args)
    if getattr(args, "l2_model", None):
        settings.l2_model = args.l2_model.strip()
    if getattr(args, "l2_format", None):
        settings.l2_format = args.l2_format.strip()
    if getattr(args, "l2_compact_thought", False):
        settings.l2_compact_thought = True
    settings.normalize()
    if settings.provider == "codex":
        print("Codex CLI is direct only. Omit the gateway or select another provider.", file=sys.stderr)
        return 2
    visual_holo = not speech_only and uses_holo(settings.provider)
    if visual_holo:
        if not settings.model:
            settings.model = "holo-3.1-4b"
        incompatible = (
            "demo", "adapter", "compact", "no_4bit", "api_key", "api_key_env", "image_max_pixels",
            "allowed_actions", "max_kv_turns", "swa_window", "l2_model", "l2_base_url", "l2_format",
            "l2_compact_thought", "sglang_constrained", "sglang_coord_space",
            "sglang_max_tokens", "stt_base_url", "stt_api_key", "stt_model", "stt_device",
        )
        if (any(getattr(args, name, None) for name in incompatible)
                or (settings.provider == "vllm" and requested_format)
                or getattr(args, "kv_mode", None) not in {None, "prefix", "auto"}
                or getattr(args, "stt_backend", None) not in {None, "off"}):
            print(f"error: {settings.provider} uses a local merged Holo model, server-managed prefix caching "
                  "and separate ASR. Check the gateway options.", file=sys.stderr)
            return 2
    visual_holo4 = not speech_only and uses_holo4(settings.provider)
    if visual_holo4:
        if not settings.model:
            settings.model = "holo4-35b-a3b"
        incompatible = (
            "demo", "adapter", "compact", "no_4bit", "api_key", "api_key_env",
            "allowed_actions", "max_kv_turns", "swa_window", "l2_model", "l2_base_url", "l2_format",
            "l2_compact_thought", "sglang_constrained", "sglang_coord_space",
            "sglang_max_tokens", "stt_base_url", "stt_api_key", "stt_model", "stt_device",
        )
        if (any(getattr(args, name, None) for name in incompatible)
                or requested_format
                or getattr(args, "kv_mode", None) not in {None, "auto"}
                or getattr(args, "stt_backend", None) not in {None, "off"}):
            print("error: holo4 uses an OpenAI-compatible local Holo4 server, canonical v2 output and "
                  "separate ASR. Check the gateway options.", file=sys.stderr)
            return 2
    visual_qwen4 = not speech_only and uses_qwen4(settings.provider)
    if visual_qwen4:
        if not settings.model:
            settings.model = "qwen4-35b-a3b"
        incompatible = (
            "demo", "adapter", "compact", "no_4bit", "api_key", "api_key_env",
            "allowed_actions", "max_kv_turns", "swa_window", "l2_model", "l2_base_url", "l2_format",
            "l2_compact_thought", "sglang_constrained", "sglang_coord_space",
            "sglang_max_tokens", "stt_base_url", "stt_api_key", "stt_model", "stt_device",
        )
        if (any(getattr(args, name, None) for name in incompatible)
                or requested_format
                or getattr(args, "kv_mode", None) not in {None, "auto"}
                or getattr(args, "stt_backend", None) not in {None, "off"}):
            print("error: qwen4 uses an OpenAI-compatible local Qwen4 server (SGLang 1.0.1), "
                  "canonical v2 output and separate ASR. Check the gateway options.", file=sys.stderr)
            return 2
    if settings.provider == "qwen-stream" and not settings.effective_model:
        print("error: supply --model with a local Qwen3.5 checkpoint directory", file=sys.stderr)
        return 2
    if settings.provider != "qwen-stream" and getattr(args, "allowed_actions", None):
        print("error: --allowed-actions only applies to --provider qwen-stream", file=sys.stderr)
        return 2

    adapter_opts = GatewayAdapterOptions(
        adapter=args.adapter.strip() if getattr(args, "adapter", None) is not None else None,
        load_4bit=False if getattr(args, "no_4bit", False) else None,
        compact=True if getattr(args, "compact", False) else None,
        image_max_pixels=int(args.image_max_pixels) if getattr(args, "image_max_pixels", None) else None,
        kv_mode=args.kv_mode if getattr(args, "kv_mode", None) and not (visual_holo or visual_holo4 or visual_qwen4) else None,
        max_kv_turns=int(args.max_kv_turns) if getattr(args, "max_kv_turns", None) else None,
        swa_window=int(args.swa_window) if getattr(args, "swa_window", None) else None,
        allowed_actions=str(args.allowed_actions) if getattr(args, "allowed_actions", None) is not None else None,
        sglang_constrained=True if getattr(args, "sglang_constrained", False) else None,
        sglang_coord_space=args.sglang_coord_space if getattr(args, "sglang_coord_space", None) else None,
        sglang_max_tokens=int(args.sglang_max_tokens) if getattr(args, "sglang_max_tokens", None) else None,
    )

    try:
        registry = (
            AdapterRegistry()
            if speech_only
            else build_default_registry(settings, sglang_format=sglang_format, options=adapter_opts)
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if getattr(args, "preload", False):
        for adapter in registry.adapters:
            loader = getattr(adapter, "preload", None)
            if callable(loader):
                print(f"Preparing adapter '{adapter.route}'...", flush=True)
                try:
                    await asyncio.to_thread(loader)
                except ValueError as exc:
                    print(f"error: {exc}", file=sys.stderr)
                    return 2

    raw_token = (getattr(args, "token", None) or os.environ.get("OPENSKYDIVE_GATEWAY_TOKEN") or "").strip()
    tokens = {raw_token} if raw_token else set()
    visual_local = visual_holo or visual_holo4 or visual_qwen4
    stt_backend = "off" if visual_local or getattr(args, "no_stt", False) else (
        getattr(args, "stt_backend", None) or os.environ.get("OPENSKYDIVE_GATEWAY_STT_BACKEND") or "auto"
    )
    if speech_only:
        # A standalone local recognizer must never inherit a remote fallback.
        stt_backend = getattr(args, "stt_backend", None) or "sensevoice"
        if (stt_backend not in {"sensevoice", "sherpa", "paraformer", "whisper"}
                or args.no_stt or args.stt_base_url or args.demo or getattr(args, "provider", None)):
            print("error: --stt-only requires a local STT backend and no planner.", file=sys.stderr)
            return 2
    stt = GatewaySTT(
        backend=stt_backend,
        model=(getattr(args, "stt_model", None) or os.environ.get("OPENSKYDIVE_GATEWAY_STT_MODEL") or "small"),
        device=(getattr(args, "stt_device", None) or os.environ.get("OPENSKYDIVE_GATEWAY_STT_DEVICE") or "cpu"),
        base_url="" if speech_only or visual_local else (getattr(args, "stt_base_url", None) or os.environ.get("OPENSKYDIVE_GATEWAY_STT_URL") or ""),
        api_key="" if speech_only or visual_local else (getattr(args, "stt_api_key", None) or os.environ.get("OPENSKYDIVE_GATEWAY_STT_KEY") or ""),
    )
    if not stt.available and stt_backend not in {"auto", "off"}:
        print(f"error: STT backend '{stt_backend}' unavailable. Install openskydive[asr] or faster-whisper.", file=sys.stderr)
        return 2
    if getattr(args, "preload", False) and stt.mode in {"sensevoice", "paraformer", "local"}:
        print(f"Preloading gateway STT ({stt.backend_name})...", flush=True)
        await asyncio.to_thread(stt.preload)
    loopback = args.host in {"127.0.0.1", "localhost", "::1"}
    if not loopback and not tokens and os.environ.get("OPENSKYDIVE_GATEWAY_ALLOW_UNAUTHENTICATED") != "1":
        print(
            f"error: refusing to bind unauthenticated gateway to {args.host}. "
            "Pass --token or set OPENSKYDIVE_GATEWAY_ALLOW_UNAUTHENTICATED=1.",
            file=sys.stderr,
        )
        return 2
    app = create_gateway_app(settings, registry=registry, auth_tokens=tokens, stt=stt,
                             max_sessions=args.max_sessions, max_audio_requests=args.max_audio_requests,
                             max_sessions_per_connection=getattr(args, "max_sessions_per_connection", None))
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, args.host, args.port)
    try:
        await site.start()
    except OSError as exc:
        print(f"error: could not bind {args.host}:{args.port}: {exc}", file=sys.stderr)
        await runner.cleanup()
        return 2
    base = f"{_connectable_host(args.host)}:{args.port}/gateway/v1"
    if speech_only:
        print(f"OpenSkydive local ASR {__version__} listening on http://{base}/audio/transcriptions")
        if stt.supports_streaming:
            print(f"  streaming       : ws://{base}/audio/stream")
    else:
        print(f"OpenSkydive Gateway {__version__} listening on ws://{base}/ws")
        print(f"  backend route   : {settings.provider} ({settings.effective_model})")
    if visual_holo:
        print(f"  visual stream   : {settings.effective_base_url}, image prefix warmup, separate ASR")
    elif visual_holo4:
        adapter = registry.adapters[0]
        print(f"  holo4           : {settings.effective_base_url}, {adapter.model}, "
              f"format={adapter.output_format}, max_actions={adapter.max_actions}, "
              f"visual_budget={adapter.max_pixels}px/{adapter.max_width}w, "
              f"confidence={adapter.confidence}, separate ASR")
    elif visual_qwen4:
        adapter = registry.adapters[0]
        print(f"  qwen4           : {settings.effective_base_url}, {adapter.model}, "
              f"format={adapter.output_format}, max_actions={adapter.max_actions}, "
              f"visual_budget={adapter.max_pixels}px/{adapter.max_width}w, "
              f"thinking={adapter.enable_thinking}, reasoning_effort={adapter.reasoning_effort}, "
              f"confidence={adapter.confidence}, separate ASR")
    elif not speech_only and settings.provider == "qwen-stream":
        adapter = registry.adapters[0]
        print(f"  visual stream   : {adapter.pixels} pixels, cache={adapter.kv_mode}")
        print(f"  action set      : {', '.join(adapter.words)}")
    elif settings.provider == "local-omni":
        adapter = registry.adapters[0]
        runtime = adapter._runtime
        label = "v4-1080 (merged)" if adapter.v4_export else runtime.adapter_id or "none"
        print(f"  omni adapter    : {label} ({'compact' if runtime.compact else 'json'})")
        print(f"  4-bit NF4       : {runtime.load_in_4bit}")
        print(f"  wide decoder    : {runtime.wide_decoder}")
        print(f"  image budget    : {runtime.image_max_pixels} pixels")
        print(f"  kv cache        : {runtime.kv_mode} (max_turns={runtime.max_kv_turns}, tokens={runtime.max_kv_tokens})")
    elif settings.provider == "sglang":
        print(f"  sglang url      : {settings.effective_base_url}")
        print(
            f"  sglang mode     : format={sglang_format}, "
            f"kv={adapter_opts.kv_mode or os.environ.get('OPENSKYDIVE_SGLANG_KV_MODE', 'auto')} "
            f"(max_turns={adapter_opts.max_kv_turns or os.environ.get('OPENSKYDIVE_SGLANG_MAX_TURNS', '4')}), "
            f"constrained={adapter_opts.sglang_constrained if adapter_opts.sglang_constrained is not None else os.environ.get('OPENSKYDIVE_SGLANG_CONSTRAINED', '0') == '1'}, "
            f"coord_space={adapter_opts.sglang_coord_space or os.environ.get('OPENSKYDIVE_SGLANG_COORD_SPACE', 'auto')}, "
            f"json_max_tokens={adapter_opts.sglang_max_tokens or os.environ.get('OPENSKYDIVE_SGLANG_MAX_TOKENS', '128')}"
        )
    if settings.l2_base_url and any("l2" in (a.route or "").lower() for a in registry.adapters):
        print(
            f"  vllm l2 url     : {settings.l2_base_url} "
            f"(model={settings.l2_model or 'local-omni'}, format={settings.l2_format}, audio=native)"
        )
    print(f"  stt             : {stt.backend_name}")
    print(f"  auth            : {'Bearer token required' if tokens else 'open (local dev)'}")
    print("  press Ctrl+C to stop", flush=True)
    try:
        await asyncio.Event().wait()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await runner.cleanup()
    return 0


async def _wait_for_desktop_exit() -> None:
    """On Windows a crashed Electron shell cannot run its normal child cleanup."""
    shell = os.environ.get("OPENSKYDIVE_SHELL_PID", "")
    if sys.platform == "win32" and shell.isdecimal() and 0 < int(shell) < 2**32:
        import _winapi

        try:
            handle = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, int(shell))
        except OSError as exc:
            if exc.winerror == 87:  # The shell exited before the daemon was ready.
                return
        else:
            try:
                while _winapi.WaitForSingleObject(handle, 0) == _winapi.WAIT_TIMEOUT:
                    await asyncio.sleep(0.5)
            finally:
                _winapi.CloseHandle(handle)
            return
    # A standalone or separately managed daemon has no Electron owner.
    await asyncio.Event().wait()


async def _run_daemon(args: argparse.Namespace) -> int:
    from aiohttp import web
    from .server import create_app

    settings = Settings() if args.demo else load_settings()
    if args.demo and not getattr(args, "provider", None):
        settings.provider = "mock"
    if args.demo:
        settings.cursor_speed = 0
    _apply_overrides(settings, args)
    if getattr(args, "l2_model", None):
        settings.l2_model = args.l2_model.strip()
    if getattr(args, "l2_format", None):
        settings.l2_format = args.l2_format.strip()
    if getattr(args, "l2_compact_thought", False):
        settings.l2_compact_thought = True
    settings.normalize()

    embedded = bool(getattr(args, "embedded_gateway", False))
    if embedded and settings.provider == "codex":
        print("Codex CLI is direct only. Omit --embedded-gateway.", file=sys.stderr)
        return 2
    env_gateway = "" if args.provider == "codex" else os.environ.get("OPENSKYDIVE_GATEWAY_URL")
    gw_url = (getattr(args, "gateway_url", "") or env_gateway or "").strip()
    if not gw_url and embedded:
        gw_url = f"ws://{_connectable_host(args.host)}:{args.port}/gateway/v1/ws"
    if gw_url:
        settings.update({"gateway_url": gw_url})
    elif args.demo:
        # In --demo without explicit gateway flags, do not inherit a stale persisted gateway_url.
        settings.gateway_url = ""
    gw_token = (getattr(args, "gateway_token", None) or os.environ.get("OPENSKYDIVE_GATEWAY_TOKEN") or "").strip()
    if gw_token and settings.gateway_url:
        settings.gateway_token = gw_token
    if getattr(args, "record", False):
        settings.record_trajectory = True

    if args.demo and args.vision_only:
        print("Use --virtual --vision-only with a vision model instead of --demo.", file=sys.stderr)
        return 2
    if args.demo:
        settings.vision_only = False
    elif args.vision_only:
        settings.vision_only = True
    mode = "virtual" if args.demo or args.virtual else "real"
    try:
        _client_profile(args, settings)
        settings.normalize()
        runtime = await _runtime_for(args, settings, mode)
    except Exception as exc:
        print(f"Cannot start runtime: {exc}", file=sys.stderr)
        return 2
    mode = runtime.mode
    store = Store(db_path())
    store.mark_stale_running()
    loopback = args.host in {"127.0.0.1", "localhost", "::1"}
    if not loopback:
        print(
            f"warning: binding daemon to {args.host} exposes desktop control to other machines on the network.",
            file=sys.stderr,
        )
    tokens = {settings.gateway_token} if embedded and settings.gateway_token else set()
    app = create_app(
        settings,
        runtime=runtime,
        store=store,
        persist_settings=not args.demo,
        embed_gateway=embedded,
        gateway_auth_tokens=tokens,
    )
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, args.host, args.port)
    try:
        await site.start()
    except OSError as exc:
        print(f"error: could not bind {args.host}:{args.port}: {exc}", file=sys.stderr)
        await runner.cleanup()
        return 2
    url = f"http://{args.host}:{args.port}"
    print(f"OpenSkydive Client Daemon {__version__} ({mode}) listening on {url}")
    print(f"  gateway_url     : {settings.gateway_url or '(direct local provider)'}")
    print(f"  embedded_gateway: {embedded}")
    print(f"  realtime_stream : {settings.realtime}")
    print(f"  auto_overlay    : {settings.auto_overlay}")
    print(f"  recording       : {settings.record_trajectory}")
    print("  press Ctrl+C to stop")
    try:
        await _wait_for_desktop_exit()
    except (KeyboardInterrupt, asyncio.CancelledError):
        pass
    finally:
        await runner.cleanup()
    return 0


def _positive_count(value: str) -> int:
    count = int(value)
    if count <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="openskydive", description="Open-source real-time computer-use agent for your desktop.")
    parser.add_argument("--version", action="version", version=f"openskydive {__version__}")
    sub = parser.add_subparsers(dest="command")

    serve = sub.add_parser("serve", help="Run the local console against your real desktop (default)")
    serve.add_argument("--demo", action="store_true", help="Use the virtual demo desktop + scripted planner")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=9998)
    serve.add_argument("--no-open", action="store_true", help="Do not open the browser")
    _add_common_provider_args(serve)
    _add_client_args(serve)

    demo = sub.add_parser("demo", help="Run the virtual demo desktop (no screen permissions, no API key)")
    demo.add_argument("--host", default="127.0.0.1")
    demo.add_argument("--port", type=int, default=9998)
    demo.add_argument("--no-open", action="store_true")
    _add_common_provider_args(demo)

    run = sub.add_parser("run", help="Run one task headlessly and print the action log")
    run.add_argument("task")
    run.add_argument("--demo", action="store_true", help="Use the virtual demo desktop + scripted planner")
    run.add_argument(
        "--yes", action="store_true",
        help="Auto-approve ordinary virtual prompts or a single local strict-policy check. Deny sensitive requests.",
    )
    run.add_argument("--json", action="store_true", help="Print the session result as JSON")
    _add_common_provider_args(run)
    _add_client_args(run)

    doctor = sub.add_parser("doctor", help="Check platform capabilities, permissions and provider config")
    doctor.add_argument("--demo", action="store_true")

    bench = sub.add_parser("bench", help="Run the virtual-desktop task benchmark and latency report")
    bench.add_argument("--repeat", type=int, default=1)
    bench.add_argument("--json", action="store_true")
    bench.add_argument("--out", help="Write the JSON report to this path")
    bench.add_argument("--provider", choices=["openai", "anthropic", "gemini", "mock"], help="Evaluate a real model provider instead of the scripted planner")
    bench.add_argument("--model")
    bench.add_argument("--base-url")

    gw = sub.add_parser("gateway", help="Run the standalone openskydive.gateway.v1 inference gateway")
    gw.add_argument("--demo", action="store_true", help="Serve the scripted mock adapter (no API key)")
    gw.add_argument("--host", default="127.0.0.1")
    gw.add_argument("--port", type=int, default=8780)
    gw.add_argument("--token", default="", help="Optional Bearer token required by clients")
    gw.add_argument("--max-sessions", type=_positive_count,
                    help="Limit model sessions including startup and disconnected sessions awaiting resume")
    gw.add_argument("--max-sessions-per-connection", type=_positive_count,
                    help="Limit concurrent sessions created on a single WebSocket connection")
    gw.add_argument("--max-audio-requests", type=_positive_count,
                    help="Limit simultaneous speech streams and file transcriptions together")
    gw.add_argument("--adapter", default=None, help="LoRA directory for qwen-stream, or local path / Hub ID for local-omni")
    gw.add_argument("--no-4bit", action="store_true", help="Disable 4-bit NF4 quantization for --provider local-omni")
    gw.add_argument("--compact", action="store_true", help="Force compact DSL output mode for --provider local-omni")
    gw.add_argument("--allowed-actions", help="Limit qwen-stream commands, e.g. Left,Right,Up,Down,Tab,Enter")
    gw.add_argument("--image-max-pixels", type=int, default=None, help="Max encoder pixels (262144, or 2359296 for Omni v4)")
    gw.add_argument(
        "--kv-mode",
        choices=["auto", "stateful", "prefix", "single", "stateless"],
        default=None,
        help="KV mode for local-omni, sglang or qwen-stream. Holo uses server caching (auto or prefix).",
    )
    gw.add_argument("--max-kv-turns", type=int, default=None, help="Max visual turns in session KV/Radix before rebase (default 4)")
    gw.add_argument("--swa-window", type=int, default=None, help="Optional hybrid sliding-window attention size for local-omni")
    gw.add_argument("--sglang-format", choices=["compact", "json", "ui-tars", "holo"], default=None,
                    help="SGLang output format (default: compact). Select holo for a merged local Holo visual policy.")
    gw.add_argument("--sglang-constrained", action="store_true", help="Enable XGrammar regex/json_schema constrained decoding for --provider sglang")
    gw.add_argument(
        "--sglang-coord-space",
        choices=["auto", "norm1000", "pixels"],
        default=None,
        help="Force SGLang coordinate contract (default: auto-detect; Qwen3-VL should be norm1000)",
    )
    gw.add_argument(
        "--sglang-max-tokens",
        type=int,
        default=None,
        help="Max output tokens for SGLang JSON actions (default: 128)",
    )
    gw.add_argument("--l2-base-url", default=None, help="Local vLLM/L2 OpenAI-compatible URL with native audio (e.g. http://127.0.0.1:8000/v1)")
    gw.add_argument("--l2-model", default=None, help="Model name served by --l2-base-url (default: local-omni)")
    gw.add_argument("--l2-format", choices=["compact", "json"], default=None, help="Output format for local vLLM L2 (default: compact)")
    gw.add_argument("--l2-compact-thought", action="store_true", help="Enable short 'think:' line in compact mode (Light CoT)")
    gw.add_argument(
        "--stt-backend",
        choices=["auto", "sensevoice", "paraformer", "sherpa", "whisper", "remote", "off"],
        default=None,
        help="Gateway STT backend (default: auto = SenseVoice-Small + Silero VAD if sherpa-onnx is installed)",
    )
    gw.add_argument("--stt-model", default=None, help="Gateway STT model (default: small for faster-whisper, or whisper-1 for remote)")
    gw.add_argument("--stt-device", default=None, help="Local faster-whisper device: cpu (default, 0 VRAM) or cuda")
    gw.add_argument("--stt-base-url", default=None, help="Optional remote OpenAI-compatible STT base URL for the gateway")
    gw.add_argument("--stt-api-key", default=None, help="Optional API key for --stt-base-url")
    gw.add_argument("--stt-only", action="store_true", help="Serve only local speech recognition (default: SenseVoice)")
    gw.add_argument("--no-stt", action="store_true", help="Disable gateway-side /gateway/v1/audio/transcriptions")
    gw.add_argument("--preload", action="store_true", help="Prepare local models or probe the Holo server before accepting clients")
    _add_common_provider_args(gw, gateway=True)

    daemon = sub.add_parser("daemon", help="Run the decoupled desktop client daemon for the Electron HUD shell")
    daemon.add_argument("--demo", action="store_true", help="Run against the virtual demo desktop")
    daemon.add_argument("--host", default="127.0.0.1")
    daemon.add_argument("--port", type=int, default=9998)
    daemon.add_argument("--gateway-url", default="", help="Inference gateway WSS URL (e.g. ws://127.0.0.1:8780/gateway/v1/ws)")
    daemon.add_argument("--gateway-token", default="", help="Bearer token for the inference gateway")
    daemon.add_argument("--profile", help="Override the saved gateway profile for this run")
    daemon.add_argument("--embedded-gateway", action="store_true", help="Mount a local /gateway/v1/ws on this same port for one-command demos")
    daemon.add_argument("--realtime", action="store_true", help="Enable continuous background frame streaming + realtime audio/interruption mode")
    daemon.add_argument("--record", action="store_true", help="Enable opt-in norm1000 trajectory recording")
    _add_common_provider_args(daemon, gateway=True)
    _add_control_args(daemon)

    version = sub.add_parser("version", help="Print version")
    version.set_defaults(command="version")
    return parser


def main(argv: list[str] | None = None) -> int:
    use_system_roots()  # aiohttp reads the roots when a command first imports it.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # avoid crashes on legacy code pages (e.g. cp1252)
        except Exception:  # noqa: BLE001
            pass
    parser = build_parser()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if not raw_argv:
        raw_argv = ["serve"]
    elif raw_argv[0].startswith("-") and raw_argv[0] not in {"-h", "--help", "--version"}:
        # Allow `openskydive --port 9000` as shorthand for `openskydive serve --port 9000`.
        raw_argv = ["serve", *raw_argv]
    args = parser.parse_args(raw_argv)
    cmd = args.command
    if cmd == "version":
        print(f"openskydive {__version__}")
        return 0
    if cmd == "doctor":
        return _cmd_doctor(args)
    if cmd == "bench":
        return asyncio.run(_run_bench(args))
    if cmd == "run":
        try:
            return asyncio.run(_run_headless(args))
        except KeyboardInterrupt:
            return 130
    if cmd == "gateway":
        try:
            return asyncio.run(_run_gateway(args))
        except KeyboardInterrupt:
            return 130
    if cmd in {"daemon", "serve", "demo"}:
        start_log(default_home())
    if cmd == "daemon":
        try:
            return asyncio.run(_run_daemon(args))
        except KeyboardInterrupt:
            return 130
    if cmd in {"serve", "demo"}:
        if cmd == "demo":
            args.demo = True
        try:
            return asyncio.run(_run_server(args))
        except KeyboardInterrupt:
            return 130
    parser.print_help()
    return 1
