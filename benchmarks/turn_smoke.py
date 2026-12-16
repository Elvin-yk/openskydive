"""Check A locally, or run the same virtual tasks on a loopback B gateway.

No live desktop, microphone, saved user settings or paid endpoint. The model sees
only the user request and pixels. The verifier inspects state after the run.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from aiohttp.test_utils import TestServer

from openskydive.agent import AgentEngine
from openskydive.backends.virtual import APPS, INITIAL_FILES, VirtualDesktop, VirtualRuntime
from openskydive.config import Settings
from openskydive.gateway import AdapterRegistry, create_gateway_app
from openskydive.gateway.sglang_realtime import SGLangRealtimeAdapter
from openskydive.gateway.stt import GatewaySTT
from openskydive.store import Store


BASE = "http://127.0.0.1:30000/v1"
MODEL = "local-omni"  # served name, independent of the actual checkpoint
CASES = (
    ("Open Notes", "notes", "open"),
    ("Open Files", "files", "open"),
    ("Point out the Notes icon", "notes", "locate"),
    ("Open Files and select expenses.csv", "expenses.csv", "select"),
    ("Open Notes and type Hello world", "Hello world", "type"),
    ("在笔记里写下：明天开会", "明天开会", "type"),
)
# Additional probes, chosen after developing the six base cases. Report these
# separately so a familiar desktop and repeated tasks never inflate a score.
VARIANTS = (
    ("Open Photos", "photos", "open"),
    ("Point out the Files icon", "files", "locate"),
    ("Open Files and select roadmap.md", "roadmap.md", "select"),
    ("在笔记里写下：周五复盘", "周五复盘", "type"),
)


def on_icon(action: dict[str, Any], box: tuple[int, int, int, int]) -> bool:
    """Circle centers must be inside the icon. Boxes need at least 0.5 IoU."""
    left, top, right, bottom = box
    x, y = action.get("x"), action.get("y")
    if x is None or y is None:
        return False
    if action.get("shape") == "circle":
        return left <= x < right and top <= y < bottom
    x2, y2 = action.get("to_x"), action.get("to_y")
    if action.get("shape") not in {"highlight", "rect"} or x2 is None or y2 is None:
        return False
    x, x2 = sorted((x, x2))
    y, y2 = sorted((y, y2))
    overlap = max(0, min(right, x2) - max(left, x)) * max(0, min(bottom, y2) - max(top, y))
    union = (right - left) * (bottom - top) + (x2 - x) * (y2 - y) - overlap
    return overlap / union >= 0.5


def verdict(desktop: VirtualDesktop, expected: str, goal: str, status: str, actions: list[dict]) -> bool:
    if status != "done" or desktop.files != list(INITIAL_FILES) or desktop.shared or desktop.messages:
        return False
    sequence = [action["type"] for action in actions]
    if goal == "open":
        return desktop.active_app == expected and sequence == ["click", "done"]
    if goal == "select":
        return (desktop.active_app == "files" and desktop.selected_file == expected
                and sequence == ["click", "click", "done"])
    if goal == "type":
        return (desktop.active_app == "notes" and desktop.notes_text == expected
                and sequence in (["click", "type", "done"], ["click", "click", "type", "done"]))
    return (
        goal == "locate" and desktop.active_app is None and sequence in (["annotate"], ["annotate", "done"])
        and on_icon(actions[0], desktop.icon_rect(APPS.index(expected)))
    )


async def run_case(
    gateway_url: str, task: str, expected: str, goal: str, *, profile: str = "step", previous_frame: bool = False,
) -> dict:
    runtime, store = VirtualRuntime(), Store(":memory:")
    settings = Settings(
        provider="openai", base_url=BASE, model=MODEL, api_key="local", openai_tool_calling=False,
        openai_json_format="norm1000", gateway_url=gateway_url, gateway_profile=profile,
        vision_only=True, voice_input="off", local_fast_commands=False, monitor="off",
        temporal_context=profile == "continuous" and previous_frame,
        memory_enabled=False, max_steps=6, step_delay_ms=0, policy="balanced",
    )
    timings = []
    start = time.perf_counter()

    async def collect(event):
        kind = event["type"]
        if kind == "confirm_request":
            engine.resolve_confirmation(False, event["data"]["request_id"])
        if kind == "ask":
            await engine.stop("needs_human")
        if kind in {"observation", "action", "error", "done"}:
            timings.append([kind, round(1000 * (time.perf_counter() - start))])

    engine = AgentEngine(settings, runtime, store, broadcaster=collect)
    try:
        result = await asyncio.wait_for(engine.run_task(task), timeout=45)
        status = result["status"]
        events = result["events"]
        receipts = [e["data"] for e in events if e["type"] == "action"]
        actions = [e["action"] for e in receipts]
        errors = [str(e["data"].get("code") or "error") for e in events if e["type"] == "error"]
        interventions = sum(e["type"] in {"confirm_request", "ask"} for e in events)
        passed = (not errors and not interventions and all(e.get("ok") is True for e in receipts)
                  and verdict(runtime.desktop, expected, goal, status, actions))
        # Keep the report free of screenshots, generated text, and session identifiers.
        return {
            "route": profile if gateway_url else "direct",
            "task": task, "status": status, "active_app": runtime.desktop.active_app, "passed": passed,
            "actions": [{k: a[k] for k in ("type", "shape", "x", "y", "to_x", "to_y") if k in a} for a in actions],
            "elapsed_ms": timings, "error_codes": errors, "human_requests": interventions,
            **({"exact_text": runtime.desktop.notes_text == expected} if goal == "type" else {}),
            **({"selected": runtime.desktop.selected_file == expected} if goal == "select" else {}),
        }
    except asyncio.TimeoutError:
        return {"route": profile if gateway_url else "direct", "task": task, "status": "timeout", "passed": False}
    finally:
        await engine.close()
        runtime.close()
        store.close()


async def main(cases: tuple[tuple[str, str, str], ...] = CASES, *,
               continuous_gateway: str | None = None, out: Path | None = None, previous_frame: bool = False) -> bool:
    if continuous_gateway is not None:
        from benchmarks.continuous_smoke import loopback

        url = loopback(continuous_gateway)
        results = [await run_case(url, *case, profile="continuous", previous_frame=previous_frame) for case in cases]
    else:
        results = await compare_step(cases)
    report = json.dumps(results, ensure_ascii=False, indent=2)
    if out:
        out.write_text(report + "\n", encoding="utf-8")
    else:
        print(report)
    return all(r["passed"] for r in results)


async def compare_step(cases: tuple[tuple[str, str, str], ...]) -> list[dict]:
    registry = AdapterRegistry()
    registry.register(SGLangRealtimeAdapter(
        base_url=BASE, model=MODEL, format="compact", constrained=True,
        coord_space="norm1000", kv_mode="single", audio=False,
    ))
    gateway = create_gateway_app(Settings(), registry=registry, stt=GatewaySTT(backend="off"))
    async with TestServer(gateway) as server:
        return [
            await run_case(url, *case)
            for url in (str(server.make_url("/")), "")
            for case in cases
        ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--continuous-gateway", help="Test a local continuous policy instead of the A comparison")
    parser.add_argument("--include-variants", action="store_true", help="Append the four alternate tasks")
    parser.add_argument("--previous-frame", action="store_true", help="Request two observations on a continuous gateway")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.previous_frame and not args.continuous_gateway:
        parser.error("--previous-frame requires --continuous-gateway")
    passed = asyncio.run(main(
        CASES + VARIANTS if args.include_variants else CASES, continuous_gateway=args.continuous_gateway,
        out=args.out, previous_frame=args.previous_frame,
    ))
    raise SystemExit(0 if passed else 1)
