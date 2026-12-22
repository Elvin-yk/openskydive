"""Isolated E2 two-button workload for the real desktop controller."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from time import perf_counter

from PIL import Image, ImageDraw

from benchmarks.continuous_smoke import SIZE, TARGET, scene
from openskydive.actions import Action
from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult, Runtime
from openskydive.config import Settings
from openskydive.store import Store

BUTTONS = {"red": (80, 245, 310, 355), "blue": TARGET}


def ms(start: float) -> float:
    return round(1000 * (perf_counter() - start), 2)


class Panel(Runtime):
    """Accept only pointer input. The app does not know the requested color."""

    mode = "virtual"
    size = SIZE

    def __init__(self):
        self.frame = scene(0)
        self.selected = None
        self.started = 0.0
        self.inputs = []
        self.captures = []

    def start(self, frame: Image.Image) -> None:
        self.frame = frame
        self.started = perf_counter()

    async def capture(self) -> Image.Image:
        start = perf_counter()
        image = self.frame.copy()
        if self.started:
            self.captures.append(ms(start))
        return image

    async def execute(self, action: Action, **kwargs) -> ActionResult:
        before = ms(self.started)
        hit = None
        if action.single_left_click and action.x is not None and action.y is not None:
            point = (action.x, action.y)
            if 0 <= point[0] < SIZE[0] and 0 <= point[1] < SIZE[1]:
                pixel = self.frame.getpixel(point)
                hit = {(255, 0, 0): "red", (0, 0, 255): "blue"}.get(pixel)
        if hit:
            self.selected = hit
            draw = ImageDraw.Draw(self.frame)
            for name, box in BUTTONS.items():
                draw.rounded_rectangle(box, 16, fill=name, outline="black" if name == hit else name, width=9)
        self.inputs.append((before, ms(self.started), hit))
        if not action.single_left_click:
            return ActionResult(False, "Unsupported input", code="invalid_action")
        # A dispatched pointer event is not proof of a button activation.
        return ActionResult()

    def check(self, expected: str) -> dict:
        def marked(name):
            left, top, right, _ = BUTTONS[name]
            return self.frame.getpixel(((left + right) // 2, top + 4)) == (0, 0, 0)

        matched = self.selected == expected and [k for k in BUTTONS if marked(k)] == [expected]
        correct = next((effect for _, effect, color in self.inputs if color == expected), None)
        return {
            "matched": matched,
            "dispatches": len(self.inputs),
            "extra_inputs": len(self.inputs) - int(correct is not None),
            "incorrect_inputs": sum(color != expected for _, _, color in self.inputs),
            "dispatch_ms": self.inputs[0][0] if self.inputs else None,
            "effect_ms": correct,
            "capture_ms": self.captures[0] if self.captures else None,
        }


class Client:
    def __init__(self, url: str, token: str, profile: str):
        settings = Settings(
            gateway_url=url, gateway_profile=profile, gateway_token=token,
            vision_only=True, voice_input="off", local_fast_commands=False, monitor="off",
            temporal_context=False, memory_enabled=False, max_steps=3, step_delay_ms=0,
            policy="balanced", cursor_speed=0, fps=2, stream_actions=False,
        )
        self.panel = Panel()
        self.store = Store(":memory:")
        self.engine = AgentEngine(settings, self.panel, self.store, broadcaster=self.collect)
        self.session_id = None
        self.events = {}
        self.errors = []

    async def collect(self, event: dict) -> None:
        kind = event["type"]
        if kind == "gateway_session":
            self.session_id = event["data"]["gateway_session_id"]
        if kind == "error":
            self.errors.append(event["data"].get("code", "error"))
        if self.panel.started:
            self.events.setdefault(kind, ms(self.panel.started))
        if kind in {"confirm_request", "ask"}:
            await self.engine.stop("needs_human")

    async def run(self, color: str, changed: bool) -> dict:
        self.panel.start(scene(1 if changed else 0))
        try:
            result = await asyncio.wait_for(self.engine.run_task(f"Click the {color} button"), timeout=45)
            status = result["status"]
        except asyncio.TimeoutError:
            await self.engine.stop("timeout")
            status = "timeout"
        elapsed = ms(self.panel.started)
        state = self.panel.check(color)
        needs_help = bool({"confirm_request", "ask"}.intersection(self.events))
        passed = (status == "done" and state["matched"] and state["dispatches"] == 1
                  and not self.errors and not needs_help)
        return {
            **state, "color": color, "status": status, "passed": passed, "human": needs_help,
            "false_done": status == "done" and not state["matched"],
            "model_false_done": "model_completion" in self.events and not state["matched"],
            "observation_ms": self.events.get("observation"), "proposal_ms": self.events.get("model_proposal"),
            "elapsed_ms": elapsed, "errors": self.errors,
        }


@asynccontextmanager
async def client(url: str, token: str, profile: str):
    instance = Client(url, token, profile)
    try:
        yield instance
    finally:
        await instance.engine.close()
        instance.panel.close()
        instance.store.close()
