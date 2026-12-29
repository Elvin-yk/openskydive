"""Run one Realtime-Bench 1.5 episode through the Direct controller. See docs/EVALUATION.md."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
from io import BytesIO
import json
import logging
import re
import time

import aiohttp
from PIL import Image

from openskydive.actions import Action
from openskydive.agent import AgentEngine
from openskydive.backends.base import ActionResult, Runtime
from openskydive.config import Settings, load_settings
from openskydive.protocol.actions_v3 import canonicalize_key_chord
from openskydive.providers.base import (
    DIRECT_FRAME_MAX_WIDTH, ActionEnvelopeError, ProviderError, ReadOnlyViolation, Usage, image_data_url,
)
from openskydive.providers.direct_prompts import progress_check
from openskydive.providers.openai_compat import OpenAICompatProvider
from openskydive.store import Store
from openskydive.websocket import websocket_session

from .realtime_actions import POLICY, ActionCall, action_tools
from .realtime_progress import VisualProgress
from .realtime_strategy import REVIEW, Strategy

VERSION = "0.3.0"  # Tide's HTTP interface in env-1.5
MAX_REQUESTS = 60


def log(event: str, **fields) -> None:
    print(json.dumps({"event": event, **fields}), flush=True)


def flash_settings() -> Settings:
    # Inherit only the key, and only for the same official recipient.
    settings = Settings(
        provider="deepseek", model="deepseek-flash", base_url="https://api.deepseek.com/v1",
        openai_tool_calling=False, openai_json_format="compact",
        voice_input="off", vision_only=True, local_fast_commands=False, memory_enabled=False,
        max_steps=MAX_REQUESTS, step_delay_ms=0, auto_overlay=False, system2_verify_done="always",
    )
    if not settings.effective_api_key:
        saved = load_settings()
        if (saved.provider == "deepseek" and saved.effective_model == settings.model
                and saved.effective_base_url == settings.base_url):
            settings.api_key = saved.api_key
    if not settings.effective_api_key:
        raise ValueError("Set DEEPSEEK_API_KEY or save a matching official Flash key.")
    return settings


class EpisodeFlash(OpenAICompatProvider):
    """Use Direct's configured codec and bound actual posting attempts, including retries."""

    requires_completion_evidence = True
    split_actions = False
    strategy = None

    def __init__(self, settings: Settings, runtime: TideRuntime):
        super().__init__(model=settings.effective_model, base_url=settings.effective_base_url,
                         api_key=settings.effective_api_key, tool_calling=settings.openai_tool_calling,
                         json_format=settings.openai_json_format, reuse_connections=True)
        self.runtime = runtime
        self.requests = 0
        self._pending_payload = None
        self._progress_check = ""
        self.progress = VisualProgress()
        self._fast_reason = ""
        self._last_low = False
        self._restarting = False

    def _pressure(self):
        remaining = self.runtime.remaining_s
        if remaining is not None and self.progress.relative_limit is not None:
            elapsed = max(0, self.runtime.time_limit_s - remaining)
            remaining = min(remaining, self.progress.relative_limit - elapsed)
        return self.progress.pressure(remaining, MAX_REQUESTS - self.requests, self.requests + 1)

    def _should_escalate_thinking(self, ctx):
        enabled = super()._should_escalate_thinking(ctx)
        if not self._direct_compact or not enabled:
            return enabled
        # A conditional sentence alone says nothing about how long the first
        # opportunity will last. Keep its trigger hint even on the fast path.
        self._fast_reason = ("opening" if self._progress_check == "condition" and not ctx.history
                             else self._pressure())
        return not self._fast_reason

    async def review_progress(self, ctx):
        if not self._direct_compact or not ctx.vision_only or self.runtime.ended:
            return False
        self.progress.sync(ctx, self._compact_guidance(ctx))
        if self._pressure() or MAX_REQUESTS - self.requests < 6:
            return False
        trigger = self.progress.checkpoint(ctx, progress_check(ctx))
        if not trigger:
            return False
        self.progress.checkpoints += 1
        await self.verify_completion(ctx, "", trigger=trigger)
        return True

    def _direct_compact_payload(self, ctx, **options):
        self.progress.sync(ctx, self._compact_guidance(ctx))
        self._progress_check = progress_check(ctx)
        self._fast_reason = ""
        self.progress.redirect(ctx, self._progress_check)
        payload, base, committed, mode, cross_task = super()._direct_compact_payload(ctx, **options)
        self._restarting = self.progress.restart_step == ctx.step and ctx.vision_only
        if self._restarting:
            # Stop imitating the repeated proposals. The latest message still
            # includes the task, corrections, receipt and current observation.
            base = base[:1]
            payload["messages"] = [*base, payload["messages"][-1]]
        if note := self.progress.prompt(ctx.step):
            payload["messages"][-1]["content"].append({"type": "text", "text": note})
        self._pending_payload = payload
        self._add_clock(payload["messages"])
        return payload, base, committed, mode, cross_task

    def _tool_payload(self, messages, **options):
        # Let Direct choose thinking per turn. Check the actual payload on every HTTP attempt.
        self._pending_payload = super()._tool_payload(messages, **options)
        return self._pending_payload

    def _headers(self):
        # A compatibility retry can remove effort or switch to plain JSON.
        payload = self._pending_payload
        if self.tool_calling and not (self._tools_supported and payload and payload.get("tools")):
            raise ProviderError("Episode requires tools on every request.")
        if not self.tool_calling and not (self._direct_compact and payload and "tools" not in payload
                                          and "response_format" not in payload):
            raise ProviderError("Episode requires Compact on every request.")
        return self._count_attempt(payload, "tools" if self.tool_calling else "compact")

    def _verification_headers(self, payload):
        # Only the explicit review path can request a non-action JSON object.
        if (payload.get("response_format") != {"type": "json_object"} or "tools" in payload
                or payload.get("stream") is not False or payload.get("reasoning_effort") != "low"):
            raise ProviderError("Unexpected episode review format.")
        return self._count_attempt(payload, "review")

    def _count_attempt(self, payload, output):
        if self.requests >= MAX_REQUESTS or self.runtime.ended:
            raise ProviderError("Episode request budget closed.")
        effort = payload.get("reasoning_effort")
        if not ((payload.get("thinking") == {"type": "disabled"} and effort is None)
                or (payload.get("thinking") == {"type": "enabled"} and effort == "low")):
            raise ProviderError("Unexpected Flash thinking configuration.")
        self.requests += 1
        self._last_low = effort == "low"
        log("request", number=self.requests, tools=output == "tools", thinking=payload["thinking"]["type"],
            output=output, progress_check=self._progress_check if output == "compact" else "",
            fast_reason=self._fast_reason if output == "compact" else "",
            context_restart=output == "compact" and self._restarting,
            strategy=("review" if output == "review" else self.strategy.mode) if self.strategy else "",
            reasoning_effort=effort)
        self.started = time.monotonic()
        return super()._headers()

    async def verify_completion(self, ctx, claimed_summary, **options):
        before = self.requests
        self.last_usage = Usage()
        trigger = options.get("trigger", "done")
        if (self._direct_compact or self.split_actions) and ctx.vision_only:
            # Isolate the reviewer from the actor's claim, prior reasoning and
            # earlier assessments. Only client-selected labels go back.
            self.progress.sync(ctx, self._compact_guidance(ctx))
            current = image_data_url(ctx.screen, max_width=DIRECT_FRAME_MAX_WIDTH, quality=72, subsampling=2)
            frames = [{"type": "image_url", "image_url": {"url": current, "detail": "high"}}]
            prompt = self.progress.review_prompt()
            if self.strategy:
                self.strategy.sync(ctx)
                prompt += REVIEW
                frames = self.strategy.review_frames(frames[0])
            response = await self._request_visual_review({
                "model": self.model, "stream": False, "temperature": 0.1,
                "max_tokens": 2048, "response_format": {"type": "json_object"},
                "thinking": {"type": "enabled"}, "reasoning_effort": "low",
                "messages": [{"role": "user", "content": [
                    {"type": "text", "text": prompt}, *frames,
                ]}],
            })
            data = response[0] if response else None
            if self.strategy and data and data.get("outcome_verified") is not True:
                data = dict(data, task_completed=False)
            passed = self.progress.accept(data, ctx.step)
            if passed is not None and response[0].get("urgent") is True:
                self.progress.urgent_until = self.requests + 5
            self.progress.redirect(ctx, trigger)
            if passed is None:
                result = (True, "verifier_skipped", "")
            else:
                result = (passed, "" if passed else "Incomplete", "")
        else:
            result = await super().verify_completion(ctx, claimed_summary, **options)
        if self.requests > before:
            self._log_response(False)
        completed, reason, _ = result
        verdict = "unknown" if reason == "verifier_skipped" else "confirmed" if completed else "incomplete"
        log("review", trigger=trigger, verdict=verdict, sent=self.requests > before,
            checks=len(self.progress.statuses), met=self.progress.statuses.count("met"),
            focus=self.progress.focus, strategy=self.progress.strategy)
        return result

    async def _read_desktop_response(self, resp, ctx, **options):
        called = None
        try:
            text, tool = await super()._read_desktop_response(resp, ctx, **options)
            called = tool is not None
            return text, tool
        finally:
            self._pending_payload = None
            self._log_response(called)

    def _log_response(self, called):
        usage = self.last_usage
        reported = bool(usage.input_tokens or usage.output_tokens)
        elapsed = time.monotonic() - self.started
        if self._last_low:
            self.progress.record_low(self.requests, elapsed)
        log("response", number=self.requests, tool_call=called,
            ms=round(elapsed * 1000, 1),
            input_tokens=usage.input_tokens if reported else None,
            cached=usage.cached_input_tokens if reported else None,
            output_tokens=usage.output_tokens if reported else None)

    def _validated_desktop_call(self, tool, ctx):
        # Only local validation of a complete call qualifies for reobservation.
        # Transport, service and stream errors must still fail the episode.
        try:
            return super()._validated_desktop_call(tool, ctx)
        except (ActionEnvelopeError, ReadOnlyViolation):
            raise
        except ProviderError as exc:
            raise ActionEnvelopeError("invalid_step") from exc

    def _build_tool_messages(self, ctx):
        messages = super()._build_tool_messages(ctx)
        if not self.split_actions:
            self._add_clock(messages)
        return messages

    def _add_clock(self, messages):
        if self.runtime.remaining_s is not None:
            # The official Flash adapter strips ephemeral text after this turn.
            messages[-1]["content"].append(
                {"type": "text", "text": (
                    f"Time left at capture: {self.runtime.remaining_s:.1f} s. "
                    f"Remaining requests including this one: {MAX_REQUESTS-self.requests}."
                )}
            )


class SplitFlash(EpisodeFlash):
    """Experiment with a native tool per input and Low reasoning across turns."""

    split_actions = True
    _retry_truncated_tool = True

    def __init__(self, settings, runtime, *, strategy=None):
        if not settings.openai_tool_calling or not settings.vision_only:
            raise ValueError("Split actions require vision-only tool calling.")
        super().__init__(settings, runtime)
        self.strategy = strategy
        self._action_tools = action_tools(runtime.size, runtime.allowed)
        self._corrections = ()

    def _new_desktop_call(self, ctx):
        return ActionCall(ctx.pixel_frame, self._action_tools)

    def _build_tool_messages(self, ctx):
        if not ctx.vision_only or ctx.drawing or ctx.pixel_frame != self.runtime.size:
            raise ProviderError("Expected full-size Tide screenshots.")
        if self._corrections != tuple(ctx.corrections):
            self._clear_conversation()
            self._corrections = tuple(ctx.corrections)
        self.progress.sync(ctx, self._corrections)
        pending_call = self._last_tool_call_id
        # Direct binds call IDs to real execution receipts and retains whole
        # turns, including reasoning, within its existing history limits.
        messages = super()._build_tool_messages(ctx)
        messages[0] = {"role": "system", "content": (
            POLICY + " Use exactly one of the supplied tools per screenshot. No preamble or parallel calls. "
            + ctx.instructions
        )}
        lines = [f"Task: {ctx.task}", ctx.pixel_instruction]
        if ctx.corrections:
            lines.extend(["Latest user corrections take priority:", *ctx.corrections])
        if ctx.metadata.get("retry_envelope"):
            lines.append("The last proposal was rejected before execution. Recheck the new image and call one tool.")
        if ctx.metadata.get("show_last_pointer_marker") and ctx.metadata.get("last_pointer_xy"):
            lines.append("The red crosshair marks the previous pointer position.")
        if self.runtime.elapsed_since_input is not None:
            lines.append(f"Time since last input at capture: {self.runtime.elapsed_since_input:.2f} s.")
        if note := self.progress.prompt(ctx.step):
            lines.append(note)
        parts = messages[-1]["content"]
        # Replace the generic desktop/steps instructions, including repair
        # text. Preserve only the screenshot and this observation's clock.
        messages[-1]["content"] = [{"type": "text", "text": "\n".join(lines)},
                                  *(p for p in parts if p["type"] == "image_url")]
        self._add_clock(messages)
        if self.strategy:
            self._action_tools = self.strategy.tools(self.runtime.size, self.runtime.allowed, ctx.task)
            return self.strategy.build(ctx, messages, pending_call)
        return messages

    def _tool_payload(self, messages, **options):
        options["thinking_enabled"] = self.strategy is None or self.strategy.keys is None
        payload = super()._tool_payload(messages, **options)
        payload.update(tools=self._action_tools, max_tokens=2048)
        return payload

    def _headers(self):
        payload = self._pending_payload or {}
        expected = "low" if not self.strategy or self.strategy.keys is None else None
        if payload.get("tools") != self._action_tools or payload.get("reasoning_effort") != expected:
            raise ProviderError("Unexpected split tools or thinking policy.")
        return super()._headers()

    async def _read_desktop_response(self, resp, ctx, **options):
        try:
            text, call = await super()._read_desktop_response(resp, ctx, **options)
        except ActionEnvelopeError:
            raise
        except (aiohttp.ClientError, asyncio.TimeoutError, ProviderError) as exc:
            # Never log exception text, request bodies or fragments from the stream.
            log("response_error", number=self.requests,
                stage="protocol" if isinstance(exc, ProviderError) else "transport")
            raise
        if call is None:
            raise ActionEnvelopeError("missing_action")
        return text, call


def tide_action(action: Action, size: tuple[int, int]) -> dict:
    """Translate one validated, native-pixel action. Never expand a proposal into a macro."""
    def point(x, y):
        if type(x) is not int or type(y) is not int or not (0 <= x < size[0] and 0 <= y < size[1]):
            raise ValueError("Missing or invalid desktop point.")
        return x, y

    kind = action.type
    params = {}
    if kind in {"click", "right_click", "double_click", "move"}:
        params["x"], params["y"] = point(action.x, action.y)
        if kind == "click":
            if action.click_count in (2, 3) and action.button in (None, "left"):
                kind = "double_click" if action.click_count == 2 else "triple_click"
            elif action.click_count not in (None, 1):
                raise ValueError("Unsupported click count.")
            else:
                params["button"] = action.button or "left"
    elif kind == "drag":
        params["x1"], params["y1"] = point(action.x, action.y)
        params["x2"], params["y2"] = point(action.to_x, action.to_y)
        params["button"] = action.button or "left"
    elif kind == "scroll":
        if action.x is not None or action.y is not None:
            params["x"], params["y"] = point(action.x, action.y)
        # Tide's wheel is positive up, OpenSkydive's positive down.
        if action.dx is not None or action.dy is not None:
            if (action.amount is not None or action.axis is not None or action.fingers is not None
                    or not (action.dx or action.dy)):
                raise ValueError("Expected nonzero pixel deltas without notch fields.")

            def notches(px):
                # Use the same quantization as RealRuntime's wheel backend.
                if not px:
                    return 0
                return (1 if px > 0 else -1) * max(1, round(abs(px) / 100))

            params.update(dx=notches(action.dx), dy=-notches(action.dy))
        else:
            if not action.amount or action.fingers not in (None, 2):
                raise ValueError("Only wheel notches are supported.")
            horizontal = action.axis == "horizontal"
            params.update(dx=action.amount if horizontal else 0, dy=0 if horizontal else -action.amount)
    elif kind == "type" and not action.interval_ms:
        params["text"] = action.text
    elif kind == "key":
        params["key"] = canonicalize_key_chord(action.keys)
        if action.hold_ms:
            kind = "hold_key"
            params["duration"] = action.hold_ms / 1000
    else:
        raise ValueError("Unsupported Tide action.")
    return {"type": kind, "parameters": params}


class TideRuntime(Runtime):
    """Tide owns the virtual display, clock, permitted GUI operations and final verdict."""

    mode = "virtual"
    MAX_ACTIONS = 1
    SUPPORTED_ACTIONS = frozenset({
        "click", "right_click", "double_click", "move", "drag", "scroll", "type", "key",
        "wait", "noop", "ask", "done",
    })

    def __init__(self, sheet: dict, call):
        if (sheet["protocol_version"] != VERSION or sheet["rules"] != "turn_based"
                or sheet["clock"] != "wall" or sheet["observation"] != "screenshot"
                or sheet["ended_by"] != "referee" or "max_cost_usd" in sheet or "tempo" in sheet):
            raise ValueError("Expected the default wall-clock screenshot suite.")
        self._size = (sheet["screen"]["width"], sheet["screen"]["height"])
        self.seat = sheet["seat_id"]
        self.allowed = set(sheet["action_types"])
        self.call = call
        self.pending: tuple[str, str] | None = None
        self.ack: str | None = None
        self.decisions: set[str] = set()
        self.time_limit_s = sheet["time_limit_s"]
        self.remaining_s = None
        self.last_input_at = self.elapsed_since_input = None
        self.ended = False
        self.refused = False
        self.engine: AgentEngine | None = None

    @property
    def size(self):
        return self._size

    async def _submit(self, action: dict) -> str:
        if self.ended or self.pending is None:
            return "stale"
        decision, frame = self.pending
        self.pending = None  # even an ambiguous response must never dispatch twice
        action_id = f"osk-{decision}"
        result = await self.call("/act", {
            "seat_id": self.seat, "action_id": action_id, "action": action,
            "basis_frame_id": frame, "decision_id": decision,
        })
        if result["kind"] == "ended":
            self.ended = True
            return "ended"
        if result["kind"] != "turn_settled":
            return "rejected"
        receipt = result["decision"]
        if (receipt["decision_id"] != decision or receipt["reply"] != "accepted"
                or receipt.get("action_id") != action_id):
            return "stale"
        self.ack = decision
        return receipt["execution"]["status"]

    async def capture(self) -> Image.Image:
        # AgentEngine sleeps locally for wait. Settle that decision without a second wait.
        # This also retires an unused frame before format recovery or a correction.
        if self.ended:
            raise asyncio.CancelledError
        if self.pending is not None and await self._submit({"type": "no_action"}) != "none":
            if self.ended:
                raise asyncio.CancelledError
            raise ValueError("Tide did not settle the unused frame.")
        packet = await self.call("/look", {"acknowledge": self.ack} if self.ack is not None else {})
        if packet["kind"] == "ended" or self.ended:
            self.ended = True
            raise asyncio.CancelledError
        if packet["kind"] != "frame" or "page" in packet or packet["decision_id"] in self.decisions:
            raise ValueError("Expected a new screenshot decision.")
        self.decisions.add(packet["decision_id"])
        self.ack = None
        geom, shot = packet["geometry"], packet["screenshot"]
        if (tuple(geom["screen_size"]) != self.size or tuple(geom["image_size"]) != self.size
                or tuple(geom["capture_bbox_screen"]) != (0, 0, *self.size)):
            raise ValueError("Require the full native desktop.")
        raw = base64.b64decode(shot["data"], altchars=b"-_", validate=True)
        if hashlib.sha256(raw).hexdigest() != shot["sha256"]:
            raise ValueError("Screenshot digest mismatch.")
        with Image.open(BytesIO(raw), formats=["PNG", "JPEG"]) as image:
            if image.size != self.size:
                raise ValueError("Screenshot dimensions changed.")
            frame = image.convert("RGB")
        self.pending = (packet["decision_id"], packet["frame_id"])
        self.remaining_s = packet.get("remaining_s")
        if self.last_input_at is not None:
            self.elapsed_since_input = time.monotonic() - self.last_input_at
        for message in packet.get("user_messages", []):
            if not self.engine or not await self.engine.send_message(message["text"]):
                raise ValueError("Could not apply task revision.")
        return frame

    async def execute(self, action: Action, **kwargs) -> ActionResult:
        try:
            request = tide_action(action, self.size)
            if request["type"] not in self.allowed:
                raise ValueError("Action unavailable.")
        except ValueError:
            status = "unsupported"
        else:
            sent = time.monotonic()
            status = await self._submit(request)
            if status == "applied":
                self.last_input_at = sent
        self.refused = status in {"rejected", "unsupported"}
        log("dispatch", action=action.type, status=status)
        return ActionResult(status == "applied", status)


async def play(sheet: dict, call, notices, settings: Settings, *, split_low=False, adaptive=False) -> None:
    runtime = TideRuntime(sheet, call)
    split = split_low or adaptive
    provider = (SplitFlash(settings, runtime, strategy=Strategy(sheet.get("keys")) if adaptive else None)
                if split else EpisodeFlash(settings, runtime))
    store = Store(":memory:")
    inputs = (runtime.allowed & runtime.SUPPORTED_ACTIONS) | {"wait"}
    if "hold_key" in runtime.allowed:
        inputs.add("key")
    settings.custom_instructions = (
        "The virtual desktop runs in real time. Check the current state and any deadline before acting. "
        "Stay inside the task application. In a browser use page content only. Avoid the address bar, "
        "browser controls and shortcuts for zoom, history, reload, tabs or navigation. "
        f"Allowed actions are {', '.join(sorted(inputs))}. Use one per turn. Ignore examples of unavailable actions. "
        "Check each requested outcome on the latest screen before finishing. "
        "For a conditional task, prepare reversible navigation before the trigger. Only commit when it is visible. "
        "Use the on-screen deadline if earlier than the session limit. Keep waits short near an event, "
        "up to 15000 ms only for a distant event. Recheck each result and keep monitoring pending events. "
        "A click or a changing clock alone does not confirm success. If an error persists, change your approach."
    )
    if split:
        settings.custom_instructions = (
            "Avoid zoom, history, reload, address bars, tabs and navigation shortcuts. "
            "Time left describes the outer session. In-app deadlines take priority. "
            "A successful input receipt does not prove the requested outcome."
        )
    if "hold_key" in runtime.allowed:
        settings.custom_instructions += (" For a timed press use press_key with hold_ms." if split else
                                         " For a timed press use key with hold_ms.")
    if sheet.get("keys"):
        settings.custom_instructions += " Available keys: " + ", ".join(sheet["keys"])

    error_code = None

    async def record(event):
        nonlocal observed, error_code
        kind, data = event["type"], event["data"]
        if kind in {"confirm_request", "ask"}:
            await engine.stop(kind)
        elif kind in {"action", "done"}:
            log(kind, action=data.get("action", {}).get("type"), ok=data.get("ok"),
                elapsed_ms=round((time.monotonic() - observed) * 1000, 1),
                execution_ms=data.get("latency_ms", 0))
        elif kind == "observation":
            observed = time.monotonic()
            log(kind, step=data["step"], remaining_s=runtime.remaining_s)
        elif kind in {"model_format", "error", "reobserve"}:
            if kind == "error":
                error_code = data.get("code")
            log(kind, code=data.get("code"), reason=data.get("reason"))

    async def watch():
        try:
            async for message in notices:
                notice = message.json()
                if notice["kind"] == "ended":
                    runtime.ended = True
                    log("referee", cause=notice["cause"])
                    return
            raise RuntimeError("Tide disconnected before the episode ended.")
        finally:
            await engine.stop("episode_ended" if runtime.ended else "disconnected")

    observed = time.monotonic()
    engine = runtime.engine = AgentEngine(settings, runtime, store, provider=provider, broadcaster=record)
    watcher = asyncio.create_task(watch())
    try:
        log("start", size=runtime.size, time_limit_s=sheet["time_limit_s"])
        result = await engine.run_task(sheet["goal"])
        # A terminal input can race the controller's token counter. Use the response rows for usage.
        log("controller", requests=provider.requests, status=result["status"],
            stop_reason=result["stop_reason"], steps=result["steps"])
        # A model format failure or loop guard ends input, not the episode.
        # Keep provider, transport and unexpected controller failures visible to Tide.
        agent_stopped = error_code in {"loop_guard", "invalid_envelope", "premature_done"}
        if (result["status"] == "error" and provider.requests < MAX_REQUESTS
                and not runtime.ended and not runtime.refused and not agent_stopped):
            raise RuntimeError("Agent or provider failure.")
        await watcher
    finally:
        watcher.cancel()
        await asyncio.gather(watcher, return_exceptions=True)
        await engine.close()
        store.close()


async def run(address: str, token: str, *, split_low=False, adaptive=False) -> None:
    if not re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", address):
        raise ValueError("Use Tide's numeric loopback address.")
    settings = flash_settings()
    if split_low or adaptive:
        settings.openai_tool_calling = True
    headers = {"Authorization": f"Bearer {token}", "Realtime-Protocol-Version": VERSION}
    async with websocket_session(timeout=aiohttp.ClientTimeout(total=45)) as session:
        async def call(path, body=None):
            async with session.request("GET" if body is None else "POST", address + path,
                                       json=body, headers=headers, allow_redirects=False) as response:
                if response.status != 200:
                    if path == "/act":
                        log("dispatch_error", http_status=response.status)
                    raise RuntimeError(f"Tide HTTP {response.status}")
                return await response.json()

        sheet = await call("/sheet")
        async with session.ws_connect(address + "/notices", headers=headers) as notices:
            await asyncio.wait_for(play(sheet, call, notices, settings, split_low=split_low, adaptive=adaptive),
                                   sheet["time_limit_s"] + 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True, help="Send episode images to paid DeepSeek Flash.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--split-low", action="store_true", help="Use the experimental split-action Low card.")
    mode.add_argument("--adaptive", action="store_true", help="Use the adaptive split-action benchmark card.")
    parser.add_argument("--env", required=True)
    parser.add_argument("--token", required=True)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)  # keep raw service diagnostics out of Tide's agent.log
    try:
        asyncio.run(run(args.env, args.token, split_low=args.split_low, adaptive=args.adaptive))
    except Exception as exc:
        raise SystemExit(f"Episode failed: {type(exc).__name__}") from None
