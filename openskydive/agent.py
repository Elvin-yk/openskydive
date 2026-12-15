"""Agent engine: observe -> stream-plan -> safety-review -> act, continuously.

Design highlights
-----------------
* Token streaming with incremental JSON action parsing: complete action objects
  are executed while the model is still generating.
* Two-tier synchronous safety review (fast classifier -> optional reasoning
  monitor) with human confirmation for sensitive actions.
* Mid-task user corrections, ask/user-input pauses, stop + Esc×2, and
  mouse-takeover pause detection for real desktops.
* Everything is persisted as a structured event audit trail; frames/audio are
  never written to disk.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from .actions import Action, ActionError, ParsedPlan, parse_plans
from .backends.base import ActionResult, Runtime
from .config import Settings
from .json_stream import JsonObjectStream
from .monitor import TwoTierSafety
from .providers.base import PlanContext, Provider, ProviderError, Usage
from .providers.factory import create_provider
from .safety import SafetyPolicy, Verdict
from .store import Store

logger = logging.getLogger("openskydive.agent")

Broadcaster = Callable[[dict[str, Any]], Awaitable[None]]

ACTION_SPEED_PRESETS = {"deliberate": 600, "balanced": 1800, "fast": 5000}

_MEMORY_RE = re.compile(r"^(?:remember(?:\s+that)?|请?记住|记一下)\s*[:：,，]?\s*(.+)$", re.I)


@dataclass
class SessionInfo:
    id: str
    task: str
    started_at: float
    source: str = "text"
    status: str = "running"
    step: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    corrections: list[str] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0


def scan_json_objects(buffer: str, start: int = 0) -> tuple[list[str], int]:
    """Incrementally extract complete balanced ``{...}`` objects from *buffer*.

    Returns (objects, next_scan_offset). If an object is still incomplete, scanning
    resumes from its opening brace on the next call.
    """
    scanner = JsonObjectStream()
    objects = scanner.feed(buffer[start:])
    return objects, len(buffer) - scanner.pending_length


class BusyError(RuntimeError):
    pass


class AgentEngine:
    def __init__(
        self,
        settings: Settings,
        runtime: Runtime,
        store: Store,
        *,
        broadcaster: Broadcaster | None = None,
        provider: Provider | None = None,
        monitor_provider: Provider | None = None,
    ) -> None:
        self.settings = settings
        self.runtime = runtime
        self.store = store
        self.broadcaster = broadcaster
        self._provider_override = provider
        self._monitor_override = monitor_provider

        self.session: SessionInfo | None = None
        self.state: str = "idle"
        self.stop_reason: str | None = None
        self._runner: asyncio.Task | None = None
        self._cancel = asyncio.Event()
        self._confirm_future: asyncio.Future | None = None
        self._confirm_id: str | None = None
        self._ask_event = asyncio.Event()
        self._stream_task: asyncio.Task | None = None
        self._provider: Provider | None = None
        self._safety: TwoTierSafety | None = None
        self._current_source = "text"
        self._prev_frame: Any = None
        self._pending_confirm_payload: dict[str, Any] | None = None
        self._last_confirm_id: str | None = None
        # Optional duplex realtime session (see providers/realtime.py); when set,
        # binary microphone frames from the console are forwarded via send_audio().
        self.realtime: Any = None
        # Optional callable returning the latest L1 FrameAnalysis (set by server.py).
        self.stream_provider: Any = None
        self.last_tier: dict[str, Any] | None = None

    # ------------------------------------------------------------------ status
    @property
    def active(self) -> bool:
        return bool(self._runner and not self._runner.done())

    def status(self) -> dict[str, Any]:
        s = self.session
        return {
            "state": self.state,
            "active": self.active,
            "session_id": s.id if s else None,
            "task": s.task if s else None,
            "step": s.step if s else 0,
            "stop_reason": self.stop_reason,
            "runtime": self.runtime.mode,
            "screen": list(self.runtime.size),
            "provider": self._provider.name if self._provider else self.settings.provider,
            "model": self.settings.effective_model,
            "input_tokens": s.input_tokens if s else 0,
            "output_tokens": s.output_tokens if s else 0,
            "budget_tokens": self.settings.budget_tokens,
            "confirmation": self._pending_confirm_payload,
            "tier": self.last_tier,
        }

    # ---------------------------------------------------------------- emitting
    async def _emit(self, type_: str, data: dict[str, Any]) -> dict[str, Any]:
        sid = self.session.id if self.session else ""
        ts = time.time()
        event: dict[str, Any] = {"session_id": sid, "ts": ts, "type": type_, "data": data}
        if sid:
            stored = self.store.add_event(sid, type_, data, ts)
            event["id"] = stored["id"]
        if self.broadcaster is not None:
            try:
                await self.broadcaster(event)
            except Exception:  # noqa: BLE001
                logger.exception("broadcaster failed")
        return event

    # ------------------------------------------------------------------ control
    def start_task(self, task: str, *, source: str = "text") -> str:
        if self.active:
            raise BusyError("A task is already running. Send guidance or stop it first.")
        task = (task or "").strip()
        if not task:
            raise ValueError("Task text is empty.")
        session = SessionInfo(id=uuid.uuid4().hex[:12], task=task, started_at=time.time(), source=source)
        self.session = session
        self._current_source = source
        self.state = "running"
        self.stop_reason = None
        self._cancel = asyncio.Event()
        self._confirm_future = None
        self._confirm_id = None
        self._pending_confirm_payload = None
        self._last_confirm_id = None
        self._ask_event = asyncio.Event()
        self._stream_task = None
        self._prev_frame = None
        self._provider = self._make_provider()
        monitor = self._make_monitor_provider()
        self._safety = TwoTierSafety(
            SafetyPolicy(self.settings.policy),
            monitor_provider=monitor,
            mode=self.settings.monitor if self._provider.name != "mock" else "off",
        )
        self.store.create_session(
            session.id,
            task,
            mode=self.runtime.mode,
            provider=self._provider.name,
            model=self.settings.effective_model,
            started_at=session.started_at,
        )
        self._runner = asyncio.create_task(self._run_session(session), name=f"openskydive-{session.id}")
        return session.id

    async def run_task(self, task: str, *, source: str = "text") -> dict[str, Any]:
        """Start a task and wait for it to finish (used by the CLI/test-suite)."""
        self.start_task(task, source=source)
        assert self._runner is not None
        await self._runner
        assert self.session is not None
        return {
            "session_id": self.session.id,
            "status": self.session.status,
            "stop_reason": self.stop_reason,
            "steps": self.session.step,
            "input_tokens": self.session.input_tokens,
            "output_tokens": self.session.output_tokens,
            "events": self.store.get_events(self.session.id),
        }

    def _make_provider(self) -> Provider:
        if self._provider_override is not None:
            return self._provider_override
        return create_provider(self.settings)

    def _make_monitor_provider(self) -> Provider | None:
        if self.settings.monitor != "auto":
            return None
        if self._monitor_override is not None:
            return self._monitor_override
        if self._provider_override is not None:
            return None
        try:
            provider = create_provider(self.settings)
        except Exception:  # noqa: BLE001
            return None
        return provider

    def _interrupt_turn(self) -> None:
        """Wake a blocked turn without cancelling an input already sent to the OS."""
        if self._confirm_future is not None and not self._confirm_future.done():
            self._confirm_future.set_result(False)
        self._ask_event.set()
        if self._stream_task is not None and not self._stream_task.done():
            self._stream_task.cancel()

    def _interrupted(self, session: SessionInfo, ctx: PlanContext) -> bool:
        # Guidance is append-only for this session. Each turn sees a snapshot.
        return self._cancel.is_set() or len(session.corrections) != len(ctx.corrections)

    async def stop(self, reason: str = "user") -> bool:
        if not self.active:
            return False
        self.stop_reason = reason
        self._cancel.set()
        self._interrupt_turn()
        await self._emit("stop_requested", {"reason": reason})
        assert self._runner is not None
        if asyncio.current_task() is self._runner:
            # stop() called from inside an engine event listener: the runner will
            # notice the cancel flag at its next check; awaiting itself would deadlock.
            return True
        try:
            await self._runner
        except Exception:  # noqa: BLE001
            logger.exception("runner crashed while stopping")
        return True

    async def send_message(self, text: str) -> bool:
        """Mid-task guidance / reply to an ``ask`` action."""
        text = (text or "").strip()
        if not text or not self.active or self.session is None or self._cancel.is_set():
            return False
        # Invalidate the old plan before yielding to any event listener.
        self.session.corrections.append(text)
        self._interrupt_turn()
        await self._emit("user_message", {"text": text, "source": "text"})
        if self.settings.memory_enabled:
            m = _MEMORY_RE.match(text)
            if m:
                content = m.group(1).strip()
                if content:
                    self.store.add_memory(content)
                    await self._emit("memory", {"text": content, "action": "added"})
        return True

    def resolve_confirmation(self, approved: bool, request_id: str | None = None) -> bool:
        if self._confirm_future is None or self._confirm_future.done():
            return False
        if request_id and self._confirm_id and request_id != self._confirm_id:
            return False
        self._confirm_future.set_result(bool(approved))
        return True

    async def close(self) -> None:
        if self.active:
            await self.stop("shutdown")
        if self._provider is not None:
            try:
                await self._provider.aclose()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------- session loop
    async def _run_session(self, session: SessionInfo) -> None:
        try:
            await self._emit(
                "state",
                {
                    "state": "running",
                    "session_id": session.id,
                    "task": session.task,
                    "runtime": self.runtime.mode,
                    "provider": self._provider.name if self._provider else self.settings.provider,
                    "model": self.settings.effective_model,
                    "policy": self.settings.policy,
                },
            )
            await self._emit("task", {"text": session.task, "source": session.source})
            status = await self._loop(session)
            session.status = status
        except asyncio.CancelledError:
            session.status = "stopped"
            self.stop_reason = self.stop_reason or "cancelled"
        except ProviderError as exc:
            session.status = "error"
            await self._emit("error", {"message": str(exc), "hint": exc.hint})
        except Exception as exc:  # noqa: BLE001
            session.status = "error"
            logger.exception("agent session crashed")
            await self._emit("error", {"message": f"Internal error: {type(exc).__name__}: {exc}"})
        finally:
            ended = time.time()
            self.store.update_session(
                session.id,
                status=session.status,
                ended_at=ended,
                step_count=session.step,
                input_tokens=session.input_tokens,
                output_tokens=session.output_tokens,
            )
            if session.status == "stopped":
                await self._emit("stopped", {"reason": self.stop_reason or "user", "session_id": session.id})
            self.state = "idle"
            await self._emit(
                "state",
                {"state": "idle", "session_id": session.id, "status": session.status},
            )
            await self._emit(
                "session_end",
                {
                    "session_id": session.id,
                    "status": session.status,
                    "stop_reason": self.stop_reason,
                    "steps": session.step,
                    "input_tokens": session.input_tokens,
                    "output_tokens": session.output_tokens,
                },
            )
            if self._provider is not None and self._provider_override is None:
                try:
                    await self._provider.aclose()
                except Exception:  # noqa: BLE001
                    pass

    async def _loop(self, session: SessionInfo) -> str:
        assert self._provider is not None
        provider = self._provider
        while True:
            if self._cancel.is_set():
                return "stopped"
            if session.step >= self.settings.max_steps:
                await self._emit(
                    "error",
                    {
                        "message": f"Reached the maximum of {self.settings.max_steps} steps.",
                        "hint": "Raise 'Max steps' in Settings if this task legitimately needs more actions.",
                    },
                )
                return "error"
            frame = await self.runtime.capture()
            prev_screen = self._prev_frame if self.settings.temporal_context else None
            self._prev_frame = frame
            meta = dict(self.runtime.metadata())
            meta.setdefault("mode", self.runtime.mode)
            if "targets" in meta:
                meta["virtual_state"] = {k: v for k, v in meta.items() if k not in {"targets", "mode"}}
            # Attach the latest L1 streaming analysis (diff/keyframe/UI-ready + watcher decision).
            if callable(self.stream_provider):
                try:
                    analysis = self.stream_provider()
                    if analysis is not None:
                        meta["stream"] = analysis.to_dict()
                except Exception:  # noqa: BLE001
                    pass
            speed_name = self._speed_name()
            ctx = PlanContext(
                task=session.task,
                step=session.step + 1,
                screen=frame,
                screen_size=self.runtime.size,
                history=list(session.history),
                corrections=list(session.corrections),
                instructions=self.settings.custom_instructions,
                memories=self.store.list_memories_text() if self.settings.memory_enabled else [],
                metadata=meta,
                action_speed=speed_name,
                prev_screen=prev_screen,
            )
            await self._emit(
                "observation",
                {
                    "step": session.step + 1,
                    "screen": list(self.runtime.size),
                    "mode": self.runtime.mode,
                    "active_app": meta.get("active_app"),
                },
            )
            policy = getattr(provider, "policy", None)
            tier_info = None
            if policy is not None and hasattr(provider, "choose_tier"):
                try:
                    tier_info = policy.route(
                        ctx,
                        l2_available=bool(getattr(provider, "l2", None)),
                        failures=int(getattr(provider, "failures", 0)),
                    )
                    self.last_tier = tier_info
                    await self._emit("tier", tier_info)
                except Exception:  # noqa: BLE001
                    tier_info = None
            if self._interrupted(session, ctx):
                continue
            try:
                outcome = await self._consume_model_turn(session, ctx, provider)
            except ActionError as exc:
                # A single malformed object shouldn't kill the run if the stream is otherwise valid.
                await self._emit("error", {"message": f"Could not parse the model action: {exc}", "hint": "Retry or use a stronger vision model."})
                return "error"
            if outcome == "replan":
                # Early exit can skip the stream's end marker. Account for any
                # usage the provider already reported before starting a new turn.
                await self._apply_usage(session, provider.last_usage)
                provider.last_usage = Usage()
                if await self._budget_reached(session):
                    return "stopped"
            actual = getattr(provider, "last_decision", None)
            if tier_info is not None and isinstance(actual, dict):
                if actual.get("fallback") or actual.get("used_tier") != tier_info.get("tier"):
                    self.last_tier = actual
                    await self._emit("tier_result", actual)
            if outcome in {"done", "stopped", "error"}:
                return outcome
            # "continue"/"replan": run another model turn.

    def _speed_name(self) -> str:
        for name, px in ACTION_SPEED_PRESETS.items():
            if abs(self.settings.cursor_speed - px) <= 150:
                return name
        return "balanced"

    # -------------------------------------------------------------- model turn
    async def _consume_model_turn(self, session: SessionInfo, ctx: PlanContext, provider: Provider) -> str:
        if not self.settings.stream_actions or not getattr(provider, "streaming", True):
            chunks: list[str] = []

            async def collect() -> None:
                async for chunk in provider.stream_raw(ctx):
                    if self._cancel.is_set():
                        return
                    chunks.append(chunk)

            collector = asyncio.create_task(collect(), name="openskydive-stream")
            self._stream_task = collector
            try:
                await collector
            except asyncio.CancelledError:
                if self._interrupted(session, ctx):
                    return "replan"
                raise
            except ProviderError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise ProviderError(f"Model stream failed: {type(exc).__name__}: {exc}") from exc
            finally:
                if self._stream_task is collector:
                    self._stream_task = None
            if self._interrupted(session, ctx):
                return "replan"
            raw = "".join(chunks)
            objects, _ = scan_json_objects(raw, 0)
            await self._apply_usage(session, provider.last_usage)
            provider.last_usage = Usage()
            if await self._budget_reached(session):
                return "stopped"
            if not objects:
                raise ProviderError(
                    f"The model did not return a JSON action (got {raw[:160]!r}).",
                    hint="Ask the model to answer with JSON only, or try a stronger model.",
                )
            for obj_text in objects:
                for p in self._parse_objects(obj_text, ctx):
                    outcome = await self._handle_plan(session, ctx, p)
                    if outcome in {"done", "stopped", "replan"}:
                        return outcome
            return "continue"

        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        async def produce() -> None:
            try:
                async for chunk in provider.stream_raw(ctx):
                    if self._cancel.is_set():
                        break
                    await queue.put(("chunk", chunk))
                await queue.put(("end", None))
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                await queue.put(("error", exc))

        def wake_on_cancel(task: asyncio.Task) -> None:
            # Also runs when cancelled before produce() starts.
            if task.cancelled():
                queue.put_nowait(("cancelled", None))

        producer = asyncio.create_task(produce(), name="openskydive-stream")
        producer.add_done_callback(wake_on_cancel)
        self._stream_task = producer
        scanner = JsonObjectStream()
        preview = ""
        parse_errors: list[str] = []
        got_any_chunk = False
        had_valid = False
        baseline: tuple[int, int] | None = None
        if self.settings.takeover_guard and self.runtime.mode == "real":
            try:
                baseline = self.runtime.cursor_pos()
            except Exception:  # noqa: BLE001
                baseline = None
        try:
            while True:
                if self._interrupted(session, ctx):
                    return "replan"
                # Mouse-takeover pause while waiting for the first model tokens.
                if not got_any_chunk and baseline is not None:
                    try:
                        pos = self.runtime.cursor_pos()
                    except Exception:  # noqa: BLE001
                        pos = None
                    if pos is not None and (abs(pos[0] - baseline[0]) > 16 or abs(pos[1] - baseline[1]) > 16):
                        # A response to the pre-takeover screenshot is stale,
                        # even if tokens arrive while the user is moving.
                        producer.cancel()
                        await self._wait_for_mouse_idle(session, pos)
                        return "replan"
                    try:
                        kind, payload = await asyncio.wait_for(queue.get(), timeout=0.05)
                    except asyncio.TimeoutError:
                        continue
                else:
                    kind, payload = await queue.get()
                if self._interrupted(session, ctx):
                    return "replan"
                if kind == "cancelled":
                    return "stopped"
                if kind == "error":
                    if isinstance(payload, ProviderError):
                        raise payload
                    raise ProviderError(f"Model stream failed: {type(payload).__name__}: {payload}")
                if kind == "end":
                    await self._apply_usage(session, provider.last_usage)
                    provider.last_usage = Usage()
                    if await self._budget_reached(session):
                        return "stopped"
                    if not had_valid:
                        if parse_errors:
                            raise ProviderError(
                                f"Model returned invalid JSON action(s): {'; '.join(parse_errors[-2:])}",
                                hint="Retry or use a stronger vision model.",
                            )
                        raise ProviderError(
                            f"The model did not return a JSON action (got {preview!r}).",
                            hint="Retry or use a stronger vision model.",
                        )
                    return "continue"
                # kind == "chunk"
                got_any_chunk = True
                chunk = str(payload)
                if len(preview) < 160:
                    preview += chunk[: 160 - len(preview)]
                for obj_text in scanner.feed(chunk):
                    for p in self._parse_objects(obj_text, ctx, parse_errors):
                        had_valid = True
                        outcome = await self._handle_plan(session, ctx, p)
                        if outcome in {"done", "stopped", "replan"}:
                            return outcome
        finally:
            if self._stream_task is producer:
                self._stream_task = None
            if not producer.done():
                producer.cancel()
            try:
                await producer
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

    def _parse_objects(self, obj_text: str, ctx: PlanContext, errors: list[str] | None = None) -> list[ParsedPlan]:
        try:
            return parse_plans(obj_text, *ctx.screen_size)
        except ActionError as exc:
            if errors is not None:
                errors.append(str(exc))
                return []
            raise

    async def _apply_usage(self, session: SessionInfo, usage: Usage | None) -> None:
        if usage is None or (
            usage.input_tokens == 0 and usage.output_tokens == 0 and usage.total_tokens == 0
        ):
            return
        session.input_tokens += usage.input_tokens
        session.output_tokens += usage.output_tokens
        total = session.input_tokens + session.output_tokens
        percent = round(100.0 * total / self.settings.budget_tokens, 1) if self.settings.budget_tokens else 0
        await self._emit(
            "usage",
            {
                "input_tokens": session.input_tokens,
                "output_tokens": session.output_tokens,
                "total_tokens": total,
                "budget_tokens": self.settings.budget_tokens,
                "percent": percent,
            },
        )

    async def _budget_reached(self, session: SessionInfo) -> bool:
        if not self.settings.budget_tokens:
            return False
        total = session.input_tokens + session.output_tokens
        if total < self.settings.budget_tokens:
            return False
        self.stop_reason = "budget"
        await self._emit(
            "usage_limit",
            {
                "message": "Local token budget reached — task stopped.",
                "input_tokens": session.input_tokens,
                "output_tokens": session.output_tokens,
                "budget_tokens": self.settings.budget_tokens,
            },
        )
        return True

    # ------------------------------------------------------------- action loop
    async def _handle_plan(self, session: SessionInfo, ctx: PlanContext, plan: ParsedPlan) -> str:
        # A single chunk may contain multiple plans. The outer loop enforces
        # stop and step limits before taking another screenshot.
        if self._interrupted(session, ctx) or session.step >= self.settings.max_steps:
            return "replan"
        action = plan.action
        session.step += 1
        step_no = session.step
        if plan.thought:
            await self._emit("thought", {"step": step_no, "text": plan.thought})
        if plan.message:
            await self._emit("message", {"step": step_no, "text": plan.message})
        if self._interrupted(session, ctx):
            return "replan"

        if action.type == "done":
            summary = action.text or plan.message or "Task complete."
            # Apply any usage reported with this final model turn before closing,
            # so token accounting and the local budget guard see the last turn too.
            if self._provider is not None and self._provider.last_usage:
                await self._apply_usage(session, self._provider.last_usage)
                self._provider.last_usage = Usage()
            if await self._budget_reached(session):
                return "stopped"
            if self._interrupted(session, ctx):
                return "replan"
            session.history.append(
                {"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": True, "detail": summary}
            )
            await self._emit("action", {"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": True, "detail": summary, "thought": plan.thought, "message": plan.message})
            if self._interrupted(session, ctx):
                return "replan"
            await self._emit("done", {"step": step_no, "session_id": session.id, "text": summary})
            return "done"

        if action.type == "ask":
            question = action.text or "The agent needs more information to continue."
            session.history.append({"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": True, "detail": "Waiting for user reply."})
            self.state = "waiting_user"
            self._ask_event.clear()
            await self._emit("state", {"state": "waiting_user", "session_id": session.id})
            await self._emit("ask", {"step": step_no, "text": question})
            if not await self._wait_for_user_input(session):
                return "stopped"
            return "replan"

        if action.type == "noop":
            session.history.append({"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": True, "detail": action.text or "noop"})
            await self._emit("action", {"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": True, "detail": action.text or "No-op", "thought": plan.thought, "message": plan.message})
            return "continue"

        # ---- Safety review ------------------------------------------------
        point_ctx = None
        if action.x is not None and action.y is not None:
            try:
                point_ctx = self.runtime.describe_point(action.x, action.y)
            except Exception:  # noqa: BLE001
                point_ctx = None
        assert self._safety is not None
        active_window = None
        try:
            active_window = self.runtime.metadata().get("active_window")
        except Exception:  # noqa: BLE001
            active_window = None
        verdict, trace = await self._safety.assess(
            action,
            task=session.task,
            point_context=point_ctx,
            screen_size=self.runtime.size,
            recent_history=session.history[-6:],
            active_window=active_window,
        )
        await self._emit(
            "safety",
            {
                "step": step_no,
                "action": action.to_dict(),
                "describe": action.describe(),
                "decision": verdict.decision,
                "category": verdict.category,
                "reason": verdict.reason,
                "tiers": trace,
            },
        )
        if self._interrupted(session, ctx):
            return "replan"
        if verdict.decision == "block":
            detail = f"Blocked by the safety layer: {verdict.reason}"
            session.history.append({"step": step_no, "kind": "denied", "action": action.to_dict(), "describe": action.describe(), "ok": False, "detail": detail})
            await self._emit("action", {"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": False, "blocked": True, "detail": detail, "thought": plan.thought, "message": plan.message})
            return "replan"

        if verdict.decision == "confirm":
            approved = await self._ask_confirmation(session, step_no, action, verdict, plan, trace)
            if approved is None:
                return "stopped"
            await self._emit(
                "confirm_result",
                {"step": step_no, "request_id": self._last_confirm_id, "approved": approved,
                 "superseded": self._interrupted(session, ctx), "action": action.to_dict(), "describe": action.describe()},
            )
            if self._interrupted(session, ctx):
                return "replan"
            if not approved:
                detail = "User denied this action."
                session.history.append({"step": step_no, "kind": "denied", "action": action.to_dict(), "describe": action.describe(), "ok": False, "detail": detail})
                await self._emit("action", {"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": False, "denied": True, "detail": detail, "thought": plan.thought, "message": plan.message})
                return "replan"

        # ---- Execute ------------------------------------------------------
        started = time.perf_counter()
        if action.type == "wait":
            cancelled = await self.runtime.sleep_interruptible(action.duration_ms or 500, lambda: self._interrupted(session, ctx))
            result = ActionResult(ok=not cancelled, detail="Waited." if not cancelled else "Interrupted while waiting.", cancelled=cancelled)
        else:
            try:
                result = await self.runtime.execute(
                    action,
                    cursor_speed=self.settings.cursor_speed,
                    annotate_ttl_ms=self.settings.annotate_ttl_ms,
                )
            except Exception as exc:  # noqa: BLE001
                result = ActionResult(False, f"{type(exc).__name__}: {exc}")
        latency_ms = round((time.perf_counter() - started) * 1000, 1)

        session.history.append({"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": result.ok, "detail": result.detail})
        await self._emit(
            "action",
            {
                "step": step_no,
                "action": action.to_dict(),
                "describe": action.describe(),
                "ok": result.ok,
                "detail": result.detail,
                "latency_ms": latency_ms,
                "thought": plan.thought,
                "message": plan.message,
            },
        )
        self.store.update_session(session.id, step_count=session.step, input_tokens=session.input_tokens, output_tokens=session.output_tokens)
        if action.type == "annotate" and result.ok:
            ttl = action.ttl_ms or self.settings.annotate_ttl_ms
            annotation = action.to_dict()
            annotation["ttl_ms"] = ttl
            await self._emit("annotation", {"step": step_no, "annotation": annotation, "expires_at": time.time() + ttl / 1000.0})

        if self._cancel.is_set():
            return "stopped"
        if self._interrupted(session, ctx):
            return "replan"
        if result.cancelled:
            return "stopped"
        if self.settings.step_delay_ms > 0:
            if await self.runtime.sleep_interruptible(self.settings.step_delay_ms, lambda: self._interrupted(session, ctx)):
                return "replan"
        return "continue"

    async def _ask_confirmation(
        self,
        session: SessionInfo,
        step_no: int,
        action: Action,
        verdict: Verdict,
        plan: ParsedPlan,
        trace: list[dict[str, Any]],
    ) -> bool | None:
        request_id = uuid.uuid4().hex[:8]
        self._confirm_id = request_id
        self._last_confirm_id = request_id
        self._confirm_future = asyncio.get_running_loop().create_future()
        self.state = "waiting_confirmation"
        await self._emit(
            "state",
            {"state": "waiting_confirmation", "session_id": session.id, "reason": verdict.reason},
        )
        confirm_payload = {
            "request_id": request_id,
            "step": step_no,
            "action": action.to_dict(),
            "describe": action.describe(),
            "decision": verdict.decision,
            "category": verdict.category,
            "reason": verdict.reason,
            "thought": plan.thought,
            "message": plan.message,
            "tiers": trace,
        }
        try:
            if not self._confirm_future.done():
                self._pending_confirm_payload = confirm_payload
                await self._emit("confirm_request", confirm_payload)
            approved = await self._confirm_future
        finally:
            self._confirm_future = None
            self._confirm_id = None
            self._pending_confirm_payload = None
        if self._cancel.is_set():
            return None
        self.state = "running"
        await self._emit("state", {"state": "running", "session_id": session.id, "reason": "confirmation_resolved"})
        return bool(approved)

    async def _wait_for_mouse_idle(self, session: SessionInfo, pos: tuple[int, int]) -> None:
        self.state = "paused"
        await self._emit("state", {"state": "paused", "reason": "mouse_takeover", "session_id": session.id})
        settled_since = time.monotonic()
        while not self._cancel.is_set():
            await asyncio.sleep(0.05)
            try:
                current = self.runtime.cursor_pos()
            except Exception:  # noqa: BLE001
                current = None
            if current is not None and (abs(current[0] - pos[0]) > 3 or abs(current[1] - pos[1]) > 3):
                pos = current
                settled_since = time.monotonic()
            if time.monotonic() - settled_since >= 0.7 and not self._cancel.is_set():
                self.state = "running"
                await self._emit("state", {"state": "running", "reason": "user_idle", "session_id": session.id})
                return

    async def _wait_for_user_input(self, session: SessionInfo) -> bool:
        await self._ask_event.wait()
        if self._cancel.is_set():
            return False
        self._ask_event.clear()
        self.state = "running"
        await self._emit("state", {"state": "running", "session_id": session.id, "reason": "user_replied"})
        return True
