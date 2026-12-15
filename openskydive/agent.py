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
from pathlib import Path
from typing import Any, Awaitable, Callable

from .actions import Action, ActionError, ParsedPlan, parse_plan, parse_plans
from .backends.base import ActionResult, Runtime, encode_jpeg
from .client import GatewayClient, GatewayConnectionError, TrajectoryRecorder
from .config import Settings
from .monitor import TwoTierSafety
from .protocol import (
    ProtocolError,
    action_norm1000_to_pixel,
    action_pixel_to_norm1000,
    now_ms,
)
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
    objects: list[str] = []
    i = start
    n = len(buffer)
    while i < n:
        if buffer[i] != "{":
            i += 1
            continue
        depth = 0
        in_str = False
        esc = False
        j = i
        while j < n:
            ch = buffer[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    objects.append(buffer[i : j + 1])
                    i = j + 1
                    break
            j += 1
        else:
            # Incomplete object: wait for more data.
            return objects, i
    return objects, n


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
        gateway_client: GatewayClient | None = None,
        recordings_dir: Path | None = None,
    ) -> None:
        self.settings = settings
        self.runtime = runtime
        self.store = store
        self.broadcaster = broadcaster
        self._provider_override = provider
        self._monitor_override = monitor_provider
        self._gateway_override = gateway_client
        self._recordings_dir = recordings_dir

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
        self._gateway: GatewayClient | None = None
        self._active_turn_id: str | None = None
        self._recorder: TrajectoryRecorder | None = None
        self._last_frame_seq: int | None = None
        self._last_recorded_frame_seq: int | None = None
        self._last_frame_rel: str | None = None
        self._prev_frame_rel: str | None = None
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

    @property
    def using_gateway(self) -> bool:
        if self._provider_override is not None:
            return False
        return bool(self._gateway_override is not None or self.settings.gateway_url.strip())

    def status(self) -> dict[str, Any]:
        s = self.session
        gateway_mode = self.using_gateway
        return {
            "state": self.state,
            "active": self.active,
            "session_id": s.id if s else None,
            "task": s.task if s else None,
            "step": s.step if s else 0,
            "stop_reason": self.stop_reason,
            "runtime": self.runtime.mode,
            "screen": list(self.runtime.size),
            "provider": "gateway" if gateway_mode else (self._provider.name if self._provider else self.settings.provider),
            "model": (self._gateway.route if self._gateway else self.settings.gateway_profile) if gateway_mode else self.settings.effective_model,
            "gateway_mode": gateway_mode,
            "gateway_url": self.settings.gateway_url if gateway_mode else "",
            "route": self._gateway.route if self._gateway else None,
            "recording": bool(self.settings.record_trajectory),
            "auto_overlay": bool(self.settings.auto_overlay),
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
        self._active_turn_id = None
        self._last_frame_seq = None
        self._last_recorded_frame_seq = None
        self._last_frame_rel = None
        self._prev_frame_rel = None
        self._recorder = None
        if self.settings.record_trajectory:
            self._recorder = TrajectoryRecorder(
                session.id,
                task=task,
                mode=self.runtime.mode,
                screen_size=self.runtime.size,
                root=self._recordings_dir,
            )
        if self.using_gateway:
            self._provider = None
            self._gateway = self._gateway_override or GatewayClient(
                self.settings.gateway_url,
                token=self.settings.gateway_token,
            )
            self._safety = TwoTierSafety(
                SafetyPolicy(self.settings.policy),
                monitor_provider=None,
                mode="off",
            )
            store_provider = "gateway"
            store_model = self.settings.gateway_profile
        else:
            self._gateway = None
            self._provider = self._make_provider()
            monitor = self._make_monitor_provider()
            self._safety = TwoTierSafety(
                SafetyPolicy(self.settings.policy),
                monitor_provider=monitor,
                mode=self.settings.monitor if self._provider.name != "mock" else "off",
            )
            store_provider = self._provider.name
            store_model = self.settings.effective_model
        self.store.create_session(
            session.id,
            task,
            mode=self.runtime.mode,
            provider=store_provider,
            model=store_model,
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

    async def stop(self, reason: str = "user") -> bool:
        if not self.active:
            return False
        self.stop_reason = reason
        self._cancel.set()
        if self._confirm_future is not None and not self._confirm_future.done():
            self._confirm_future.set_result(False)
        self._ask_event.set()
        if self._stream_task is not None and not self._stream_task.done():
            self._stream_task.cancel()
        if self._gateway is not None and self._active_turn_id:
            try:
                await self._gateway.cancel_turn(self._active_turn_id, reason=reason)
            except Exception:  # noqa: BLE001
                pass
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
        if not text or not self.active or self.session is None:
            return False
        await self._emit("user_message", {"text": text, "source": "text"})
        if self.settings.memory_enabled:
            m = _MEMORY_RE.match(text)
            if m:
                content = m.group(1).strip()
                if content:
                    self.store.add_memory(content)
                    await self._emit("memory", {"text": content, "action": "added"})
        if self._gateway is not None and self._gateway.connected:
            # In gateway mode send once via user.message (avoid duplicating into turn.request.user_messages).
            try:
                await self._gateway.send_user_message(text)
            except Exception:  # noqa: BLE001
                self.session.corrections.append(text)
        else:
            self.session.corrections.append(text)
        if self.state == "waiting_user":
            self._ask_event.set()
        return True

    async def send_audio(self, pcm16: bytes) -> None:
        """Forward raw PCM16 16kHz mono microphone audio to gateway or realtime hook."""
        if not pcm16:
            return
        if self._gateway is not None and self._gateway.connected:
            try:
                await self._gateway.send_audio(pcm16)
            except Exception:  # noqa: BLE001
                logger.debug("gateway audio forwarding failed", exc_info=True)
            return
        if self.realtime is not None:
            try:
                await self.realtime.send_audio(pcm16)
            except Exception:  # noqa: BLE001
                logger.debug("realtime audio forwarding failed", exc_info=True)

    async def end_audio(self) -> None:
        if self._gateway is not None and self._gateway.connected:
            try:
                await self._gateway.end_audio()
            except Exception:  # noqa: BLE001
                pass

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
                    "provider": "gateway" if self._gateway is not None else (self._provider.name if self._provider else self.settings.provider),
                    "model": self.settings.gateway_profile if self._gateway is not None else self.settings.effective_model,
                    "gateway_mode": self._gateway is not None,
                    "policy": self.settings.policy,
                    "recording": self._recorder is not None,
                },
            )
            await self._emit("task", {"text": session.task, "source": session.source})
            if self._gateway is not None:
                status = await self._gateway_loop(session)
            else:
                status = await self._loop(session)
            session.status = status
        except asyncio.CancelledError:
            session.status = "stopped"
            self.stop_reason = self.stop_reason or "cancelled"
        except (ProviderError, GatewayConnectionError, ProtocolError) as exc:
            session.status = "error"
            hint = getattr(exc, "hint", "")
            await self._emit("error", {"message": str(exc), "hint": hint})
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
            if self._recorder is not None:
                try:
                    rec_path = await asyncio.to_thread(self._recorder.finish, session.status)
                    await self._emit(
                        "recording_saved",
                        {
                            "session_id": session.id,
                            "path": str(rec_path),
                            "steps": self._recorder.step_count,
                        },
                    )
                except Exception:  # noqa: BLE001
                    logger.debug("failed to finalize trajectory recording", exc_info=True)
                self._recorder = None
            if self._provider is not None and self._provider_override is None:
                try:
                    await self._provider.aclose()
                except Exception:  # noqa: BLE001
                    pass
            if self._gateway is not None and self._gateway_override is None:
                try:
                    await self._gateway.close()
                except Exception:  # noqa: BLE001
                    pass
                self._gateway = None

    async def _gateway_loop(self, session: SessionInfo) -> str:
        """Decoupled client orchestration over openskydive.gateway.v1."""
        assert self._gateway is not None
        gateway = self._gateway
        if not gateway.connected:
            await gateway.connect()

        meta = dict(self.runtime.metadata())
        meta.setdefault("mode", self.runtime.mode)
        if "targets" in meta:
            meta["virtual_state"] = {k: v for k, v in meta.items() if k not in {"targets", "mode"}}

        created = await gateway.create_session(
            task=session.task,
            mode="realtime" if self.settings.realtime else "step",
            instructions=self.settings.custom_instructions,
            profile=self.settings.gateway_profile,
            temporal_frames=2 if self.settings.temporal_context else 1,
            streaming_actions=self.settings.stream_actions,
            audio=self.settings.realtime,
            metadata=meta,
        )
        negotiated_mode = str(created.get("mode") or ("realtime" if self.settings.realtime else "step"))
        negotiated_caps = dict(created.get("capabilities") or {})
        await self._emit(
            "gateway_session",
            {
                "gateway_session_id": created.get("session_id"),
                "mode": negotiated_mode,
                "route": created.get("route"),
                "capabilities": negotiated_caps,
            },
        )

        executed_action_ids: set[str] = set()
        last_action_done_ms = 0
        frame_send_lock = asyncio.Lock()
        pump_allowed = asyncio.Event()
        pump_task: asyncio.Task | None = None
        stale_retries = 0

        async def _realtime_frame_pump() -> None:
            """Continuously stream screen frames while realtime mode is active and safe."""
            max_fps = max(1, int(negotiated_caps.get("max_fps") or 4))
            target_fps = max(1, min(max_fps, int(self.settings.fps or 2)))
            interval = 1.0 / float(target_fps)
            while not self._cancel.is_set():
                await asyncio.sleep(interval)
                if self._cancel.is_set() or not gateway.connected:
                    continue
                if not pump_allowed.is_set() or self.state in {"waiting_confirmation", "waiting_user"}:
                    continue
                if frame_send_lock.locked():
                    continue
                async with frame_send_lock:
                    if not pump_allowed.is_set() or not gateway.connected:
                        continue
                    try:
                        t0 = time.perf_counter()
                        img = await self.runtime.capture()
                        cap_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                        seq, _, _ = await gateway.send_frame(
                            img,
                            screen_size=self.runtime.size,
                            capture_ts_ms=max(now_ms(), last_action_done_ms + 1),
                            telemetry={"capture_ms": cap_ms, "stream": True},
                        )
                        self._last_frame_seq = seq
                    except asyncio.CancelledError:
                        raise
                    except Exception:  # noqa: BLE001
                        logger.debug("realtime background frame push skipped", exc_info=True)

        if negotiated_mode == "realtime":
            pump_task = asyncio.create_task(_realtime_frame_pump(), name=f"openskydive-rt-frames-{session.id}")

        try:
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

                # Pause background pump across observation capture -> turn.request -> turn.started
                # so the 2-frame gateway ring buffer never evicts obs_seq or prev_frame mid-handoff.
                pump_allowed.clear()
                async with frame_send_lock:
                    t_cap0 = time.perf_counter()
                    frame = await self.runtime.capture()
                    capture_ms = round((time.perf_counter() - t_cap0) * 1000.0, 2)
                    cap_ts_ms = max(now_ms(), last_action_done_ms + 1)

                    meta = dict(self.runtime.metadata())
                    meta.setdefault("mode", self.runtime.mode)
                    if "targets" in meta:
                        meta["virtual_state"] = {k: v for k, v in meta.items() if k not in {"targets", "mode"}}

                    obs_seq, _, raw_jpeg = await gateway.send_frame(
                        frame,
                        screen_size=self.runtime.size,
                        capture_ts_ms=cap_ts_ms,
                        prev_frame_seq=self._last_frame_seq if self.settings.temporal_context else None,
                        telemetry={"capture_ms": capture_ms},
                    )
                    self._prev_frame_rel = self._last_frame_rel
                    self._last_frame_seq = obs_seq
                    self._last_recorded_frame_seq = obs_seq
                    if self._recorder is not None:
                        self._last_frame_rel = await asyncio.to_thread(self._recorder.save_frame, obs_seq, raw_jpeg)

                    corrections = list(session.corrections)
                    session.corrections.clear()
                    turn_id = await gateway.request_turn(
                        obs_seq=obs_seq,
                        step=session.step + 1,
                        include_prev=self.settings.temporal_context,
                        history=list(session.history[-18:]),
                        user_messages=corrections,
                        memories=self.store.list_memories_text() if self.settings.memory_enabled else [],
                        metadata=meta,
                    )
                    self._active_turn_id = turn_id

                await self._emit(
                    "observation",
                    {
                        "step": session.step + 1,
                        "obs_seq": obs_seq,
                        "screen": list(self.runtime.size),
                        "mode": self.runtime.mode,
                        "realtime": negotiated_mode == "realtime",
                        "active_app": meta.get("active_app"),
                    },
                )

                turn_outcome = await self._consume_gateway_turn(
                    session,
                    gateway,
                    turn_id,
                    executed_action_ids,
                    pump_allowed=pump_allowed,
                )
                pump_allowed.clear()
                last_action_done_ms = now_ms()
                self._active_turn_id = None
                if turn_outcome == "stale_observation":
                    stale_retries += 1
                    if stale_retries <= 3:
                        continue
                    await self._emit(
                        "error",
                        {"message": "Repeated stale_observation from gateway.", "code": "stale_observation"},
                    )
                    return "error"
                stale_retries = 0
                if turn_outcome in {"done", "stopped", "error"}:
                    return turn_outcome
        finally:
            pump_allowed.clear()
            if pump_task is not None and not pump_task.done():
                pump_task.cancel()
                try:
                    await pump_task
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass

    async def _consume_gateway_turn(
        self,
        session: SessionInfo,
        gateway: GatewayClient,
        turn_id: str,
        executed_action_ids: set[str],
        *,
        pump_allowed: asyncio.Event | None = None,
        idle_timeout_s: float = 90.0,
    ) -> str:
        baseline: tuple[int, int] | None = None
        if self.settings.takeover_guard and self.runtime.mode == "real":
            try:
                baseline = self.runtime.cursor_pos()
            except Exception:  # noqa: BLE001
                baseline = None
        paused_for_takeover = False
        last_pos: tuple[int, int] | None = None
        settled_since: float | None = None
        got_first_event = False
        outcome = "continue"
        pending_stop_turn = False
        last_event_at = time.monotonic()
        reconnect_attempts = 0

        while True:
            if self._cancel.is_set():
                await gateway.cancel_turn(turn_id, reason=self.stop_reason or "user")
                return "stopped"

            if not got_first_event and baseline is not None:
                try:
                    pos = self.runtime.cursor_pos()
                except Exception:  # noqa: BLE001
                    pos = None
                if pos is not None:
                    moved = abs(pos[0] - baseline[0]) > 16 or abs(pos[1] - baseline[1]) > 16
                    if moved:
                        if not paused_for_takeover:
                            paused_for_takeover = True
                            last_pos = pos
                            settled_since = None
                            self.state = "paused"
                            await self._emit("state", {"state": "paused", "reason": "mouse_takeover", "session_id": session.id})
                        elif last_pos is not None and (abs(pos[0] - last_pos[0]) > 3 or abs(pos[1] - last_pos[1]) > 3):
                            last_pos = pos
                            settled_since = None
                        elif settled_since is None:
                            settled_since = time.monotonic()
                        elif time.monotonic() - settled_since >= 0.7:
                            paused_for_takeover = False
                            baseline = pos
                            self.state = "running"
                            await self._emit("state", {"state": "running", "reason": "user_idle", "session_id": session.id})

            try:
                ev = await gateway.next_event(timeout=0.05)
            except asyncio.TimeoutError:
                if time.monotonic() - last_event_at > idle_timeout_s:
                    await gateway.cancel_turn(turn_id, reason="timeout")
                    await self._emit(
                        "error",
                        {"message": f"Gateway turn '{turn_id}' timed out after {int(idle_timeout_s)}s.", "code": "timeout"},
                    )
                    return "error"
                continue

            if ev is None:
                # Attempt bounded reconnect & event_seq resume before failing the session.
                if not self._cancel.is_set() and reconnect_attempts < 2:
                    reconnect_attempts += 1
                    try:
                        resumed = await gateway.reconnect_and_resume()
                        if resumed.get("type") == "welcome.resume":
                            last_event_at = time.monotonic()
                            continue
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("gateway reconnect attempt %d failed: %s", reconnect_attempts, exc)
                raise GatewayConnectionError("Gateway connection closed mid-turn")

            last_event_at = time.monotonic()
            etype = ev.get("type")
            if etype == "transport.closed":
                continue
            if etype == "route.changed":
                gateway.route = ev.get("route") or gateway.route
                if isinstance(ev.get("capabilities"), dict):
                    gateway.session_capabilities = dict(ev["capabilities"])
                await self._emit("gateway_session", {"route": gateway.route, "capabilities": gateway.session_capabilities})
                continue

            ev_turn = ev.get("turn_id")
            if ev_turn and ev_turn != turn_id:
                continue

            if etype == "turn.started":
                if pump_allowed is not None:
                    pump_allowed.set()
                continue

            got_first_event = True
            if paused_for_takeover:
                paused_for_takeover = False
                self.state = "running"
                await self._emit("state", {"state": "running", "reason": "tokens_arrived", "session_id": session.id})

            if etype == "thought":
                text = str(ev.get("text") or "")
                if text:
                    await self._emit("thought", {"step": session.step + 1, "text": text})
                continue

            if etype == "message":
                text = str(ev.get("text") or "")
                if text:
                    await self._emit("message", {"step": session.step + 1, "text": text})
                continue

            if etype == "usage":
                usage = Usage(
                    input_tokens=int(ev.get("input_tokens") or 0),
                    output_tokens=int(ev.get("output_tokens") or 0),
                    total_tokens=int(ev.get("total_tokens") or 0),
                )
                await self._apply_usage(session, usage)
                if await self._budget_reached(session):
                    await gateway.cancel_turn(turn_id, reason="budget")
                    return "stopped"
                continue

            if etype == "interrupted":
                await self._emit("interrupted", {"turn_id": turn_id, "reason": ev.get("reason", "interrupted")})
                return "replan"

            if etype == "turn.cancelled":
                return "stopped" if self._cancel.is_set() else "replan"

            if etype == "turn.failed":
                err = ev.get("error") or {}
                if err.get("code") == "stale_observation":
                    return "stale_observation"
                await self._emit(
                    "error",
                    {
                        "message": str(err.get("message") or "Gateway turn failed"),
                        "code": err.get("code", "internal"),
                    },
                )
                return "error"

            if etype == "error":
                err = ev.get("error") or {}
                if err.get("code") == "stale_observation":
                    return "stale_observation"
                await self._emit(
                    "error",
                    {
                        "message": str(err.get("message") or "Gateway protocol error"),
                        "code": err.get("code", "internal"),
                    },
                )
                return "error"

            if etype == "turn.completed":
                return outcome

            if etype == "action":
                if pending_stop_turn:
                    continue
                action_id = str(ev.get("action_id") or "")
                if action_id and action_id in executed_action_ids:
                    # Idempotency on reconnect/replay (openskydive.actions.v2 §2.3).
                    continue
                norm_action = ev.get("action")
                pixel_action = action_norm1000_to_pixel(norm_action, *self.runtime.size)
                plan = ParsedPlan(
                    action=pixel_action,
                    thought=str(ev.get("thought") or ""),
                    message=str(ev.get("message") or ""),
                )
                res_outcome = await self._handle_plan(
                    session,
                    None,
                    plan,
                    norm_action=norm_action,
                    gateway_action_id=action_id,
                    gateway_turn_id=turn_id,
                    emit_thought_message=False,
                )
                if action_id:
                    executed_action_ids.add(action_id)
                if res_outcome in {"done", "stopped"}:
                    outcome = res_outcome
                    pending_stop_turn = True
                    if res_outcome == "stopped":
                        await gateway.cancel_turn(turn_id, reason=self.stop_reason or "user")
                        return "stopped"
                elif res_outcome in {"safety_denied", "replan"}:
                    outcome = "replan"
                    pending_stop_turn = True
                    cancel_reason = "safety_denied" if res_outcome == "safety_denied" else "ask_replan"
                    await gateway.cancel_turn(turn_id, reason=cancel_reason)
                    return "replan"

    async def _loop(self, session: SessionInfo) -> str:
        assert self._provider is not None
        provider = self._provider
        frame_seq_local = 0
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
            frame_seq_local += 1
            self._prev_frame_rel = self._last_frame_rel
            self._last_frame_seq = frame_seq_local
            if self._recorder is not None:
                jpeg = await asyncio.to_thread(encode_jpeg, frame, 72)
                self._last_frame_rel = await asyncio.to_thread(self._recorder.save_frame, frame_seq_local, jpeg)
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
            session.corrections.clear()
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
            try:
                outcome = await self._consume_model_turn(session, ctx, provider)
            except ActionError as exc:
                # A single malformed object shouldn't kill the run if the stream is otherwise valid.
                await self._emit("error", {"message": f"Could not parse the model action: {exc}", "hint": "Retry or use a stronger vision model."})
                return "error"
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
                while not collector.done():
                    if self._cancel.is_set():
                        return "stopped"
                    await asyncio.wait({collector}, timeout=0.05)
                if self._cancel.is_set():
                    return "stopped"
                try:
                    collector.result()
                except asyncio.CancelledError:
                    if self._cancel.is_set():
                        return "stopped"
                    raise
                except ProviderError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    raise ProviderError(f"Model stream failed: {type(exc).__name__}: {exc}") from exc
            finally:
                if self._stream_task is collector:
                    self._stream_task = None
                if not collector.done():
                    collector.cancel()
                try:
                    await collector
                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                    pass
            raw = "".join(chunks)
            objects, _ = scan_json_objects(raw, 0)
            if self._cancel.is_set():
                return "stopped"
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
                    if outcome in {"done", "stopped", "replan", "safety_denied"}:
                        return "replan" if outcome == "safety_denied" else outcome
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

        producer = asyncio.create_task(produce(), name="openskydive-stream")
        self._stream_task = producer
        buffer = ""
        scan_pos = 0
        parse_errors: list[str] = []
        got_any_chunk = False
        had_valid = False
        baseline: tuple[int, int] | None = None
        if self.settings.takeover_guard and self.runtime.mode == "real":
            try:
                baseline = self.runtime.cursor_pos()
            except Exception:  # noqa: BLE001
                baseline = None
        paused_for_takeover = False
        last_pos: tuple[int, int] | None = None
        settled_since: float | None = None
        try:
            while True:
                if self._cancel.is_set():
                    return "stopped"
                # Mouse-takeover pause while waiting for the first model tokens.
                if not got_any_chunk and baseline is not None:
                    try:
                        pos = self.runtime.cursor_pos()
                    except Exception:  # noqa: BLE001
                        pos = None
                    if pos is not None:
                        moved = abs(pos[0] - baseline[0]) > 16 or abs(pos[1] - baseline[1]) > 16
                        if moved:
                            if not paused_for_takeover:
                                paused_for_takeover = True
                                last_pos = pos
                                settled_since = None
                                self.state = "paused"
                                await self._emit("state", {"state": "paused", "reason": "mouse_takeover", "session_id": session.id})
                            elif last_pos is not None and (abs(pos[0] - last_pos[0]) > 3 or abs(pos[1] - last_pos[1]) > 3):
                                last_pos = pos
                                settled_since = None
                            elif settled_since is None:
                                settled_since = time.monotonic()
                            elif time.monotonic() - settled_since >= 0.7:
                                paused_for_takeover = False
                                baseline = pos
                                self.state = "running"
                                await self._emit("state", {"state": "running", "reason": "user_idle", "session_id": session.id})
                try:
                    kind, payload = await asyncio.wait_for(queue.get(), timeout=0.05)
                except asyncio.TimeoutError:
                    continue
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
                    objects, _ = scan_json_objects(buffer, scan_pos)
                    for obj_text in objects:
                        for p in self._parse_objects(obj_text, ctx, parse_errors):
                            had_valid = True
                            outcome = await self._handle_plan(session, ctx, p)
                            if outcome in {"done", "stopped", "replan", "safety_denied"}:
                                return "replan" if outcome == "safety_denied" else outcome
                    if not had_valid:
                        if parse_errors:
                            raise ProviderError(
                                f"Model returned invalid JSON action(s): {'; '.join(parse_errors[-2:])}",
                                hint="Retry or use a stronger vision model.",
                            )
                        raise ProviderError(
                            f"The model did not return a JSON action (got {buffer[:160]!r}).",
                            hint="Retry or use a stronger vision model.",
                        )
                    return "continue"
                # kind == "chunk"
                got_any_chunk = True
                if paused_for_takeover:
                    paused_for_takeover = False
                    self.state = "running"
                    await self._emit("state", {"state": "running", "reason": "tokens_arrived", "session_id": session.id})
                buffer += str(payload)
                objects, scan_pos = scan_json_objects(buffer, scan_pos)
                for obj_text in objects:
                    for p in self._parse_objects(obj_text, ctx, parse_errors):
                        had_valid = True
                        outcome = await self._handle_plan(session, ctx, p)
                        if outcome in {"done", "stopped", "replan", "safety_denied"}:
                            return "replan" if outcome == "safety_denied" else outcome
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
    async def _emit_auto_overlay(
        self,
        step_no: int,
        action: Action,
        norm_action: dict[str, Any],
    ) -> None:
        if not self.settings.auto_overlay:
            return
        if action.type not in {"click", "double_click", "right_click", "drag", "scroll"}:
            return
        if action.x is None or action.y is None:
            return
        ttl = min(1800, max(600, int(self.settings.annotate_ttl_ms // 2)))
        shape = "arrow" if action.type == "drag" else "circle"
        payload: dict[str, Any] = {
            "step": step_no,
            "action_type": action.type,
            "shape": shape,
            "x": action.x,
            "y": action.y,
            "to_x": action.to_x,
            "to_y": action.to_y,
            "norm": {
                k: norm_action[k]
                for k in ("x", "y", "to_x", "to_y", "path", "amount")
                if k in norm_action
            },
            "label": action.label or action.describe(),
            "ttl_ms": ttl,
            "expires_at": time.time() + ttl / 1000.0,
        }
        await self._emit("auto_overlay", payload)

    async def _report_gateway_result(
        self,
        *,
        gateway_turn_id: str | None,
        gateway_action_id: str | None,
        ok: bool,
        detail: str,
        latency_ms: float = 0.0,
        denied: bool = False,
        blocked: bool = False,
    ) -> None:
        if self._gateway is None or not gateway_turn_id or not gateway_action_id:
            return
        try:
            await self._gateway.send_action_result(
                turn_id=gateway_turn_id,
                action_id=gateway_action_id,
                ok=ok,
                detail=detail,
                latency_ms=latency_ms,
                denied=denied,
                blocked=blocked,
            )
        except Exception:  # noqa: BLE001
            logger.debug("failed to report action.result to gateway", exc_info=True)

    async def _handle_plan(
        self,
        session: SessionInfo,
        ctx: PlanContext | None,
        plan: ParsedPlan,
        *,
        norm_action: dict[str, Any] | None = None,
        gateway_action_id: str | None = None,
        gateway_turn_id: str | None = None,
        emit_thought_message: bool = True,
    ) -> str:
        action = plan.action
        canonical_action = norm_action
        if canonical_action is None:
            try:
                canonical_action = action_pixel_to_norm1000(action, *self.runtime.size)
            except Exception:  # noqa: BLE001
                canonical_action = action.to_dict()

        session.step += 1
        step_no = session.step
        if emit_thought_message:
            if plan.thought:
                await self._emit("thought", {"step": step_no, "text": plan.thought})
            if plan.message:
                await self._emit("message", {"step": step_no, "text": plan.message})

        if action.type == "done":
            summary = action.text or plan.message or "Task complete."
            session.history.append(
                {"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": True, "detail": summary}
            )
            if self._provider is not None and self._provider.last_usage:
                await self._apply_usage(session, self._provider.last_usage)
                self._provider.last_usage = Usage()
            if await self._budget_reached(session):
                return "stopped"
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id,
                gateway_action_id=gateway_action_id,
                ok=True,
                detail=summary,
            )
            if self._recorder is not None:
                await asyncio.to_thread(
                    self._recorder.record_step,
                    step=step_no,
                    frame_seq=self._last_recorded_frame_seq or self._last_frame_seq,
                    frame_rel=self._last_frame_rel,
                    prev_frame_rel=self._prev_frame_rel,
                    action_norm1000=canonical_action,
                    thought=plan.thought,
                    message=plan.message,
                    ok=True,
                    detail=summary,
                )
            await self._emit("action", {"step": step_no, "action": action.to_dict(), "norm_action": canonical_action, "describe": action.describe(), "ok": True, "detail": summary, "thought": plan.thought, "message": plan.message})
            await self._emit("done", {"step": step_no, "session_id": session.id, "text": summary})
            return "done"

        if action.type == "ask":
            question = action.text or "The agent needs more information to continue."
            session.history.append({"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": True, "detail": "Waiting for user reply."})
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id,
                gateway_action_id=gateway_action_id,
                ok=True,
                detail="Waiting for user reply.",
            )
            self.state = "waiting_user"
            self._ask_event.clear()
            await self._emit("state", {"state": "waiting_user", "session_id": session.id})
            await self._emit("ask", {"step": step_no, "text": question})
            if not await self._wait_for_user_input(session):
                return "stopped"
            return "replan"

        if action.type == "noop":
            detail = action.text or "No-op"
            session.history.append({"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": True, "detail": detail})
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id,
                gateway_action_id=gateway_action_id,
                ok=True,
                detail=detail,
            )
            await self._emit("action", {"step": step_no, "action": action.to_dict(), "norm_action": canonical_action, "describe": action.describe(), "ok": True, "detail": detail, "thought": plan.thought, "message": plan.message})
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
        safety_summary = {
            "decision": verdict.decision,
            "category": verdict.category,
            "reason": verdict.reason,
        }
        await self._emit(
            "safety",
            {
                "step": step_no,
                "action": action.to_dict(),
                "norm_action": canonical_action,
                "describe": action.describe(),
                "decision": verdict.decision,
                "category": verdict.category,
                "reason": verdict.reason,
                "tiers": trace,
            },
        )
        if verdict.decision == "block":
            detail = f"Blocked by the safety layer: {verdict.reason}"
            session.history.append({"step": step_no, "kind": "denied", "action": action.to_dict(), "describe": action.describe(), "ok": False, "detail": detail})
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id,
                gateway_action_id=gateway_action_id,
                ok=False,
                detail=detail,
                blocked=True,
                denied=True,
            )
            if self._recorder is not None:
                await asyncio.to_thread(
                    self._recorder.record_step,
                    step=step_no,
                    frame_seq=self._last_recorded_frame_seq or self._last_frame_seq,
                    frame_rel=self._last_frame_rel,
                    prev_frame_rel=self._prev_frame_rel,
                    action_norm1000=canonical_action,
                    thought=plan.thought,
                    message=plan.message,
                    ok=False,
                    detail=detail,
                    safety=safety_summary,
                )
            await self._emit("action", {"step": step_no, "action": action.to_dict(), "norm_action": canonical_action, "describe": action.describe(), "ok": False, "blocked": True, "detail": detail, "thought": plan.thought, "message": plan.message})
            return "safety_denied"

        if verdict.decision == "confirm":
            approved = await self._ask_confirmation(session, step_no, action, verdict, plan, trace)
            if approved is None:
                await self._report_gateway_result(
                    gateway_turn_id=gateway_turn_id,
                    gateway_action_id=gateway_action_id,
                    ok=False,
                    detail="Session stopped while awaiting confirmation.",
                    denied=True,
                )
                return "stopped"
            await self._emit(
                "confirm_result",
                {"step": step_no, "request_id": getattr(self, "_last_confirm_id", None), "approved": approved, "action": action.to_dict(), "describe": action.describe()},
            )
            if not approved:
                detail = "User denied this action."
                session.history.append({"step": step_no, "kind": "denied", "action": action.to_dict(), "describe": action.describe(), "ok": False, "detail": detail})
                await self._report_gateway_result(
                    gateway_turn_id=gateway_turn_id,
                    gateway_action_id=gateway_action_id,
                    ok=False,
                    detail=detail,
                    denied=True,
                )
                if self._recorder is not None:
                    await asyncio.to_thread(
                        self._recorder.record_step,
                        step=step_no,
                        frame_seq=self._last_recorded_frame_seq or self._last_frame_seq,
                        frame_rel=self._last_frame_rel,
                        prev_frame_rel=self._prev_frame_rel,
                        action_norm1000=canonical_action,
                        thought=plan.thought,
                        message=plan.message,
                        ok=False,
                        detail=detail,
                        safety=safety_summary,
                    )
                await self._emit("action", {"step": step_no, "action": action.to_dict(), "norm_action": canonical_action, "describe": action.describe(), "ok": False, "denied": True, "detail": detail, "thought": plan.thought, "message": plan.message})
                return "safety_denied"

        # ---- Auto-derived overlay -----------------------------------------
        await self._emit_auto_overlay(step_no, action, canonical_action)

        # ---- Execute ------------------------------------------------------
        started = time.perf_counter()
        if action.type == "wait":
            wait_ms = action.duration_ms if action.duration_ms is not None else 500
            cancelled = await self.runtime.sleep_interruptible(wait_ms, self._cancel.is_set)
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
        await self._report_gateway_result(
            gateway_turn_id=gateway_turn_id,
            gateway_action_id=gateway_action_id,
            ok=result.ok,
            detail=result.detail,
            latency_ms=latency_ms,
        )
        if self._recorder is not None:
            await asyncio.to_thread(
                self._recorder.record_step,
                step=step_no,
                frame_seq=self._last_recorded_frame_seq or self._last_frame_seq,
                frame_rel=self._last_frame_rel,
                prev_frame_rel=self._prev_frame_rel,
                action_norm1000=canonical_action,
                thought=plan.thought,
                message=plan.message,
                ok=result.ok,
                detail=result.detail,
                latency_ms=latency_ms,
                safety=safety_summary,
                interrupted=result.cancelled or self._cancel.is_set(),
            )
        await self._emit(
            "action",
            {
                "step": step_no,
                "action": action.to_dict(),
                "norm_action": canonical_action,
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
            annotation["norm"] = {k: canonical_action[k] for k in ("x", "y", "to_x", "to_y") if k in canonical_action}
            await self._emit("annotation", {"step": step_no, "annotation": annotation, "expires_at": time.time() + ttl / 1000.0})

        if result.cancelled or self._cancel.is_set():
            return "stopped"
        if self.settings.step_delay_ms > 0:
            if await self.runtime.sleep_interruptible(self.settings.step_delay_ms, self._cancel.is_set):
                return "stopped"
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
        self._pending_confirm_payload = confirm_payload
        await self._emit("confirm_request", confirm_payload)
        try:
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

    async def _wait_for_user_input(self, session: SessionInfo) -> bool:
        while not self._cancel.is_set():
            try:
                await asyncio.wait_for(self._ask_event.wait(), timeout=0.1)
                break
            except asyncio.TimeoutError:
                continue
        if self._cancel.is_set():
            return False
        self._ask_event.clear()
        self.state = "running"
        await self._emit("state", {"state": "running", "session_id": session.id, "reason": "user_replied"})
        return True
