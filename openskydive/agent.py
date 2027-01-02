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
import json
import logging
import re
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from PIL import Image

from .actions import Action, ActionError, ParsedPlan, model_screen_size, parse_plans, rescale_action_to_screen
from .backends.base import ActionResult, Runtime, encode_jpeg
from .backends.browser import PageChanged
from .backends.overlay_engine import OverlayEngine, OverlayError
from .backends.windows_display import DisplayUnavailable
from .client import GatewayClient, GatewayConnectionError, TrajectoryRecorder
from .client.documents import capture_block_reason, client_settings_visible
from .client.continuous import ContinuousTurns
from .client.drawing_edits import DrawingEdit, DrawingRequest, adds_to_drawing, drawing_request
from .client.scope import (
    STEP_ABSTENTION, TaskScope, answer_dismissal, clear_annotations_requested, clear_drawing_requested,
    drawing_followup, drawing_withdrawal, requests_text_answer, standalone_withdrawal,
)
from .client.turns import GatewayTurns, Turn, changed_tiles
from .config import Settings
from .control_hints import observation_metadata
from .diagnostics import redact
from .drawing import (
    DRAWING_REPAIRS, MAX_DRAWING_ACTIONS, OBSCURED_MARK, MarkChange, additive_marks, drawing_action_limit,
    drawing_sequence, mark_anchor, numbered_marks,
)
from .grounding import GroundingRefiner
from .json_stream import JsonObjectStream
from .local_commands import LocalCommandRouter
from .protocol.actions_v3 import PEN_TOOLS
from .protocol.client_v2 import DEFAULT_MAX_ACTIONS
from .protocol.errors import (
    COORDINATE_OUT_OF_RANGE,
    MALFORMED_OUTPUT,
    TOO_MANY_ACTIONS,
    UNSUPPORTED_ACTION,
)
from .protocol import (
    INVALID_ACTION,
    MODEL_UNAVAILABLE,
    RATE_LIMITED,
    UNSUPPORTED_CAPABILITY,
    ProtocolError,
    action_pixel_to_v3,
    action_v3_to_pixel,
    now_ms,
)
from .providers.base import (
    USAGE_DRAIN_TIMEOUT_S, ActionEnvelopeError, PlanContext, Provider, ProviderError, ReadOnlyViolation, Usage,
    open_provider_stream,
)
from .providers.codex_server import CodexAppServer
from .providers.factory import create_provider
from .routing import resolve_connection
from .safety import GUIDE_BLOCKED_INPUTS, SafetyPolicy, Verdict, held_input_conflict
from .store import Store
from .ui_elements import WindowId

_TRANSIENT_TITLE_RE = re.compile(
    r"(?:^|\b)(?:untitled|about:blank|loading|new tab)(?:\b|$)|正在加载|新标签页",
    re.I,
)


logger = logging.getLogger("openskydive.agent")


class SurfaceChanged(RuntimeError):
    """The display or foreground window changed while an observation was pinned to it."""

    def __init__(self, cause: str) -> None:
        self.cause = cause if cause in {"foreground_changed", "display_changed"} else "display_changed"
        message = ("The display layout changed while observing." if self.cause == "display_changed"
                   else "The foreground window changed while observing.")
        super().__init__(message)


_SERVICE_ERROR_CODES = frozenset({
    "model_unavailable", "rate_limited", "gateway_lost", "timeout", "unauthorized", "unsupported_capability",
})
_RETRYABLE_SERVICE_CODES = frozenset({
    "model_unavailable", "rate_limited", "gateway_lost", "timeout", "connection_failed",
})


def _transient_service_error(exc: BaseException) -> bool:
    """Whether a service failure can recover on its own before the first action runs."""
    if isinstance(exc, asyncio.TimeoutError):
        return True
    code = getattr(exc, "code", "")
    return code in _RETRYABLE_SERVICE_CODES or bool(getattr(exc, "retryable", False))


Broadcaster = Callable[[dict[str, Any]], Awaitable[None]]

_SPEECH_FINAL_TIMEOUT_S = 12.0
ACTION_SPEED_PRESETS = {"deliberate": 600, "balanced": 1800, "fast": 5000}
_SAFE_BURST_ARROW_KEYS = frozenset({"up", "down", "left", "right"})
_MAX_ADVANCING_CLICKS = 8
# Gateway audio clips shorter than 100 ms are rejected as truncated (same floor as Qwen4).
_NATIVE_AUDIO_MIN_BYTES = 3200

# The protocol uses done.text for both answers and completion acknowledgements.
# Match only whole acknowledgements so even short results such as "4" survive.
_ACKNOWLEDGEMENTS = frozenset({
    "", "done", "all done", "ok", "okay", "finished", "complete", "completed", "task complete",
    "task completed", "completed successfully", "success", "好了", "好的", "完成", "完成了", "已完成",
    "已完成任务", "已完成任務", "任务完成", "任務完成", "任务已完成", "任務已完成", "操作完成", "搞定", "搞定了",
})


def _spoken_drawing_intent(session: Any, action: Action) -> bool:
    """Unlabelled shapes during native-audio voice narrow an untouched task to drawing."""
    if not session.spoken or session.scope.single_location or session.scope.drawing:
        return False
    stroke = action.type == "ink" and action.tool in PEN_TOOLS and bool(action.points)
    drawing_shape = action.type == "annotate" and not action.text and (
        action.shape in {"ellipse", "arc", "polyline", "line", "rect"}
        or (action.shape == "circle" and bool(action.radius))
    )
    if not (stroke or drawing_shape):
        return False
    # Once a spoken task has already sent desktop input, a later shape is a model
    # drift, not a read-only drawing goal; switching scope would deadlock the task.
    return not any(
        isinstance(item, dict) and isinstance(item.get("action"), dict)
        and item["action"].get("type") in GUIDE_BLOCKED_INPUTS
        for item in session.history
    )


def _is_safe_nav_burst_action(action: Action) -> bool:
    if action.type == "scroll":
        return True
    return action.type == "key" and (action.keys or "").strip().lower() in _SAFE_BURST_ARROW_KEYS

_MEMORY_RE = re.compile(r"^(?:remember(?:\s+that)?|请?记住|记一下)\s*[:：,，]?\s*(.+)$", re.I)


@dataclass(frozen=True)
class GuideMarker:
    """Local identity for ordinary guidance and previews after grounding."""

    surface: tuple
    shape: str | None
    points: tuple[int | None, ...]
    literal: str | None

    @classmethod
    def from_action(cls, action: Action, surface: tuple) -> GuideMarker:
        literal = action.text if action.shape in ("text", "label") else None
        return cls(surface, action.shape, (action.x, action.y, action.to_x, action.to_y), literal)

    def matches(self, other: GuideMarker) -> bool:
        return (self.surface == other.surface and self.shape == other.shape and self.literal == other.literal
                and all(a == b or (a is not None and b is not None and abs(a - b) <= 3)
                        for a, b in zip(self.points, other.points)))


@dataclass
class SessionInfo:
    id: str
    task: str
    started_at: float
    source: str = "text"
    spoken: bool = False
    status: str = "running"
    step: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    corrections: list[str] = field(default_factory=list)
    latest_guidance: str = field(default="", repr=False)
    correction_step: int | None = None
    revision: int = 0
    planner: str = ""
    first_proposal: str = ""
    scope: TaskScope = field(default_factory=TaskScope)
    wants_answer: bool = False
    drawing_overlay: OverlayEngine | None = field(default=None, repr=False)
    drawing_background: Image.Image | None = field(default=None, repr=False)
    drawing_surface: tuple | None = None
    resume_surface: tuple | None = None
    # A follow-up adds to the last drawing. A request changes one that is finished.
    drawing_join: bool = False
    drawing_request: DrawingRequest | None = None
    drawing_changed: bool = False
    drawing_marks: int = 0
    drawing_feedback: str = ""
    guide_markers: list[GuideMarker] = field(default_factory=list, repr=False)
    input_tokens: int = 0
    output_tokens: int = 0
    system2_checks: int = 0
    pending_inspect_crop: tuple[int, int, int, int] | None = None
    consecutive_inspects: int = 0
    last_pointer_xy: tuple[int, int] | None = None
    # Local only. Never include screen samples in history sent to a model.
    click_views: list[bytes] = field(default_factory=list, repr=False)

    @property
    def drawing_edit(self) -> int | None:
        """The finished drawing that the model has to change."""
        request = self.drawing_request
        return request.number if request and not request.edits else None

    @property
    def planning_task(self) -> str:
        return self.scope.planning_text(self.task)


def scan_json_objects(buffer: str, start: int = 0) -> tuple[list[str], int]:
    """Incrementally extract complete balanced ``{...}`` objects from *buffer*.

    Returns (objects, next_scan_offset). If an object is still incomplete, scanning
    resumes from its opening brace on the next call.
    """
    scanner = JsonObjectStream()
    objects = scanner.feed(buffer[start:])
    return objects, len(buffer) - scanner.pending_length


# Long enough to look at the drawing and say what to change.
DRAWING_FOCUS_S = 60.0
DRAWING_GRACE_S = 5.0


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
        clarification_planner: Any = None,
        gateway_client: GatewayClient | None = None,
        recordings_dir: Path | None = None,
    ) -> None:
        self.settings = settings
        self.runtime = runtime
        try:
            self.runtime.safety_guards_enabled = settings.safety_guards_enabled
        except Exception:
            pass
        self.store = store
        self.broadcaster = broadcaster
        self._provider_override = provider
        self._codex_server: CodexAppServer | None = None
        self._monitor_provider: Provider | None = None
        del monitor_provider, clarification_planner
        self._gateway_override = gateway_client
        self._recordings_dir = recordings_dir

        self.session: SessionInfo | None = None
        self.state: str = "idle"
        self.stop_reason: str | None = None
        self._runner: asyncio.Task | None = None
        self._cancel = asyncio.Event()
        self._confirm_future: asyncio.Future | None = None
        self._confirm_id: str | None = None
        self._confirmation_presses: int | None = None
        self._ask_event = asyncio.Event()
        self._stream_task: asyncio.Task | None = None
        self._provider: Provider | None = None
        self._gateway: GatewayClient | None = None
        self._turn: Turn | None = None
        self._gateway_turns: GatewayTurns | None = None
        self._continuous: ContinuousTurns | None = None
        self._opening_media = asyncio.Lock()
        self._media_closures: set[asyncio.Task[None]] = set()
        self._active_turn_id: str | None = None
        self._recorder: TrajectoryRecorder | None = None
        self._recording_lock = asyncio.Lock()
        self._last_frame_seq: int | None = None
        self._last_recorded_frame_seq: int | None = None
        self._last_frame_rel: str | None = None
        self._prev_frame_rel: str | None = None
        self._safety: SafetyPolicy | None = None
        self._current_source = "text"
        self._prev_frame: Any = None
        self._pending_confirm_payload: dict[str, Any] | None = None
        self._last_confirm_id: str | None = None
        self._cursor_baseline: tuple[int, int] | None = None
        self._phys_mouse_seq: int = 0
        self._ownership: str = "agent"
        self._resume_event = asyncio.Event()
        # Optional duplex realtime session (see providers/realtime.py); when set,
        # binary microphone frames from the console are forwarded via send_audio().
        self.realtime: Any = None
        # Optional callable returning the latest L1 FrameAnalysis (set by server.py).
        self.stream_provider: Any = None
        self.last_tier: dict[str, Any] | None = None
        self._local_router = LocalCommandRouter()
        self._grounder: GroundingRefiner | None = None
        self._hud_dodged_turn: tuple[int, int] | None = None
        self._last_format_error: str = ""
        self._unexpected_pcm = False
        self._pending_frame: Any = None
        self._warm_frame: Any = None
        self._warm_frame_at: float = 0.0
        self._warm_frame_window_id: Any = None
        self._warm_frame_layout: Any = None
        self._warm_capture_task: asyncio.Task[None] | None = None
        self._cleanup_tasks: set[asyncio.Task] = set()
        # Reuse one direct HTTP provider (and its rolling cross-task context) across tasks.
        self._cached_provider: Provider | None = None
        self._cached_provider_key: tuple[Any, ...] | None = None
        # Reuse one GatewayClient/WebSocket across tasks on this engine.
        self._gateway_client: GatewayClient | None = None
        self._gateway_client_key: tuple[str, str, str, int] | None = None
        self._speech_waiting: asyncio.Event = asyncio.Event()
        self._speech_waiting.set()
        self._native_audio = bytearray()
        self._native_audio_max = 16000 * 2 * 30
        self._speech_gen = 0
        # For a while after a drawing, short requests such as "bigger" refer to it.
        self._drawing_focus_until = 0.0
    # ------------------------------------------------------------------ status
    @property
    def active(self) -> bool:
        return bool(self._runner and not self._runner.done())

    @property
    def recording_active(self) -> bool:
        return self._recorder is not None

    async def revoke_recording(self) -> None:
        """Detach synchronously, then wait for any already-started file write."""
        self.settings.record_trajectory = False
        recorder, self._recorder = self._recorder, None
        if recorder is not None:
            recorder.revoke()
            self._last_frame_rel = self._prev_frame_rel = self._last_recorded_frame_seq = None
        async with self._recording_lock:
            if recorder is not None:
                await asyncio.to_thread(recorder.finish, "revoked")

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
            "vision_only": self.settings.vision_only,
            "policy": self.settings.policy,
            "safety_guards_enabled": self.settings.safety_guards_enabled,
            "screen": list(self.runtime.size),
            "provider": "gateway" if gateway_mode else (self._provider.name if self.active and self._provider else self.settings.provider),
            "model": (self._gateway.route if self._gateway else self.settings.gateway_profile) if gateway_mode else self.settings.effective_model,
            "gateway_mode": gateway_mode,
            "connection": resolve_connection(self.settings, gateway=gateway_mode).public(),
            "continuous": bool(self._continuous and not self._continuous.closing),
            "revision": s.revision if s else 0,
            "read_only": s.scope.read_only if s and self.active else self.settings.policy == "guide",
            "drawing": bool(s and self.active and self.state != "idle" and s.scope.drawing),
            "sketch": bool(s and self.active and self.state != "idle" and s.scope.sketch),
            "drawing_focus_ms": self._drawing_focus_ms(),
            "gateway_url": self.settings.gateway_url if gateway_mode else "",
            "route": self._gateway.route if self._gateway else None,
            "gateway_capabilities": (
                dict(self._gateway.session_capabilities) if gateway_mode and self._gateway else {}
            ),
            "recording": bool(self.settings.record_trajectory),
            "recording_active": self.recording_active,
            "auto_overlay": bool(self.settings.auto_overlay),
            "input_tokens": s.input_tokens if s else 0,
            "output_tokens": s.output_tokens if s else 0,
            "budget_tokens": self.settings.budget_tokens,
            "confirmation": self._pending_confirm_payload,
            "tier": self.last_tier,
            "planner": s.planner if s else "",
            "first_proposal": s.first_proposal if s else "",
            "ownership": self._ownership,
        }

    # ---------------------------------------------------------------- emitting
    async def resume(self) -> bool:
        """Hand control back from USER_OWNED pause to AGENT_OWNED execution."""
        if not self.active or self.state != "paused" or self._ownership != "user":
            return False
        self._phys_mouse_seq = self._safe_physical_mouse_seq()
        self._cursor_baseline = self._safe_cursor_pos()
        self._resume_event.set()
        return True

    async def _emit(self, type_: str, data: dict[str, Any]) -> dict[str, Any]:
        session = self.session
        if session is not None and type_ == "state":
            # A state update describes the current task even while an old turn drains.
            data = {**data, "revision": session.revision,
                    "drawing": session.scope.drawing and data.get("state") != "idle",
                    "sketch": session.scope.sketch and data.get("state") != "idle",
                    "drawing_focus_ms": self._drawing_focus_ms()}
        elif session is not None and type_ in {
            "observation", "model_proposal", "model_completion", "safety", "action", "confirm_request",
            "drawing_checked", "done",
        }:
            turn = self._turn
            data = {
                **data,
                "revision": turn.revision if turn else session.revision,
                "obs_seq": turn.obs_seq if turn else None,
            }
            if type_ == "done":
                data["verification"] = "unknown"
        if type_ == "error":
            logger.warning("Task error: %s", redact(data.get("message", "")))
        elif type_ == "model_format":
            detail = ""
            if "action_index" in data:
                detail = f" (draw action {data['action_index']}"
                if data.get("fields"):
                    detail += ", fields " + ", ".join(data["fields"])
                detail += ")"
            logger.warning("The model's reply was refused: %s%s", data.get("reason"), detail)
        sid = session.id if session else ""
        ts = time.time()
        event: dict[str, Any] = {"session_id": sid, "ts": ts, "type": type_, "data": data}
        if session is not None:
            progress = None
            if self._recorder is not None:
                self._recorder.evidence.event(type_, data, step=session.step, revision=session.revision)
            if type_ in {"action", "usage"}:
                progress = (session.step, session.input_tokens, session.output_tokens)
            stored = self.store.add_event(sid, type_, data, ts, progress=progress)
            event["id"] = stored["id"]
        if self.broadcaster is not None:
            try:
                await self.broadcaster(event)
            except Exception:  # noqa: BLE001
                logger.exception("broadcaster failed")
        return event

    # ------------------------------------------------------------------ control
    def start_task(self, task: str, *, source: str = "text", spoken: bool = False) -> str:
        if self.active:
            raise BusyError("A task is already running. Send guidance or stop it first.")
        task = (task or "").strip()
        route = resolve_connection(self.settings, gateway=self.using_gateway)
        if route.continuous and route.problem:
            raise ValueError(route.problem)
        if self._continuous and self._continuous.speaking:
            raise BusyError("Finish the current utterance before starting a task.")
        native_step = bool(getattr(route, "visual_step", False)) and route.voice == "native"
        if spoken:
            if native_step:
                if source != "voice" or task:
                    raise ValueError("Expected a complete native spoken goal.")
            elif (not route.continuous or not self._continuous or route.voice != "native"
                    or source != "voice" or task):
                raise ValueError("Expected a complete native spoken goal.")
        elif not task:
            raise ValueError("Task text is empty.")
        if not spoken:
            # A typed task must never inherit PCM left over from a cancelled voice clip.
            self._native_audio.clear()
        session = SessionInfo(id=uuid.uuid4().hex[:12], task=task, started_at=time.time(),
                              source=source, spoken=spoken, wants_answer=requests_text_answer(task))
        clears_overlay = bool(answer_dismissal(task)) or self._clears_drawing(task)
        allow_drawing = self.runtime.drawing_overlay() is not None
        session.scope = TaskScope(read_only=self.settings.policy == "guide" or clears_overlay).restrict(
            task, allow_drawing=allow_drawing,
        )
        previous = self.session
        surface = (previous.drawing_surface if previous and previous.status == "done" and previous.scope.drawing
                   else None)
        request = None if spoken or clears_overlay else self._drawing_request(task, source)
        if request and request.edits:
            session.scope = TaskScope(read_only=True)
            session.drawing_request = request
        elif drawing_followup(task) and (surface or self._drawing_kept()):
            session.scope = TaskScope(read_only=True, drawing=True)
            session.resume_surface = surface
            session.drawing_join = True
        elif request:
            session.scope = TaskScope(read_only=True, drawing=True)
            session.drawing_request = request
        elif not clears_overlay:
            # The user moved on, so "undo" belongs to the application again. A new drawing starts its own time.
            self._drawing_focus_until = 0.0
        self.session = session
        self.last_tier = None
        self._current_source = source
        self.state = "running"
        self.stop_reason = None
        self._cancel = asyncio.Event()
        self._confirm_future = None
        self._confirm_id = None
        self._pending_confirm_payload = None
        self._last_confirm_id = None
        self._cursor_baseline = None
        self._phys_mouse_seq = self._safe_physical_mouse_seq()
        self._ownership = "agent"
        self._resume_event = asyncio.Event()
        self._ask_event = asyncio.Event()
        self._stream_task = None
        self._turn = None
        self._gateway_turns = None
        self._prev_frame = None
        self._active_turn_id = None
        self._last_frame_seq = None
        self._last_recorded_frame_seq = None
        self._last_frame_rel = None
        self._prev_frame_rel = None
        self._speech_waiting.set()
        self._recorder = None
        if self.settings.record_trajectory:
            self._recorder = TrajectoryRecorder(
                session.id,
                task=task,
                mode=self.runtime.mode,
                screen_size=self.runtime.size,
                root=self._recordings_dir,
                source=source,
            )
        if self.using_gateway:
            self._provider = None
            if route.continuous:
                self._gateway = self._continuous.client if self._continuous else self._new_live_client()
            elif self._gateway_override is not None:
                self._gateway = self._gateway_override
            else:
                key = (self.settings.gateway_url, self.settings.gateway_token, route.profile,
                       self.settings.gateway_frame_width)
                if self._gateway_client is None or self._gateway_client_key != key:
                    old = self._gateway_client
                    if old is not None:
                        try:
                            task = asyncio.get_running_loop().create_task(old.close())
                            self._cleanup_tasks.add(task)
                            task.add_done_callback(self._cleanup_tasks.discard)
                        except RuntimeError:
                            pass
                    self._gateway_client = GatewayClient.desktop(
                        self.settings.gateway_url,
                        profile=route.profile,
                        token=self.settings.gateway_token,
                        supported_action_types=self.runtime.supported_actions(),
                        max_width=(self.settings.gateway_frame_width or None)
                        if route.qwen4 else None,
                    )
                    self._gateway_client_key = key
                self._gateway = self._gateway_client
            store_provider = "gateway"
            store_model = self.settings.gateway_profile
        else:
            self._gateway = None
            self._provider = self._make_provider()
            store_provider = self._provider.name
            store_model = self.settings.effective_model
        self._safety = SafetyPolicy(self.settings.policy, vision_only=self.settings.vision_only)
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
            "verification": "unknown",
            "text_verification": "unknown",
            "control_verification": "unknown",
            "stop_reason": self.stop_reason,
            "steps": self.session.step,
            "input_tokens": self.session.input_tokens,
            "output_tokens": self.session.output_tokens,
            "events": self.store.get_events(self.session.id),
        }

    def _codex_process(self) -> CodexAppServer:
        if self._codex_server is None:
            self._codex_server = CodexAppServer()
        return self._codex_server

    async def _close_codex(self) -> None:
        if self._codex_server is not None:
            server, self._codex_server = self._codex_server, None
            await server.aclose()

    async def prepare_codex(self) -> None:
        """Warm only a committed direct connection. A missing CLI must not lock the settings page."""
        if not self.settings.direct_codex or self._provider_override is not None:
            await self._close_codex()
            return
        try:
            await self._codex_process().start()
        except ProviderError as exc:
            logger.warning("Codex CLI unavailable: %s", exc)

    def _provider_cache_key(self) -> tuple[Any, ...]:
        s = self.settings
        return (
            s.provider, s.effective_model, s.effective_base_url, s.effective_api_key,
            s.openai_tool_calling, s.openai_json_format,
            s.vision_only, s.custom_instructions, s.memory_enabled,
        )

    def _make_provider(self) -> Provider:
        if self._provider_override is not None:
            return self._provider_override
        if self.settings.direct_codex:
            return create_provider(self.settings, codex_server=self._codex_process())
        if self.settings.provider in {"openai", "deepseek", "anthropic", "gemini"}:
            key = self._provider_cache_key()
            if self._cached_provider is not None and self._cached_provider_key == key:
                return self._cached_provider
            old = self._cached_provider
            if old is not None:
                try:
                    task = asyncio.get_running_loop().create_task(old.aclose())
                    self._cleanup_tasks.add(task)
                    task.add_done_callback(self._cleanup_tasks.discard)
                except RuntimeError:
                    pass
            prov = create_provider(self.settings)
            self._cached_provider = prov
            self._cached_provider_key = key
            return prov
        return create_provider(self.settings)

    def _interrupt_turn(self) -> None:
        """Wake a blocked turn without cancelling an input already sent to the OS."""
        self._prev_frame = None
        if self._gateway_turns:
            self._gateway_turns.stream_enabled.clear()
        if self._confirm_future is not None and not self._confirm_future.done():
            self._confirm_future.set_result(False)
        self._ask_event.set()
        self._cancel_stream()

    def _cancel_stream(self) -> None:
        # Claim cancellation before yielding. A second cancel can interrupt
        # turn/interrupt, thread release or the provider's response cleanup.
        stream, self._stream_task = self._stream_task, None
        if stream is not None and not stream.done():
            stream.cancel()

    def _advance_revision(self, session: SessionInfo) -> None:
        session.revision += 1
        session.planner = session.first_proposal = ""
        session.guide_markers.clear()
        session.drawing_feedback = ""
        self.last_tier = None

    async def _publish_revision(self, session: SessionInfo) -> None:
        # A pending question or confirmation publishes the new revision on resume.
        # Never pair the old prompt with a revision that could answer the next one.
        if self.session is session and self.state in {"running", "paused"}:
            await self._emit("state", {"state": self.state, "session_id": session.id, "reason": "revision_changed"})

    def _interrupted(self, session: SessionInfo) -> bool:
        if self._turn is not None:
            return self._cancel.is_set() or self._turn.revision != session.revision or not self._speech_waiting.is_set()
        # L0 can be interrupted before there is a model observation.
        return self._cancel.is_set() or bool(session.corrections) or not self._speech_waiting.is_set()

    def _clear_warm_frame(self) -> None:
        self._warm_frame = None
        self._warm_frame_at = 0.0
        self._warm_frame_window_id = None
        self._warm_frame_layout = None
        task, self._warm_capture_task = self._warm_capture_task, None
        if task is not None and not task.done():
            task.cancel()

    def prewarm_observation(self) -> None:
        """Capture one in-memory warm frame on speech onset so final transcript skips blocking capture."""
        if self.runtime.mode != "real" or self.active or self.settings_in_front():
            return
        if self._warm_capture_task is not None and not self._warm_capture_task.done():
            return
        if self._warm_frame is not None and (time.monotonic() - self._warm_frame_at) < 0.18:
            return

        async def _capture_warm() -> None:
            try:
                frame = await self.runtime.capture()
                if self.active or self.settings_in_front():
                    return
                self._warm_frame = frame
                self._warm_frame_at = time.monotonic()
                self._warm_frame_window_id = self._foreground_id()
                self._warm_frame_layout = self._display_layout()
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001
                logger.debug("warm observation pre-capture skipped", exc_info=True)

        try:
            self._warm_capture_task = asyncio.get_running_loop().create_task(
                _capture_warm(), name="openskydive-warm-frame",
            )
        except RuntimeError:
            pass

    async def _release_owned_inputs(self) -> bool:
        session = self.session
        release = getattr(self.runtime, "release_inputs", None)
        if release is None:
            return True
        try:
            await release()
        except Exception:
            if session is self.session and self.stop_reason != "input_release_failed":
                self.stop_reason = "input_release_failed"
                self._cancel.set()
                self._interrupt_turn()
                await self._emit("error", {
                    "code": "input_release_failed",
                    "message": "Could not release all held input. Check the keyboard and mouse before continuing.",
                })
            return False
        return session is self.session

    async def settle(self, timeout: float = 3.0) -> None:
        """Wait for a task that has already ended to finish its cleanup."""
        if self.active and self.state == "idle" and self._runner is not asyncio.current_task():
            await asyncio.wait({self._runner}, timeout=timeout)

    async def _finish_task(self, session: SessionInfo, payload: dict[str, Any]) -> str:
        revision = session.revision
        if not await self._release_owned_inputs():
            return "error"
        if self._cancel.is_set():
            return "stopped"
        if session.revision != revision:
            return "replan"
        await self._emit("done", payload)
        return "done"

    async def _stop_gateway_turn(self) -> None:
        # The stop callback and the event consumer can wake concurrently.
        # Claim the turn before yielding so only one cancellation goes out.
        turn_id, self._active_turn_id = self._active_turn_id, None
        if self._gateway is not None and turn_id:
            try:
                await self._gateway.cancel_turn(turn_id, reason=self.stop_reason or "user")
            except Exception:  # noqa: BLE001
                pass

    async def stop(self, reason: str = "user", *, keep_listening: bool = False) -> bool:
        self.discard_pending_audio()
        link = self._continuous
        if link and not keep_listening:
            link.listening = False
        if not self.active:
            if link and not keep_listening:
                await self.close_media()
            return False
        runner = self._runner
        assert runner is not None
        if self.stop_reason != "input_release_failed":
            self.stop_reason = reason
        self._cancel.set()
        self._speech_waiting.set()
        self._clear_warm_frame()
        self._interrupt_turn()
        await self._release_owned_inputs()
        if runner is not self._runner:
            return True
        await self._stop_gateway_turn()
        if runner is not self._runner:
            return True
        await self._emit("stop_requested", {"reason": reason})
        if asyncio.current_task() is runner:
            # stop() called from inside an engine event listener: the runner will
            # notice the cancel flag at its next check; awaiting itself would deadlock.
            return True
        try:
            await runner
        except Exception:  # noqa: BLE001
            logger.exception("runner crashed while stopping")
        if not keep_listening and runner is self._runner:
            await self.close_media()
        return True

    def _drawing_kept(self) -> bool:
        """Whether a finished drawing is still on the screen."""
        snapshot = self.runtime.overlay_snapshot()
        return isinstance(snapshot, dict) and any(item.get("kept") for item in snapshot.get("items", ()))

    def _clears_drawing(self, text: str) -> bool:
        return clear_annotations_requested(text) or (clear_drawing_requested(text) and self._drawing_kept())

    def _drawing_focus_ms(self) -> int:
        """How long short requests such as "bigger" still refer to the last drawing."""
        return max(0, round((self._drawing_focus_until - time.monotonic()) * 1000))

    def _drawing_request(self, text: str, source: str) -> DrawingRequest | None:
        """Whether the user means a finished drawing. Decide before a model or a shortcut sees the request."""
        # Speech that began in time can arrive a little late.
        recent = time.monotonic() < self._drawing_focus_until + DRAWING_GRACE_S if self._drawing_focus_until else False
        if not recent and not self._drawing_kept():
            return None
        overlay = self.runtime.drawing_overlay()
        if overlay is None:
            return None
        request = drawing_request(text, overlay.drawings(), recent=recent, spoken=source == "voice")
        if request is None or request.edits:
            return request
        # A new drawing, a mark on a control or a known shortcut is not a change to this one.
        if TaskScope().restrict(text) != TaskScope() or (
                self.settings.local_fast_commands and not self.settings.vision_only
                and self._local_router.match(text, screen_size=self.runtime.size, runtime_mode=self.runtime.mode,
                                             allow_macros=False, spoken=source == "voice")):
            return None
        return request

    def edit_drawing(self, group_id: str, *, dx: int = 0, dy: int = 0, remove: bool = False) -> int:
        """Apply a local gesture between tasks and return the new focus duration, or zero on rejection."""
        if self.active or self.state != "idle" or not self._drawing_kept():
            return 0
        overlay = self.runtime.drawing_overlay()
        if overlay is None or not overlay.edit_group(group_id, dx=dx, dy=dy, remove=remove):
            return 0
        self._drawing_focus_until = time.monotonic() + DRAWING_FOCUS_S
        return self._drawing_focus_ms()

    async def _change_drawing(self, session: SessionInfo, edits: tuple[DrawingEdit, ...]) -> str:
        """Carry out the user's own words on the overlay. No model, capture or input is involved."""
        overlay = self.runtime.drawing_overlay()
        if overlay is None:
            raise ProviderError("Drawing mode requires an available overlay on the current desktop.")
        text = ""
        changes: list[MarkChange] = []

        def apply() -> str:
            """Apply the collected changes as one step that the user can take back."""
            if not changes:
                return text
            batch, changes[:] = tuple(changes), []
            if not overlay.drawings():
                return "There is no drawing on the screen."
            if not overlay.change_drawing(session.drawing_request.number, batch):
                first = batch[0]
                return ("The drawing already fills the screen." if first.scale > 1 else
                        "The drawing can't get any smaller." if first.scale < 1 else
                        "There is nothing left to remove." if first.remove else
                        "The drawing is already there.")
            if len(batch) > 1:
                return "Changed the drawing. Say “undo” to go back."
            change = batch[0]
            return ("Removed the last stroke. Say “undo” to bring it back." if change.marks else
                    "Removed the drawing. Say “undo” to bring it back." if change.remove else
                    "Made it bigger. Say “undo” to go back." if change.scale > 1 else
                    "Made it smaller. Say “undo” to go back." if change.scale < 1 else
                    "Moved it. Say “undo” to go back.")

        for edit in edits:
            if edit.op in {"reshape", "remove", "last_mark"}:
                changes.append(MarkChange(
                    marks=(-1,) if edit.op == "last_mark" else (), remove=edit.op != "reshape", scale=edit.scale,
                    dx=edit.right * overlay.width, dy=edit.down * overlay.height, place=edit.place,
                ))
                continue
            text = apply()
            if edit.op == "undo":
                steps = sum(overlay.undo_drawing() for _ in range(edit.times))
                text = "Undone. Say “redo” to change it back." if steps else "There is nothing to undo."
            elif edit.op == "redo":
                # Right after a change, "restore" can only mean the drawing as it was before.
                restored = overlay.redo_drawing() or overlay.undo_drawing()
                text = "Restored the drawing." if restored else "There is nothing to restore."
            elif edit.op == "clear":
                await self.clear_annotations()
                text = "Cleared the drawings. Say “undo” to bring them back."
            else:
                text = "OK. The drawing stays."
        text = apply()
        self._drawing_focus_until = time.monotonic() + DRAWING_FOCUS_S
        await self._publish_overlay_snapshot(session.step)
        return await self._finish_task(session, {
            "step": 0, "session_id": session.id, "reason": "drawing_changed", "text": text,
        })

    async def clear_annotations(self) -> None:
        """Retire an active drawing before clearing so pending marks cannot reappear."""
        session = self.session
        if self.active and session and session.scope.drawing:
            await self.stop("user", keep_listening=True)
        if self.session is session:
            if self._drawing_kept():
                # "Undo" can bring the drawings back.
                self._drawing_focus_until = time.monotonic() + DRAWING_FOCUS_S
            self.runtime.clear_annotations()
            await self._emit("annotation_clear", {})

    async def send_message(self, text: str, *, source: str = "text") -> bool:
        """Accept guidance, question replies, or text confirmation decisions; voice replies require ``waiting_user`` or active B steering and cannot authorize confirmations."""
        text = (text or "").strip()
        if not text or not self.active or self.session is None or self._cancel.is_set():
            return False
        route = resolve_connection(self.settings, gateway=self.using_gateway)
        # While a question is open, a bare "clear" can be its answer.
        if (clear_annotations_requested(text) and (self.session.scope.drawing or self._drawing_kept())
                or self.state == "running" and self.session.scope.drawing and clear_drawing_requested(text)):
            await self.clear_annotations()
            return True
        if drawing_withdrawal(text) and self.session.scope.drawing:
            return await self.stop("voice_stop" if source == "voice" else "user", keep_listening=source == "voice")
        if source == "voice":
            continuous_steering = (
                self._continuous is not None
                and self._continuous.bound
                and isinstance(self._gateway_turns, ContinuousTurns)
                and self.state == "running"
            )
            if self.state != "waiting_user" and not continuous_steering:
                return False
            if route.mode == "step" and standalone_withdrawal(text):
                return await self.stop("voice_stop", keep_listening=True)
        # Capture the ID before yielding to the broadcaster. A delayed answer
        # must never approve or dismiss the next request.
        if (
            self.state == "waiting_confirmation"
            and self._confirm_future is not None
            and not self._confirm_future.done()
        ):
            cleaned_confirm = text.lower().strip("，,。.！!？?、~… \t\n")
            approve_set = {
                "确认", "确定", "好的", "好", "可以", "行", "是", "是的", "对",
                "发送", "发", "继续", "允许", "同意", "点吧", "执行",
                "ok", "okay", "yes", "yeah", "yep", "confirm", "approve", "send", "continue", "go", "go ahead",
            }
            deny_set = {
                "取消", "不要", "别发", "别点", "拒绝", "算了", "不", "不行", "不是", "不同意",
                "no", "nope", "cancel", "deny", "reject", "abort", "dont", "don't",
            }
            request_id = self._confirm_id
            if cleaned_confirm in approve_set:
                if self._requires_bound_approval():
                    return False
                await self._emit("user_message", {"text": text, "source": "text", "confirm": "approve"})
                return self.resolve_confirmation(True, request_id)
            if cleaned_confirm in deny_set:
                await self._emit("user_message", {"text": text, "source": "text", "confirm": "deny"})
                return self.resolve_confirmation(False, request_id)
        if source == "text" and standalone_withdrawal(text) and route.mode == "step":
            return await self.stop("user")
        # The pointer used to submit an answer belongs to the question. Take
        # this sample before waking the runner so later movement still pauses.
        if (self.state == "waiting_user" and self._ownership == "agent"
                and self.settings.active_takeover_guard and self.runtime.mode == "real"
                and not self._safe_mouse_button_down()):
            self._phys_mouse_seq = self._safe_physical_mouse_seq()
            self._cursor_baseline = self._safe_cursor_pos() or self._cursor_baseline
        session = self.session
        scope = session.scope.restrict(text, allow_drawing=self.runtime.drawing_overlay() is not None)
        switching_view = scope.drawing != session.scope.drawing
        if switching_view and session.scope.drawing:
            # Movement during the drawing was free. Watch from here on.
            self._phys_mouse_seq = self._safe_physical_mouse_seq()
            # The request is no longer a change to a drawing, and "undo" belongs to the application again.
            session.drawing_request, session.drawing_changed = None, False
            self._drawing_focus_until = 0.0
        # Invalidate the old plan before yielding to any event listener.
        speech_gen = self._speech_gen
        self._advance_revision(session)
        if self._recorder is not None:
            self._recorder.evidence.corrected(session.revision, "guidance")
        session.scope = scope
        # A reply to a clarification supplies content for the existing request.
        if self.state != "waiting_user":
            session.wants_answer = requests_text_answer(text)
        session.latest_guidance = scope.planning_text(text)
        session.corrections.append(session.latest_guidance)
        session.correction_step = session.step
        self._interrupt_turn()
        if switching_view:
            session.pending_inspect_crop = session.last_pointer_xy = None
            session.drawing_marks = 0
            self._last_frame_rel = self._prev_frame_rel = None
            await self._finish_drawing(session)
        if not await self._release_owned_inputs():
            return False
        await self._emit("user_message", {"text": text, "source": source})
        if route.mode == "step":
            await self._publish_revision(session)
        if (self._continuous is not None and self._continuous.bound
                and isinstance(self._gateway_turns, ContinuousTurns)):
            try:
                await self._continuous.steer_goal(text)
            except Exception as exc:  # noqa: BLE001
                logger.warning("continuous steer_goal failed: %s", exc)
        # Another onset can arrive while a different client is sending guidance.
        if self.session is session and self._speech_gen == speech_gen:
            self._speech_waiting.set()
        if self.settings.memory_enabled:
            m = _MEMORY_RE.match(text)
            if m:
                content = m.group(1).strip()
                if content:
                    self.store.add_memory(content)
                    await self._emit("memory", {"text": content, "action": "added"})
        return True

    def _new_live_client(self) -> GatewayClient:
        plan = resolve_connection(self.settings, gateway=True)
        return self._gateway_override or GatewayClient.continuous(
            self.settings.gateway_url, token=self.settings.gateway_token,
            supported_action_types=self.runtime.supported_actions(),
            max_width=(self.settings.gateway_frame_width or None)
            if plan.qwen4 else None,
        )

    def _capture_block(self, *, preview: bool = False) -> str:
        if self.state in {"paused", "waiting_confirmation", "waiting_user"}:
            return "paused"
        if self.runtime.mode != "real":
            return ""
        if not self.settings.safety_guards_enabled:
            return ""
        title, owned = self.runtime.capture_foreground()
        task = self.session
        local_read_only = (
            not preview and self.active and task is not None and task.source == "text" and task.scope.read_only
            and self._gateway is not None and self._gateway.loopback
            and not (self._continuous and self._continuous.listening)
            and self._recorder is None and not self.settings.record_trajectory
        )
        # Custom focus-guard title keywords are part of the safety layer and
        # become inert under policy='off'. The hard settings/config document
        # guard in capture_block_reason remains enforced.
        keywords = self.settings.focus_guard_windows if self.settings.safety_guards_enabled else ""
        return capture_block_reason(title, owned, keywords, local_read_only=local_read_only)

    def _suspend_capture(self) -> bool:
        return bool(self._capture_block())

    def _suspend_background_frames(self) -> bool:
        # The continuous pump also checks this after an in-flight desktop capture.
        return bool(self.active and self.session and self.session.scope.drawing) or self._suspend_capture()

    def _can_share_controls(self) -> bool:
        """An injected gateway client must also match the saved destination."""
        if self.runtime.mode != "real" or not self.settings.controls_shared:
            return False
        if self.using_gateway:
            return bool(self.settings.gateway_url
                        and getattr(self._gateway, "gateway_url", "") == self.settings.gateway_url)
        return not self.settings.gateway_url

    async def open_media(self, *, listening: bool = True) -> ContinuousTurns:
        """Called on explicit microphone activation or when starting a keyboard task."""
        async with self._opening_media:
            route = resolve_connection(self.settings, gateway=self.using_gateway)
            if (not route.continuous or route.problem or (listening and route.voice == "off")):
                raise ValueError(route.problem or "Continuous input is disabled")
            if self._continuous:
                self._continuous.check()
                if listening:
                    self._continuous.listening = True
                return self._continuous
            client = self._gateway or self._new_live_client()
            live = ContinuousTurns(client, self.settings, route)
            self._continuous = live

            def failed(reason: str) -> None:
                if self._continuous is live:
                    self._cancel.set()
                    self._interrupt_turn()
                    asyncio.create_task(self._failed_media(live, reason))

            try:
                await live.start(self.runtime, self._suspend_background_frames, failed, listening=listening)
                if self._continuous is not live:
                    raise GatewayConnectionError("Media activation was cancelled")
                return live
            except BaseException:
                if self._continuous is live:
                    await self.close_media()
                else:
                    await live.close()
                raise

    async def _failed_media(self, link: ContinuousTurns, reason: str) -> None:
        if self._continuous is not link:
            return
        await self.stop("media_failed")
        if self._continuous is None and self.broadcaster:
            data = {"message": reason}
            if link.failure_code:
                data["code"] = link.failure_code
            await self.broadcaster({"type": "media_failed", "data": data, "ts": time.time()})

    async def close_media(self) -> None:
        live, self._continuous = self._continuous, None
        if live:
            # Revoke capture synchronously. A closing HUD may cancel its request
            # while the gateway is still acknowledging media eviction.
            live.revoke()
            cleanup = asyncio.create_task(live.close(), name="continuous-close")
            self._media_closures.add(cleanup)
            cleanup.add_done_callback(self._media_closures.discard)
        # Engine shutdown also drains transports detached by an earlier stop.
        for pending in tuple(self._media_closures):
            await asyncio.shield(pending)

    async def pause_for_speech(self) -> None:
        """Cancel the active continuous turn and await spoken steering without clearing the goal."""
        live = self._continuous
        if live is None or not self.active or self._cancel.is_set():
            return
        if not live.bound or self._gateway_turns is not live:
            await self.stop("speech_onset", keep_listening=True)
            return
        self._speech_gen += 1
        if not self._speech_waiting.is_set():
            # The local onset and recognizer can both announce the same phrase.
            return
        self._speech_waiting.clear()
        turn_id = self._active_turn_id
        self._interrupt_turn()
        await live.interrupt_turn(turn_id)

    async def speech_started(self, *, pcm: bool) -> None:
        """Invalidate every pre-speech proposal before waiting for a transcript or network."""
        live = self._continuous
        if live is None or not live.listening or (pcm and live.plan.voice != "native"):
            raise GatewayConnectionError("No authorized microphone session")
        live.check()
        if live.speaking:
            return
        live.speaking = True
        capture_ms = int(time.monotonic() * 1000)
        if self.active:
            if not pcm:
                await self.pause_for_speech()
            else:
                await self.stop("speech_onset", keep_listening=True)
        if pcm:
            try:
                await live.client.begin_speech(capture_ms)
            except Exception:
                live.speaking = False
                raise

    async def speech_ended(self, *, pcm: bool) -> None:
        live = self._continuous
        if live is None or not live.speaking or pcm != (live.plan.voice == "native"):
            raise GatewayConnectionError("Speech endpoint does not match an active utterance")
        live.check()
        if pcm:
            try:
                await live.client.end_audio()
            except Exception:
                live.speaking = False
                raise
        if live is not self._continuous or not live.listening:
            live.speaking = False
            raise GatewayConnectionError("Microphone was closed")
        live.speaking = False
        # Silence ends capture. Only accepted guidance may resume an interrupted goal.
        if pcm:
            self.start_task("", source="voice", spoken=True)

    def discard_pending_audio(self) -> None:
        """Reset stray PCM marker and buffered step audio on stop or a destination change."""
        self._unexpected_pcm = False
        self._native_audio.clear()

    async def send_audio(self, pcm16: bytes) -> None:
        """Forward raw PCM16 16kHz mono microphone audio to gateway or realtime hook."""
        if not pcm16:
            return
        route = resolve_connection(self.settings, gateway=self.using_gateway)
        if route.continuous:
            live = self._continuous
            if live is None or not live.speaking or route.voice != "native":
                raise GatewayConnectionError("Start native speech before sending audio")
            live.check()
            await live.client.send_audio(pcm16)
            return
        if not route.accepts_live_pcm:
            # Ignore stray microphone packets on A. The legacy auto client
            # still needs an explicit rejection instead of a transcript retry.
            if self.using_gateway and route.profile == "auto" and self.settings.voice_input == "auto" and not self.active:
                self._unexpected_pcm = True
            return
        if self._gateway is not None and self._gateway.connected and self._gateway.session_id:
            try:
                await self._gateway.send_audio(pcm16)
            except Exception:  # noqa: BLE001
                logger.debug("gateway audio forwarding failed", exc_info=True)
            return
        if getattr(route, "visual_step", False) and route.voice == "native":
            self._native_audio.extend(pcm16)
            if len(self._native_audio) > self._native_audio_max:
                del self._native_audio[: len(self._native_audio) - self._native_audio_max]
            return
        if self.realtime is not None:
            try:
                await self.realtime.send_audio(pcm16)
            except Exception:  # noqa: BLE001
                logger.debug("realtime audio forwarding failed", exc_info=True)

    async def end_audio(self) -> None:
        if self._gateway is not None and self._gateway.connected and self._gateway.session_id:
            try:
                await self._gateway.end_audio()
            except Exception:  # noqa: BLE001
                pass
            return
        route = resolve_connection(self.settings, gateway=self.using_gateway)
        if getattr(route, "visual_step", False) and route.voice == "native" and not self.active:
            if len(self._native_audio) < _NATIVE_AUDIO_MIN_BYTES:
                # A tap or stray noise must not open a session the gateway will reject as truncated.
                self._native_audio.clear()
                return
            self.start_task("", source="voice", spoken=True)

    def _requires_bound_approval(self) -> bool:
        return self.runtime.mode != "virtual"

    def can_auto_confirm(self, request_id: str) -> bool:
        """Keep unattended approval limited to ordinary prompts on the current request."""
        payload = self._pending_confirm_payload
        if not payload or not request_id or request_id != self._confirm_id or request_id != payload.get("request_id"):
            return False
        if self.runtime.mode == "virtual":
            return not self._requires_bound_approval()
        tiers = payload.get("tiers") or []
        return (payload.get("category") == "strict" and len(tiers) == 1
                and tiers[0].get("tier") == 1 and tiers[0].get("decision") == "confirm"
                and tiers[0].get("category") == "strict")

    def resolve_confirmation(self, approved: bool, request_id: str | None = None, *, hud_click: bool = False,
                             hud_hotkey: bool = False, alternative: str = "", voice_text: str | None = None) -> bool:
        if type(approved) is not bool or self._confirm_future is None or self._confirm_future.done():
            return False
        if request_id is not None and (not isinstance(request_id, str) or request_id != self._confirm_id):
            return False
        if approved and self._requires_bound_approval() and (
            not request_id or not self._pending_confirm_payload
            or self._pending_confirm_payload.get("request_id") != request_id
        ):
            return False
        # A global shortcut needs no mouse input. Preserve any concurrent takeover.
        if not hud_hotkey and (approved or alternative) and request_id and self._confirmation_presses is not None:
            seq = (
                self.runtime.approval_click_seq(self._confirmation_presses)
                if hud_click
                else self._safe_physical_mouse_seq()
            )
            if seq is not None and seq > self._phys_mouse_seq:
                self._phys_mouse_seq = seq
            self._cursor_baseline = self._safe_cursor_pos() or self._cursor_baseline
        self._confirm_future.set_result(alternative or bool(approved))
        return True

    async def close(self) -> None:
        self._unexpected_pcm = False
        self._clear_warm_frame()
        if self.active:
            await self.stop("shutdown")
        await self.close_media()
        if self._provider is not None and self._provider is not self._cached_provider:
            try:
                await self._provider.aclose()
            except Exception:  # noqa: BLE001
                pass
        if self._cached_provider is not None:
            try:
                await self._cached_provider.aclose()
            except Exception:  # noqa: BLE001
                pass
            self._cached_provider = None
            self._cached_provider_key = None
        await self._close_codex()
        if self._grounder is not None:
            try:
                await self._grounder.aclose()
            except Exception:  # noqa: BLE001
                pass
            self._grounder = None
        if self._gateway_client is not None:
            try:
                await self._gateway_client.close()
            except Exception:  # noqa: BLE001
                pass
            self._gateway_client = None
            self._gateway_client_key = None
        if self._cleanup_tasks:
            await asyncio.gather(*list(self._cleanup_tasks), return_exceptions=True)
            self._cleanup_tasks.clear()

    def _planner_metadata(self, *, initial: bool = False) -> dict[str, Any]:
        """Use one observation boundary for both direct and gateway planners."""
        restrictions = self.session.scope.metadata() if self.session else {}
        # Target guidance can still use the simulator's existing hints outside
        # vision-only mode. A free sketch never needs simulated application state.
        virtual_guide = self.runtime.mode == "virtual" and self.session and self.session.scope.multi_location
        if self.settings.vision_only or (restrictions.get("drawing") and (initial or not virtual_guide)):
            # Only the current observation can select the drawing view. An initial
            # session flag would survive a later request to point at a control.
            if initial:
                restrictions.pop("drawing", None)
            return {"mode": self.runtime.mode, "vision_only": self.settings.vision_only, **restrictions}
        # Only a pinned observation may supply verified control hints. Do not
        # inherit a backend's raw element lists or its own retry directions.
        meta = observation_metadata(self.runtime.metadata())
        if client_settings_visible(str(meta.get("active_window") or "")):
            meta.pop("active_window")
        meta.update(restrictions)
        meta.setdefault("mode", self.runtime.mode)
        if "targets" in meta:
            meta["virtual_state"] = {k: v for k, v in meta.items() if k not in {"targets", "mode"}}
        return meta

    def _planner_history(self, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.settings.vision_only and not (self.session and self.session.scope.drawing):
            return list(events)
        # Receipts can reveal file names, window titles or even a simulator's
        # exact state. A delivered input is not proof of completing the task.
        return [
            {k: item[k] for k in ("step", "action", "norm_action", "describe", "ok", "kind", "screen_changed", "repeat_warning") if k in item}
            for item in events
        ]

    @property
    def _use_shortcuts(self) -> bool:
        scope = self.session.scope if self.session else TaskScope()
        return self.settings.local_fast_commands and not self.settings.vision_only and not scope.read_only

    def _get_grounder(self) -> GroundingRefiner:
        if self.settings.direct_codex:
            # A previously configured visual refiner is a separate screenshot destination.
            return GroundingRefiner(anchor_enabled=self.settings.grounding_anchor and not self.settings.vision_only)
        if (
            self._grounder is None
            or self._grounder.anchor_enabled != (self.settings.grounding_anchor and not self.settings.vision_only)
            or self._grounder.base_url != self.settings.grounder_base_url.rstrip("/")
            or self._grounder.model != self.settings.grounder_model
            or self._grounder.api_key != self.settings.effective_grounder_api_key
            or self._grounder.zoom_crop != bool(self.settings.grounder_zoom_crop)
        ):
            old_grounder = self._grounder
            if old_grounder is not None:
                try:
                    task = asyncio.get_running_loop().create_task(old_grounder.aclose())
                    self._cleanup_tasks.add(task)
                    task.add_done_callback(self._cleanup_tasks.discard)
                except RuntimeError:
                    pass
            self._grounder = GroundingRefiner(
                anchor_enabled=(self.settings.grounding_anchor and not self.settings.vision_only),
                base_url=self.settings.grounder_base_url,
                model=self.settings.grounder_model,
                api_key=self.settings.effective_grounder_api_key,
                zoom_crop=bool(self.settings.grounder_zoom_crop),
            )
        return self._grounder

    async def _try_l0_local_commands(
        self,
        session: SessionInfo,
        *,
        override_text: str | None = None,
    ) -> str | None:
        """L0 zero-screenshot deterministic fast path (still runs full safety & audit)."""
        if not self._use_shortcuts:
            return None
        target_text = override_text if override_text is not None else session.task
        plans = self._local_router.match(
            target_text,
            screen_size=self.runtime.size,
            runtime_mode=self.runtime.mode,
            allow_macros=False,
            spoken=session.source == "voice" and override_text is None,
        )
        if not plans:
            return None
        if self.settings.active_takeover_guard and self.runtime.mode == "real" and self._cursor_baseline is None:
            self._cursor_baseline = self._safe_cursor_pos()
        is_mid_session = override_text is not None
        tier_info = {
            "tier": "L0",
            "action_tier": "L0",
            "reason": (
                "L0 mid-session local command bypass"
                if is_mid_session
                else "L0 zero-screenshot local command bypass"
            ),
            "complexity": 0,
            "budget_ms": 0,
        }
        session.planner = "l0"
        self.last_tier = tier_info
        await self._emit("tier", tier_info)
        wrote_input = False
        for plan in plans:
            if self._cancel.is_set():
                return "stopped"
            outcome = await self._handle_plan(session, None, plan)
            if outcome == "continue":
                if session.history and not session.history[-1].get("ok", True):
                    if not wrote_input:
                        return None  # Pre-input L0 failure transparently falls back to VLM.
                    await self._emit("error", {
                        "message": "Local command failed after possible input. Check the desktop before retrying.",
                        "code": "local_command_incomplete",
                    })
                    return "error"
                wrote_input |= plan.action.type in GUIDE_BLOCKED_INPUTS and self.settings.policy != "guide"
                self._local_router.record_completed(plan.action)
                continue
            if outcome == "takeover":
                await self._wait_for_mouse_idle(session, self._safe_cursor_pos() or (0, 0))
                if not session.corrections:
                    return "stopped"
                return None
            if outcome in {"done", "stopped", "error"}:
                return outcome
            # User sent mid-task guidance -> hand over to full model loop.
            return None
        return "done"

    def _local_guidance(self, session: SessionInfo) -> str | None:
        """Only explicit direction guidance may replace the current task locally."""
        if not session.corrections or not self._use_shortcuts or session.scope.single_location:
            return None
        latest = session.corrections[-1]
        plans = self._local_router.match(
            latest,
            screen_size=self.runtime.size,
            runtime_mode=self.runtime.mode,
            allow_macros=False,
        )
        if not plans or len(plans) < 2 or plans[-1].action.type != "done":
            return None
        if any(p.action.type != "key" or p.action.keys not in {"up", "down", "left", "right"} for p in plans[:-1]):
            return None
        return latest

    async def _try_l0_corrections(self, session: SessionInfo) -> str | None:
        latest = self._local_guidance(session)
        if latest is None:
            return None
        saved = list(session.corrections)
        session.corrections.clear()
        outcome = await self._try_l0_local_commands(session, override_text=latest)
        if outcome is None and not session.corrections:
            # L0 failed (e.g., open_app shortcut missing) -> restore corrections for VLM fallback.
            session.corrections.extend(saved)
        return outcome

    # ------------------------------------------------------------- session loop
    async def _run_session(self, session: SessionInfo) -> None:
        self._hud_dodged_turn = None
        try:
            if not await self._release_owned_inputs():
                session.status = "error"
                return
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
                    "safety_guards_enabled": self.settings.safety_guards_enabled,
                    "recording": self._recorder is not None,
                },
            )
            await self._emit("task", {
                "text": session.task, "source": session.source, "read_only": session.scope.read_only,
            })
            if self._cancel.is_set():
                session.status = "stopped"
                return
            route = resolve_connection(self.settings, gateway=self.using_gateway)
            final_transcript = session.source == "voice" and not session.spoken and route.mode == "step"
            if not session.spoken and not session.revision and (dismiss := answer_dismissal(session.task)):
                # Only fresh user tasks can dismiss cards. Replies to questions and model text are data.
                outcome = await self._finish_task(session, {
                    "step": 0, "session_id": session.id, "reason": "answer_clear", "all": dismiss == "all",
                    "text": "Dismissed all answers." if dismiss == "all" else "Dismissed the answer.",
                })
                if outcome != "replan":
                    session.status = outcome
                    return
            if not session.spoken and not session.revision and self._clears_drawing(session.task):
                drawn = self._drawing_kept()
                await self.clear_annotations()
                session.status = await self._finish_task(session, {
                    "step": 0, "session_id": session.id, "reason": "annotation_clear",
                    "text": "Cleared the drawings. Say “undo” to bring them back." if drawn
                    else "Cleared the desktop annotations.",
                })
                return
            if session.drawing_request and session.drawing_request.edits:
                session.status = await self._change_drawing(session, session.drawing_request.edits)
                return
            if session.drawing_edit and not getattr(self._provider, "edits_drawings", False):
                if not adds_to_drawing(session.task):
                    await self._emit("error", {
                        "code": "drawing_edit_unsupported",
                        "message": "This connection can't change part of a drawing. Resize, move or remove the whole drawing instead.",
                    })
                    session.status = "error"
                    return
                # Any connection can add marks to the drawing.
                session.drawing_request, session.drawing_join = None, True
            if (drawing_withdrawal(session.task) or
                    ((final_transcript or (session.source == "text" and route.mode == "step"))
                     and standalone_withdrawal(session.task))):
                await self.stop("voice_stop" if final_transcript else "user", keep_listening=final_transcript)
                session.status = "stopped"
                return
            if route.continuous and (reason := self._capture_block()):
                session.status = await self._protected_stop(reason)
                return
            if self._unexpected_pcm and session.source == "voice":
                raise ProtocolError(UNSUPPORTED_CAPABILITY, "Choose an explicit audio input before sending PCM.")
            l0_status = None
            if not session.revision and not session.spoken:
                l0_status = await self._try_l0_local_commands(session)
            session.status = l0_status or await self._run_turns(session)
        except asyncio.CancelledError:
            session.status = "stopped"
            self.stop_reason = self.stop_reason or "cancelled"
        except PageChanged as exc:
            session.status = "error"
            await self._emit("error", {"code": "control_changed", "cause": "navigation_changed", "message": str(exc)})
        except SurfaceChanged as exc:
            session.status = "error"
            await self._emit("error", {"code": "control_changed", "cause": exc.cause, "message": str(exc)})
        except DisplayUnavailable as exc:
            session.status = "error"
            await self._emit("error", {"code": exc.code, "message": str(exc)})
        except (ProviderError, GatewayConnectionError, ProtocolError) as exc:
            session.status = "error"
            hint = getattr(exc, "hint", "")
            code = getattr(exc, "code", None)
            if isinstance(exc, GatewayConnectionError) and code in (None, "", "connection_failed"):
                code = "gateway_lost"
            payload = {"message": str(exc), "hint": hint}
            if isinstance(code, str) and code in _SERVICE_ERROR_CODES:
                payload["code"] = code
            await self._emit("error", payload)
        except Exception as exc:  # noqa: BLE001
            session.status = "error"
            logger.exception("agent session crashed")
            await self._emit("error", {"message": f"Internal error: {type(exc).__name__}: {exc}"})
        finally:
            # Pre-session PCM belongs to this attempt, including rejected sessions
            # and local commands that never entered the gateway loop.
            self.discard_pending_audio()
            self._turn = None
            session.click_views.clear()
            if not await self._release_owned_inputs() or self.stop_reason == "input_release_failed":
                session.status = "error"
            await self._finish_drawing(session)
            if isinstance(self._gateway_turns, ContinuousTurns):
                link = self._gateway_turns
                try:
                    await link.finish_goal()
                except Exception:
                    link.listening = False
                    logger.warning("Discarding continuous session after a failed goal reset")
                if not link.listening and self._continuous is link:
                    await self.close_media()
                self._gateway_turns = None
            elif self._gateway_turns is not None:
                await self._gateway_turns.close()
                self._gateway_turns = None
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
                self.stop_reason = self.stop_reason or "cancelled"
                if self._continuous and self._continuous.plan.voice != "native":
                    # A cancelled correction may never send a speech endpoint.
                    self._continuous.speaking = False
                await self._emit("stopped", {"reason": self.stop_reason, "session_id": session.id})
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
                    "verification": "unknown",
                    "text_verification": "unknown",
                    "control_verification": "unknown",
                    "stop_reason": self.stop_reason,
                    "steps": session.step,
                    "input_tokens": session.input_tokens,
                    "output_tokens": session.output_tokens,
                },
            )
            recorder, self._recorder = self._recorder, None
            if recorder is not None:
                try:
                    async with self._recording_lock:
                        rec_path = await asyncio.to_thread(recorder.finish, session.status)
                    await self._emit(
                        "recording_saved",
                        {
                            "session_id": session.id,
                            "path": str(rec_path),
                            "steps": recorder.step_count,
                        },
                    )
                except Exception:  # noqa: BLE001
                    logger.debug("failed to finalize trajectory recording", exc_info=True)
            if self._provider is not None and self._provider_override is None:
                if self._provider is self._cached_provider:
                    done_hook = getattr(self._provider, "on_task_complete", None)
                    if callable(done_hook):
                        try:
                            done_hook(status=session.status)
                        except TypeError:
                            done_hook()
                else:
                    try:
                        await self._provider.aclose()
                    except Exception:  # noqa: BLE001
                        pass
            if self._continuous and self._continuous.client is self._gateway:
                self._gateway = None
            if self._gateway is not None and self._gateway_override is None:
                try:
                    # Keep the persistent WebSocket/HTTP pool for the next task and only
                    # retire this gateway session; close() releases the transport.
                    await self._gateway.close_session()
                except Exception:  # noqa: BLE001
                    pass
                self._gateway = None

    async def _open_gateway(self, session: SessionInfo) -> GatewayTurns:
        assert self._gateway is not None
        # Drawing guidance belongs to the observation. A correction can change
        # the image source without replacing the gateway session.
        instructions = self.settings.custom_instructions
        if not session.scope.drawing:
            instructions = session.scope.instructions(instructions)
        if resolve_connection(self.settings, gateway=True).continuous:
            live = self._continuous or await self.open_media(listening=False)
            self._gateway_turns = live
            created = await live.bind_goal(
                session.planning_task, spoken=session.spoken,
                instructions=instructions,
                metadata=self._planner_metadata(initial=True),
            )
            await self._emit("gateway_session", created)
            return live
        link = GatewayTurns(self._gateway, self.settings, resolve_connection(self.settings, gateway=True))
        self._gateway_turns = link
        task_text = session.planning_task
        if session.spoken and not task_text.strip():
            task_text = "Voice command."
        created = await link.open(
            task_text,
            instructions=instructions,
            transcript=session.source == "voice",
            has_audio=bool(self._native_audio),
            metadata=self._planner_metadata(initial=True),
        )
        if self._native_audio:
            pcm = bytes(self._native_audio)
            self._native_audio.clear()
            for i in range(0, len(pcm), 32000):
                await link.client.send_audio(pcm[i:i + 32000])
            await link.client.end_audio()
        await self._emit("gateway_session", created)
        link.start_pump(self.runtime, int(created["capabilities"].get("max_fps") or 4))
        return link

    async def _open_gateway_with_retry(self, session: SessionInfo) -> GatewayTurns:
        """Retry a short model-service or gateway outage before the task has done anything."""
        for attempt in range(3):
            try:
                return await self._open_gateway(session)
            except (ProtocolError, GatewayConnectionError, ProviderError, asyncio.TimeoutError) as exc:
                timed_out = isinstance(exc, asyncio.TimeoutError)
                failure = (ProtocolError(MODEL_UNAVAILABLE, "Timed out waiting for the model service.",
                                         retryable=True) if timed_out else exc)
                if (not _transient_service_error(failure) or attempt >= 2
                        or self._interrupted(session)):
                    if timed_out:
                        raise ProtocolError(MODEL_UNAVAILABLE, "Timed out waiting for the model service.",
                                            retryable=False) from exc
                    raise
                old, self._gateway_turns = self._gateway_turns, None
                if old is not None:
                    try:
                        await old.client.close_session()
                    except Exception:  # noqa: BLE001
                        pass
                    try:
                        await old.close()
                    except Exception:  # noqa: BLE001
                        pass
                delay_s = 1.0 if attempt == 0 else 2.0
                await self._emit("reobserve", {
                    "reason": "transient_provider_error",
                    "attempt": attempt + 1,
                    "status": getattr(failure, "status", None),
                })
                await self.runtime.sleep_interruptible(
                    int(round(min(5.0, delay_s) * 1000)) if self.runtime.mode == "real" else 50,
                    lambda: self._interrupted(session),
                )
                if self._interrupted(session):
                    raise failure
        raise ProtocolError(MODEL_UNAVAILABLE, "The model service did not recover.", retryable=False)

    async def _run_turns(self, session: SessionInfo) -> str:
        """Both drivers use the same observation, revision, proposal and dispatch checks."""
        link = await self._open_gateway_with_retry(session) if self._gateway is not None else None
        seen_revision = -1
        stale_retries = 0
        transient_retries = 0
        format_retry: tuple[int, int, str] | None = None
        while not self._cancel.is_set():
            if not self._speech_waiting.is_set():
                try:
                    await asyncio.wait_for(self._speech_waiting.wait(), timeout=_SPEECH_FINAL_TIMEOUT_S)
                except asyncio.TimeoutError:
                    if not self._speech_waiting.is_set() and not self._cancel.is_set():
                        await self.stop("speech_timeout", keep_listening=True)
                continue
            if session.step >= self.settings.max_steps:
                await self._emit("error", {
                    "message": f"Reached the maximum of {self.settings.max_steps} steps.",
                    "hint": "Raise 'Max steps' in Settings if this task legitimately needs more actions.",
                })
                return "error"
            if session.step and self._guards_mouse():
                pos = self._detect_mouse_takeover(self._cursor_baseline)
                if pos is not None:
                    await self._wait_for_mouse_idle(session, pos)
                    continue
            if session.corrections and seen_revision != session.revision:
                seen_revision = session.revision
                status = await self._try_l0_corrections(session)
                if status is not None:
                    return status
                if seen_revision != session.revision:
                    continue

            revision = session.revision
            step_before = session.step
            if session.drawing_changed:
                # The last attempt was cut short. Start again from the drawing as it was.
                self._reset_drawing_edit(session)
            turn = await self._observe_turn(session)
            if revision != session.revision or self._cancel.is_set():
                # Never bind a correction to a frame captured before it arrived.
                continue
            if turn is None or self.settings_in_front():
                outcome = await self._protected_document(session)
                if outcome == "replan":
                    continue
                return outcome
            if format_retry and format_retry[:2] != (session.step, revision):
                format_retry = None
                self._last_format_error = ""
            if format_retry:
                turn.context.metadata["retry_envelope"] = True
                rejection = format_retry[2]
                if rejection == "truncated":
                    turn.context.metadata["retry_truncated"] = True
                elif turn.context.drawing and rejection in DRAWING_REPAIRS:
                    turn.context.metadata["drawing_rejection"] = rejection
                elif not turn.context.drawing and (
                    rejection in ActionEnvelopeError.diagnostics or rejection == "read_only"
                ):
                    turn.context.metadata["action_rejection"] = rejection
            self._turn = turn
            outcome = "error"
            retry_transient: ProviderError | None = None
            try:
                outcome = await self._run_turn(session, turn, link)
            except ProviderError as exc:
                if (exc.retryable and not turn.sent_input
                        and session.step == step_before and transient_retries < 2
                        and not self._interrupted(session)):
                    retry_transient = exc
                else:
                    raise
            finally:
                self._turn = None
                if link is not None:
                    link.stream_enabled.clear()
                    link.last_action_ms = now_ms()
                    self._active_turn_id = None

            if retry_transient is not None:
                transient_retries += 1
                delay_s = (
                    retry_transient.retry_after
                    if retry_transient.retry_after is not None
                    else (0.5 if transient_retries == 1 else 1.5)
                )
                delay_s = min(5.0, delay_s) if self.runtime.mode == "real" else 0.05
                await self._emit("reobserve", {
                    "reason": "transient_provider_error",
                    "attempt": transient_retries,
                    "status": retry_transient.status,
                })
                await self.runtime.sleep_interruptible(
                    int(round(delay_s * 1000)), lambda: self._interrupted(session),
                )
                continue

            if outcome in {"done", "stopped", "error"}:
                return outcome
            if outcome in {"invalid_envelope", "premature_done", "read_only"}:
                if self._cancel.is_set() or session.revision != revision:
                    continue
                reason = turn.context.metadata.get("rejection")
                rejection = reason if isinstance(reason, str) else ""
                drawing_retry = outcome == "invalid_envelope" and (
                    (session.scope.drawing or session.spoken) and rejection == "truncated"
                    or turn.context.drawing and rejection in DRAWING_REPAIRS
                )
                if (format_retry is not None or turn.sent_input or session.step != step_before
                        or session.step + 1 >= self.settings.max_steps
                        or (link and link.mode != "step" and not drawing_retry)):
                    if outcome == "read_only":
                        # Refused as intended, so this is not a failure of the model connection.
                        self.stop_reason = "guide_only" if self.settings.policy == "guide" else "read_only_task"
                        await self._emit("error", {
                            "code": self.stop_reason,
                            "message": "This task only allows marks and answers, so nothing was clicked or typed.",
                        })
                        return "stopped"
                    await self._emit("error", {
                        "code": outcome,
                        "message": self._last_format_error or "Expected a single unambiguous desktop action. Check the model output.",
                    })
                    self._last_format_error = ""
                    return "error"
                session.step += 1
                format_retry = (session.step, revision, rejection)
                if link is not None and drawing_retry:
                    session.corrections[:0] = turn.context.corrections
                self._prev_frame = None
                await self._emit("reobserve", {
                    "reason": outcome, "step": session.step,
                })
                continue
            if outcome == "stale_observation":
                if link is not None:
                    session.corrections[:0] = turn.context.corrections
                stale_retries += 1
                if stale_retries > 3:
                    await self._emit("error", {"message": "Repeated stale observations.", "code": "stale_observation"})
                    return "error"
                if self.runtime.mode == "real":
                    await self.runtime.sleep_interruptible(150 * stale_retries, lambda: self._interrupted(session))
                continue
            stale_retries = 0
            transient_retries = 0
            format_retry = None
            self._last_format_error = ""
            if session.step > step_before:
                self._hud_dodged_turn = None
            if session.revision != revision:
                continue
            if session.step > step_before and (outcome == "continue" or turn.sent_input):
                await self._settle_observation(session, turn=turn)
        return "stopped"

    def settings_in_front(self) -> bool:
        """Share the local foreground check with the preview server."""
        return self.runtime.mode == "real" and client_settings_visible(self._safe_foreground_window_title())

    def preview_blocked(self) -> bool:
        """Apply the active route's capture guard to the preview and background monitor."""
        if resolve_connection(self.settings, gateway=self.using_gateway).continuous:
            return bool(self._capture_block(preview=True))
        return self.settings_in_front()

    async def _observe_controls(
        self, session: SessionInfo, ctx: PlanContext, window_id: WindowId | int | None, revision: int,
        *, local: bool = False,
    ) -> Any:
        controls = getattr(self.runtime, "controls", None)
        anchor = self.settings.grounding_anchor
        share = not local and self._can_share_controls()
        link = self._gateway_turns
        if (not controls or self.settings.vision_only or not (anchor or share)
                or (link and not isinstance(link, ContinuousTurns) and link.mode != "step")):
            return None

        hint_budget = 0.16
        try:
            observed = await asyncio.wait_for(controls.observe(window_id, ctx.screen_size), 0.25)
        except asyncio.TimeoutError:
            return None
        snapshot = observed if anchor else None

        def permitted() -> bool:
            return (self._can_share_controls() and session.revision == revision and not self._cancel.is_set()
                    and not self._capture_block(preview=True))

        if (not share or observed.window != window_id or observed.size != ctx.screen_size
                or observed.status != "ready" or not permitted()):
            return snapshot
        try:
            rows = await asyncio.wait_for(controls.model_hints(observed), hint_budget)
            if rows and permitted():
                ctx.metadata["control_hints"] = rows
        except asyncio.TimeoutError:
            return snapshot
        return snapshot

    def _drawing_surface(self, session: SessionInfo, *, window_id: Any, layout: Any,
                         size: tuple[int, int]) -> tuple:
        """A free sketch belongs to the screen; control marks belong to the foreground window."""
        return (None if session.scope.sketch else window_id, layout, size)

    def _drawing_overlay(self, session: SessionInfo) -> OverlayEngine:
        overlay = self.runtime.drawing_overlay()
        if overlay is None:
            raise ProviderError("Drawing mode requires an available overlay on the current desktop.")
        if (self.runtime.size != (overlay.width, overlay.height)
                or (session.drawing_overlay is not None and session.drawing_overlay is not overlay)):
            raise self._observation_error()
        if session.drawing_overlay is None:
            surface = self._drawing_surface(
                session, window_id=self._foreground_id(), layout=self._display_layout(),
                size=self.runtime.size,
            )
            overlay.begin_drawing(resume=surface == session.resume_surface, name=session.planning_task,
                                  join=session.drawing_join, edit=session.drawing_edit)
            session.resume_surface = None
            session.drawing_surface = surface
            session.drawing_overlay = overlay
        # Native speech has no transcript that tells a sketch from marks on controls.
        overlay.sketching = not session.spoken and not session.scope.multi_location
        return overlay

    async def _finish_drawing(self, session: SessionInfo) -> None:
        session.drawing_background = None
        overlay, session.drawing_overlay = session.drawing_overlay, None
        if overlay is not None:
            # Marks on controls go stale when the window changes. A sketch does not.
            keep = session.status == "done" and session.scope.sketch
            overlay.finish_drawing(None if keep else self.settings.annotate_ttl_ms)
            if keep or session.drawing_edit is not None:
                self._drawing_focus_until = time.monotonic() + DRAWING_FOCUS_S
            await self._publish_overlay_snapshot(session.step)

    async def _observe_turn(self, session: SessionInfo) -> Turn | None:
        revision = session.revision
        live = isinstance(self._gateway_turns, ContinuousTurns)
        if (live or session.scope.drawing) and self._suspend_capture():
            return None
        layout = self._display_layout()
        size = self.runtime.size
        window = self._safe_foreground_window_title() if self.runtime.mode == "real" else ""
        if client_settings_visible(window):
            return None
        window_id = self._foreground_id()
        if self._guards_mouse() and self._cursor_baseline is None:
            self._cursor_baseline = self._safe_cursor_pos()
        start = time.perf_counter()
        projection_ms = 0.0
        frame = None
        if session.scope.drawing:
            self._clear_warm_frame()
            surface = self._drawing_surface(session, window_id=window_id, layout=layout, size=size)
            resume = session.resume_surface == surface
            if (session.drawing_overlay is None and not resume and not session.scope.multi_location
                    and session.drawing_edit is None):
                # Give a new free sketch a clear center before planning the layout.
                # Check the physical obstruction even when the model sees through the orb.
                await self._move_hud(session, session.step + 1, size[0] // 2, size[1] // 2)
                if self._cancel.is_set() or revision != session.revision or self._suspend_capture():
                    return None
            overlay = self._drawing_overlay(session)
            if session.drawing_surface != surface:
                expected = session.drawing_surface
                same_display = (isinstance(expected, tuple) and len(expected) == 3
                                and expected[1] == layout and expected[2] == size)
                raise SurfaceChanged("foreground_changed" if same_display else "display_changed")
            if resume:
                await self._publish_overlay_snapshot(session.step)
                if self._interrupted(session) or self._suspend_capture():
                    return None
        elif session.step == 0 and self._warm_frame is not None:
            warm, warm_at = self._warm_frame, self._warm_frame_at
            warm_win, warm_layout = self._warm_frame_window_id, self._warm_frame_layout
            self._warm_frame = None
            self._warm_frame_at = 0.0
            self._warm_frame_window_id = None
            self._warm_frame_layout = None
            if (
                (time.monotonic() - warm_at) <= 0.55
                and warm_win == window_id
                and warm_layout == layout
                and warm.size == size
            ):
                frame = warm
                observed_at = warm_at
        else:
            self._warm_frame = None
            self._warm_frame_at = 0.0
            self._warm_frame_window_id = None
            self._warm_frame_layout = None
        if frame is None:
            frame = await self._capture_observation()
            observed_at = time.monotonic()
        if layout is not None and (size != frame.size or not self._same_display(layout)):
            raise self._observation_error()
        if self.runtime.mode == "real" and window_id is None and frame.size == self.runtime.size:
            # On non-Windows hosts the first requested capture establishes
            # geometry without probing the screen during client startup.
            size = frame.size
        if self.settings_in_front() or (live and self._suspend_capture()):
            return None
        if revision != session.revision or self._cancel.is_set():
            return None
        if session.scope.drawing:
            if self.runtime.drawing_overlay() is not overlay or frame.size != (overlay.width, overlay.height):
                raise self._observation_error()
            if (not session.scope.sketch and window_id is not None
                    and self._foreground_id() != window_id):
                raise SurfaceChanged("foreground_changed")
            reference = session.drawing_background
            if reference is None and self.runtime.mode == "real" and "_client_obstructions" not in frame.info:
                # Only a capture that may include the overlay needs an earlier background.
                session.drawing_background = frame
            projection_start = time.perf_counter()
            frame = await asyncio.to_thread(overlay.drawing_frame, frame, reference=reference)
            projection_ms = round((time.perf_counter() - projection_start) * 1000, 2)
            if self._suspend_capture() or revision != session.revision or self._cancel.is_set():
                return None
        capture_ms = round((time.perf_counter() - start) * 1000, 2)
        if self._prev_frame is not None and session.history:
            last = session.history[-1]
            if last.get("ok") is True and last.get("kind") != "denied" and "screen_changed" not in last:
                last_type = (last.get("action") or {}).get("type")
                if last_type not in {"move", "annotate", "ink", "noop", "wait", "done", "ask"}:
                    ignore_boxes = None
                    if self.runtime.mode == "real":
                        ignore_boxes = (*self._prev_frame.info.get("_client_masks", ()), *frame.info.get("_client_masks", ()))
                    tiles = changed_tiles(self._prev_frame, frame, ignore_boxes=ignore_boxes)
                    if tiles is not None:
                        changed = tiles > 0
                        last["screen_changed"] = changed
                        if not self.settings.vision_only:
                            last.setdefault("effect", "changed" if changed else "unchanged")
                        if last_type == "click" and self.settings.active_loop_guard:
                            self._observe_click_progress(session, self._prev_frame, frame, changed)
                        if not changed and self._repeat_streak(session) >= 2:
                            last["repeat_warning"] = True
        meta = self._planner_metadata()
        if session.scope.drawing:
            meta.update(
                drawing_marks=session.drawing_marks,
                drawing_feedback=session.drawing_feedback,
                drawing_action_limit=min(MAX_DRAWING_ACTIONS, self.settings.max_steps - session.step),
            )
            if session.drawing_overlay is not None and session.drawing_overlay.earlier_drawing():
                meta["earlier_drawing"] = True
            if not session.spoken:
                meta["drawing_targets"] = session.scope.multi_location
        elif session.pending_inspect_crop is not None:
            crop_box = session.pending_inspect_crop
            session.pending_inspect_crop = None
            x0, y0, x1, y1 = crop_box
            fw, fh = frame.size
            cx0, cy0 = max(0, min(fw - 1, int(x0))), max(0, min(fh - 1, int(y0)))
            cx1, cy1 = max(cx0 + 1, min(fw, int(x1))), max(cy0 + 1, min(fh, int(y1)))
            if cx1 > cx0 and cy1 > cy0:
                meta["inspect_crop_image"] = frame.crop((cx0, cy0, cx1, cy1))
                meta["inspect_crop_box_norm"] = [
                    round(cx0 * 1000 / max(1, fw - 1)),
                    round(cy0 * 1000 / max(1, fh - 1)),
                    round((cx1 - 1) * 1000 / max(1, fw - 1)),
                    round((cy1 - 1) * 1000 / max(1, fh - 1)),
                ]
        if not session.scope.drawing and self.settings.show_last_pointer_marker and session.last_pointer_xy is not None:
            meta["show_last_pointer_marker"] = True
            meta["last_pointer_xy"] = session.last_pointer_xy
        instructions = session.scope.instructions(self.settings.custom_instructions)
        if session.scope.drawing and frame.info.get("_client_masks"):
            instructions += "\nAvoid the unavailable areas marked with gray diagonal stripes."
        ctx = PlanContext(
            task=session.planning_task,
            step=session.step + 1,
            screen=frame,
            screen_size=size,
            action_frame_size=model_screen_size(frame.size),
            history=self._planner_history(session.history),
            corrections=list(session.corrections),
            instructions=instructions,
            memories=self.store.list_memories_text() if self.settings.memory_enabled else [],
            metadata=meta,
            action_speed=self._speed_name(),
            prev_screen=self._prev_frame if self.settings.temporal_context and not session.scope.drawing else None,
            observed_at=observed_at,
        )
        if session.drawing_edit is not None:
            marks = overlay.drawing_marks(session.drawing_edit)
            meta["drawing_edit"] = numbered_marks([(mark, overlay.drawing_box(mark)) for mark in marks],
                                                  size, ctx.pixel_frame)
            meta["drawing_name"] = dict(overlay.drawings()).get(session.drawing_edit, "")
        snapshot = None
        if not session.scope.drawing:
            snapshot = await self._observe_controls(session, ctx, window_id, revision, local=False)
        return Turn(ctx, revision, capture_ms, window, window_id=window_id, controls=snapshot,
                    display_layout=layout, drawing_ids=overlay.drawing_ids() if session.scope.drawing else (),
                    projection_ms=projection_ms)

    async def _run_turn(
        self, session: SessionInfo, turn: Turn, link: GatewayTurns | None,
    ) -> str:
        ctx = turn.context
        if not self._same_display(turn.display_layout):
            raise self._observation_error()
        window_changed = (
            turn.window_id is not None and not session.scope.sketch
            and (not turn.window_id or (isinstance(turn.window_id, tuple) and not all(turn.window_id))
                 or turn.window_id != self._foreground_id())
        )
        if (window_changed or ctx.screen_size != self.runtime.size
                or ctx.screen.size != ctx.screen_size or (turn.controls and turn.controls.status == "changed")):
            await self._emit("reobserve", {"reason": "display_or_foreground_changed"})
            return "stale_observation"
        self._prev_frame = ctx.screen
        self._prev_frame_rel = self._last_frame_rel
        jpeg = None
        if link is not None:
            # Remove only the corrections actually sent. A new one can arrive
            # while encoding a frame or awaiting the socket write.
            if ctx.drawing:
                cap = link.client.session_capabilities.get("max_actions", DEFAULT_MAX_ACTIONS)
                if type(cap) is int and 1 <= cap <= MAX_DRAWING_ACTIONS:
                    ctx.metadata["drawing_action_limit"] = drawing_action_limit(ctx.metadata, cap)
                turn.request_started = time.perf_counter()
            jpeg = await link.request(
                turn,
                lambda: self._interrupted(session) or bool(self._continuous and self._continuous.speaking),
            )
            if jpeg is None:
                return "replan"
            del session.corrections[:len(ctx.corrections)]
            self._active_turn_id = turn.turn_id
        else:
            turn.obs_seq = (self._last_frame_seq or 0) + 1
        await self._record_observation(turn, jpeg)
        # Identify the selected adapter separately from a returned proposal.
        # A connection, a screenshot or even an HTTP request can fail before one arrives.
        if isinstance(link, ContinuousTurns):
            planner = "continuous"
        elif link is not None:
            planner = "step" if link.mode == "step" else "realtime"
        elif self._provider and self._provider.name == "mock":
            planner = "mock"
        else:
            planner = "direct"
        first = turn.revision == session.revision and session.planner != planner
        if first:
            session.planner = planner
            session.first_proposal = ""
            self.last_tier = None
        await self._emit("observation", {
            "planner": planner, "path_start": first,
            "drawing": ctx.drawing,
            "sketch": session.scope.sketch,
            **({"drawing_stats": turn.drawing_stats()} if ctx.drawing else {}),
            "step": ctx.step,
            "screen": list(ctx.screen_size),
            "mode": self.runtime.mode,
            "realtime": bool(link and link.mode == "realtime"),
            "active_app": ctx.metadata.get("active_window") or ctx.metadata.get("active_app"),
            "controls": turn.controls.status if turn.controls else "off",
            "control_count": len(turn.controls.items) if turn.controls else 0,
            **({"control_hint_count": len(ctx.metadata.get("control_hints", []))} if self._can_share_controls() else {}),
        })
        recorder = self._recorder if ctx.drawing else None
        outcome = "error"
        try:
            if link is None:
                if ctx.drawing:
                    turn.request_started = time.perf_counter()
                    ctx.draw_capacity = self.settings.max_steps - session.step
                outcome = await self._direct_turn(session, ctx)
            else:
                outcome = await self._gateway_response(session, turn, link)
            return outcome
        finally:
            if recorder is not None and recorder is self._recorder:
                await asyncio.to_thread(
                    recorder.record_drawing_turn, turn, planner=planner,
                    provider=self.settings.provider if link is None else "gateway",
                    model=self.settings.effective_model if link is None else "",
                    spoken=session.spoken, outcome=outcome,
                    interrupted=self._cancel.is_set() or turn.revision != session.revision,
                )

    async def _gateway_response(self, session: SessionInfo, turn: Turn, link: GatewayTurns) -> str:
        outcome = await self._consume_gateway_turn(
            session, link.client, turn.turn_id, link.executed, pump_allowed=link.stream_enabled,
        )
        link.stream_enabled.clear()
        if outcome == "guidance":
            # Local guidance must be matched before forwarding it to a model.
            if self._local_guidance(session):
                await link.client.cancel_turn(turn.turn_id, reason="local_command")
                await self._emit("interrupted", {"turn_id": turn.turn_id, "reason": "local_command"})
            else:
                await link.send_guidance(turn.turn_id, session.corrections, self._cancel)
                await self._emit("interrupted", {"turn_id": turn.turn_id, "reason": "user_message"})
        return outcome

    async def _record_observation(self, turn: Turn, jpeg: bytes | None = None) -> None:
        self._last_frame_seq = turn.obs_seq
        recorder = self._recorder
        if recorder is None:
            return
        if jpeg is None:
            jpeg = await asyncio.to_thread(encode_jpeg, turn.context.screen, 72)
        if recorder is self._recorder:
            frame_rel = await asyncio.to_thread(recorder.save_frame, turn.obs_seq, jpeg)
            if recorder is self._recorder:
                self._last_recorded_frame_seq = turn.obs_seq
                self._last_frame_rel = frame_rel
                if frame_rel is not None:
                    recorder.evidence.observed(turn.obs_seq, turn.revision)

    async def _direct_turn(self, session: SessionInfo, ctx: PlanContext) -> str:
        assert self._provider is not None
        if self._interrupted(session):
            return "replan"
        provider = self._provider
        try:
            review = getattr(provider, "review_progress", None)
            if (ctx.vision_only and self.settings.system2_verify_done == "always"
                    and callable(review) and await review(ctx)):
                # A visual checkpoint consumes this observation. Never act on
                # the older frame after a second inference or a correction.
                await self._emit("reobserve", {"reason": "progress_review", "step": ctx.step})
                outcome = "replan"
            else:
                outcome = await self._consume_model_turn(session, ctx, provider)
        except (ActionEnvelopeError, ReadOnlyViolation) as exc:
            ctx.metadata["rejection"] = exc.reason
            details = exc.details if isinstance(exc, ActionEnvelopeError) else {}
            if details and self._turn is not None:
                self._turn.drawing_rejection_details = details
            await self._emit("model_format", {"reason": exc.reason, "step": ctx.step, **details})
            outcome = exc.outcome
        except ActionError as exc:
            if (self._turn is None or not self._turn.sent_input) and session.step == ctx.step - 1:
                if ctx.drawing:
                    ctx.metadata["rejection"] = "invalid_step"
                self._last_format_error = DRAWING_REPAIRS["invalid_step"] if ctx.drawing else str(exc)
                await self._emit("model_format", {"reason": ctx.metadata.get("rejection", "action_error"), "step": ctx.step})
                outcome = "invalid_envelope"
            else:
                await self._emit("error", {"message": f"Could not parse the model action: {exc}", "hint": "Retry or use a stronger vision model."})
                return "error"
        if outcome in {"replan", "invalid_envelope", "premature_done", "read_only"}:
            # Early exit can skip the stream's end marker. Account for any
            # usage the provider already reported before starting a new turn.
            await self._apply_usage(session, provider.last_usage)
            provider.last_usage = Usage()
            if await self._budget_reached(session):
                return "stopped"
        return outcome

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
        baseline = self._cursor_baseline
        outcome = "continue"
        first_step = session.step
        pending_stop_turn = False
        done_deadline: float | None = None
        last_event_at = time.monotonic()
        reconnect_attempts = 0
        drawing_turn = session.scope.drawing
        marks: dict[str, dict] = {}
        streamed_drawing: list[dict] = []
        ready: list[dict] = []

        async def next_event() -> dict | None:
            return ready.pop(0) if ready else await gateway.next_event()

        def withdraw() -> None:
            if self.session is session and not self._interrupted(session):
                self.stop_reason = "gateway_lost"
                self._cancel.set()
                self._interrupt_turn()

        async def mouse_takeover() -> bool:
            if not self._watch_mouse():
                return False
            position = self._detect_mouse_takeover(baseline)
            if position is None:
                return False
            if pump_allowed is not None:
                pump_allowed.clear()
            self._cancel_stream()
            await gateway.cancel_turn(turn_id, reason="mouse_takeover")
            await self._wait_for_mouse_idle(session, position)
            return True

        while True:
            draining_done = pending_stop_turn and outcome == "done"
            if draining_done:
                if self._cancel.is_set():
                    return "done"
            else:
                if self._cancel.is_set():
                    await self._stop_gateway_turn()
                    return "stopped"
                if not self._speech_waiting.is_set():
                    return "replan"
                if session.corrections:
                    return "guidance"

                if await mouse_takeover():
                    return "replan"

            # Stop and guidance cancel just the pending read, never the
            # WebSocket reader or an action that's already being dispatched.
            speech_gen = self._speech_gen
            read = asyncio.create_task(next_event(), name="openskydive-gateway-event")
            self._stream_task = read
            try:
                # A mouse poll is not a read timeout. Cancelling the await on the
                # same tick as a queue pop can lose an action or its completion.
                while not read.done():
                    if draining_done and done_deadline is not None:
                        remaining = done_deadline - time.monotonic()
                        if remaining <= 0:
                            read.cancel()
                            await asyncio.gather(read, return_exceptions=True)
                            try:
                                await gateway.cancel_turn(turn_id, reason="done")
                            except Exception:  # noqa: BLE001
                                pass
                            return "done"
                        await asyncio.wait({read}, timeout=min(0.05, remaining))
                        if read.done():
                            break
                        continue
                    poll = min(0.05, idle_timeout_s) if self._watch_mouse() else idle_timeout_s
                    await asyncio.wait({read}, timeout=poll)
                    if read.done():
                        break
                    if time.monotonic() - last_event_at >= idle_timeout_s:
                        self._cancel_stream()
                        await gateway.cancel_turn(turn_id, reason="timeout")
                        await self._emit("error", {
                            "message": f"Gateway turn '{turn_id}' timed out after {int(idle_timeout_s)}s.",
                            "code": "timeout",
                        })
                        return "error"
                    if await mouse_takeover():
                        return "replan"
                ev = read.result()
            except asyncio.CancelledError:
                if draining_done:
                    return "done"
                if not self._speech_waiting.is_set() or self._speech_gen != speech_gen:
                    return "replan"
                if self._interrupted(session):
                    continue
                raise
            finally:
                if self._stream_task is read:
                    self._stream_task = None
                if not read.done():
                    read.cancel()
                    await asyncio.gather(read, return_exceptions=True)

            if ev is None:
                if draining_done:
                    return "done"
                # Attempt bounded reconnect & event_seq resume before failing the session.
                if not gateway.session_capabilities.get("continuous") and not self._cancel.is_set() and reconnect_attempts < 2:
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
                if isinstance(self._gateway_turns, ContinuousTurns):
                    raise GatewayConnectionError("Continuous sessions cannot switch routes")
                gateway.route = ev.get("route") or gateway.route
                if isinstance(ev.get("capabilities"), dict):
                    gateway.session_capabilities = dict(ev["capabilities"])
                await self._emit("gateway_session", {"route": gateway.route, "capabilities": gateway.session_capabilities})
                continue

            ev_turn = ev.get("turn_id")
            if gateway.session_capabilities.get("continuous") and ev_turn:
                if ev.get("revision") != gateway.goal_revision or ev.get("session_id") != gateway.session_id:
                    continue
            if ev_turn and ev_turn != turn_id:
                # A correction can retire actions before the previous turn's
                # trailing usage reaches us. Charge it only to its own session.
                if etype != "usage" or ev.get("session_id") != gateway.session_id:
                    continue
            if ev.get("session_id") and ev["session_id"] != gateway.session_id:
                continue
            if etype != "usage" and self._interrupted(session) and not draining_done:
                continue

            if etype == "turn.started":
                if pump_allowed is not None and not session.scope.drawing:
                    pump_allowed.set()
                continue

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
                if not draining_done and await self._budget_reached(session):
                    await gateway.cancel_turn(turn_id, reason="budget")
                    return "stopped"
                continue

            if etype == "interrupted":
                if draining_done:
                    return "done"
                await self._emit("interrupted", {"turn_id": turn_id, "reason": ev.get("reason", "interrupted")})
                return "replan"

            if etype == "turn.cancelled":
                if draining_done:
                    return "done"
                return "stopped" if self._cancel.is_set() else "replan"

            if etype == "turn.failed":
                if draining_done:
                    return "done"
                err = ev.get("error") or {}
                if (err.get("code") == MODEL_UNAVAILABLE and err.get("retryable") is True
                        and not executed_action_ids and session.step == first_step):
                    raise ProviderError(
                        str(err.get("message") or "Model service unavailable."),
                        retryable=True, code=MODEL_UNAVAILABLE,
                    )
                err_code = err.get("code")
                gateway_rejections = {
                    INVALID_ACTION: "invalid_step",
                    MALFORMED_OUTPUT: "syntax",
                    COORDINATE_OUT_OF_RANGE: "drawing_bounds",
                    TOO_MANY_ACTIONS: "drawing_limit",
                    UNSUPPORTED_ACTION: "invalid_step",
                }
                if err_code in gateway_rejections and session.step == first_step:
                    detail = str(err.get("message") or "")
                    rejected = (
                        ActionEnvelopeError.from_message(detail) or ReadOnlyViolation.from_message(detail)
                    ) if err_code == INVALID_ACTION else None
                    if rejected:
                        if self._turn is not None:
                            self._turn.context.metadata["rejection"] = rejected.reason
                        self._last_format_error = detail
                        await self._emit("model_format", {"reason": rejected.reason, "step": first_step + 1})
                        return rejected.outcome
                    if err_code == INVALID_ACTION and err.get("retryable") is True:
                        self._last_format_error = detail
                        await self._emit("model_format", {"reason": "invalid_action", "step": first_step + 1})
                        return "invalid_envelope"
                    # Marks and questions count as executed but send no input, so the rejections
                    # above stay repairable after them. Infer a reason only if nothing has run.
                    if not executed_action_ids:
                        reason = gateway_rejections[err_code]
                        if self._turn is not None:
                            self._turn.context.metadata["rejection"] = reason
                        self._last_format_error = detail
                        await self._emit("model_format", {"reason": reason, "step": first_step + 1})
                        return "invalid_envelope"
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
                if draining_done:
                    return "done"
                err = ev.get("error") or {}
                if (err.get("code") == MODEL_UNAVAILABLE and err.get("retryable") is True
                        and not executed_action_ids and session.step == first_step):
                    raise ProviderError(
                        str(err.get("message") or "Model service unavailable."),
                        retryable=True, code=MODEL_UNAVAILABLE,
                    )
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
                if marks:
                    # Wait for the complete response, including truncation and usage
                    # events. Replay through the same per-action dispatch checks.
                    group = list(marks.values())
                    n = len(group)
                    limit = gateway.session_capabilities.get("max_actions", DEFAULT_MAX_ACTIONS)
                    counts = [ev.get("action_count", n), *(e.get("response_action_count", n) for e in group)]
                    if (ev_turn != turn_id or self._turn is None or type(limit) is not int
                            or not 1 <= limit <= MAX_DRAWING_ACTIONS
                            or n > drawing_action_limit(self._turn.context.metadata, limit)
                            or any(type(count) is not int or count != n for count in counts)
                            or (n > 1 and not drawing_sequence([e["action"] for e in group]))):
                        if self._turn is not None:
                            self._turn.context.metadata["rejection"] = "batch"
                        await self._emit("model_format", {"reason": "batch", "step": first_step + 1})
                        return "invalid_envelope"
                    if self._recorder is not None:
                        self._turn.drawing_proposal = [e["action"] for e in group]
                    ready.extend({**action, "response_action_count": n} for action in group)
                    ready.append(ev)
                    marks.clear()
                    continue
                if drawing_turn and streamed_drawing:
                    n = len(streamed_drawing)
                    limit = gateway.session_capabilities.get("max_actions", DEFAULT_MAX_ACTIONS)
                    action_count = ev.get("action_count", n)
                    if (ev_turn != turn_id or self._turn is None or type(limit) is not int
                            or not 1 <= limit <= MAX_DRAWING_ACTIONS
                            or n > drawing_action_limit(self._turn.context.metadata, limit)
                            or type(action_count) is not int or action_count != n
                            or not drawing_sequence([e["action"] for e in streamed_drawing], limit)):
                        if self._turn is not None:
                            self._turn.context.metadata["rejection"] = "batch"
                        await self._emit("model_format", {"reason": "batch", "step": first_step + 1})
                        return "invalid_envelope"
                    if self._recorder is not None:
                        self._turn.drawing_proposal = [e["action"] for e in streamed_drawing]
                    streamed_drawing.clear()
                return outcome

            if etype == "action":
                if pending_stop_turn:
                    continue
                action_id = str(ev.get("action_id") or "")
                if not action_id or ev_turn != turn_id:
                    await gateway.cancel_turn(turn_id, reason="invalid_action")
                    await self._emit("error", {"message": "Gateway action has no matching turn or action ID."})
                    return "error"
                if action_id and action_id in executed_action_ids:
                    # Idempotency on reconnect/replay (openskydive.actions.v3.1 §2.3).
                    continue
                streaming_draw = drawing_turn and ev.get("streaming") is True
                if drawing_turn and not ready and not streaming_draw:
                    if action_id in marks and marks[action_id].get("action") == ev.get("action"):
                        continue
                    index = ev.get("index", len(marks))
                    if (action_id in marks or len(marks) >= MAX_DRAWING_ACTIONS or self._turn is None
                            or type(index) is not int or index != len(marks)):
                        await gateway.cancel_turn(turn_id, reason="invalid_action")
                        return "invalid_envelope"
                    # Preflight every coordinate before displaying any part of the group.
                    action_v3_to_pixel(ev.get("action"), *self._turn.context.screen_size)
                    marks[action_id] = ev
                    continue
                if streaming_draw:
                    index = ev.get("index")
                    if (self._turn is None or type(index) is not int or index != len(streamed_drawing)
                            or len(streamed_drawing) >= MAX_DRAWING_ACTIONS):
                        await gateway.cancel_turn(turn_id, reason="invalid_action")
                        await self._emit("error", {
                            "message": "Streamed drawing action is out of order or exceeds the limit.",
                            "code": INVALID_ACTION,
                        })
                        return "invalid_envelope"
                    # Preflight this mark's coordinates before displaying it live.
                    action_v3_to_pixel(ev.get("action"), *self._turn.context.screen_size)
                    streamed_drawing.append(ev)
                ev_action = ev.get("action") if isinstance(ev.get("action"), dict) else {}
                additive_mark_batch = (
                    not drawing_turn
                    and ev_action.get("type") in {"ink", "annotate"}
                    and type(ev.get("response_action_count")) is int
                    and ev.get("response_action_count", 1) > 1
                )
                if (not drawing_turn and not additive_mark_batch and session.step > first_step and
                        (self.settings.vision_only or session.scope.drawing or isinstance(self._gateway_turns, ContinuousTurns))):
                    # A second proposal must use an observation after the input.
                    await gateway.cancel_turn(turn_id, reason="fresh_observation")
                    return "continue"
                norm_action = ev.get("action")
                assert self._turn is not None
                pixel_action = action_v3_to_pixel(norm_action, *self._turn.context.screen_size)
                if await mouse_takeover():
                    return "replan"
                raw_conf = ev.get("confidence")
                confidence = (
                    float(raw_conf)
                    if isinstance(raw_conf, (int, float)) and not isinstance(raw_conf, bool)
                    and 0.0 <= float(raw_conf) <= 100.0
                    else None
                )
                raw_count = ev.get("response_action_count")
                response_count = (
                    int(raw_count)
                    if isinstance(raw_count, int) and not isinstance(raw_count, bool) and 1 <= raw_count <= 8
                    else None
                )
                plan = ParsedPlan(
                    action=pixel_action,
                    thought=str(ev.get("thought") or ""),
                    message=str(ev.get("message") or ""),
                    confidence=confidence,
                    response_action_count=response_count,
                    streaming=streaming_draw,
                )
                with gateway.guard_proposal(withdraw):
                    res_outcome = await self._handle_plan(
                        session,
                        None,
                        plan,
                        norm_action=norm_action,
                        gateway_action_id=action_id,
                        gateway_turn_id=turn_id,
                        emit_thought_message=False,
                    )
                if self.stop_reason == "gateway_lost":
                    await self._emit("error", {
                        "code": "gateway_lost", "message": "Gateway disconnected. Check the target before retrying.",
                    })
                    return "stopped"
                if action_id:
                    executed_action_ids.add(action_id)
                if res_outcome == "takeover":
                    if pump_allowed is not None:
                        pump_allowed.clear()
                    await gateway.cancel_turn(turn_id, reason="mouse_takeover")
                    pos_now = self._safe_cursor_pos() or baseline or (0, 0)
                    await self._wait_for_mouse_idle(session, pos_now)
                    return "replan"
                if self._cursor_baseline is not None:
                    baseline = self._cursor_baseline
                if self._interrupted(session):
                    continue
                if res_outcome == "error":
                    await gateway.cancel_turn(turn_id, reason="client_error")
                    return "error"
                if res_outcome == "stopped":
                    outcome = "stopped"
                    pending_stop_turn = True
                    await gateway.cancel_turn(turn_id, reason=self.stop_reason or "user")
                    return "stopped"
                if res_outcome == "done":
                    outcome = "done"
                    pending_stop_turn = True
                    # Drain briefly so trailing usage and turn.completed arrive without executing more actions.
                    done_deadline = time.monotonic() + min(idle_timeout_s, 2.0)
                    continue
                elif res_outcome == "replan":
                    outcome = "replan"
                    pending_stop_turn = True
                    await gateway.cancel_turn(turn_id, reason="ask_replan")
                    return "replan"

    async def _capture_observation(self) -> Any:
        """Capture a fresh observation from the runtime."""
        return await self.runtime.capture()

    async def _settle_observation(self, session: SessionInfo, *, turn: Turn | None = None) -> None:
        """Brief bounded settle delay after real desktop actions, with short stability checks for navigation."""
        if not self.settings.ui_settle or self.runtime.mode != "real":
            return
        history = getattr(session, "history", None) or []
        last_action = history[-1].get("action") if history else None
        kind = last_action.get("type") if isinstance(last_action, dict) else None
        if kind in {"move", "annotate", "ink", "noop", "wait"}:
            return
        started = time.perf_counter()
        timeout_ms = max(0, int(self.settings.ui_settle_timeout_ms))
        chord = ""
        nav_or_launch = False
        if kind == "type":
            cap_ms = min(timeout_ms, 80)
        elif kind in {"click", "right_click"}:
            cap_ms = min(timeout_ms, 180)
        elif kind == "scroll":
            cap_ms = min(timeout_ms, 85)
        elif kind == "key":
            chord = str((last_action or {}).get("keys") or "").lower()
            parts = {p.strip() for p in chord.split("+") if p.strip()}
            if chord in {"ctrl+t", "cmd+t"}:
                cap_ms = min(timeout_ms, 350)
            else:
                nav_or_launch = (
                    bool(parts & {"enter", "return", "win", "meta", "super", "escape", "esc"})
                    or chord in {"alt+tab", "alt+f4", "ctrl+l", "ctrl+w"}
                )
                cap_ms = min(timeout_ms, 250 if nav_or_launch else (55 if chord in _SAFE_BURST_ARROW_KEYS else 100))
        else:
            cap_ms = min(timeout_ms, 250)
        if cap_ms > 0:
            interrupted = await self.runtime.sleep_interruptible(
                cap_ms, lambda: self._interrupted(session),
            )
            if interrupted:
                return
        stable_frames = 1
        screen_changed: bool | None = None
        transient_title = False
        should_check_transient = self._prev_frame is not None and (
            kind in {"click", "double_click", "open_app"}
            or (kind == "key" and (chord in {"ctrl+t", "cmd+t"} or nav_or_launch))
        )
        if should_check_transient:
            max_total_ms = min(max(timeout_ms, 500), 650)

            def remaining_ms() -> float:
                return max_total_ms - (time.perf_counter() - started) * 1000.0

            while remaining_ms() > 60:
                title = self._safe_foreground_window_title()
                if title and _TRANSIENT_TITLE_RE.search(title):
                    transient_title = True
                    if await self.runtime.sleep_interruptible(
                        min(120, int(remaining_ms())), lambda: self._interrupted(session),
                    ):
                        return
                    continue
                break
            if transient_title and remaining_ms() >= 60:
                f1 = await self._capture_observation()
                diff1 = changed_tiles(self._prev_frame, f1)
                if diff1 is not None:
                    screen_changed = diff1 > 0
                stable_frames = 2
        self._pending_frame = None
        payload: dict[str, Any] = {
            "elapsed_ms": round((time.perf_counter() - started) * 1000.0, 1),
            "timed_out": False,
            "ui_state": "ready",
            "stable_frames": stable_frames,
            "changed_fraction": 0.0,
            "screen_changed": screen_changed,
            "settle_cap_ms": cap_ms,
        }
        if transient_title:
            payload["transient_title"] = True
        await self._emit("ui_settle", payload)

    def _speed_name(self) -> str:
        for name, px in ACTION_SPEED_PRESETS.items():
            if abs(self.settings.cursor_speed - px) <= 150:
                return name
        return "balanced"

    # -------------------------------------------------------------- model turn
    async def _consume_model_turn(self, session: SessionInfo, ctx: PlanContext, provider: Provider) -> str:
        if ctx.drawing or not self.settings.stream_actions or not getattr(provider, "streaming", True):
            chunks: list[str] = []

            async def collect() -> None:
                async with open_provider_stream(provider, ctx) as stream:
                    async for chunk in stream:
                        if self._cancel.is_set():
                            return
                        chunks.append(chunk)

            collector = asyncio.create_task(collect(), name="openskydive-stream")
            self._stream_task = collector
            try:
                while not collector.done() and self._watch_mouse():
                    if self._interrupted(session):
                        break
                    pos = self._detect_mouse_takeover(self._cursor_baseline)
                    if pos is not None:
                        self._cancel_stream()
                        try:
                            await self._wait_for_mouse_idle(session, pos)
                        finally:
                            await asyncio.gather(collector, return_exceptions=True)
                        return "replan"
                    await asyncio.wait({collector}, timeout=0.05)
                await collector
            except asyncio.CancelledError:
                if self._interrupted(session):
                    return "replan"
                raise
            except ProviderError:
                raise
            except Exception as exc:  # noqa: BLE001
                raise ProviderError(f"Model stream failed: {type(exc).__name__}: {exc}") from exc
            finally:
                if self._stream_task is collector:
                    self._stream_task = None
            if self._interrupted(session):
                return "replan"
            raw = "".join(chunks)
            if ctx.drawing:
                # A malformed tail invalidates the whole group, including the first mark.
                from .providers.desktop_stream import load_desktop_json, unwrap_json_reply

                raw = unwrap_json_reply(raw)
                doc = load_desktop_json(raw)
                if "actions" in doc and ("action" in doc or "type" in doc):
                    raise ActionError("An overlay response must have one unambiguous envelope.")
                objects = [raw]
            else:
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
                plans = self._parse_objects(obj_text, ctx)
                if ctx.drawing and self._recorder is not None and self._turn is not None:
                    try:
                        self._turn.drawing_proposal = [
                            action_pixel_to_v3(p.action, *ctx.screen_size) for p in plans
                        ]
                    except ProtocolError:
                        # The ordinary dispatch checks still report invalid single proposals.
                        self._turn.drawing_proposal = None
                if ctx.mark_changes:
                    outcome = await self._apply_mark_changes(session, ctx)
                    if outcome != "continue":
                        return outcome
                active = ctx
                for index, p in enumerate(plans):
                    if ctx.drawing and index and index % MAX_DRAWING_ACTIONS == 0:
                        # Only a validated direct draw call can span multiple local groups.
                        if self._turn is None or self._interrupted(session):
                            return "replan"
                        fresh = await self._check_drawing_delivery(
                            session, self._turn, MAX_DRAWING_ACTIONS, completing=False,
                        )
                        if fresh is None or self._interrupted(session):
                            return "replan"
                        fresh.obs_seq = (self._last_frame_seq or 0) + 1
                        fresh.context.coordinate_source = ctx.coordinate_source
                        fresh.context.request_frame_size = ctx.request_frame_size
                        self._turn = fresh
                        active = fresh.context
                        self._prev_frame_rel = self._last_frame_rel
                        await self._record_observation(fresh)
                        await self._emit("drawing_checked", {
                            "step": session.step, "marks": MAX_DRAWING_ACTIONS, "drawing_stats": fresh.drawing_stats(),
                        })
                    outcome = await self._handle_plan(session, active, p)
                    if outcome == "takeover":
                        await self._wait_for_mouse_idle(session, self._safe_cursor_pos() or (0, 0))
                        return "replan"
                    if outcome != "continue":
                        return outcome
            return "continue"

        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        async def produce() -> None:
            try:
                async with open_provider_stream(provider, ctx) as stream:
                    async for chunk in stream:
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
        had_valid = False
        read: asyncio.Task | None = None
        try:
            while True:
                if self._interrupted(session):
                    return "replan"
                # A partial response can stall just as long as the first token.
                if self._watch_mouse():
                    pos = self._detect_mouse_takeover(self._cursor_baseline)
                    if pos is not None:
                        # A response to the pre-takeover screenshot is stale,
                        # even if tokens arrive while the user is moving.
                        self._cancel_stream()
                        await self._wait_for_mouse_idle(session, pos)
                        return "replan"
                    # Poll for takeover without cancelling a read that already
                    # owns a chunk, an error or the last event in the stream.
                    if read is None:
                        read = asyncio.create_task(queue.get())
                    await asyncio.wait({read}, timeout=0.05)
                    if not read.done():
                        continue
                if read is not None:
                    kind, payload = await read
                    read = None
                else:
                    kind, payload = await queue.get()
                if self._interrupted(session):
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
                            raise ActionError(
                                f"Model returned invalid JSON action(s): {'; '.join(parse_errors[-2:])}",
                            )
                        raise ProviderError(
                            f"The model did not return a JSON action (got {preview!r}).",
                            hint="Retry or use a stronger vision model.",
                        )
                    return "continue"
                # kind == "chunk"
                chunk = str(payload)
                if len(preview) < 160:
                    preview += chunk[: 160 - len(preview)]
                for obj_text in scanner.feed(chunk):
                    for p in self._parse_objects(obj_text, ctx, parse_errors):
                        had_valid = True
                        outcome = await self._handle_plan(session, ctx, p)
                        if outcome == "takeover":
                            self._cancel_stream()
                            pos_now = self._safe_cursor_pos() or self._cursor_baseline or (0, 0)
                            await self._wait_for_mouse_idle(session, pos_now)
                            return "replan"
                        if outcome != "continue":
                            return outcome
        finally:
            if self._stream_task is producer:
                self._cancel_stream()
            if read is not None:
                read.cancel()
                await asyncio.gather(read, return_exceptions=True)
            try:
                await producer
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass

    def _parse_objects(self, obj_text: str, ctx: PlanContext, errors: list[str] | None = None) -> list[ParsedPlan]:
        try:
            model_size = (ctx.response_frame_size or ctx.action_frame_size
                          or model_screen_size(getattr(ctx.screen, "size", ctx.screen_size)))
            native_size = (int(ctx.screen_size[0]), int(ctx.screen_size[1]))
            plans = parse_plans(obj_text, *model_size)
            if model_size != native_size:
                plans = [
                    ParsedPlan(
                        action=rescale_action_to_screen(plan.action, model_size, native_size),
                        thought=plan.thought,
                        message=plan.message,
                        confidence=plan.confidence,
                        response_action_count=plan.response_action_count,
                    )
                    for plan in plans
                ]
            if ctx.drawing and len(plans) > 1:
                limit = ctx.draw_limit if ctx.coordinate_source == "draw_pixel" else drawing_action_limit(ctx.metadata)
                if len(plans) > limit:
                    raise ActionError("Overlay proposal exceeds the remaining task budget.")
                marks = [p.action.to_dict() for p in plans]
                if marks[-1]["type"] == "done":
                    marks.pop()
                if not all(additive_marks(marks[i:i + MAX_DRAWING_ACTIONS])
                           for i in range(0, len(marks), MAX_DRAWING_ACTIONS)):
                    raise ActionError("Expected overlay marks with an optional final done.")
                for i, p in enumerate(plans):
                    start = i - i % MAX_DRAWING_ACTIONS
                    p.response_action_count = min(MAX_DRAWING_ACTIONS, len(plans) - start)
                    try:
                        action_pixel_to_v3(p.action, *native_size)
                    except ProtocolError as exc:
                        raise ActionError("Invalid overlay group.") from exc
            return plans
        except ActionError as exc:
            if errors is not None:
                errors.append(str(exc))
                return []
            raise

    def _reset_drawing_edit(self, session: SessionInfo) -> None:
        overlay, session.drawing_overlay = session.drawing_overlay, None
        if overlay is not None:
            overlay.finish_drawing(self.settings.annotate_ttl_ms)
        session.drawing_changed = False
        session.drawing_marks = 0

    async def _apply_mark_changes(self, session: SessionInfo, ctx: PlanContext) -> str:
        """Erase and change marks before the new ones are drawn. Until the task ends this can be reversed."""
        overlay, turn = session.drawing_overlay, self._turn
        if (overlay is None or turn is None or session.drawing_edit is None or self._interrupted(session)
                or overlay.drawing_ids() != turn.drawing_ids):
            return "replan"
        try:
            changed = overlay.change_drawing(session.drawing_edit, ctx.mark_changes)
        except OverlayError as exc:
            await self._emit("error", {"code": "drawing_edit_failed", "message": f"The drawing was not changed. {exc}"})
            return "error"
        if changed:
            session.drawing_changed = True
            session.drawing_marks += 1
            turn.drawing_ids = overlay.drawing_ids()
            await self._emit("drawing_changed", {
                "step": ctx.step,
                "removed": sum(len(change.marks) for change in ctx.mark_changes if change.remove),
                "changed": sum(len(change.marks) for change in ctx.mark_changes if not change.remove),
            })
            await self._publish_overlay_snapshot(session.step)
        return "replan" if self._interrupted(session) else "continue"

    async def _check_drawing_delivery(
        self, session: SessionInfo, turn: Turn, expected: int, *, completing: bool = True,
    ) -> Turn | None:
        """Check receipts and the live overlay locally. Never use a model claim as visual proof."""
        receipts = session.history[-expected:]
        if (not session.drawing_overlay or session.step != turn.context.step + expected - 1 + int(completing)
                or len(receipts) != expected
                or any(row.get("step") != turn.context.step + index or row.get("ok") is not True
                       for index, row in enumerate(receipts))):
            return None
        ids = session.drawing_overlay.drawing_ids()
        before = turn.drawing_ids
        # A changed drawing can take new marks between the old ones, in the same order.
        kept = tuple(i for i in ids if i in before) if session.drawing_edit is not None else ids[:len(before)]
        if len(ids) != len(before) + expected or kept != before:
            return None
        fresh = await self._observe_turn(session)
        window_changed = (
            not session.scope.sketch
            and (fresh is None or fresh.window_id != turn.window_id
                 or self._foreground_id() != turn.window_id)
        )
        if (fresh is None or fresh.revision != turn.revision
                or window_changed or fresh.display_layout != turn.display_layout
                or fresh.context.screen_size != turn.context.screen_size or fresh.drawing_ids != ids
                or self.runtime.drawing_overlay() is not session.drawing_overlay
                or not self._same_display(turn.display_layout)):
            return None
        return fresh

    async def _finish_usage(self, session: SessionInfo, ctx: PlanContext | None) -> str | None:
        """Drain late usage on ordinary and locally verified completion without executing queued actions."""
        producer = self._stream_task
        if ctx is not None and producer is not None and not producer.done():
            await asyncio.wait({producer}, timeout=USAGE_DRAIN_TIMEOUT_S)
            if self._interrupted(session):
                return "replan"
        if self._provider is not None and self._provider.last_usage:
            await self._apply_usage(session, self._provider.last_usage)
            self._provider.last_usage = Usage()
        if await self._budget_reached(session):
            return "stopped"
        return "replan" if self._interrupted(session) else None

    async def _apply_usage(self, session: SessionInfo, usage: Usage | None) -> None:
        if usage is None or (
            usage.input_tokens == 0 and usage.output_tokens == 0 and usage.total_tokens == 0
        ):
            return
        session.input_tokens += usage.input_tokens
        session.output_tokens += usage.output_tokens
        total = session.input_tokens + session.output_tokens
        percent = round(100.0 * total / self.settings.budget_tokens, 1) if self.settings.budget_tokens else 0
        payload = {
            "input_tokens": session.input_tokens,
            "output_tokens": session.output_tokens,
            "total_tokens": total,
            "budget_tokens": self.settings.budget_tokens,
            "percent": percent,
        }
        if usage.cached_input_tokens > 0:
            payload["prompt_cache_hit_tokens"] = usage.cached_input_tokens
        await self._emit("usage", payload)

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
    async def _publish_overlay_snapshot(self, step: int, snapshot: dict | None = None) -> None:
        if snapshot is None:
            snapshot = self.runtime.overlay_snapshot()
        if isinstance(snapshot, dict):
            await self._emit("overlay_snapshot", {
                "step": step, "snapshot": snapshot,
                "expires_at_epoch": snapshot.get("expires_at_epoch"),
                "has_persistent": bool(snapshot.get("has_persistent")),
            })

    async def _emit_auto_overlay(
        self,
        step_no: int,
        action: Action,
        norm_action: dict[str, Any],
    ) -> None:
        if not self.settings.auto_overlay:
            return
        if action.type not in {"click", "double_click", "right_click", "middle_click", "drag", "scroll", "move"}:
            return
        from_x: int | None = None
        from_y: int | None = None
        x = action.x
        y = action.y
        if action.type == "move":
            # Relative moves carry dx/dy only; resolve the on-screen trail from
            # the current pointer position before dispatch.
            current = self._safe_cursor_pos()
            if current is not None:
                from_x, from_y = int(current[0]), int(current[1])
            if x is None or y is None:
                if action.dx is None or action.dy is None or current is None:
                    return
                x = int(current[0] + action.dx)
                y = int(current[1] + action.dy)
        if x is None or y is None:
            return
        ttl = min(1800, max(600, int(self.settings.annotate_ttl_ms // 2)))
        if action.type == "move":
            ttl = min(1600, max(700, ttl))
        shape = "arrow" if action.type == "drag" else "circle"
        norm_keys = ("x", "y", "to_x", "to_y", "dx", "dy", "path", "amount", "axis", "fingers")
        payload: dict[str, Any] = {
            "step": step_no,
            "action_type": action.type,
            "shape": shape,
            "x": x,
            "y": y,
            "to_x": action.to_x,
            "to_y": action.to_y,
            "from_x": from_x,
            "from_y": from_y,
            "button": action.button,
            "click_count": action.click_count,
            "screen": [int(self.runtime.size[0]), int(self.runtime.size[1])],
            "norm": {k: norm_action[k] for k in norm_keys if k in norm_action},
            "label": action.label or action.describe(),
            "ttl_ms": ttl,
            "expires_at": time.time() + ttl / 1000.0,
        }
        if action.path:
            payload["path"] = [list(pt) for pt in action.path]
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
                detail="" if self.settings.vision_only else detail,
                latency_ms=latency_ms,
                denied=denied,
                blocked=blocked,
            )
        except Exception:  # noqa: BLE001
            logger.debug("failed to report action.result to gateway", exc_info=True)

    @staticmethod
    def _action_guard_key(action: Action) -> tuple[Any, ...]:
        t = action.type
        if t == "type":
            return (t, action.text or "", action.mode, action.interval_ms)
        if t in {"key", "key_down", "key_up"}:
            return (t, (action.keys or "").replace(" ", "").lower(), action.hold_ms)
        if t in {"click", "double_click", "right_click", "middle_click"}:
            button = {"right_click": "right", "middle_click": "middle"}.get(t, action.button or "left")
            count = 2 if t == "double_click" else action.click_count or 1
            return ("click", action.x, action.y, button, count)
        if t == "move":
            return (t, action.x, action.y, action.dx, action.dy, action.speed)
        if t == "drag":
            return (
                t, action.x, action.y, action.to_x, action.to_y,
                tuple(tuple(p) for p in (action.path or [])), action.button, action.speed,
            )
        if t == "scroll":
            return (t, action.x, action.y, action.amount, action.axis, action.fingers, action.dx, action.dy)
        if t in {"mouse_down", "mouse_up"}:
            return (t, action.x, action.y, action.button)
        if t in {"ink", "ink_move", "ink_down", "ink_up", "stroke", "hold", "append", "fill", "canvas"}:
            return (
                t, action.tool, action.op, action.x, action.y,
                tuple(tuple(p) for p in (action.points or [])),
                action.color, action.width, action.fill, action.drawing_id, action.canvas_id,
                action.duration_ms, action.speed, action.title,
            )
        return (t, action.describe())

    _LOOP_EXEMPT_KEYS = frozenset({
        "up", "down", "left", "right", "backspace", "delete", "tab",
        "pageup", "pagedown", "home", "end",
    })

    def _repeat_streak(self, session: SessionInfo, action: Action | None = None) -> int:
        history = session.history
        if action is None:
            idx = len(history) - 1
            while idx >= 0 and (history[idx].get("kind") == "denied" or history[idx].get("ok") is False):
                idx -= 1
            if idx < 0:
                return 0
            raw = history[idx].get("action")
            if not isinstance(raw, dict):
                return 0
            try:
                action = Action(**{k: v for k, v in raw.items() if k in Action.__dataclass_fields__})
            except Exception:  # noqa: BLE001
                return 0
            prior = history[:idx]
        else:
            prior = history
        if action.type in {"scroll", "wait", "noop", "done", "ask", "annotate"}:
            return 0
        if session.scope.drawing and action.type == "ink":
            # Layering the same stroke is valid on the overlay.
            return 0
        if action.type == "key" and (action.keys or "").strip().lower() in self._LOOP_EXEMPT_KEYS:
            return 0
        cur_key = self._action_guard_key(action)
        streak = 1
        for item in reversed(prior):
            if session.correction_step is not None and item.get("step", 0) <= session.correction_step:
                break
            if item.get("kind") == "denied" or item.get("ok") is False:
                continue
            raw = item.get("action")
            if not isinstance(raw, dict):
                continue
            try:
                prev_action = Action(**{k: v for k, v in raw.items() if k in Action.__dataclass_fields__})
            except Exception:  # noqa: BLE001
                break
            prev_key = self._action_guard_key(prev_action)
            if cur_key[0] != prev_key[0]:
                break
            if cur_key[0] in {"click", "move"}:
                if cur_key[0] == "click" and cur_key[3:] != prev_key[3:]:
                    break
                try:
                    same = abs(int(cur_key[1]) - int(prev_key[1])) <= 16 and abs(int(cur_key[2]) - int(prev_key[2])) <= 16
                except (TypeError, ValueError):
                    same = False
                if not same:
                    break
            elif cur_key != prev_key:
                break
            streak += 1
        return streak

    def _observe_click_progress(
        self, session: SessionInfo, before: Image.Image, after: Image.Image, changed: bool,
    ) -> None:
        """Keep a short run of visually distinct pages. A toggle returns to a known view."""
        views = session.click_views
        streak = self._repeat_streak(session)
        if streak == 1:
            views.clear()
        if not changed or streak >= _MAX_ADVANCING_CLICKS:
            return

        def sample(frame: Image.Image) -> bytes:
            return frame.resize((32, 18), Image.Resampling.BOX).convert("L").tobytes()

        if streak == 1:
            views.append(sample(before))
        if len(views) != streak:
            return
        current = sample(after)
        # Require a visible difference over at least 5% of the coarse samples.
        if all(sum(abs(a - b) >= 36 for a, b in zip(current, old)) * 20 >= len(current) for old in views):
            views.append(current)

    def _blocked_repeat_after_unchanged(self, session: SessionInfo, action: Action) -> bool:
        """Keep the usual limit unless each single left click reached a different view."""
        if not self.settings.active_loop_guard:
            return False
        streak = self._repeat_streak(session, action)
        if streak < 4:
            return False
        return not (action.type == "click" and self._action_guard_key(action)[3:] == ("left", 1)
                    and streak <= _MAX_ADVANCING_CLICKS and len(session.click_views) == streak)

    async def _move_hud(
        self, session: SessionInfo, step: int, x: int, y: int, *, action: Action | None = None,
    ) -> bool:
        """Ask the shell to move its own orb at most once for this observation."""
        if self.runtime.mode != "real" or self.broadcaster is None:
            return False

        def covered() -> bool:
            bounds = self.runtime.hud_bounds(for_input=action is not None and mark_anchor(action) is None)
            return bool(bounds and bounds[0] <= x < bounds[2] and bounds[1] <= y < bounds[3])

        key = (step, session.revision)
        if self._hud_dodged_turn == key or not covered():
            return False
        self._hud_dodged_turn = key
        await self._emit("hud_dodge", {"x": int(x), "y": int(y)})
        for _ in range(8):
            if await self.runtime.sleep_interruptible(25, lambda: self._interrupted(session)):
                return False
            # Only the orb can move. An application action also needs all
            # other protected regions to clear before requesting a new frame.
            if not (self.runtime.input_obscured(action) if action is not None else covered()):
                return True
        return False

    async def _try_dodge_hud(
        self,
        session: SessionInfo,
        turn: Turn | None,
        action: Action,
        gateway_turn_id: str | None,
        gateway_action_id: str | None,
    ) -> bool:
        x, y = mark_anchor(action) or (action.x, action.y)
        if turn is None or x is None or y is None:
            return False
        if not await self._move_hud(session, turn.context.step, x, y, action=action):
            return False
        session.step = max(0, session.step - 1)
        await self._report_gateway_result(
            gateway_turn_id=gateway_turn_id,
            gateway_action_id=gateway_action_id,
            ok=False,
            denied=True,
            detail="HUD moved out of the way; reobserving.",
        )
        await self._emit("reobserve", {"reason": "hud_dodged", "obs_seq": turn.obs_seq})
        return True

    async def _handle_control_action(
        self,
        session: SessionInfo,
        plan: ParsedPlan,
        action: Action,
        canonical_action: dict[str, Any] | None,
        step_no: int,
        *,
        gateway_turn_id: str | None,
        gateway_action_id: str | None,
    ) -> str:
        """Client-addressed v2 control requests. Never self-approving."""
        t = action.type
        if t in {"stop", "hangup"}:
            self.stop_reason = t
            try:
                await self.runtime.execute(Action(type="release"), cursor_speed=0, annotate_ttl_ms=0)
            except Exception:  # noqa: BLE001
                pass
            detail = f"{t} requested by model."
            session.history.append({
                "step": step_no, "action": action.to_dict(), "describe": action.describe(),
                "ok": True, "detail": detail,
            })
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
                ok=True, detail=detail,
            )
            await self._emit("action", {
                "step": step_no, "action": action.to_dict(), "norm_action": canonical_action,
                "describe": action.describe(), "ok": True, "detail": detail,
                "thought": plan.thought, "message": plan.message, **self._plan_meta(plan),
            })
            return "stopped"
        if t == "confirm_cancel":
            pending = getattr(self, "_confirm_future", None)
            if pending is not None and not pending.done():
                self.resolve_confirmation(False)
            detail = "Cancelled pending confirmation."
            session.history.append({
                "step": step_no, "action": action.to_dict(), "describe": action.describe(),
                "ok": True, "detail": detail,
            })
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
                ok=True, detail=detail,
            )
            await self._emit("action", {
                "step": step_no, "action": action.to_dict(), "norm_action": canonical_action,
                "describe": action.describe(), "ok": True, "detail": detail,
                "thought": plan.thought, "message": plan.message, **self._plan_meta(plan),
            })
            return "continue"
        if t == "inspect":
            has_box = all(v is not None for v in (action.x, action.y, action.to_x, action.to_y))
            if has_box:
                if session.consecutive_inspects >= 2:
                    detail = "Inspect zoom limit reached; choose a concrete action."
                elif int(action.x) >= int(action.to_x) or int(action.y) >= int(action.to_y):
                    detail = "Invalid inspect crop box; fresh full-screen inspection requested."
                else:
                    session.pending_inspect_crop = (int(action.x), int(action.y), int(action.to_x), int(action.to_y))
                    session.consecutive_inspects += 1
                    detail = "Zoomed inspection requested."
            else:
                detail = "Fresh inspection requested."
            session.history.append({
                "step": step_no, "action": action.to_dict(), "describe": action.describe(),
                "ok": True, "detail": detail,
            })
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
                ok=True, detail=detail,
            )
            await self._emit("action", {
                "step": step_no, "action": action.to_dict(), "norm_action": canonical_action,
                "describe": action.describe(), "ok": True, "detail": detail,
                "thought": plan.thought, "message": plan.message, **self._plan_meta(plan),
            })
            await self._emit("reobserve", {"reason": "model_inspect", "step": step_no})
            return "replan"
        if t in {"confirm", "review"}:
            reason = (
                f"Model requested confirmation: {action.label or action.describe()}"
                if t == "confirm" else "Model requested a client safety review."
            )
            verdict = Verdict("confirm", "model_request", reason)
            answer = await self._ask_confirmation(session, step_no, action, verdict, plan, [])
            if answer is None:
                await self._report_gateway_result(
                    gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
                    ok=False, detail="Session stopped while awaiting confirmation.", denied=True,
                )
                return "stopped"
            approved = answer is True
            detail = (
                f"{t} request {'approved' if approved else 'denied'} by the user."
            )
            session.history.append({
                "step": step_no, "action": action.to_dict(), "describe": action.describe(),
                "ok": approved, "detail": detail,
            })
            await self._emit(
                "confirm_result",
                {
                    "step": step_no, "request_id": self._last_confirm_id, "approved": approved,
                    "superseded": self._interrupted(session), "action": action.to_dict(),
                    "describe": action.describe(),
                },
            )
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
                ok=approved, detail=detail, denied=not approved,
            )
            await self._emit("action", {
                "step": step_no, "action": action.to_dict(), "norm_action": canonical_action,
                "describe": action.describe(), "ok": approved, "detail": detail,
                "thought": plan.thought, "message": plan.message, **self._plan_meta(plan),
            })
            return "replan"
        # task_* operations are client-side queue state, not desktop input.
        try:
            result = await self.runtime.execute(
                action, cursor_speed=self.settings.cursor_speed, annotate_ttl_ms=self.settings.annotate_ttl_ms,
            )
        except Exception as exc:  # noqa: BLE001
            result = ActionResult(False, f"{type(exc).__name__}: {exc}")
        session.history.append({
            "step": step_no, "action": action.to_dict(), "describe": action.describe(),
            "ok": result.ok, "detail": result.detail,
        })
        await self._report_gateway_result(
            gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
            ok=result.ok, detail=result.detail, denied=not result.ok,
        )
        await self._emit("action", {
            "step": step_no, "action": action.to_dict(), "norm_action": canonical_action,
            "describe": action.describe(), "ok": result.ok, "detail": result.detail,
            "thought": plan.thought, "message": plan.message, **self._plan_meta(plan),
        })
        return "continue" if result.ok else "replan"

    def _should_verify_done(self, session: SessionInfo, ctx: PlanContext | None) -> bool:
        mode = getattr(self.settings, "system2_verify_done", "auto")
        if mode == "off" or ctx is None or self.using_gateway:
            return False
        if self._provider is None or not callable(getattr(self._provider, "verify_completion", None)):
            return False
        if (session.scope.single_location or session.scope.read_only
                or ctx.metadata.get("review_only") or session.planner == "l0"):
            return False
        if mode == "always" and getattr(self._provider, "requires_completion_evidence", False):
            # A wait-only turn and a second completion after a failed check
            # still need evidence. The ordinary step and request budgets apply.
            return True
        if session.system2_checks > 0:
            return False
        mutating = [
            item for item in session.history
            if isinstance(item, dict)
            and (item.get("action") or {}).get("type") in GUIDE_BLOCKED_INPUTS
        ]
        if mode == "always":
            return len(mutating) >= 1
        if not mutating:
            return False
        last = mutating[-1]
        if last.get("ok") is False or last.get("screen_changed") is False:
            return True
        if len(mutating) < 3 and re.search(r",|，|然后|并且|并|再|\band\b|\bthen\b", session.task, re.I):
            return True
        return False

    @staticmethod
    def _plan_meta(plan: ParsedPlan) -> dict[str, Any]:
        """Protocol v2 response metadata forwarded to status and UI events."""
        meta: dict[str, Any] = {}
        if plan.confidence is not None:
            meta["confidence"] = plan.confidence
            if plan.confidence < 55.0:
                meta["low_confidence"] = True
        if plan.response_action_count is not None:
            meta["response_action_count"] = plan.response_action_count
        return meta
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
        # A single model response or gateway turn can contain multiple plans.
        if self._interrupted(session) or session.step >= self.settings.max_steps:
            return "replan"
        if self._turn is not None and self._turn.sent_input:
            burst_limit = 0
            if not self.settings.vision_only and ctx is not None:
                try:
                    burst_limit = min(4, int(ctx.metadata.get("safe_nav_burst") or 0))
                except (TypeError, ValueError):
                    burst_limit = 0
            if (
                burst_limit > 1
                and self._turn.nav_burst_sent < burst_limit
                and _is_safe_nav_burst_action(plan.action)
            ):
                if self.runtime.mode == "real":
                    if await self.runtime.sleep_interruptible(40, lambda: self._interrupted(session)):
                        return "replan"
            else:
                # Even a trailing completion or marker was proposed before the
                # input took effect. Never apply it to the resulting desktop.
                await self._emit("reobserve", {"reason": "input_already_sent", "obs_seq": self._turn.obs_seq})
                return "replan"
        group_size = plan.response_action_count or 1
        drawing_group = (self._turn is not None and self._turn.context.drawing
                         and session.scope.drawing
                         and (group_size > 1 or (plan.streaming and plan.action.type in {"ink", "annotate"})))
        if (self.settings.vision_only or session.scope.drawing) and ctx is not None and session.step >= ctx.step:
            if not (drawing_group and (plan.action.type == "done" or additive_marks([plan.action.to_dict()]))):
                return "replan"
        turn = self._turn
        proposal_timing = {}
        if turn is not None and turn.request_started is not None and session.step + 1 == turn.context.step:
            # One wait per observation, measured before dispatch or local delivery checks.
            proposal_timing["proposal_ms"] = round((time.perf_counter() - turn.request_started) * 1000, 2)
        if self._recorder is not None:
            self._recorder.evidence.proposal(
                step=session.step + 1, revision=session.revision,
                frame=self._last_recorded_frame_seq if self._turn else None,
                planner=session.planner if self._turn else "l0", action=plan.action,
                size=self.runtime.size, original=norm_action,
            )
        action = session.scope.propose(plan.action, self.runtime.size)
        preview_only = action is not plan.action
        if preview_only:
            # A provider's original wire coordinates and action type no longer apply.
            norm_action = None
        canonical_action = norm_action
        # Gateway dispatch uses the same pinned observation even when it has
        # no direct provider context. Keep old masks through final refinement.
        observed = turn.context.screen if turn else (ctx.screen if ctx else None)
        layout = turn.display_layout if turn else (
            self._display_layout() if action.type in GUIDE_BLOCKED_INPUTS else None
        )
        if turn is not None and session.planner != "l0" and not session.first_proposal:
            session.first_proposal = plan.action.type
            await self._emit("model_proposal", {
                "planner": session.planner, "kind": session.first_proposal, "step": session.step + 1,
                **({"confidence": plan.confidence} if plan.confidence is not None else {}),
                **({"response_action_count": plan.response_action_count}
                   if plan.response_action_count is not None else {}),
            })
            if self._interrupted(session):
                return "replan"
        if turn is not None and plan.action.type == "done":
            # Count the claim even when the controller refuses it. Omit the
            # model's text and keep locally checked completion independent.
            await self._emit("model_completion", {"step": session.step + 1})
            if self._interrupted(session):
                return "replan"
        session.step += 1
        step_no = session.step
        async def refuse(code: str, detail: str, *, cause: str = "") -> str:
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
                ok=False, blocked=True, denied=True, detail=detail,
            )
            await self._emit("safety", {
                "step": step_no, "action": action.to_dict(), "norm_action": canonical_action,
                "describe": action.describe(), "decision": "block", "category": "task_scope", "reason": detail,
            })
            hint = {"cause": cause} if cause else {}
            await self._emit("error", {"code": code, "message": detail, **hint})
            return "error"

        async def changed_display() -> str:
            if self.runtime.mode == "browser":
                return await refuse("control_changed", str(PageChanged()), cause="navigation_changed")
            return await refuse("control_changed", "The display or its scaling changed. Inspect the target again.",
                                cause="display_changed")

        async def reject_held_input() -> str:
            await self._release_owned_inputs()
            return await refuse("held_input_conflict", "A held input would change this action. "
                                "Use a single explicit shortcut or drag in a new request.")

        if action.type not in {"stop", "hangup", "release"} and not self._same_display(layout):
            return await changed_display()

        # Never substitute a pixel action for a failed wire conversion in overlays or recordings.
        if canonical_action is None:
            try:
                canonical_action = action_pixel_to_v3(action, *self.runtime.size)
            except ProtocolError as exc:
                return await refuse(exc.code, "The proposal cannot be represented in actions.v3.")

        # Native audio has no trusted transcript. Unlabelled drawing primitives
        # can narrow the goal. A point marker or an arrow still needs the desktop.
        stroke = action.type == "ink" and action.tool in PEN_TOOLS and bool(action.points)
        if _spoken_drawing_intent(session, action):
            session.scope = TaskScope(read_only=True, drawing=True)
            self._prev_frame = None
            if self._gateway_turns:
                self._gateway_turns.stream_enabled.clear()
        if session.scope.drawing:
            if (plan.action.type not in {"ink", "annotate", "ask", "done", "stop", "hangup", "release"}
                    and not (session.scope.multi_location and preview_only and action.type == "annotate")):
                return await refuse("task_scope", "Drawing tasks can only mark the current overlay.")
            if action.type in {"ink", "annotate"}:
                if action.canvas_id or (action.type == "ink" and not (stroke or action.tool == "text1")):
                    return await refuse("task_scope", "Use a pen or shape on the active overlay.")
                if self.settings.safety_guards_enabled and self.runtime.input_obscured(action, observed):
                    if await self._try_dodge_hud(session, turn, action, gateway_turn_id, gateway_action_id):
                        return "replan"
                    if session.drawing_feedback:
                        return await refuse("client_obscured", "Move the client window away from the target.")
                    session.drawing_feedback = "obscured_mark"
                    await self._report_gateway_result(
                        gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
                        ok=False, blocked=True, denied=True, detail=OBSCURED_MARK,
                    )
                    await self._emit("reobserve", {"step": step_no, "reason": "obscured_mark"})
                    return "replan"
            if action.type == "done":
                if not session.drawing_marks or not session.drawing_overlay:
                    return await refuse("missing_drawing", "No drawing was delivered.")
                if not drawing_group and turn is not None and (
                    (not turn.drawing_ids and session.drawing_edit is None)
                    or turn.drawing_ids != session.drawing_overlay.drawing_ids()
                ):
                    return await refuse("missing_drawing", "The drawing changed before completion.")
        if action.type == "ink" and (session.scope.single_location or (ctx is not None and not ctx.allow_ink)):
            return await refuse("task_scope", "Freehand ink is unavailable for this turn.")

        if action.type == "done" and session.scope.single_location:
            # A delivered preview already terminates the turn. A bare 'done'
            # here necessarily means we never received the requested marker.
            return await refuse("missing_annotation", "The model finished without indicating the requested target.")

        if emit_thought_message:
            if plan.thought:
                await self._emit("thought", {"step": step_no, "text": plan.thought})
            if plan.message:
                await self._emit("message", {"step": step_no, "text": plan.message})
        if self._interrupted(session):
            return "replan"

        snapshot = turn.controls if turn else None
        # Drawing marks were checked above so that an obscured sketch can be replanned.
        if (self.settings.safety_guards_enabled
                and not (session.scope.drawing and action.type in {"ink", "annotate"})
                and self.runtime.input_obscured(action, observed)):
            if await self._try_dodge_hud(session, turn, action, gateway_turn_id, gateway_action_id):
                return "replan"
            return await refuse("client_obscured", "Move the client window away from the requested target.")
        controls = getattr(self.runtime, "controls", None)

        if self._blocked_repeat_after_unchanged(session, action):
            if (
                getattr(self.settings, "system2_verify_done", "off") in {"auto", "always"}
                and session.system2_checks < 2
                and ctx is not None
                and not self.using_gateway
                and self._provider is not None
                and callable(getattr(self._provider, "verify_completion", None))
            ):
                session.system2_checks += 1
                try:
                    completed, reason, next_hint = await self._provider.verify_completion(
                        ctx,
                        "",
                        trigger="loop",
                        loop_note=f"Repeated identical action blocked: {action.describe()}. Check actual progress.",
                    )
                except TypeError:
                    completed, reason, next_hint = await self._provider.verify_completion(ctx, "")
                if getattr(self._provider, "last_usage", None):
                    await self._apply_usage(session, self._provider.last_usage)
                    self._provider.last_usage = Usage()
                if self._interrupted(session):
                    return "replan"
                if not completed and (next_hint or ctx.vision_only):
                    detail = f"{reason}. {next_hint}".strip()
                    session.history.append({
                        "step": step_no,
                        "kind": "system2_review",
                        "action": action.to_dict(),
                        "describe": "System 2 loop recovery",
                        "ok": False,
                        "detail": detail,
                    })
                    await self._emit(
                        "reobserve",
                        {"reason": "system2_loop_recovery", "step": step_no, "detail": reason},
                    )
                    return "replan"
            detail = "Blocked a repeated action to prevent a loop."
            session.history.append(
                {
                    "step": step_no,
                    "kind": "denied",
                    "action": action.to_dict(),
                    "describe": action.describe(),
                    "ok": False,
                    "detail": detail,
                    "cause": "loop_guard",
                }
            )
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id,
                gateway_action_id=gateway_action_id,
                ok=False,
                detail=detail,
                denied=True,
                blocked=True,
            )
            await self._emit("loop_guard", {"step": step_no, "action": action.to_dict(), "reason": detail})
            await self._emit(
                "action",
                {
                    "step": step_no,
                    "action": action.to_dict(),
                    "norm_action": canonical_action,
                    "describe": action.describe(),
                    "ok": False,
                    "blocked": True,
                    "loop_guard": True,
                    "detail": detail,
                    "thought": plan.thought,
                    "message": plan.message,
                },
            )
            self.stop_reason = "loop_guard"
            await self._emit("error", {"code": "loop_guard", "message": detail})
            return "error"

        if action.type == "done":
            summary = action.text or plan.message or "Task complete."
            if outcome := await self._finish_usage(session, ctx):
                return outcome
            if drawing_group:
                expected = group_size - 1
                checked = await self._check_drawing_delivery(session, turn, expected)
                if self._interrupted(session):
                    return "replan"
                if self._watch_mouse() and self._detect_mouse_takeover(self._cursor_baseline) is not None:
                    return "takeover"
                if checked is None:
                    return await refuse("missing_drawing", "The drawing changed before completion.")
                await self._emit("drawing_checked", {
                    "step": step_no, "marks": expected, "drawing_stats": checked.drawing_stats(),
                })
                if self._interrupted(session):
                    return "replan"
            if self._should_verify_done(session, ctx):
                session.system2_checks += 1
                completed, reason, next_hint = await self._provider.verify_completion(ctx, summary)
                if getattr(self._provider, "last_usage", None):
                    await self._apply_usage(session, self._provider.last_usage)
                    self._provider.last_usage = Usage()
                if self._interrupted(session):
                    return "replan"
                if await self._budget_reached(session):
                    return "stopped"
                unverified = (reason == "verifier_skipped" and self.settings.system2_verify_done == "always"
                              and getattr(self._provider, "requires_completion_evidence", False))
                if unverified:
                    completed = False
                if not completed:
                    detail = f"Not complete yet: {reason}. {next_hint}".strip()
                    session.history.append({
                        "step": step_no,
                        "kind": "system2_review",
                        "action": action.to_dict(),
                        "describe": "System 2 visual check",
                        "ok": False,
                        "detail": detail,
                    })
                    await self._emit(
                        "reobserve",
                        {"reason": "system2_unverified" if unverified else "system2_rejected_done",
                         "step": step_no, "detail": reason},
                    )
                    return "replan"
            session.history.append(
                {"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": True, "detail": summary}
            )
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
            await self._emit("action", {
                "step": step_no, "action": action.to_dict(), "norm_action": canonical_action,
                "describe": action.describe(), "ok": True, "detail": summary,
                "thought": plan.thought, "message": plan.message, **self._plan_meta(plan), **proposal_timing,
            })
            if self._interrupted(session):
                return "replan"
            result: dict[str, Any] = {"step": step_no, "session_id": session.id, "text": summary}
            if session.drawing_edit is not None:
                result.update(reason="drawing_changed", text="Changed the drawing. Say “undo” to go back.")
            elif session.scope.sketch:
                result["sketch"] = True
            elif (session.wants_answer and turn is not None and session.planner != "l0" and not session.scope.drawing
                  and summary.strip().rstrip(".!。！").strip().casefold() not in _ACKNOWLEDGEMENTS):
                result["answer"] = True
            return await self._finish_task(session, result)

        if action.type == "ask":
            if self._gateway_turns:
                self._gateway_turns.stream_enabled.clear()
            question = action.text or "The agent needs more information to continue."
            if (not self._gateway_turns or self._gateway_turns.mode == "step") and question == STEP_ABSTENTION:
                # A generic abstention has no missing parameter. Repeatedly feeding
                # new commands into the old scope can strand the user in one task.
                if ctx is not None and (outcome := await self._finish_usage(session, ctx)):
                    return outcome
                attempted = any(item.get("ok") and item.get("action", {}).get("type") in GUIDE_BLOCKED_INPUTS
                                for item in session.history)
                await self._report_gateway_result(
                    gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
                    ok=False, detail="No actionable proposal. Returned control to the user.",
                )
                if self._interrupted(session):
                    return "replan"
                self.stop_reason = "unverified_result" if attempted else "step_abstained"
                detail = ("Input was already sent. Check the result before trying again." if attempted else
                          "No clear next action. Check the target and give a new instruction.")
                spoken_draft = (
                    not attempted
                    and session.source == "voice"
                    and not session.spoken
                    and session.revision == 0
                    and step_no == 1
                    and not session.history
                    and not session.corrections
                )
                await self._emit("error", {
                    "code": self.stop_reason,
                    "message": detail,
                    **({"spoken_draft": True} if spoken_draft else {}),
                })
                return "stopped"
            session.history.append({"step": step_no, "action": action.to_dict(), "describe": action.describe(), "ok": True, "detail": "Waiting for user reply."})
            await self._report_gateway_result(
                gateway_turn_id=gateway_turn_id,
                gateway_action_id=gateway_action_id,
                ok=True,
                detail="Waiting for user reply.",
            )
            if self._interrupted(session):
                return "replan"
            if not await self._ask_user(session, question):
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
            await self._emit("action", {
                "step": step_no, "action": action.to_dict(), "norm_action": canonical_action,
                "describe": action.describe(), "ok": True, "detail": detail,
                "thought": plan.thought, "message": plan.message, **self._plan_meta(plan), **proposal_timing,
            })
            return "continue"

        if action.type != "inspect":
            session.consecutive_inspects = 0
        if action.type in {
            "stop", "hangup", "confirm", "review", "confirm_cancel", "inspect",
            "task_activate", "task_dismiss", "task_finish",
        }:
            return await self._handle_control_action(
                session, plan, action, canonical_action, step_no,
                gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
            )

        # ---- Precision grounding refinement (anchor + optional zoom grounder)
        grounder = self._get_grounder()
        low_confidence = (
            plan.confidence is not None
            and plan.confidence < 55.0
            and action.type in {"click", "double_click", "right_click", "annotate"}
        )
        if not session.scope.drawing and ((grounder.anchor_enabled and not controls) or grounder.has_visual_grounder):
            try:
                rt_meta = None if self.settings.vision_only or controls else self.runtime.metadata()
            except Exception:  # noqa: BLE001
                rt_meta = None
            if isinstance(rt_meta, dict) and grounder.anchor_enabled:
                try:
                    elements = self.runtime.ui_elements() if hasattr(self.runtime, "ui_elements") else []
                except Exception:  # noqa: BLE001
                    elements = []
                if elements and not rt_meta.get("elements"):
                    rt_meta = {**rt_meta, "elements": elements}
            ref_screen = ctx.screen if (ctx is not None and ctx.screen is not None) else self._prev_frame
            ref = await grounder.refine(
                action,
                screen=ref_screen,
                screen_size=self.runtime.size,
                runtime_metadata=rt_meta,
            )
            if ref.refined:
                action = ref.action
                try:
                    canonical_action = action_pixel_to_v3(action, *self.runtime.size)
                except ProtocolError as exc:
                    canonical_action = None
                    return await refuse(exc.code, "The refined target is outside the observed screen.")
                await self._emit(
                    "grounding",
                    {
                        "step": step_no,
                        "source": ref.source,
                        "original": list(ref.original_xy) if ref.original_xy else None,
                        "refined": list(ref.refined_xy) if ref.refined_xy else None,
                        "crop_box": list(ref.crop_box) if ref.crop_box else None,
                        **({"low_confidence": True} if low_confidence else {}),
                    },
                )

        # ---- Safety review ------------------------------------------------
        marker = None
        if (not session.scope.drawing or preview_only) and self.settings.active_loop_guard and action.type == "annotate":
            surface = (turn.window_id, turn.window, turn.context.screen_size) if turn else (self.runtime.size,)
            marker = GuideMarker.from_action(action, surface)
            if any(previous.matches(marker) for previous in session.guide_markers):
                if self._interrupted(session):
                    return "replan"
                detail = "This marker was already shown. Check the location or give a new instruction."
                self.stop_reason = "guide_repeated"
                await self._emit("loop_guard", {"step": step_no, "action": action.to_dict(), "reason": detail})
                await refuse("guide_repeated", detail)
                return "stopped"
        if self.settings.safety_guards_enabled and held_input_conflict(action, *self.runtime.held_inputs()):
            return await reject_held_input()
        if self.settings.safety_guards_enabled and self.runtime.input_obscured(action, observed):
            if await self._try_dodge_hud(session, turn, action, gateway_turn_id, gateway_action_id):
                return "replan"
            return await refuse("client_obscured", "The refined point is covered by a client window.")
        point_ctx = None
        control_role = None
        if snapshot is not None and action.x is not None and action.y is not None:
            hit = snapshot.at(action.x, action.y)
            if hit:
                if self.settings.safety_guards_enabled and not hit.enabled and action.type in {"click", "double_click", "right_click"}:
                    return await refuse("control_conflict", "The final point lies on a disabled control.", cause="disabled")
                point_ctx = f"{hit.name} ({hit.role})"
                if not self.settings.vision_only:
                    control_role = hit.role
        elif not controls and action.x is not None and action.y is not None:
            try:
                point_ctx = self.runtime.describe_point(action.x, action.y)
            except Exception:  # noqa: BLE001
                point_ctx = None
        if self._interrupted(session):
            return "replan"
        assert self._safety is not None
        active_window = None
        try:
            active_window = self.runtime.metadata().get("active_window")
        except Exception:  # noqa: BLE001
            active_window = None
        if client_settings_visible(str(active_window or "")):
            active_window = None
        safety_started = time.perf_counter()
        verdict = self._safety.assess(
            action,
            point_context=point_ctx,
            active_window=active_window,
            control_role=control_role,
        )
        safety_ms = round((time.perf_counter() - safety_started) * 1000, 2)
        trace = [{
            "tier": 1,
            "decision": verdict.decision,
            "category": verdict.category,
            "reason": verdict.reason,
            "latency_ms": safety_ms,
        }]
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
                "policy": self.settings.policy,
                "safety_guards_enabled": self.settings.safety_guards_enabled,
                "tiers": trace,
            },
        )
        if self._interrupted(session):
            return "replan"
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
            await self._emit("action", {
                "step": step_no, "action": action.to_dict(), "norm_action": canonical_action,
                "describe": action.describe(), "ok": False, "blocked": True, "detail": detail,
                "thought": plan.thought, "message": plan.message, **self._plan_meta(plan), **proposal_timing,
            })
            self.stop_reason = self.stop_reason or "safety_blocked"
            return "stopped"

        if verdict.decision == "confirm":
            if self._gateway_turns:
                self._gateway_turns.stream_enabled.clear()
            answer = await self._ask_confirmation(session, step_no, action, verdict, plan, trace)
            if answer is None:
                await self._report_gateway_result(
                    gateway_turn_id=gateway_turn_id,
                    gateway_action_id=gateway_action_id,
                    ok=False,
                    detail="Session stopped while awaiting confirmation.",
                    denied=True,
                )
                return "stopped"
            approved = answer is True
            alternative = answer if isinstance(answer, str) else ""
            await self._emit(
                "confirm_result",
                {"step": step_no, "request_id": self._last_confirm_id, "approved": approved,
                 **({"alternative": alternative} if alternative else {}),
                 "superseded": self._interrupted(session), "action": action.to_dict(), "describe": action.describe()},
            )
            if self._interrupted(session):
                return "replan"
            if alternative == "reobserve":
                return await refuse("control_changed", "Cannot refresh the target in the original window.")
            if alternative in {"point", "clarify"}:
                detail = "No input sent. The user requested a marker." if alternative == "point" else (
                    "No input sent. The user will clarify the target."
                )
                session.history.append({"step": step_no, "kind": "denied", "ok": False, "detail": detail})
                await self._report_gateway_result(
                    gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
                    ok=False, denied=True, detail=detail,
                )
                if self._interrupted(session):
                    return "replan"
                if alternative == "point":
                    session.scope = TaskScope(read_only=True, single_location=True)
                    self._advance_revision(session)
                    if self._recorder is not None:
                        self._recorder.evidence.corrected(session.revision, "point")
                    session.corrections.append("Mark the requested location only. Do not click.")
                    self._interrupt_turn()
                    await self._publish_revision(session)
                else:
                    if not await self._ask_user(session, "Enter the full name of the control to click."):
                        return "stopped"
                return "replan"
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
                await self._emit("action", {
                    "step": step_no, "action": action.to_dict(), "norm_action": canonical_action,
                    "describe": action.describe(), "ok": False, "denied": True, "detail": detail,
                    "thought": plan.thought, "message": plan.message, **self._plan_meta(plan), **proposal_timing,
                })
                self.stop_reason = self.stop_reason or "action_declined"
                return "stopped"
            focused = turn.window_id if turn is not None else None
            if isinstance(focused, tuple) and getattr(controls, "restores_focus", False):
                focused = focused[0]
            if (
                isinstance(focused, int)
                and focused > 0
                and action.type in {"type", "key", "key_down"}
                and self.runtime.mode == "real"
            ):
                restore_fn = getattr(self.runtime, "restore_window_focus", None)
                if callable(restore_fn):
                    await asyncio.to_thread(restore_fn, focused)

        # Recheck display geometry and protection state before dispatch.
        # Do NOT kill turns on blinking carets, clocks, tooltips, or window title changes.
        if not self._same_display(layout):
            return await changed_display()
        live = isinstance(self._gateway_turns, ContinuousTurns)
        if (live or session.scope.drawing) and self._suspend_capture():
            return await refuse("protected_screen", "The active screen is protected.")
        if ((live or session.scope.drawing) and turn and turn.window_id is not None
                and not session.scope.sketch
                and (action.type in GUIDE_BLOCKED_INPUTS or action.type in {"annotate", "ink"})
                and turn.window_id != self._foreground_id()):
            retries = 0
            for entry in reversed(session.history):
                if entry.get("live_retry"):
                    retries += 1
                else:
                    break
            if retries < 3:
                detail = "The foreground window changed before dispatch. Reobserving."
                session.history.append({
                    "step": step_no, "kind": "denied", "ok": False,
                    "detail": detail, "cause": "foreground_changed", "live_retry": True,
                })
                await self._report_gateway_result(
                    gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
                    ok=False, denied=True, blocked=True, detail=detail,
                )
                await self._emit("reobserve", {
                    "reason": "foreground_changed", "step": step_no, "obs_seq": turn.obs_seq,
                })
                return "replan"
        if turn is not None and turn.window_id is not None and turn.context.screen_size != self.runtime.size:
            return await refuse("control_changed", "The display size changed before dispatch. Check the target and retry.",
                                cause="display_changed")
        # ---- Auto-derived overlay -----------------------------------------
        await self._emit_auto_overlay(step_no, action, canonical_action)
        if self._interrupted(session):
            return "replan"
        if not self._same_display(layout):
            return await changed_display()
        if turn is not None and action.type in GUIDE_BLOCKED_INPUTS:
            if self.settings.active_takeover_guard and self.runtime.mode == "real" and self._detect_mouse_takeover(self._cursor_baseline) is not None:
                return "takeover"
            if turn.context.screen_size != self.runtime.size:
                if snapshot is not None and target is not None:
                    return await refuse("control_changed", "The target changed immediately before dispatch.",
                                        cause="control_mismatch")
                await self._emit("reobserve", {"reason": "target_changed", "obs_seq": turn.obs_seq})
                await self._report_gateway_result(
                    gateway_turn_id=gateway_turn_id, gateway_action_id=gateway_action_id,
                    ok=False, denied=True, detail="Target changed before dispatch.",
                )
                return "replan"

        # ---- Foreground Focus Guard (Route A) -----------------------------
        # Block stray typing/editing keys into OpenSkydive's own console window (plus
        # any user-configured extra keywords in settings.focus_guard_windows), while
        # always allowing OS-level app-launch and window-switch hotkeys (Win/Meta, Alt+Tab, etc.).
        focus_blocked_detail: str | None = None
        if (
            self.settings.active_focus_guard
            and self.runtime.mode == "real"
            and action.type in {"type", "key", "key_down"}
        ):
            is_system_nav_key = False
            if action.type in {"key", "key_down"}:
                tokens = [
                    tok.strip().lower()
                    for tok in (action.keys or "").replace(" ", "+").split("+")
                    if tok.strip()
                ]
                sys_mods = {"win", "meta", "super", "cmd", "command"}
                if tokens and (
                    tokens[0] in sys_mods
                    or all(tok in sys_mods for tok in tokens)
                    or (set(tokens) in ({"alt", "tab"}, {"alt", "shift", "tab"}, {"ctrl", "alt", "tab"}))
                ):
                    is_system_nav_key = True
            if not is_system_nav_key:
                # A browser tab or folder can contain the project name without
                # belonging to the desktop client. Task text grants no exception.
                title, owned = self.runtime.capture_foreground()
                if capture_block_reason(title, owned, self.settings.focus_guard_windows):
                    focus_blocked_detail = (
                        f"Focus guard blocked {action.type} into a protected window. "
                        "Focus the target application before retrying."
                    )

        # ---- Execute ------------------------------------------------------
        if isinstance(self._gateway_turns, ContinuousTurns):
            # A media error or disconnect may arrive during human confirmation.
            self._gateway_turns.check()
        if self.settings.safety_guards_enabled and held_input_conflict(action, *self.runtime.held_inputs()):
            return await reject_held_input()
        if self.settings.safety_guards_enabled and self.runtime.input_obscured(action):
            if await self._try_dodge_hud(session, turn, action, gateway_turn_id, gateway_action_id):
                return "replan"
            return await refuse("client_obscured", "A client window moved over the target. No input sent.")
        window = turn.window_id if turn else (controls.foreground() if controls else None)
        control_moved = False

        started = time.perf_counter()
        if focus_blocked_detail is not None:
            result = ActionResult(ok=False, detail=focus_blocked_detail)
        elif action.type == "wait":
            if action.until_monotonic is not None:
                wait_ms = max(0, int(round((float(action.until_monotonic) - time.monotonic()) * 1000)))
            else:
                wait_ms = action.duration_ms if action.duration_ms is not None else 500
            cancelled = await self.runtime.sleep_interruptible(wait_ms, lambda: self._interrupted(session))
            result = ActionResult(ok=not cancelled, detail="Waited." if not cancelled else "Interrupted while waiting.", cancelled=cancelled)
        else:
            try:
                if action.type in GUIDE_BLOCKED_INPUTS and turn is not None:
                    turn.sent_input = True
                    if _is_safe_nav_burst_action(action):
                        turn.nav_burst_sent += 1
                if session.scope.drawing and action.type in {"ink", "annotate"}:
                    self._drawing_overlay(session)
                    if (session.drawing_background is None and turn and self.runtime.mode == "real"
                            and "_client_obstructions" not in turn.context.screen.info):
                        # Native audio can enter annotation mode on its first mark.
                        session.drawing_background = turn.context.screen
                if action.type == "annotate" and turn is not None:
                    turn.annotate_burst_sent += 1
                use_takeover_abort = (
                    self._guards_mouse()
                    and bool(getattr(self.runtime, "supports_takeover_abort", False))
                )
                dispatch_options = {}
                if (action.type in GUIDE_BLOCKED_INPUTS
                        and getattr(self.runtime, "supports_dispatch_guard", False) is True):
                    dispatch_open = True
                    cancellation = self._cancel
                    revision = turn.revision if turn else session.revision
                    size = turn.context.screen_size if turn else self.runtime.size

                    def dispatch_allowed() -> bool:
                        # Called between events on the worker. No UIA or model calls here.
                        return (dispatch_open and not cancellation.is_set() and self.session is session
                                and self._turn is turn and session.revision == revision
                                and self._ownership == "agent" and self._same_display(layout)
                                and self.runtime.size == size)

                    dispatch_options["dispatch_guard"] = dispatch_allowed
                if controls and action.type in {"type", "key", "key_down"} and (window or verdict.decision == "confirm"):
                    keyboard_block: tuple[str, str] | None = None

                    def keyboard_valid() -> bool:
                        nonlocal keyboard_block
                        has_window = (
                            (isinstance(window, int) and window > 0)
                            or (isinstance(window, (tuple, list)) and bool(window) and all(window))
                        )
                        if self._turn is not turn or self._interrupted(session):
                            keyboard_block = ("input_interrupted", "Keyboard dispatch was interrupted. No key was sent.")
                        elif self.settings_in_front():
                            keyboard_block = ("settings_in_front", "Settings has focus. No key was sent.")
                        elif not has_window or controls.foreground() != window:
                            keyboard_block = ("foreground_changed", "The original window lost focus. No key was sent.")
                        elif (self.settings.active_takeover_guard
                              and self._detect_mouse_takeover(self._cursor_baseline) is not None):
                            keyboard_block = ("mouse_takeover", "Mouse takeover before dispatch. No key was sent.")
                        return keyboard_block is None

                    result = await self.runtime.execute(
                        action, cursor_speed=self.settings.cursor_speed, annotate_ttl_ms=self.settings.annotate_ttl_ms,
                        takeover_guard=use_takeover_abort, target_guard=keyboard_valid,
                        **dispatch_options,
                    )
                    if result.cancelled and keyboard_block and action.type in {"key", "key_down"}:
                        result.code, result.detail = keyboard_block
                elif controls and turn and action.type in {"click", "double_click", "right_click"}:
                    # Only the macOS reader looks again here, on the input thread. Without
                    # evidence of a change it lets the click through.
                    recheck = getattr(controls, "target_changed", None)
                    matched = (snapshot.at(action.x, action.y) if recheck and snapshot is not None
                               and action.x is not None and action.y is not None else None)

                    def still_valid() -> bool:
                        nonlocal control_moved
                        if (self._turn is not turn or self._interrupted(session)
                                or self.runtime.size != turn.context.screen_size):
                            return False
                        control_moved = matched is not None and recheck(snapshot, matched, (action.x, action.y))
                        return not control_moved

                    result = await self.runtime.execute(
                        action, cursor_speed=self.settings.cursor_speed, annotate_ttl_ms=self.settings.annotate_ttl_ms,
                        takeover_guard=use_takeover_abort, target_guard=still_valid,
                        **dispatch_options,
                    )
                elif use_takeover_abort:
                    result = await self.runtime.execute(
                        action,
                        cursor_speed=self.settings.cursor_speed,
                        annotate_ttl_ms=self.settings.annotate_ttl_ms,
                        takeover_guard=True,
                        **dispatch_options,
                    )
                else:
                    result = await self.runtime.execute(
                        action,
                        cursor_speed=self.settings.cursor_speed,
                        annotate_ttl_ms=self.settings.annotate_ttl_ms,
                        **dispatch_options,
                    )
            except Exception as exc:  # noqa: BLE001
                result = ActionResult(False, f"{type(exc).__name__}: {exc}")
            finally:
                dispatch_open = False
        latency_ms = round((time.perf_counter() - started) * 1000, 1)
        if marker is not None and result.ok and not result.cancelled and not self._interrupted(session):
            session.guide_markers.append(marker)
        if self._recorder is not None and focus_blocked_detail is None and action.type in GUIDE_BLOCKED_INPUTS:
            self._recorder.evidence.receipt(step_no, canonical_action, ok=result.ok, cancelled=result.cancelled)
        is_mouse_takeover = result.cancelled and (
            result.code == "mouse_takeover" or "takeover" in (result.detail or "").lower()
        )
        if result.ok and not result.cancelled and self._guards_mouse():
            # Some backends leave the cursor in place. Accept the old position
            # or the requested target, never a third position or a hardware event.
            if action.type in {"click", "double_click", "right_click", "middle_click", "mouse_down"}:
                if action.x is not None and action.y is not None and self._safe_cursor_pos() != self._cursor_baseline:
                    self._cursor_baseline = (action.x, action.y)
            elif action.type in {"move", "drag", "scroll"}:
                self._cursor_baseline = self._safe_cursor_pos()

        if result.ok and not result.cancelled and action.type in {
            "click", "double_click", "right_click", "middle_click", "move", "drag",
        }:
            px = action.to_x if action.type == "drag" and action.to_x is not None else action.x
            py = action.to_y if action.type == "drag" and action.to_y is not None else action.y
            if px is not None and py is not None:
                session.last_pointer_xy = (int(px), int(py))
        elif result.ok and not result.cancelled and action.type in {"open_app", "key", "type", "scroll"}:
            session.last_pointer_xy = None
        entry = {"step": step_no, "action": action.to_dict(), "describe": action.describe(),
                 "ok": result.ok, "detail": result.detail}
        if session.scope.drawing and action.type in {"ink", "annotate"} and norm_action is not None:
            # Preserve subpixel anchors on screens smaller than the normalized grid.
            entry["norm_action"] = norm_action
        session.history.append(entry)
        await self._report_gateway_result(
            gateway_turn_id=gateway_turn_id,
            gateway_action_id=gateway_action_id,
            ok=result.ok and not preview_only,
            denied=preview_only or bool(focus_blocked_detail),
            blocked=bool(focus_blocked_detail),
            detail="Only a preview was displayed. No input sent." if preview_only else result.detail,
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
                **({"code": result.code} if result.cancelled and result.code else {}),
                "latency_ms": latency_ms,
                **({"focus_blocked": True, "blocked": True} if focus_blocked_detail else {}),
                "coordinates": ctx.coordinate_source if ctx else ("gateway_0_1000" if gateway_action_id else "local"),
                "model_frame": ctx.request_frame_size if ctx else None,
                **proposal_timing,
                **({"response_action_count": group_size} if proposal_timing else {}),
                "thought": plan.thought,
                "message": plan.message,
            },
        )
        if not result.ok and result.code == "uipi_elevation_required":
            self.stop_reason = "uipi_elevation_required"
            await self._emit("error", {"code": "uipi_elevation_required", "message": result.detail})
            return "stopped"
        overlay_action_types = {
            "annotate", "ink", "ink_move", "ink_down", "ink_up", "stroke", "hold",
            "append", "fill", "canvas", "canvas_list", "clear",
        }
        if session.scope.drawing and result.ok and action.type in {"ink", "annotate"}:
            session.drawing_marks += 1
            if turn is None or turn.revision == session.revision:
                session.drawing_feedback = ""
        overlay_snap: dict[str, Any] | None = None
        if result.ok and action.type in overlay_action_types:
            snapshot_fn = getattr(self.runtime, "overlay_snapshot", None)
            if callable(snapshot_fn):
                try:
                    overlay_snap = snapshot_fn()
                except Exception:  # noqa: BLE001
                    overlay_snap = None
        if action.type == "annotate" and result.ok:
            ttl = action.ttl_ms or self.settings.annotate_ttl_ms
            annotation = action.to_dict()
            annotation["ttl_ms"] = ttl
            annotation["norm"] = {k: canonical_action[k] for k in ("x", "y", "to_x", "to_y") if k in canonical_action}
            await self._emit("annotation", {
                "step": step_no, "annotation": annotation, "expires_at": time.time() + ttl / 1000.0,
                **({"snapshot_managed": True} if isinstance(overlay_snap, dict) else {}),
            })
        if action.type in overlay_action_types and result.ok and not self._interrupted(session):
            # Publish the exact scene first. A receipt alone cannot reproduce
            # the active canvas, smoothed paths or current expiration times.
            if isinstance(overlay_snap, dict):
                await self._publish_overlay_snapshot(step_no, overlay_snap)
            if not self._interrupted(session):
                await self._emit("overlay_action", {
                    "step": step_no, "action": action.to_dict(), "norm_action": canonical_action,
                })
        if is_mouse_takeover:
            return "takeover"

        if self._cancel.is_set():
            return "stopped"
        if turn and turn.sent_input and not result.ok and not result.cancelled:
            # Even a negative receipt can arrive after the application has
            # consumed the input. Do not turn that into a request to retry.
            await self._emit("error", {
                "code": "click_uncertain" if action.type in {"click", "double_click", "right_click"} else "input_uncertain",
                "message": "Input may be incomplete. Check the result before retrying.",
            })
            return "error"
        if self._interrupted(session):
            return "replan"
        if result.cancelled and action.type == "type":
            await self._emit("error", {
                "code": "input_uncertain", "message": "Typing was interrupted. Check the document before retrying.",
            })
            return "error"
        if result.cancelled and control_moved:
            # The pointer moved but no button was pressed. Look again once, then stop.
            self._cursor_baseline = self._safe_cursor_pos()
            session.history[-1]["cause"] = "control_changed"
            if len(session.history) > 1 and session.history[-2].get("cause") == "control_changed":
                await self._emit("error", {
                    "code": "control_changed", "cause": "control_mismatch",
                    "message": "The target changed again before the click. No input sent.",
                })
                return "error"
            await self._emit("reobserve", {"reason": "control_retry", "step": step_no})
            return "replan"
        if result.cancelled:
            self.stop_reason = self.stop_reason or result.code or "input_interrupted"
            return "stopped"
        annotate_burst_pending = (
            action.type == "annotate"
            and not preview_only
            and not session.scope.single_location
            and not session.scope.location_question
            and not session.scope.drawing
            and turn is not None
            and (plan.response_action_count or 1) > 1
            and turn.annotate_burst_sent < (plan.response_action_count or 1)
        )
        if (annotate_burst_pending or session.scope.drawing) and not result.ok:
            await self._emit("error", {"code": "preview_failed", "message": "Could not display the preview."})
            return "error"
        if not annotate_burst_pending and (
            (preview_only and (self.settings.policy != "guide" or live))
            or (session.spoken and session.scope.read_only and not session.scope.drawing and action.type == "annotate")
            or ((session.scope.single_location or session.scope.location_question) and action.type == "annotate")
        ):
            # A requested single preview is a deliverable. Its accuracy has
            # not been verified. Do not let the model redraw it indefinitely.
            if not result.ok:
                await self._emit("error", {"code": "preview_failed", "message": "Could not display the preview."})
                return "error"
            return await self._finish_task(session, {
                "step": step_no, "session_id": session.id, "reason": "preview_only",
                "text": "Only the model's suggested mark is shown. The desktop was not touched. Check the position.",
            })
        if self.settings.step_delay_ms > 0 and (session.scope.drawing or not (
                self.settings.ui_settle and self.runtime.mode == "real")):
            if await self.runtime.sleep_interruptible(self.settings.step_delay_ms, lambda: self._interrupted(session)):
                return "replan"
        return "continue"

    async def _protected_stop(self, reason: str = "settings") -> str:
        await self._emit("error", {
            "code": "protected_document" if reason == "settings" else "protected_screen",
            "reason": reason,
            "message": "OpenSkydive settings are protected. Focus another window before retrying."
                       if reason == "settings" else "Capture is paused. Focus the target window before retrying.",
        })
        return "error"

    async def _protected_document(self, session: SessionInfo) -> str:
        """Stop cleanly when a protected window or client settings is in front."""
        self._prev_frame = None
        return await self._protected_stop(self._capture_block() or "settings")

    async def _ask_confirmation(
        self,
        session: SessionInfo,
        step_no: int,
        action: Action,
        verdict: Verdict,
        plan: ParsedPlan,
        trace: list[dict[str, Any]],
    ) -> bool | str | None:
        confirm_payload = {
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
        return await self._wait_for_confirmation(session, confirm_payload)

    async def _wait_for_confirmation(self, session: SessionInfo, confirm_payload: dict[str, Any]) -> bool | str | None:
        if not self.settings.safety_guards_enabled:
            # Explicit unsafe opt-in: auto-approve safety confirmations without
            # emitting a confirm_request. A dictation text review keeps the
            # original transcript, matching an unchanged approval.
            if self._cancel.is_set():
                return None
            if confirm_payload.get("category") == "voice_text":
                return confirm_payload.get("voice_text")
            return True
        revision = session.revision
        if not await self._release_owned_inputs() or self._cancel.is_set():
            return None
        if revision != session.revision:
            return "replan"
        request_id = uuid.uuid4().hex[:8]
        self._confirm_id = self._last_confirm_id = request_id
        confirm_payload["request_id"] = request_id
        self._confirm_future = asyncio.get_running_loop().create_future()
        self.state = "waiting_confirmation"
        try:
            await self._emit(
                "state",
                {"state": "waiting_confirmation", "session_id": session.id, "reason": confirm_payload["reason"]},
            )
            if not self._confirm_future.done():
                if (self.settings.active_takeover_guard and self.runtime.mode == "real"
                        and self._detect_mouse_takeover(self._cursor_baseline) is None):
                    self._confirmation_presses = self.runtime.pointer_press_count()
                self._pending_confirm_payload = confirm_payload
                await self._emit("confirm_request", confirm_payload)
            approved = await self._confirm_future
        finally:
            self._confirmation_presses = None
            self._confirm_future = None
            self._confirm_id = None
            self._pending_confirm_payload = None
        if self._cancel.is_set():
            return None
        self.state = "running"
        await self._emit("state", {"state": "running", "session_id": session.id, "reason": "confirmation_resolved"})
        return approved

    def _safe_cursor_pos(self) -> tuple[int, int] | None:
        try:
            return self.runtime.cursor_pos()
        except Exception:  # noqa: BLE001
            return None

    def _safe_mouse_button_down(self) -> bool:
        try:
            return bool(self.runtime.mouse_button_down())
        except Exception:  # noqa: BLE001
            return False

    def _safe_physical_mouse_seq(self) -> int:
        try:
            return int(self.runtime.physical_mouse_seq())
        except Exception:  # noqa: BLE001
            return 0

    def _foreground_id(self) -> WindowId | int | None:
        """Prefer the HWND and process pair. A backend can also supply an opaque handle."""
        controls = getattr(self.runtime, "controls", None)
        if controls:
            return controls.foreground()
        return self.runtime.foreground_window_id()

    def _foreground_bounds(self) -> tuple[int, int, int, int] | None:
        if self.runtime.mode != "real" or self.settings.vision_only:
            return None
        read = getattr(self.runtime, "foreground_bounds", None)
        if read:
            try:
                return read()
            except OSError:
                pass
        return None

    def _observation_error(self) -> RuntimeError:
        return PageChanged() if self.runtime.mode == "browser" else DisplayUnavailable()

    def _display_layout(self) -> object | None:
        query = getattr(self.runtime, "display_layout", None)
        return query() if query else None

    def _same_display(self, expected: object | None) -> bool:
        try:
            return expected is None or self._display_layout() == expected
        except DisplayUnavailable:
            return False

    def _safe_foreground_window_title(self) -> str:
        try:
            return str(self.runtime.foreground_window_title() or "")
        except Exception:  # noqa: BLE001
            return ""

    def _guards_mouse(self) -> bool:
        """Whether moving the mouse hands the desktop back to the user. A free drawing sends no input to it."""
        sketch = self.session is not None and self.session.scope.sketch
        return self.settings.active_takeover_guard and self.runtime.mode == "real" and not sketch

    def _watch_mouse(self) -> bool:
        return self._guards_mouse() and self._cursor_baseline is not None

    def _detect_mouse_takeover(
        self,
        baseline: tuple[int, int] | None,
        *,
        threshold: int = 16,
    ) -> tuple[int, int] | None:
        if baseline is None:
            return None
        pos = self._safe_cursor_pos()
        phys_seq = self._safe_physical_mouse_seq()
        if phys_seq > 0:
            if phys_seq > self._phys_mouse_seq or self._safe_mouse_button_down():
                return pos or baseline
            return None
        if self._safe_mouse_button_down():
            return pos or baseline
        if pos is not None and (abs(pos[0] - baseline[0]) > threshold or abs(pos[1] - baseline[1]) > threshold):
            return pos
        return None

    async def _wait_for_mouse_idle(self, session: SessionInfo, pos: tuple[int, int]) -> None:
        """One-shot ownership yield: hand control to USER and NEVER auto-reclaim.

        Resumes only when the user explicitly clicks Resume (``engine.resume()``)
        or submits new guidance (``session.corrections``), or stops on cancel.
        """
        self._prev_frame = None
        if self._gateway_turns:
            self._gateway_turns.stream_enabled.clear()
        paused_revision = session.revision
        self._ownership = "user"
        self._resume_event.clear()
        if not await self._release_owned_inputs() or self._cancel.is_set():
            return
        self.state = "paused"
        await self._emit(
            "state",
            {
                "state": "paused",
                "reason": "mouse_takeover",
                "ownership": "user",
                "session_id": session.id,
            },
        )
        settled_since = time.monotonic()
        last_phys = self._safe_physical_mouse_seq()
        while not self._cancel.is_set():
            await asyncio.sleep(0.05)
            current = self._safe_cursor_pos()
            button_down = self._safe_mouse_button_down()
            phys_now = self._safe_physical_mouse_seq()
            moved = (
                (phys_now > last_phys)
                or button_down
                or (current is not None and (abs(current[0] - pos[0]) > 3 or abs(current[1] - pos[1]) > 3))
            )
            if moved:
                if current is not None:
                    pos = current
                last_phys = phys_now
                settled_since = time.monotonic()

            if self._resume_event.is_set() and not button_down and not self._cancel.is_set():
                self._resume_event.clear()
                self._cursor_baseline = current or pos
                self._phys_mouse_seq = self._safe_physical_mouse_seq()
                self._ownership = "agent"
                self.state = "running"
                await self._emit(
                    "state",
                    {
                        "state": "running",
                        "reason": "user_resumed",
                        "ownership": "agent",
                        "session_id": session.id,
                    },
                )
                return

            # When the user sends explicit new guidance while paused, wait briefly
            # for their hand to settle so we don't yank the mouse on Enter, then resume.
            if (session.revision > paused_revision and time.monotonic() - settled_since >= 0.35
                    and not self._cancel.is_set()):
                self._cursor_baseline = current or pos
                self._phys_mouse_seq = self._safe_physical_mouse_seq()
                self._ownership = "agent"
                self.state = "running"
                await self._emit(
                    "state",
                    {
                        "state": "running",
                        "reason": "user_idle",
                        "ownership": "agent",
                        "session_id": session.id,
                    },
                )
                return

    async def _ask_user(self, session: SessionInfo, question: str) -> bool:
        revision = session.revision
        if not await self._release_owned_inputs() or self._cancel.is_set():
            return False
        if revision != session.revision:
            return True
        self.state = "waiting_user"
        self._ask_event.clear()
        await self._emit("state", {"state": "waiting_user", "session_id": session.id})
        # A correction or stop can arrive while the waiting state is being published.
        if not self._ask_event.is_set():
            await self._emit("ask", {"step": session.step, "text": question})
        return await self._wait_for_user_input(session)

    async def _wait_for_user_input(self, session: SessionInfo) -> bool:
        await self._ask_event.wait()
        if self._cancel.is_set():
            return False
        self._ask_event.clear()
        self.state = "running"
        await self._emit("state", {"state": "running", "session_id": session.id, "reason": "user_replied"})
        return True
