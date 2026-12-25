"""Inference Gateway adapters (openskydive.gateway.v1 §3.3).

All provider-specific details (API keys, base URLs, prompts, image resizing,
pixel->norm1000 normalization, SSE/realtime wire formats) live strictly behind
:class:`InferenceAdapter` and :class:`AdapterSession`.
"""

from __future__ import annotations

import asyncio
import os
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any, AsyncIterator, Callable

from ..actions import Action, ActionError, model_screen_size, parse_plans
from ..config import Settings
from ..json_stream import JsonObjectStream
from ..protocol import (
    COORDINATE_SPACE,
    INTERNAL,
    INVALID_ACTION,
    MODEL_UNAVAILABLE,
    RATE_LIMITED,
    TERMINAL_ACTION_TYPES,
    FramePacket,
    ProtocolError,
    action_pixel_to_v3,
    canonicalize_key_chord,
    validate_v3_action,
)
from ..providers.base import (
    NormalizedEnvelopeError, PlanContext, Provider, ProviderError, ReadOnlyViolation, Usage, open_provider_stream,
)
from ..providers.factory import create_provider
from ..providers.mock import MockProvider
from ..protocol.actions_v3 import CANONICAL_ACTION_TYPES, canonical_action_subset
from ..protocol.client_v2 import default_client_capabilities, negotiate_profile, parse_response_v2, sanitize_model_action
from .continuous import ContinuousInput


@dataclass
class AdapterCapabilities:
    vision: bool = True
    streaming_actions: bool = True
    temporal_frames: int = 2  # 1 or 2
    audio: bool = False
    coordinate_space: str = COORDINATE_SPACE
    max_fps: int = 4
    max_frame_width: int = 1280
    modes: tuple[str, ...] = ("step",)
    live_vision: bool = False
    incremental_audio: bool = False
    action_schema: str = "openskydive.actions.v3"
    max_actions: int = 3
    # Feature flags are fail-closed: an adapter advertises confidence/MTP only
    # after implementing the corresponding parsing or decoding path.
    confidence: bool = False
    mtp: bool = False
    mtp_layers: int = 0
    # Optional JSON-serializable model identity/config exposed in gateway
    # session metadata and `/gateway/v1/health`.
    model: dict[str, Any] | None = None
    # Canonical action types this adapter can actually emit/validate.  Gateway
    # capability negotiation advertises only this subset.
    actions: tuple[str, ...] | None = CANONICAL_ACTION_TYPES

    def __post_init__(self) -> None:
        self.actions = canonical_action_subset(self.actions)
        if not isinstance(self.model, dict):
            self.model = None
        if not isinstance(self.mtp_layers, int) or isinstance(self.mtp_layers, bool) or self.mtp_layers < 0:
            self.mtp_layers = 0
        if not self.mtp:
            self.mtp_layers = 0


@dataclass
class SessionConfig:
    session_id: str
    mode: str = "step"
    task: str = ""
    instructions: str = ""
    profile: str = "auto"
    requirements: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    media: ContinuousInput | None = None

    @property
    def requires_clip(self) -> bool:
        # In step mode an audio requirement is the user's recorded goal.
        # Its absence can never be interpreted as permission to guess from pixels.
        return self.mode == "step" and bool(self.requirements.get("audio"))


@dataclass
class TurnRequest:
    session_id: str
    turn_id: str
    obs_seq: int
    step: int
    frame: FramePacket
    prev_frame: FramePacket | None = None
    include_prev: bool = True
    history: list[dict[str, Any]] = field(default_factory=list)
    user_messages: list[str] = field(default_factory=list)
    memories: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AdapterEvent:
    """Normalized semantic event yielded by an :class:`AdapterSession`."""

    kind: str
    data: dict[str, Any] = field(default_factory=dict)


class AdapterSession(ABC):
    async def media_changed(self) -> None:
        """Notify an opted-in adapter of new speech or a goal boundary."""

    async def clear_goal(self) -> None:
        """Drop all instruction-specific state while keeping the visual stream."""

    @abstractmethod
    async def push_frame(self, frame: FramePacket) -> None:
        raise NotImplementedError

    @abstractmethod
    async def push_audio(self, pcm16: bytes) -> None:
        raise NotImplementedError

    @abstractmethod
    def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
        raise NotImplementedError

    @abstractmethod
    async def cancel(self, turn_id: str) -> None:
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError


class InferenceAdapter(ABC):
    route: str = "default"
    profiles: tuple[str, ...] = ("auto",)
    priority: int = 100

    @abstractmethod
    def capabilities(self) -> AdapterCapabilities:
        raise NotImplementedError

    @abstractmethod
    async def open(self, cfg: SessionConfig) -> AdapterSession:
        raise NotImplementedError

    def runtime_status(self) -> dict[str, Any]:
        """Advertised model identity, implemented features and runtime readiness."""
        caps = self.capabilities()
        model = dict(caps.model) if isinstance(caps.model, dict) else None
        return {
            "route": self.route,
            "model": model,
            "readiness": {
                "state": "unverified",
                "checked": False,
                "detail": "Adapter has not probed its runtime.",
                "checked_at": None,
            },
            "capabilities": {
                "actions": list(canonical_action_subset(caps.actions)),
                "max_actions": int(caps.max_actions),
                "confidence": bool(caps.confidence),
                "mtp": bool(caps.mtp),
                "mtp_layers": int(caps.mtp_layers),
                "audio": bool(caps.audio),
                "incremental_audio": bool(caps.incremental_audio),
                "live_vision": bool(caps.live_vision),
                "streaming_actions": bool(caps.streaming_actions),
                "temporal_frames": int(caps.temporal_frames),
                "max_fps": int(caps.max_fps),
                "max_frame_width": int(caps.max_frame_width),
            },
        }


def _map_provider_error(exc: Exception) -> ProtocolError:
    if isinstance(exc, ProtocolError):
        return exc
    if isinstance(exc, ProviderError):
        status = exc.status
        if status == 429:
            return ProtocolError(RATE_LIMITED, str(exc), retryable=True)
        if status in {500, 502, 503, 504}:
            return ProtocolError(MODEL_UNAVAILABLE, str(exc), retryable=True)
        return ProtocolError(MODEL_UNAVAILABLE, str(exc), retryable=False)
    return ProtocolError(INTERNAL, f"{type(exc).__name__}: {exc}", retryable=False)


def model_action_to_wire(action: Action, width: int, height: int, *, normalized: bool) -> dict[str, Any]:
    """Preserve normalized values exactly, including when the screen has fewer than 1001 pixels."""
    if action.type in {"key", "key_down", "key_up"} and action.keys:
        try:
            action = replace(action, keys=canonicalize_key_chord(action.keys))
        except ProtocolError:
            pass
    if not normalized:
        # Clamp px == extent cleanly at the adapter boundary before strict wire conversion.
        updates: dict[str, Any] = {}
        if action.x is not None and action.x == width and width > 0:
            updates["x"] = width - 1
        if action.y is not None and action.y == height and height > 0:
            updates["y"] = height - 1
        if action.to_x is not None and action.to_x == width and width > 0:
            updates["to_x"] = width - 1
        if action.to_y is not None and action.to_y == height and height > 0:
            updates["to_y"] = height - 1
        if updates:
            action = replace(action, **updates)
        return action_pixel_to_v3(action, width, height)
    raw = sanitize_model_action(action.to_dict(), clamp_boundary=False)
    return validate_v3_action(raw)


class _StepAdapterSession(AdapterSession):
    def __init__(
        self,
        cfg: SessionConfig,
        provider: Provider,
        *,
        owns_provider: bool = True,
        model_coord_space: str = "pixel",
    ) -> None:
        self.cfg = cfg
        self.provider = provider
        self._owns_provider = owns_provider
        self._model_coord_space = model_coord_space
        self._corrections: deque[str] = deque(maxlen=6)
        self._cancelled_turns: deque[str] = deque(maxlen=128)
        self._latest_frame: FramePacket | None = None
        self._v2_profile: dict[str, Any] | None = None
        raw_profile = (cfg.metadata or {}).get("model_profile")
        if raw_profile is not None:
            caps = (cfg.metadata or {}).get("client_capabilities")
            if caps is None:
                caps = default_client_capabilities()
            self._v2_profile = negotiate_profile(raw_profile, caps)

    async def push_frame(self, frame: FramePacket) -> None:
        self._latest_frame = frame

    async def push_audio(self, pcm16: bytes) -> None:
        return None

    async def cancel(self, turn_id: str) -> None:
        if turn_id:
            self._cancelled_turns.append(turn_id)

    async def close(self) -> None:
        if self._owns_provider:
            try:
                await self.provider.aclose()
            except Exception:  # noqa: BLE001
                pass

    async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
        frame = req.frame
        screen_img = await asyncio.to_thread(frame.to_pil)
        prev_img = None
        if req.include_prev and req.prev_frame is not None:
            prev_img = await asyncio.to_thread(req.prev_frame.to_pil)

        meta = dict(self.cfg.metadata)
        meta.update(req.metadata)
        meta.setdefault("mode", "real")
        # The client sends each correction once. Stateless HTTP calls still
        # need prior guidance on later observations in the same task.
        self._corrections.extend(req.user_messages)
        instructions = self.cfg.instructions
        if req.metadata.get("text_submitted") is True:
            instructions += ("\nThe requested text was sent once. Inspect the result. "
                             "Reply done if visible, or ask if unsure. Do not input the text again.")
        elif req.metadata.get("review_only") is True:
            instructions = "The user withdrew the marker request. Reply without marking or operating the desktop."

        ctx = PlanContext(
            task=self.cfg.task,
            step=req.step,
            screen=screen_img,
            screen_size=(frame.screen_width, frame.screen_height),
            action_frame_size=model_screen_size(screen_img.size),
            accept_norm1000=True,
            history=list(req.history[-18:]),
            corrections=list(self._corrections),
            instructions=instructions,
            memories=list(req.memories[-20:]),
            metadata=meta,
            action_speed="balanced",
            prev_screen=prev_img,
        )

        model_w, model_h = model_screen_size(screen_img.size)
        if self._v2_profile is not None and self._v2_profile["format"] != "json":
            raw_parts: list[str] = []
            try:
                async with open_provider_stream(self.provider, ctx) as stream:
                    async for chunk in stream:
                        if req.turn_id in self._cancelled_turns:
                            raise asyncio.CancelledError()
                        raw_parts.append(str(chunk))
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                perr = _map_provider_error(exc)
                yield AdapterEvent("error", perr.to_error_dict())
                return
            usage = getattr(self.provider, "last_usage", Usage()) or Usage()
            self.provider.last_usage = Usage()
            total = usage.total_tokens or (usage.input_tokens + usage.output_tokens)
            if usage.input_tokens or usage.output_tokens or total:
                yield AdapterEvent("usage", {
                    "input_tokens": usage.input_tokens,
                    "output_tokens": usage.output_tokens,
                    "total_tokens": total,
                })
            frame = ctx.response_frame_size or (model_w, model_h)
            try:
                parsed = parse_response_v2("".join(raw_parts), self._v2_profile, frame=frame)
            except ProtocolError as exc:
                yield AdapterEvent("error", exc.to_error_dict())
                return
            if parsed.thought:
                yield AdapterEvent("thought", {"text": parsed.thought})
            if parsed.message:
                yield AdapterEvent("message", {"text": parsed.message})
            finish_reason = "actions"
            for idx, canonical in enumerate(parsed.actions):
                data: dict[str, Any] = {
                    "action": canonical,
                    "thought": parsed.thought,
                    "message": parsed.message,
                    "response_action_count": len(parsed.actions),
                }
                if idx == 0 and parsed.confidence is not None:
                    data["confidence"] = parsed.confidence
                yield AdapterEvent("action", data)
                atype = canonical["type"]
                if atype in TERMINAL_ACTION_TYPES:
                    finish_reason = atype
            yield AdapterEvent("turn_completed", {
                "finish_reason": finish_reason, "action_count": len(parsed.actions),
            })
            return

        for attempt in range(2):
            scanner = JsonObjectStream()
            preview = ""
            action_count = 0
            finish_reason = "actions"
            terminated = False
            parse_errors: list[str] = []

            def emit_from_objects(objects: list[str]) -> list[AdapterEvent]:
                nonlocal action_count, finish_reason, terminated
                out: list[AdapterEvent] = []
                for obj_text in objects:
                    if terminated:
                        break
                    dimensions = ctx.response_frame_size or (model_w, model_h)
                    if self._v2_profile is not None:
                        try:
                            parsed = parse_response_v2(obj_text, self._v2_profile, frame=dimensions)
                        except ProtocolError as exc:
                            parse_errors.append(exc.message)
                            continue
                        if parsed.thought:
                            out.append(AdapterEvent("thought", {"text": parsed.thought}))
                        if parsed.message:
                            out.append(AdapterEvent("message", {"text": parsed.message}))
                        for idx, canonical in enumerate(parsed.actions):
                            if terminated:
                                break
                            data: dict[str, Any] = {
                                "action": canonical,
                                "thought": parsed.thought,
                                "message": parsed.message,
                                "response_action_count": len(parsed.actions),
                            }
                            if idx == 0 and parsed.confidence is not None:
                                data["confidence"] = parsed.confidence
                            out.append(AdapterEvent("action", data))
                            action_count += 1
                            atype = canonical["type"]
                            if atype in TERMINAL_ACTION_TYPES:
                                finish_reason = atype
                                terminated = True
                                break
                            if atype == "noop" and action_count == 1:
                                finish_reason = "noop"
                        continue
                    try:
                        normalized = ctx.response_is_norm1000 or self._model_coord_space == COORDINATE_SPACE
                        plans = parse_plans(obj_text, *dimensions, strict_coordinates=normalized)
                    except ActionError as exc:
                        parse_errors.append(str(exc))
                        continue
                    for plan in plans:
                        if terminated:
                            break
                        try:
                            norm_action = model_action_to_wire(plan.action, *dimensions, normalized=normalized)
                        except ProtocolError as exc:
                            parse_errors.append(str(exc))
                            continue
                        if plan.thought:
                            out.append(AdapterEvent("thought", {"text": plan.thought}))
                        if plan.message:
                            out.append(AdapterEvent("message", {"text": plan.message}))
                        event_data = {
                            "action": norm_action,
                            "thought": plan.thought,
                            "message": plan.message,
                            "response_action_count": len(plans),
                        }
                        if plan.confidence is not None:
                            event_data["confidence"] = plan.confidence
                        out.append(AdapterEvent("action", event_data))
                        action_count += 1
                        atype = norm_action["type"]
                        if atype in TERMINAL_ACTION_TYPES:
                            finish_reason = atype
                            terminated = True
                            break
                        if atype == "noop" and action_count == 1:
                            finish_reason = "noop"
                return out

            envelope_error = None
            try:
                async with open_provider_stream(self.provider, ctx) as stream:
                    async for chunk in stream:
                        if req.turn_id in self._cancelled_turns:
                            raise asyncio.CancelledError()
                        if terminated:
                            # Keep draining trailing chunks so provider.last_usage is populated.
                            continue
                        text = str(chunk)
                        if len(preview) < 160:
                            preview += text[: 160 - len(preview)]
                        objects = scanner.feed(text)
                        if objects:
                            for ev in emit_from_objects(objects):
                                yield ev
                if req.turn_id in self._cancelled_turns:
                    raise asyncio.CancelledError()
            except asyncio.CancelledError:
                raise
            except (NormalizedEnvelopeError, ReadOnlyViolation) as exc:
                envelope_error = exc
            except Exception as exc:  # noqa: BLE001
                perr = _map_provider_error(exc)
                yield AdapterEvent("error", perr.to_error_dict())
                return

            usage: Usage = getattr(self.provider, "last_usage", Usage()) or Usage()
            self.provider.last_usage = Usage()
            total = usage.total_tokens or (usage.input_tokens + usage.output_tokens)
            if usage.input_tokens or usage.output_tokens or total:
                yield AdapterEvent(
                    "usage",
                    {
                        "input_tokens": usage.input_tokens,
                        "output_tokens": usage.output_tokens,
                        "total_tokens": total,
                    },
                )

            if envelope_error is not None:
                yield AdapterEvent("error", ProtocolError(INVALID_ACTION, str(envelope_error)).to_error_dict())
                return
            if action_count == 0:
                if attempt == 0:
                    ctx.metadata["retry_envelope"] = True
                    continue
                detail = (
                    f"Model returned invalid action JSON: {'; '.join(parse_errors[-2:])}"
                    if parse_errors
                    else f"Model did not emit a valid JSON action (got {preview!r})"
                )
                yield AdapterEvent(
                    "error",
                    {"code": INVALID_ACTION, "message": detail, "retryable": True},
                )
                return

            yield AdapterEvent(
                "turn_completed",
                {"finish_reason": finish_reason, "action_count": action_count},
            )
            return


class StepProviderAdapter(InferenceAdapter):
    """Wraps any existing step-based :class:`Provider` behind InferenceAdapter."""

    def __init__(
        self,
        *,
        route: str,
        provider_factory: Callable[[], Provider],
        profiles: tuple[str, ...] = ("auto",),
        priority: int = 100,
        streaming_actions: bool = True,
        temporal_frames: int = 2,
        max_fps: int = 4,
        owns_provider: bool = True,
        model_coord_space: str = "pixel",
    ) -> None:
        self.route = route
        self._factory = provider_factory
        self.profiles = profiles
        self.priority = priority
        self._owns_provider = owns_provider
        self._model_coord_space = model_coord_space
        self._caps = AdapterCapabilities(
            vision=True,
            streaming_actions=streaming_actions,
            temporal_frames=temporal_frames,
            audio=False,
            coordinate_space=COORDINATE_SPACE,
            max_fps=max_fps,
            max_frame_width=1280,
            modes=("step",),
            # _StepAdapterSession parses optional plan.confidence metadata.
            confidence=True,
        )

    def capabilities(self) -> AdapterCapabilities:
        return self._caps

    async def open(self, cfg: SessionConfig) -> AdapterSession:
        provider = self._factory()
        return _StepAdapterSession(
            cfg,
            provider,
            owns_provider=self._owns_provider,
            model_coord_space=self._model_coord_space,
        )


class _RealtimeAdapterSession(AdapterSession):
    """Wraps a duplex :class:`RealtimeSession` (Gemini Live / OpenAI Realtime)."""

    def __init__(self, cfg: SessionConfig, rt_session: Any) -> None:
        self.cfg = cfg
        self.rt = rt_session
        self._frame_lock = asyncio.Lock()
        self._pushed: FramePacket | None = None
        self._connected = False
        self._connect_lock = asyncio.Lock()
        self._cancelled_turns: deque[str] = deque(maxlen=128)

    async def _ensure_connected(self) -> None:
        if self._connected:
            return
        async with self._connect_lock:
            if not self._connected:
                await self.rt.connect()
                self._pushed = None
                self._connected = True

    async def push_frame(self, frame: FramePacket) -> None:
        await self._ensure_connected()
        async with self._frame_lock:
            self._pushed = None
            await self.rt.send_frame(frame.data)
            self._pushed = frame

    async def push_audio(self, pcm16: bytes) -> None:
        await self._ensure_connected()
        await self.rt.send_audio(pcm16)

    async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
        await self._ensure_connected()
        prompt = req.user_messages[-1] if req.user_messages else self.cfg.task
        # The gateway normally forwards the observation before turn.request.
        # Consume that push once. New/fallback sessions still need the image.
        async with self._frame_lock:
            pushed, self._pushed = self._pushed, None
            if (pushed is None or pushed.session_id != req.frame.session_id
                    or pushed.frame_seq != req.frame.frame_seq or pushed.data != req.frame.data):
                await self.rt.send_frame(req.frame.data)
            await self.rt.send_text(prompt)

        scanner = JsonObjectStream()
        action_count = 0
        finish_reason = "actions"
        async for ev in self.rt.events():
            if req.turn_id in self._cancelled_turns:
                raise asyncio.CancelledError()
            etype = ev.get("type")
            if etype == "text_delta":
                for obj_text in scanner.feed(str(ev.get("text") or "")):
                    try:
                        plans = parse_plans(obj_text, req.frame.width, req.frame.height)
                    except ActionError:
                        continue
                    for plan in plans:
                        try:
                            norm = action_pixel_to_v3(plan.action, req.frame.width, req.frame.height)
                        except ProtocolError:
                            continue
                        if plan.thought:
                            yield AdapterEvent("thought", {"text": plan.thought})
                        if plan.message:
                            yield AdapterEvent("message", {"text": plan.message})
                        realtime_data: dict[str, Any] = {
                            "action": norm, "thought": plan.thought, "message": plan.message,
                            "response_action_count": len(plans),
                        }
                        if plan.confidence is not None:
                            realtime_data["confidence"] = plan.confidence
                        yield AdapterEvent("action", realtime_data)
                        action_count += 1
                        if norm["type"] in TERMINAL_ACTION_TYPES:
                            finish_reason = norm["type"]
            elif etype == "interrupted":
                yield AdapterEvent("interrupted", {"reason": "server_vad"})
                yield AdapterEvent("turn_completed", {"finish_reason": "interrupted", "action_count": action_count})
                return
            elif etype == "turn_complete":
                yield AdapterEvent("turn_completed", {"finish_reason": finish_reason, "action_count": action_count})
                return
            elif etype == "error":
                yield AdapterEvent(
                    "error",
                    {"code": MODEL_UNAVAILABLE, "message": str(ev.get("message") or "realtime error"), "retryable": True},
                )
                return
            elif etype == "closed":
                break

        yield AdapterEvent("turn_completed", {"finish_reason": finish_reason, "action_count": action_count})

    async def cancel(self, turn_id: str) -> None:
        if turn_id:
            self._cancelled_turns.append(turn_id)

    async def close(self) -> None:
        self._pushed = None
        try:
            await self.rt.close()
        except Exception:  # noqa: BLE001
            pass


class RealtimeProviderAdapter(InferenceAdapter):
    """Wraps a duplex realtime provider session behind InferenceAdapter."""

    def __init__(
        self,
        *,
        route: str,
        session_factory: Callable[[SessionConfig], Any],
        profiles: tuple[str, ...] = ("auto", "realtime", "low-latency"),
        priority: int = 90,
        max_fps: int = 8,
    ) -> None:
        self.route = route
        self._factory = session_factory
        self.profiles = profiles
        self.priority = priority
        self._caps = AdapterCapabilities(
            vision=True,
            streaming_actions=True,
            temporal_frames=2,
            audio=True,
            coordinate_space=COORDINATE_SPACE,
            max_fps=max_fps,
            max_frame_width=1280,
            modes=("step", "realtime"),
            # _RealtimeAdapterSession forwards optional parse_plans confidence.
            confidence=True,
        )

    def capabilities(self) -> AdapterCapabilities:
        return self._caps

    async def open(self, cfg: SessionConfig) -> AdapterSession:
        return _RealtimeAdapterSession(cfg, self._factory(cfg))


class AdapterRegistry:
    """Routes capability requirements + opaque profile to ordered adapter candidates."""

    def __init__(self) -> None:
        self._adapters: list[InferenceAdapter] = []

    def register(self, adapter: InferenceAdapter) -> None:
        self._adapters.append(adapter)
        self._adapters.sort(key=lambda a: a.priority)

    @property
    def adapters(self) -> list[InferenceAdapter]:
        return list(self._adapters)

    def supported_modes(self) -> list[str]:
        modes: list[str] = []
        for a in self._adapters:
            for m in a.capabilities().modes:
                if m not in modes:
                    modes.append(m)
        return modes or ["step"]

    def max_temporal_frames(self) -> int:
        return max((a.capabilities().temporal_frames for a in self._adapters), default=1)

    def supported_actions(self) -> list[str]:
        """Union of action types actually implemented by registered adapters."""
        wanted: set[str] = set()
        for adapter in self._adapters:
            wanted.update(canonical_action_subset(getattr(adapter.capabilities(), "actions", None)))
        return list(canonical_action_subset(wanted))

    def resolve(
        self,
        *,
        mode: str = "step",
        profile: str = "auto",
        requirements: dict[str, Any] | None = None,
    ) -> list[InferenceAdapter]:
        req = requirements or {}
        need_audio = bool(req.get("audio", False))
        need_vision = bool(req.get("vision", True))

        candidates: list[InferenceAdapter] = []
        for adapter in self._adapters:
            caps = adapter.capabilities()
            if mode not in caps.modes:
                continue
            if need_vision and not caps.vision:
                continue
            if need_audio and not caps.audio:
                continue
            candidates.append(adapter)

        if not candidates:
            return []

        norm_profile = (profile or "auto").strip() or "auto"
        if norm_profile == "continuous":
            # Never route a live session to an ordinary image/clip backend.
            return [a for a in candidates if a.capabilities().live_vision
                    and (not need_audio or a.capabilities().incremental_audio)][:1]
        if norm_profile == "auto" or (norm_profile == "step" and mode == "step"):
            # Only adapters explicitly opting into "auto" may serve default routing;
            # demo/mock adapters must never silently catch real-desktop failures.
            eligible = [a for a in candidates if "auto" in a.profiles]
            # A/step pins the first compatible deployment for the task. The
            # old auto profile retains explicitly configured failover.
            return eligible[:1] if norm_profile == "step" else eligible

        return [a for a in candidates if norm_profile in a.profiles or a.route == norm_profile]


def resolve_sglang_format(override: str | None = None) -> str:
    return (override or os.environ.get("OPENSKYDIVE_SGLANG_FORMAT") or "compact").strip().lower()


@dataclass
class GatewayAdapterOptions:
    """Typed CLI/caller overrides for gateway adapters (falls back to env when None)."""

    adapter: str | None = None
    load_4bit: bool | None = None
    compact: bool | None = None
    image_max_pixels: int | None = None
    kv_mode: str | None = None
    max_kv_turns: int | None = None
    swa_window: int | None = None
    allowed_actions: str | None = None
    sglang_constrained: bool | None = None
    sglang_coord_space: str | None = None
    sglang_max_tokens: int | None = None
    max_new_tokens: int | None = None


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc


def build_default_registry(
    settings: Settings,
    *,
    include_mock_fallback: bool = False,
    sglang_format: str | None = None,
    options: GatewayAdapterOptions | None = None,
) -> AdapterRegistry:
    """Create an :class:`AdapterRegistry` from server-side provider settings."""
    opts = options or GatewayAdapterOptions()
    if settings.provider == "codex":
        raise ValueError("Codex CLI is a direct provider only. Choose a different gateway provider.")
    registry = AdapterRegistry()

    if settings.provider == "mock":
        registry.register(
            StepProviderAdapter(
                route="demo-mock",
                provider_factory=MockProvider,
                profiles=("auto", "demo", "mock", "low-latency"),
                priority=10,
                temporal_frames=2,
                max_fps=10,
            )
        )
        return registry

    if settings.provider == "vllm":
        from .holo_visual import HoloVllmAdapter

        registry.register(HoloVllmAdapter(settings.effective_base_url, settings.effective_model))
        return registry

    if settings.provider == "holo4":
        from .holo4 import Holo4Adapter

        registry.register(
            Holo4Adapter(
                settings.effective_base_url,
                settings.effective_model,
                api_key=settings.effective_api_key,
                output_format=os.environ.get("OPENSKYDIVE_HOLO4_FORMAT", "compact").strip().lower() or "compact",
                max_actions=_env_int("OPENSKYDIVE_HOLO4_MAX_ACTIONS", 3),
                confidence=_env_flag("OPENSKYDIVE_HOLO4_CONFIDENCE", True),
                max_pixels=(opts.image_max_pixels if opts.image_max_pixels is not None else _env_int("OPENSKYDIVE_HOLO4_MAX_PIXELS", 1280 * 720)),
                max_width=_env_int("OPENSKYDIVE_HOLO4_MAX_WIDTH", 1280),
                max_tokens=(opts.max_new_tokens if opts.max_new_tokens is not None else _env_int("OPENSKYDIVE_HOLO4_MAX_TOKENS", 512)),
                timeout=_env_float("OPENSKYDIVE_HOLO4_TIMEOUT", 120.0),
                image_quality=_env_int("OPENSKYDIVE_HOLO4_IMAGE_QUALITY", 85),
                high_res_crop=_env_flag("OPENSKYDIVE_HOLO4_HIGH_RES_CROP", False),
                chat_template_kwargs=_env_flag("OPENSKYDIVE_HOLO4_CHAT_TEMPLATE_KWARGS", True),
                max_fps=max(1, min(30, int(settings.fps or 4))),
            )
        )
        return registry

    if settings.provider == "qwen4":
        from .qwen4 import Qwen4Adapter

        registry.register(
            Qwen4Adapter(
                settings.effective_base_url,
                settings.effective_model,
                api_key=settings.effective_api_key,
                output_format=os.environ.get("OPENSKYDIVE_QWEN4_FORMAT", "compact").strip().lower() or "compact",
                max_actions=_env_int("OPENSKYDIVE_QWEN4_MAX_ACTIONS", 3),
                confidence=_env_flag("OPENSKYDIVE_QWEN4_CONFIDENCE", True),
                max_pixels=(opts.image_max_pixels if opts.image_max_pixels is not None else _env_int("OPENSKYDIVE_QWEN4_MAX_PIXELS", 1280 * 720)),
                max_width=_env_int("OPENSKYDIVE_QWEN4_MAX_WIDTH", 1280),
                max_tokens=(opts.max_new_tokens if opts.max_new_tokens is not None else _env_int("OPENSKYDIVE_QWEN4_MAX_TOKENS", 512)),
                timeout=_env_float("OPENSKYDIVE_QWEN4_TIMEOUT", 120.0),
                image_quality=_env_int("OPENSKYDIVE_QWEN4_IMAGE_QUALITY", 85),
                high_res_crop=_env_flag("OPENSKYDIVE_QWEN4_HIGH_RES_CROP", False),
                chat_template_kwargs=_env_flag("OPENSKYDIVE_QWEN4_CHAT_TEMPLATE_KWARGS", True),
                enable_thinking=_env_flag("OPENSKYDIVE_QWEN4_THINKING", False),
                reasoning_effort=(
                    os.environ.get("OPENSKYDIVE_QWEN4_REASONING_EFFORT", "off").strip().lower() or "off"
                ),
                max_fps=max(1, min(30, int(settings.fps or 4))),
            )
        )
        return registry

    if settings.provider == "qwen-stream":
        from .qwen_stream import QwenStreamAdapter

        registry.register(QwenStreamAdapter(
            settings.effective_model,
            adapter=opts.adapter if opts.adapter is not None else os.environ.get("OPENSKYDIVE_QWEN_ADAPTER", ""),
            pixels=opts.image_max_pixels if opts.image_max_pixels is not None else int(os.environ.get("OPENSKYDIVE_QWEN_PIXELS", "262144")),
            kv_mode=opts.kv_mode if opts.kv_mode is not None else os.environ.get("OPENSKYDIVE_QWEN_KV_MODE", "auto"),
            allowed_actions=opts.allowed_actions if opts.allowed_actions is not None else os.environ.get("OPENSKYDIVE_QWEN_ACTIONS", ""),
        ))
        return registry

    if settings.provider == "local-omni":
        from .local_omni import LocalOmniAdapter

        adapter_id = opts.adapter if opts.adapter is not None else os.environ.get("OPENSKYDIVE_OMNI_ADAPTER")
        load_4bit = opts.load_4bit if opts.load_4bit is not None else (os.environ.get("OPENSKYDIVE_OMNI_4BIT", "1") != "0")
        if opts.compact is not None:
            compact_flag: bool | None = opts.compact
        else:
            compact_env = os.environ.get("OPENSKYDIVE_OMNI_COMPACT", "").strip().lower()
            compact_flag = None if not compact_env else (compact_env in {"1", "true", "yes"})
        if opts.image_max_pixels is not None:
            max_px_val: int | None = int(opts.image_max_pixels)
        else:
            max_px = os.environ.get("OPENSKYDIVE_OMNI_MAX_PIXELS")
            max_px_val = int(max_px) if max_px else None
        kv_mode = (opts.kv_mode if opts.kv_mode is not None else os.environ.get("OPENSKYDIVE_OMNI_KV_MODE", "auto")).strip().lower() or "auto"
        max_kv_turns = opts.max_kv_turns if opts.max_kv_turns is not None else int(os.environ.get("OPENSKYDIVE_OMNI_MAX_KV_TURNS", "4") or "4")
        max_kv_tokens = os.environ.get("OPENSKYDIVE_OMNI_MAX_KV_TOKENS")
        swa_window = opts.swa_window if opts.swa_window is not None else int(os.environ.get("OPENSKYDIVE_OMNI_SWA_WINDOW", "0") or "0")
        registry.register(
            LocalOmniAdapter(
                model_id=settings.effective_model,
                load_in_4bit=load_4bit,
                wide_decoder=os.environ.get("OPENSKYDIVE_OMNI_WIDE_DECODER") == "1",
                image_max_pixels=max_px_val,
                compact=compact_flag,
                kv_mode=kv_mode,
                max_kv_turns=max_kv_turns,
                max_kv_tokens=int(max_kv_tokens) if max_kv_tokens else None,
                swa_window=swa_window,
                route="local-omni-4bit" if load_4bit else "local-omni",
                profiles=("auto", "local", "realtime", "low-latency"),
                priority=10,
                **({"adapter_id": adapter_id} if adapter_id is not None else {}),
            )
        )
        return registry

    if settings.provider == "tlive-omni":
        from .tlive_omni import TLiveOmniAdapter

        load_4bit = opts.load_4bit if opts.load_4bit is not None else (os.environ.get("OPENSKYDIVE_TLIVE_4BIT", "1") != "0")
        if opts.image_max_pixels is not None:
            tlive_max_px = int(opts.image_max_pixels)
        else:
            max_px = os.environ.get("OPENSKYDIVE_TLIVE_MAX_PIXELS")
            tlive_max_px = int(max_px) if max_px else 2359296
        if opts.max_new_tokens is not None:
            tlive_max_new = int(opts.max_new_tokens)
        else:
            max_new = os.environ.get("OPENSKYDIVE_TLIVE_MAX_NEW_TOKENS")
            tlive_max_new = int(max_new) if max_new else 96
        checkpoint = opts.adapter if opts.adapter is not None else (os.environ.get("OPENSKYDIVE_TLIVE_CHECKPOINT") or None)
        if checkpoint is not None and not checkpoint.strip():
            checkpoint = None
        registry.register(
            TLiveOmniAdapter(
                model_id=settings.effective_model,
                checkpoint_dir=checkpoint,
                load_in_4bit=load_4bit,
                image_max_pixels=tlive_max_px,
                max_new_tokens=tlive_max_new,
                route="tlive-omni-4bit" if load_4bit else "tlive-omni",
                profiles=("auto", "local", "realtime", "low-latency"),
                priority=10,
            )
        )
        return registry

    if settings.provider == "sglang":
        fmt = resolve_sglang_format(sglang_format)
        if fmt == "holo":
            from .holo_visual import HoloSGLangAdapter

            registry.register(HoloSGLangAdapter(settings.effective_base_url, settings.model or "holo-3.1-4b"))
            return registry

        from .sglang_realtime import DEFAULT_SGLANG_BASE_URL, DEFAULT_SGLANG_MODEL, SGLangRealtimeAdapter

        raw_kv = opts.kv_mode if opts.kv_mode is not None else (os.environ.get("OPENSKYDIVE_SGLANG_KV_MODE", "auto") or "auto")
        if raw_kv in {"prefix", "stateless"}:
            raw_kv = "single"
        kv_mode = raw_kv.strip().lower()
        max_turns = opts.max_kv_turns if opts.max_kv_turns is not None else int(os.environ.get("OPENSKYDIVE_SGLANG_MAX_TURNS", "4") or "4")
        if opts.sglang_constrained is not None:
            constrained: bool | None = opts.sglang_constrained
        else:
            raw_constrained = os.environ.get("OPENSKYDIVE_SGLANG_CONSTRAINED")
            constrained = (
                raw_constrained.strip().lower() in {"1", "true", "yes"}
                if raw_constrained is not None and raw_constrained.strip()
                else None
            )
        raw_coord = (opts.sglang_coord_space if opts.sglang_coord_space is not None else (os.environ.get("OPENSKYDIVE_SGLANG_COORD_SPACE", "auto") or "auto")).strip().lower()
        coord_space = raw_coord if raw_coord in {"auto", "norm1000", "pixels"} else "auto"
        if opts.sglang_max_tokens is not None:
            json_max_tokens = int(opts.sglang_max_tokens)
        else:
            try:
                json_max_tokens = int(os.environ.get("OPENSKYDIVE_SGLANG_MAX_TOKENS", "128") or "128")
            except ValueError:
                json_max_tokens = 128
        raw_early = os.environ.get("OPENSKYDIVE_SGLANG_EARLY_ABORT_JSON", "1").strip().lower()
        early_abort_json = raw_early not in {"0", "false", "no", "off"}
        registry.register(
            SGLangRealtimeAdapter(
                model=settings.effective_model or DEFAULT_SGLANG_MODEL,
                base_url=settings.effective_base_url or DEFAULT_SGLANG_BASE_URL,
                api_key=settings.effective_api_key or "local",
                format=fmt,
                kv_mode=kv_mode,
                max_radix_turns=max_turns,
                constrained=constrained,
                coord_space=coord_space,
                json_max_tokens=json_max_tokens,
                early_abort_json=early_abort_json,
                max_fps=max(2, min(10, int(settings.fps or 8))),
                route="sglang-realtime",
                profiles=("auto", "realtime", "low-latency", "balanced", "sglang", "local-realtime"),
                priority=10,
            )
        )
        # Optional L3 fallback candidate: an OpenAI-compatible endpoint used only
        # on retryable pre-action failures (no action emitted yet), matching the
        # gateway's existing fallback boundary. Configured purely via env (no keys
        # required in the client). When unset, behavior is unchanged.
        fb_base = (os.environ.get("OPENSKYDIVE_SGLANG_FALLBACK_BASE_URL") or "").strip()
        fb_model = (os.environ.get("OPENSKYDIVE_SGLANG_FALLBACK_MODEL") or "").strip()
        fb_key = (os.environ.get("OPENSKYDIVE_SGLANG_FALLBACK_API_KEY") or "").strip()
        if fb_base and fb_model:
            from ..providers.openai_compat import OpenAICompatProvider

            def _make_sglang_fallback() -> Provider:
                return OpenAICompatProvider(
                    model=fb_model,
                    base_url=fb_base,
                    api_key=fb_key,
                    reuse_connections=True,
                    tool_calling=True,
                )

            registry.register(
                StepProviderAdapter(
                    route="sglang-fallback",
                    provider_factory=_make_sglang_fallback,
                    profiles=("auto", "realtime", "low-latency", "balanced", "sglang"),
                    priority=50,
                    temporal_frames=2,
                    max_fps=4,
                )
            )
        return registry

    if settings.provider == "deepseek":
        from .deepseek_realtime import DeepSeekRealtimeSimAdapter

        registry.register(
            DeepSeekRealtimeSimAdapter(
                model=settings.effective_model,
                base_url=settings.effective_base_url,
                api_key=settings.effective_api_key,
                route="deepseek-realtime-sim",
                profiles=("auto", "realtime", "low-latency", "deepseek"),
                priority=15,
                max_fps=max(1, min(10, int(settings.fps or 4))),
            )
        )
        if include_mock_fallback:
            registry.register(
                StepProviderAdapter(
                    route="demo-mock",
                    provider_factory=MockProvider,
                    profiles=("demo", "mock"),
                    priority=900,
                    temporal_frames=2,
                    max_fps=10,
                )
            )
        return registry

    if settings.l2_base_url:
        from .local_realtime import LocalVllmRealtimeAdapter

        registry.register(
            LocalVllmRealtimeAdapter(
                model=settings.l2_model or "local-omni",
                base_url=settings.l2_base_url,
                api_key=settings.effective_l2_api_key or "local",
                format=settings.l2_format,
                compact_thought=bool(getattr(settings, "l2_compact_thought", False)),
                kv_mode=str(getattr(settings, "l2_kv_mode", "auto") or "auto"),
                max_fps=max(2, min(10, int(settings.fps or 4))),
                profiles=("auto", "realtime", "low-latency", "balanced", "local-realtime", "vllm"),
                priority=12,
            )
        )

    # A custom HTTP-compatible API key must never be reused for a vendor's
    # default realtime service. A separate websocket URL is an explicit opt-in.
    native_url = (settings.effective_base_url == settings.defaults["base_url"].rstrip("/")
                  or settings.effective_base_url.startswith(("ws://", "wss://")))
    if settings.provider in {"gemini", "openai"} and settings.effective_api_key and native_url:
        from ..providers.base import ACTION_SCHEMA_DOC
        from ..providers.realtime import GeminiLiveSession, OpenAIRealtimeSession

        provider_name = settings.provider
        raw_base = (settings.base_url or "").strip()
        # A ws:// / wss:// base_url points native realtime adapters at a custom
        # duplex endpoint or local test/proxy server instead of the vendor default.
        ws_url = raw_base if raw_base.startswith(("ws://", "wss://")) else None

        def _native_factory(cfg: SessionConfig) -> Any:
            prompt = "\n".join(
                [
                    f"Task: {cfg.task}",
                    cfg.instructions,
                    "",
                    ACTION_SCHEMA_DOC,
                    "Reply with ONE JSON action object and no extra text.",
                ]
            )
            if provider_name == "gemini":
                return GeminiLiveSession(
                    model=settings.effective_model,
                    api_key=settings.effective_api_key,
                    instructions=prompt,
                    url=ws_url,
                )
            model = settings.effective_model
            if "realtime" not in model.lower():
                model = "gpt-realtime"
            return OpenAIRealtimeSession(
                model=model,
                api_key=settings.effective_api_key,
                instructions=prompt,
                url=ws_url,
            )

        registry.register(
            RealtimeProviderAdapter(
                route=f"native-{provider_name}-realtime",
                session_factory=_native_factory,
                profiles=("realtime", "native-realtime"),
                priority=8,
                max_fps=8,
            )
        )

    route_alias = f"primary-{settings.provider}"

    def make_primary() -> Provider:
        return create_provider(settings)

    registry.register(
        StepProviderAdapter(
            route=route_alias,
            provider_factory=make_primary,
            profiles=("auto", "balanced", "high-accuracy", "low-latency"),
            priority=20,
            temporal_frames=2,
            max_fps=4,
        )
    )

    if include_mock_fallback:
        registry.register(
            StepProviderAdapter(
                route="demo-mock",
                provider_factory=MockProvider,
                profiles=("demo", "mock"),
                priority=900,
                temporal_frames=2,
                max_fps=10,
            )
        )
    return registry
