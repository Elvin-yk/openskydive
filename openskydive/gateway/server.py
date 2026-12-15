"""openskydive.gateway.v1 — Inference Gateway WebSocket server.

Single endpoint: ``/gateway/v1/ws`` (subprotocol ``openskydive.gateway.v1``).
Manages authentication, capability negotiation, latest-wins 2-frame memory ring
buffers, turn snapshots, strict norm1000 action validation, fallback before the
first emitted action, and 60-second event_seq resume replay.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any

from aiohttp import WSMsgType, web

from .. import __version__
from ..config import Settings, load_settings
from ..protocol import (
    ACTIONS_SCHEMA_VERSION,
    AUTH_FAILED,
    BAD_MESSAGE,
    CANCELLED,
    COORDINATE_SPACE,
    DEFAULT_HEARTBEAT_MS,
    DEFAULT_MAX_FRAME_BYTES,
    DEFAULT_MAX_MESSAGE_BYTES,
    DEFAULT_RESUME_WINDOW_S,
    GATEWAY_SUBPROTOCOL,
    GATEWAY_WS_PATH,
    INTERNAL,
    MODEL_UNAVAILABLE,
    SESSION_EXPIRED,
    STALE_OBSERVATION,
    TURN_IN_PROGRESS,
    UNSUPPORTED_CAPABILITY,
    FramePacket,
    ProtocolError,
    build_welcome,
    now_ms,
    validate_frame_message,
    validate_norm1000_action,
)
from .adapters import (
    AdapterRegistry,
    AdapterSession,
    InferenceAdapter,
    SessionConfig,
    TurnRequest,
    build_default_registry,
)

logger = logging.getLogger("openskydive.gateway")


@dataclass
class GatewaySessionState:
    session_id: str
    mode: str
    task: str
    instructions: str
    profile: str
    requirements: dict[str, Any]
    metadata: dict[str, Any]
    route: str
    candidates: list[InferenceAdapter]
    adapter_index: int = 0
    adapter_session: AdapterSession | None = None
    capabilities: dict[str, Any] = field(default_factory=dict)
    created_at: float = field(default_factory=time.monotonic)
    last_activity: float = field(default_factory=time.monotonic)
    closed: bool = False

    # Vision ring buffer: latest 2 frames only (never persisted to disk).
    frames: "OrderedDict[int, FramePacket]" = field(default_factory=OrderedDict)
    last_frame_seq: int | None = None

    # Turn / history / audio state
    active_turn_id: str | None = None
    active_turn_task: asyncio.Task | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    pending_messages: list[str] = field(default_factory=list)
    audio_active: bool = False

    # Resume replay ring (60s window)
    event_seq: int = 0
    event_buffer: "deque[tuple[float, dict[str, Any]]]" = field(default_factory=lambda: deque(maxlen=512))

    # Active WS sink (may swap on reconnect/resume)
    ws: web.WebSocketResponse | None = None
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def push_frame(self, packet: FramePacket) -> None:
        self.frames[packet.frame_seq] = packet
        self.last_frame_seq = packet.frame_seq
        while len(self.frames) > 2:
            self.frames.popitem(last=False)
        self.last_activity = time.monotonic()

    def snapshot_frames(self, obs_seq: int, include_prev: bool) -> tuple[FramePacket, FramePacket | None]:
        if obs_seq not in self.frames:
            raise ProtocolError(
                STALE_OBSERVATION,
                f"obs_seq {obs_seq} is not in the gateway frame buffer (available: {list(self.frames.keys())})",
                retryable=True,
            )
        current = self.frames[obs_seq]
        prev_packet: FramePacket | None = None
        if include_prev:
            if current.prev_frame_seq is not None and current.prev_frame_seq in self.frames:
                prev_packet = self.frames[current.prev_frame_seq]
            else:
                keys = [k for k in self.frames.keys() if k < obs_seq]
                if keys:
                    prev_packet = self.frames[keys[-1]]
        return current, prev_packet

    def prune_buffer(self, window_s: float) -> None:
        cutoff = time.monotonic() - window_s
        while self.event_buffer and self.event_buffer[0][0] < cutoff:
            self.event_buffer.popleft()

    async def emit_event(self, payload: dict[str, Any], *, window_s: float) -> dict[str, Any]:
        self.event_seq += 1
        event = dict(payload)
        event["session_id"] = self.session_id
        event["event_seq"] = self.event_seq
        now = time.monotonic()
        self.last_activity = now
        self.prune_buffer(window_s)
        self.event_buffer.append((now, event))
        ws = self.ws
        if ws is not None and not ws.closed:
            async with self.send_lock:
                if not ws.closed:
                    await ws.send_str(json.dumps(event, ensure_ascii=False))
        return event


class GatewayServer:
    """Core openskydive.gateway.v1 WebSocket handler and session manager."""

    def __init__(
        self,
        registry: AdapterRegistry,
        *,
        auth_tokens: set[str] | None = None,
        resume_window_s: float = DEFAULT_RESUME_WINDOW_S,
        max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
        heartbeat_ms: int = DEFAULT_HEARTBEAT_MS,
    ) -> None:
        self.registry = registry
        self.auth_tokens = {t.strip() for t in (auth_tokens or set()) if t and t.strip()}
        self.resume_window_s = float(resume_window_s)
        self.max_frame_bytes = int(max_frame_bytes)
        self.heartbeat_ms = int(heartbeat_ms)
        self.sessions: dict[str, GatewaySessionState] = {}

    def _check_auth(self, request: web.Request) -> bool:
        if not self.auth_tokens:
            return True
        auth = request.headers.get("Authorization", "").strip()
        if not auth.lower().startswith("bearer "):
            return False
        token = auth[7:].strip()
        return token in self.auth_tokens

    def _prune_expired_sessions(self) -> None:
        now = time.monotonic()
        expired = [
            sid
            for sid, sess in self.sessions.items()
            if sess.ws is None and (sess.closed or now - sess.last_activity > self.resume_window_s)
        ]
        for sid in expired:
            self.sessions.pop(sid, None)

    async def close_all(self) -> None:
        for sess in list(self.sessions.values()):
            await self._close_session(sess, notify=False)
        self.sessions.clear()

    async def _send_raw(self, ws: web.WebSocketResponse, payload: dict[str, Any]) -> None:
        if not ws.closed:
            await ws.send_str(json.dumps(payload, ensure_ascii=False))

    async def ws_handler(self, request: web.Request) -> web.StreamResponse:
        if not self._check_auth(request):
            return web.json_response(
                ProtocolError(AUTH_FAILED, "Missing or invalid Bearer token").to_payload(),
                status=401,
            )

        ws = web.WebSocketResponse(
            protocols=(GATEWAY_SUBPROTOCOL,),
            heartbeat=max(5.0, self.heartbeat_ms / 1000.0),
            max_msg_size=DEFAULT_MAX_MESSAGE_BYTES,
        )
        await ws.prepare(request)

        conn_id = f"c_{uuid.uuid4().hex[:10]}"
        welcomed = False
        attached_sessions: dict[str, GatewaySessionState] = {}
        active_audio_session_id: str | None = None

        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    if not welcomed:
                        await self._send_raw(ws, ProtocolError(BAD_MESSAGE, "Send hello before media").to_payload())
                        continue
                    target = attached_sessions.get(active_audio_session_id or "")
                    if target is not None and target.audio_active and target.adapter_session is not None:
                        try:
                            await target.adapter_session.push_audio(msg.data)
                        except Exception as exc:  # noqa: BLE001
                            logger.debug("audio push failed: %s", exc)
                    continue

                if msg.type == WSMsgType.ERROR:
                    break
                if msg.type != WSMsgType.TEXT:
                    continue

                try:
                    data = json.loads(msg.data)
                except ValueError:
                    await self._send_raw(ws, ProtocolError(BAD_MESSAGE, "Invalid JSON payload").to_payload())
                    continue
                if not isinstance(data, dict):
                    await self._send_raw(ws, ProtocolError(BAD_MESSAGE, "Expected JSON object").to_payload())
                    continue

                mtype = data.get("type")
                if mtype == "ping":
                    await self._send_raw(ws, {"type": "pong", "ts_ms": data.get("ts_ms", now_ms()), "server_time_ms": now_ms()})
                    continue

                if not welcomed:
                    if mtype != "hello":
                        await self._send_raw(ws, ProtocolError(BAD_MESSAGE, "First message must be 'hello'").to_payload())
                        continue
                    welcomed, resumed = await self._handle_hello(ws, conn_id, data)
                    if resumed is not None:
                        attached_sessions[resumed.session_id] = resumed
                    continue

                try:
                    if mtype == "session.create":
                        sess = await self._handle_session_create(ws, data)
                        attached_sessions[sess.session_id] = sess
                    elif mtype == "frame":
                        sess = self._resolve_session(data.get("session_id"), attached_sessions)
                        packet = validate_frame_message(
                            data,
                            expected_session_id=sess.session_id,
                            last_frame_seq=sess.last_frame_seq,
                            max_frame_bytes=self.max_frame_bytes,
                        )
                        sess.push_frame(packet)
                        if sess.adapter_session is not None:
                            await sess.adapter_session.push_frame(packet)
                    elif mtype == "turn.request":
                        sess = self._resolve_session(data.get("session_id"), attached_sessions)
                        await self._handle_turn_request(sess, data)
                    elif mtype == "action.result":
                        sess = self._resolve_session(data.get("session_id"), attached_sessions)
                        self._handle_action_result(sess, data)
                    elif mtype == "turn.cancel":
                        sess = self._resolve_session(data.get("session_id"), attached_sessions)
                        await self._handle_turn_cancel(sess, data)
                    elif mtype == "user.message":
                        sess = self._resolve_session(data.get("session_id"), attached_sessions)
                        text = str(data.get("text") or "").strip()
                        if text:
                            sess.pending_messages.append(text)
                            sess.last_activity = time.monotonic()
                            # In realtime mode, mid-turn guidance interrupts the in-flight turn immediately.
                            if (
                                sess.mode == "realtime"
                                and sess.active_turn_id
                                and sess.active_turn_task is not None
                                and not sess.active_turn_task.done()
                            ):
                                turn_id = sess.active_turn_id
                                await sess.emit_event(
                                    {"type": "interrupted", "turn_id": turn_id, "reason": "user_message"},
                                    window_s=self.resume_window_s,
                                )
                                if sess.adapter_session is not None:
                                    await sess.adapter_session.cancel(turn_id)
                                sess.active_turn_task.cancel()
                                try:
                                    await sess.active_turn_task
                                except (asyncio.CancelledError, Exception):  # noqa: BLE001
                                    pass
                    elif mtype == "audio.start":
                        sess = self._resolve_session(data.get("session_id"), attached_sessions)
                        if not sess.capabilities.get("audio"):
                            raise ProtocolError(
                                UNSUPPORTED_CAPABILITY,
                                "Session was not negotiated with audio capability",
                            )
                        sess.audio_active = True
                        active_audio_session_id = sess.session_id
                    elif mtype == "audio.end":
                        sess = self._resolve_session(data.get("session_id"), attached_sessions)
                        sess.audio_active = False
                        if active_audio_session_id == sess.session_id:
                            active_audio_session_id = None
                    elif mtype == "session.close":
                        sess = self._resolve_session(data.get("session_id"), attached_sessions)
                        await self._close_session(sess, notify=True)
                        attached_sessions.pop(sess.session_id, None)
                    else:
                        raise ProtocolError(BAD_MESSAGE, f"Unknown message type '{mtype}'")
                except ProtocolError as exc:
                    await self._send_raw(ws, exc.to_payload())
                except Exception as exc:  # noqa: BLE001
                    logger.exception("gateway message handling failed")
                    await self._send_raw(
                        ws,
                        ProtocolError(INTERNAL, f"{type(exc).__name__}: {exc}").to_payload(),
                    )
        finally:
            for sess in attached_sessions.values():
                if sess.ws is ws:
                    sess.ws = None
                    sess.last_activity = time.monotonic()
            self._prune_expired_sessions()
        return ws

    def _resolve_session(
        self,
        session_id: Any,
        attached: dict[str, GatewaySessionState],
    ) -> GatewaySessionState:
        if not isinstance(session_id, str) or not session_id:
            raise ProtocolError(BAD_MESSAGE, "Missing session_id")
        sess = attached.get(session_id) or self.sessions.get(session_id)
        if sess is None or sess.closed:
            raise ProtocolError(SESSION_EXPIRED, f"Session '{session_id}' not found or expired")
        return sess

    async def _handle_hello(
        self,
        ws: web.WebSocketResponse,
        conn_id: str,
        data: dict[str, Any],
    ) -> tuple[bool, GatewaySessionState | None]:
        self._prune_expired_sessions()
        resume = data.get("resume")
        if isinstance(resume, dict) and resume.get("session_id"):
            sid = str(resume["session_id"])
            last_seq = int(resume.get("last_event_seq") or 0)
            sess = self.sessions.get(sid)
            if sess is None or sess.closed or (time.monotonic() - sess.last_activity > self.resume_window_s):
                await self._send_raw(
                    ws,
                    {"type": "session.expired", "session_id": sid, "reason": "resume_window_expired"},
                )
                # Still welcome the connection so the client can open a fresh session immediately.
                await self._send_raw(
                    ws,
                    build_welcome(
                        conn_id,
                        modes=self.registry.supported_modes(),
                        temporal_frames=self.registry.max_temporal_frames(),
                        heartbeat_ms=self.heartbeat_ms,
                    ),
                )
                return True, None

            sess.ws = ws
            sess.prune_buffer(self.resume_window_s)
            to_replay = [ev for _, ev in sess.event_buffer if int(ev.get("event_seq", 0)) > last_seq]
            await self._send_raw(
                ws,
                build_welcome(
                    conn_id,
                    modes=self.registry.supported_modes(),
                    temporal_frames=self.registry.max_temporal_frames(),
                    heartbeat_ms=self.heartbeat_ms,
                    resumed_session_id=sid,
                    replayed_events=len(to_replay),
                ),
            )
            async with sess.send_lock:
                for ev in to_replay:
                    if not ws.closed:
                        await ws.send_str(json.dumps(ev, ensure_ascii=False))
            return True, sess

        await self._send_raw(
            ws,
            build_welcome(
                conn_id,
                modes=self.registry.supported_modes(),
                temporal_frames=self.registry.max_temporal_frames(),
                heartbeat_ms=self.heartbeat_ms,
            ),
        )
        return True, None

    async def _handle_session_create(
        self,
        ws: web.WebSocketResponse,
        data: dict[str, Any],
    ) -> GatewaySessionState:
        request_id = str(data.get("request_id") or f"r_{uuid.uuid4().hex[:8]}")
        mode = str(data.get("mode") or "step").strip().lower()
        if mode not in {"step", "realtime"}:
            raise ProtocolError(BAD_MESSAGE, f"Unsupported mode '{mode}'", request_id=request_id)
        task = str(data.get("task") or "").strip()
        if not task:
            raise ProtocolError(BAD_MESSAGE, "session.create requires non-empty 'task'", request_id=request_id)
        instructions = str(data.get("instructions") or "")
        profile = str(data.get("profile") or "auto")
        requirements = data.get("requirements") if isinstance(data.get("requirements"), dict) else {}
        metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}

        candidates = self.registry.resolve(mode=mode, profile=profile, requirements=requirements)
        if not candidates:
            raise ProtocolError(
                UNSUPPORTED_CAPABILITY,
                f"No registered adapter satisfies mode={mode!r}, profile={profile!r}, requirements={requirements}",
                request_id=request_id,
            )

        sid = f"s_{uuid.uuid4().hex[:10]}"
        primary = candidates[0]
        caps = primary.capabilities()
        cfg = SessionConfig(
            session_id=sid,
            mode=mode,
            task=task,
            instructions=instructions,
            profile=profile,
            requirements=dict(requirements),
            metadata=dict(metadata),
        )
        adapter_session = await primary.open(cfg)

        negotiated_caps = {
            "streaming_actions": bool(caps.streaming_actions and requirements.get("streaming_actions", True)),
            "temporal_frames": min(caps.temporal_frames, max(1, int(requirements.get("temporal_frames", caps.temporal_frames)))),
            "audio": bool(caps.audio and requirements.get("audio", False)),
            "max_fps": caps.max_fps,
            "max_frame_width": caps.max_frame_width,
        }
        sess = GatewaySessionState(
            session_id=sid,
            mode=mode,
            task=task,
            instructions=instructions,
            profile=profile,
            requirements=dict(requirements),
            metadata=dict(metadata),
            route=primary.route,
            candidates=candidates,
            adapter_index=0,
            adapter_session=adapter_session,
            capabilities=negotiated_caps,
            ws=ws,
        )
        self.sessions[sid] = sess
        await sess.emit_event(
            {
                "type": "session.created",
                "request_id": request_id,
                "mode": mode,
                "coordinate_space": COORDINATE_SPACE,
                "action_schema": ACTIONS_SCHEMA_VERSION,
                "capabilities": negotiated_caps,
                "route": primary.route,
            },
            window_s=self.resume_window_s,
        )
        return sess

    async def _handle_turn_request(self, sess: GatewaySessionState, data: dict[str, Any]) -> None:
        turn_id = str(data.get("turn_id") or f"t_{uuid.uuid4().hex[:8]}")
        if sess.active_turn_task is not None and not sess.active_turn_task.done():
            raise ProtocolError(TURN_IN_PROGRESS, f"Turn '{sess.active_turn_id}' is already running", turn_id=turn_id)

        obs_seq = data.get("obs_seq")
        if isinstance(obs_seq, bool) or not isinstance(obs_seq, int):
            raise ProtocolError(BAD_MESSAGE, "turn.request requires integer obs_seq", turn_id=turn_id)
        step = int(data.get("step") or 1)
        include_prev = bool(data.get("include_prev", True)) and sess.capabilities.get("temporal_frames", 1) >= 2

        current_frame, prev_frame = sess.snapshot_frames(obs_seq, include_prev)

        history = data.get("history")
        if isinstance(history, list) and history:
            merged_history = list(history[-18:])
        else:
            merged_history = list(sess.history[-18:])

        user_messages = list(data.get("user_messages") or [])
        if sess.pending_messages:
            user_messages.extend(sess.pending_messages)
            sess.pending_messages.clear()

        memories = list(data.get("memories") or [])
        metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}

        req = TurnRequest(
            session_id=sess.session_id,
            turn_id=turn_id,
            obs_seq=obs_seq,
            step=step,
            frame=current_frame,
            prev_frame=prev_frame,
            include_prev=include_prev,
            history=merged_history,
            user_messages=user_messages,
            memories=memories,
            metadata=metadata,
        )
        sess.active_turn_id = turn_id
        sess.active_turn_task = asyncio.create_task(
            self._run_turn(sess, req),
            name=f"openskydive-gw-turn-{sess.session_id}-{turn_id}",
        )

    async def _run_turn(self, sess: GatewaySessionState, req: TurnRequest) -> None:
        await sess.emit_event(
            {
                "type": "turn.started",
                "turn_id": req.turn_id,
                "obs_seq": req.obs_seq,
                "step": req.step,
            },
            window_s=self.resume_window_s,
        )

        emitted_actions = 0
        try:
            while True:
                adapter_sess = sess.adapter_session
                if adapter_sess is None:
                    raise ProtocolError(MODEL_UNAVAILABLE, "Adapter session is unavailable", turn_id=req.turn_id)

                turn_error: dict[str, Any] | None = None
                completed_payload: dict[str, Any] | None = None

                async for ev in adapter_sess.infer(req):
                    if ev.kind == "thought":
                        await sess.emit_event(
                            {"type": "thought", "turn_id": req.turn_id, "step": req.step, "text": ev.data.get("text", "")},
                            window_s=self.resume_window_s,
                        )
                    elif ev.kind == "message":
                        await sess.emit_event(
                            {"type": "message", "turn_id": req.turn_id, "step": req.step, "text": ev.data.get("text", "")},
                            window_s=self.resume_window_s,
                        )
                    elif ev.kind == "action":
                        validated_action = validate_norm1000_action(ev.data.get("action"))
                        action_id = f"a_{uuid.uuid4().hex[:12]}"
                        payload = {
                            "type": "action",
                            "turn_id": req.turn_id,
                            "step": req.step,
                            "action_id": action_id,
                            "index": emitted_actions,
                            "count": None,
                            "thought": ev.data.get("thought", ""),
                            "message": ev.data.get("message", ""),
                            "action": validated_action,
                        }
                        emitted_actions += 1
                        await sess.emit_event(payload, window_s=self.resume_window_s)
                    elif ev.kind == "usage":
                        await sess.emit_event(
                            {
                                "type": "usage",
                                "turn_id": req.turn_id,
                                "input_tokens": int(ev.data.get("input_tokens", 0)),
                                "output_tokens": int(ev.data.get("output_tokens", 0)),
                                "total_tokens": int(ev.data.get("total_tokens", 0)),
                            },
                            window_s=self.resume_window_s,
                        )
                    elif ev.kind == "interrupted":
                        await sess.emit_event(
                            {"type": "interrupted", "turn_id": req.turn_id, "reason": ev.data.get("reason", "interrupted")},
                            window_s=self.resume_window_s,
                        )
                    elif ev.kind == "turn_completed":
                        completed_payload = {
                            "type": "turn.completed",
                            "turn_id": req.turn_id,
                            "finish_reason": ev.data.get("finish_reason", "actions"),
                            "action_count": emitted_actions,
                        }
                    elif ev.kind == "error":
                        turn_error = dict(ev.data)
                        break

                if turn_error is not None:
                    # Fallback boundary (§3.3): only allowed BEFORE emitting any action event.
                    if emitted_actions == 0 and sess.adapter_index + 1 < len(sess.candidates):
                        sess.adapter_index += 1
                        next_adapter = sess.candidates[sess.adapter_index]
                        try:
                            await adapter_sess.close()
                        except Exception:  # noqa: BLE001
                            pass
                        sess.route = next_adapter.route
                        sess.adapter_session = await next_adapter.open(
                            SessionConfig(
                                session_id=sess.session_id,
                                mode=sess.mode,
                                task=sess.task,
                                instructions=sess.instructions,
                                profile=sess.profile,
                                requirements=sess.requirements,
                                metadata=sess.metadata,
                            )
                        )
                        continue
                    await sess.emit_event(
                        {"type": "turn.failed", "turn_id": req.turn_id, "error": turn_error},
                        window_s=self.resume_window_s,
                    )
                    return

                await sess.emit_event(
                    completed_payload
                    or {
                        "type": "turn.completed",
                        "turn_id": req.turn_id,
                        "finish_reason": "actions",
                        "action_count": emitted_actions,
                    },
                    window_s=self.resume_window_s,
                )
                return
        except asyncio.CancelledError:
            await sess.emit_event(
                {"type": "turn.cancelled", "turn_id": req.turn_id, "reason": CANCELLED},
                window_s=self.resume_window_s,
            )
            raise
        except ProtocolError as exc:
            await sess.emit_event(
                {"type": "turn.failed", "turn_id": req.turn_id, "error": exc.to_error_dict()},
                window_s=self.resume_window_s,
            )
        except Exception as exc:  # noqa: BLE001
            logger.exception("turn execution failed")
            await sess.emit_event(
                {
                    "type": "turn.failed",
                    "turn_id": req.turn_id,
                    "error": {"code": INTERNAL, "message": f"{type(exc).__name__}: {exc}", "retryable": False},
                },
                window_s=self.resume_window_s,
            )
        finally:
            if sess.active_turn_id == req.turn_id:
                sess.active_turn_id = None
                sess.active_turn_task = None

    def _handle_action_result(self, sess: GatewaySessionState, data: dict[str, Any]) -> None:
        action_id = data.get("action_id")
        if not isinstance(action_id, str) or not action_id:
            raise ProtocolError(BAD_MESSAGE, "action.result requires non-empty action_id")
        entry = {
            "action_id": action_id,
            "turn_id": data.get("turn_id"),
            "ok": bool(data.get("ok", False)),
            "detail": str(data.get("detail") or ""),
            "latency_ms": float(data.get("latency_ms") or 0.0),
            "kind": "denied" if data.get("denied") or data.get("blocked") else "action",
        }
        sess.history.append(entry)
        if len(sess.history) > 18:
            sess.history = sess.history[-18:]
        sess.last_activity = time.monotonic()

    async def _handle_turn_cancel(self, sess: GatewaySessionState, data: dict[str, Any]) -> None:
        turn_id = str(data.get("turn_id") or sess.active_turn_id or "")
        reason = str(data.get("reason") or "user")
        if sess.adapter_session is not None and turn_id:
            await sess.adapter_session.cancel(turn_id)
        task = sess.active_turn_task
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        elif turn_id:
            await sess.emit_event(
                {"type": "turn.cancelled", "turn_id": turn_id, "reason": reason},
                window_s=self.resume_window_s,
            )

    async def _close_session(self, sess: GatewaySessionState, *, notify: bool) -> None:
        if sess.closed:
            return
        sess.closed = True
        if sess.active_turn_task is not None and not sess.active_turn_task.done():
            sess.active_turn_task.cancel()
            try:
                await sess.active_turn_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        if sess.adapter_session is not None:
            try:
                await sess.adapter_session.close()
            except Exception:  # noqa: BLE001
                pass
            sess.adapter_session = None
        if notify:
            await sess.emit_event({"type": "session.closed"}, window_s=self.resume_window_s)
        self.sessions.pop(sess.session_id, None)


def mount_gateway(app: web.Application, gateway: GatewayServer) -> GatewayServer:
    """Attach the openskydive.gateway.v1 WS & health endpoints to an aiohttp app."""

    async def health(request: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "version": __version__,
                "protocol": GATEWAY_SUBPROTOCOL,
                "modes": gateway.registry.supported_modes(),
                "active_sessions": len(gateway.sessions),
            }
        )

    async def on_cleanup(_app: web.Application) -> None:
        await gateway.close_all()

    app.router.add_get(GATEWAY_WS_PATH, gateway.ws_handler)
    app.router.add_get("/gateway/v1/health", health)
    app.on_cleanup.append(on_cleanup)
    return gateway


GATEWAY_APP_KEY = web.AppKey("gateway", GatewayServer)


def create_gateway_app(
    settings: Settings | None = None,
    *,
    registry: AdapterRegistry | None = None,
    auth_tokens: set[str] | None = None,
    resume_window_s: float = DEFAULT_RESUME_WINDOW_S,
) -> web.Application:
    """Create a standalone Inference Gateway aiohttp application."""
    cfg = settings or load_settings()
    reg = registry or build_default_registry(cfg)
    gateway = GatewayServer(reg, auth_tokens=auth_tokens, resume_window_s=resume_window_s)
    app = web.Application(client_max_size=DEFAULT_MAX_MESSAGE_BYTES)
    app[GATEWAY_APP_KEY] = gateway
    mount_gateway(app, gateway)
    return app
