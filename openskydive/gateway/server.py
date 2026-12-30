"""openskydive.gateway.v1 — Inference Gateway WebSocket server.

Single endpoint: ``/gateway/v1/ws`` (subprotocol ``openskydive.gateway.v1``).
Manages authentication, session ownership isolation, capability negotiation,
latest-wins 2-frame memory ring buffers, turn snapshots, strict norm1000 action
validation, retryable pre-action fallback, and atomic 60-second event_seq
resume replay.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import math
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import urlsplit

from aiohttp import WSCloseCode, WSMsgType, web

from .. import __version__
from ..config import Settings, load_settings
from ..control_hints import observation_metadata
from ..drawing import drawing_sequence, drawing_action_limit
from ..protocol.actions_v3 import CANONICAL_ACTION_SET, canonical_action_subset
from ..protocol import (
    ACTIONS_SCHEMA_VERSION,
    AUDIO_CHANNELS,
    AUDIO_CODEC_PCM16,
    AUDIO_SAMPLE_RATE,
    AUTH_FAILED,
    BAD_MESSAGE,
    CANCELLED,
    COORDINATE_SPACE,
    DEFAULT_HEARTBEAT_MS,
    DEFAULT_MAX_FRAME_BYTES,
    DEFAULT_MAX_MESSAGE_BYTES,
    DEFAULT_RESUME_WINDOW_S,
    GATEWAY_PROTOCOL_VERSION,
    GATEWAY_SUBPROTOCOL,
    GATEWAY_WS_PATH,
    INTERNAL,
    INVALID_ACTION,
    MODEL_UNAVAILABLE,
    RATE_LIMITED,
    SESSION_EXPIRED,
    STALE_OBSERVATION,
    TURN_IN_PROGRESS,
    UNSUPPORTED_ACTION,
    UNSUPPORTED_CAPABILITY,
    FramePacket,
    ProtocolError,
    build_welcome,
    now_ms,
    validate_frame_message,
    validate_v3_action,
)
from .adapters import (
    AdapterRegistry,
    AdapterSession,
    InferenceAdapter,
    SessionConfig,
    TurnRequest,
    build_default_registry,
)
from ..protocol.client_v2 import (
    DEFAULT_MAX_ACTIONS, MAX_ACTIONS_LIMIT, default_client_capabilities, validate_client_capabilities,
    validate_model_profile,
)
from ..protocol.gateway_v1 import CONTINUOUS_EXTENSION, require_action_capabilities
from ..providers.transcription import AudioUploadError, read_audio_upload
from .continuous import ContinuousInput
from .streaming_asr import MAX_AUDIO_FILE_BYTES
from .stt import GatewaySTT

logger = logging.getLogger("openskydive.gateway")
_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}


def _host_only(netloc: str) -> str:
    if netloc.startswith("["):
        end = netloc.find("]")
        return netloc[: end + 1] if end != -1 else netloc
    return netloc.split(":", 1)[0]


def _gateway_origin_ok(request: web.Request) -> bool:
    """Block cross-site/DNS-rebinding browser access when no bearer token is configured."""
    try:
        host = request.host.lower()
    except Exception:  # noqa: BLE001
        return False
    if request.remote in _LOOPBACK_HOSTS and _host_only(host) not in _LOOPBACK_HOSTS:
        return False
    site = request.headers.get("Sec-Fetch-Site")
    if site and site.strip().lower() == "cross-site":
        return False
    origin = request.headers.get("Origin")
    if not origin:
        return True
    norm_origin = origin.strip().rstrip("/").lower()
    if norm_origin == "null":
        return False
    try:
        parsed_origin = urlsplit(norm_origin)
        origin_netloc = parsed_origin.netloc.lower()
    except Exception:  # noqa: BLE001
        return False
    if parsed_origin.scheme not in {"http", "https"} or not origin_netloc:
        return False
    if request.remote in _LOOPBACK_HOSTS and _host_only(origin_netloc) not in _LOOPBACK_HOSTS:
        return False
    return origin_netloc == host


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
    owner_principal: str
    adapter_index: int = 0
    adapter_session: AdapterSession | None = None
    capabilities: dict[str, Any] = field(default_factory=dict)
    client_actions: set[str] | None = None
    client_max_actions: int = DEFAULT_MAX_ACTIONS
    created_at: float = field(default_factory=time.monotonic)
    last_activity: float = field(default_factory=time.monotonic)
    closed: bool = False
    detached_at: float | None = None
    expiry_task: asyncio.Task | None = None
    closing: asyncio.Task | None = None

    # Vision ring buffer: latest 8 frames plus active turn pins (never persisted to disk).
    frames: "OrderedDict[int, FramePacket]" = field(default_factory=OrderedDict)
    pinned_frames: dict[int, FramePacket] = field(default_factory=dict)
    last_frame_seq: int | None = None

    # Turn / history / audio state
    active_turn_id: str | None = None
    active_turn_obs_seq: int | None = None
    completed_turn_id: str | None = None
    active_turn_task: asyncio.Task | None = None
    cancel_reasons: dict[str, str] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)
    pending_messages: list[str] = field(default_factory=list)
    audio_active: bool = False
    live: SessionConfig | None = None

    # Resume replay ring (60s window)
    event_seq: int = 0
    event_buffer: "deque[tuple[float, dict[str, Any]]]" = field(default_factory=lambda: deque(maxlen=512))

    # Active WS sink (may swap on reconnect/resume)
    ws: web.WebSocketResponse | None = None
    send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    out_queue: asyncio.Queue[dict[str, Any] | None] | None = None
    writer_task: asyncio.Task | None = None
    overloaded: bool = False
    on_overflow: Callable[[GatewaySessionState], None] | None = None

    def _ensure_writer(self) -> asyncio.Queue[dict[str, Any] | None]:
        if self.out_queue is None:
            self.out_queue = asyncio.Queue(maxsize=2048)
        if self.writer_task is None or self.writer_task.done():
            self.writer_task = asyncio.create_task(
                self._writer_loop(), name=f"openskydive-gw-writer-{self.session_id}"
            )
        return self.out_queue

    async def _writer_loop(self) -> None:
        """Drain outbound events without blocking adapter inference on slow sockets."""
        assert self.out_queue is not None
        while True:
            event = await self.out_queue.get()
            try:
                if event is None:
                    return
                ws = self.ws
                if ws is not None and not ws.closed:
                    try:
                        await ws.send_str(json.dumps(event, ensure_ascii=False))
                    except (ConnectionResetError, RuntimeError, OSError) as exc:
                        # Keep the event in event_buffer for welcome.resume replay.
                        logger.debug("ws writer failed for %s: %s", self.session_id, exc)
                if self.overloaded and self.out_queue.empty():
                    return
            finally:
                self.out_queue.task_done()

    def clear_out_queue(self) -> None:
        """Drop unsent queued events (they stay in event_buffer for replay)."""
        queue = self.out_queue
        if queue is None:
            return
        while True:
            try:
                queue.get_nowait()
                queue.task_done()
            except asyncio.QueueEmpty:
                break

    def push_frame(self, packet: FramePacket) -> None:
        self.frames[packet.frame_seq] = packet
        self.last_frame_seq = packet.frame_seq
        while len(self.frames) > 8:
            self.frames.popitem(last=False)
        self.last_activity = time.monotonic()

    def snapshot_frames(self, obs_seq: int, include_prev: bool) -> tuple[FramePacket, FramePacket | None]:
        current = self.frames.get(obs_seq) or self.pinned_frames.get(obs_seq)
        if current is None:
            raise ProtocolError(
                STALE_OBSERVATION,
                f"obs_seq {obs_seq} is not in the gateway frame buffer (available: {list(self.frames.keys())})",
                retryable=True,
            )
        prev_packet: FramePacket | None = None
        if include_prev:
            available = {**self.pinned_frames, **self.frames}
            if current.prev_frame_seq is not None and current.prev_frame_seq in available:
                prev_packet = available[current.prev_frame_seq]
            else:
                keys = [k for k in sorted(available.keys()) if k < obs_seq]
                if keys:
                    prev_packet = available[keys[-1]]
        return current, prev_packet

    def prune_buffer(self, window_s: float) -> None:
        cutoff = time.monotonic() - window_s
        while self.event_buffer and self.event_buffer[0][0] < cutoff:
            self.event_buffer.popleft()

    async def emit_event(self, payload: dict[str, Any], *, window_s: float) -> dict[str, Any]:
        """Atomically assign event_seq, buffer for resume replay, and enqueue transmit."""
        async with self.send_lock:
            if self.overloaded:
                return {}
            self.event_seq += 1
            event = dict(payload)
            event["session_id"] = self.session_id
            event["event_seq"] = self.event_seq
            now = time.monotonic()
            self.last_activity = now
            if self.live is None:
                self.prune_buffer(window_s)
                self.event_buffer.append((now, event))
            elif event.get("turn_id") and self.live.media:
                event["revision"] = self.live.media.revision
            ws = self.ws
            if ws is not None and not ws.closed:
                queue = self._ensure_writer()
                try:
                    queue.put_nowait(event)
                except asyncio.QueueFull:
                    # The replay ring is smaller than this queue. Never
                    # deliver a suffix after an unknown lost control event.
                    self.overloaded = True
                    self.clear_out_queue()
                    self.event_buffer.clear()
                    failure = ProtocolError(RATE_LIMITED, "Event delivery interrupted. Check the target.").to_payload()
                    queue.put_nowait({**failure, "session_id": self.session_id})
                    if self.on_overflow is not None and not self.closed:
                        self.on_overflow(self)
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
        stt: GatewaySTT | None = None,
        max_sessions: int | None = None,
        max_audio_requests: int | None = None,
        max_sessions_per_connection: int | None = None,
        idle_timeout_s: float = 600.0,
    ) -> None:
        for limit in (max_sessions, max_audio_requests, max_sessions_per_connection):
            if limit is not None and (type(limit) is not int or limit <= 0):
                raise ValueError("Gateway admission limits must be positive integers")
        self.max_sessions = max_sessions
        self.max_audio_requests = max_audio_requests
        self.max_sessions_per_connection = max_sessions_per_connection
        self.idle_timeout_s = float(idle_timeout_s)
        self._opening_sessions = 0
        self.registry = registry
        self.auth_tokens = {t.strip() for t in (auth_tokens or set()) if t and t.strip()}
        self.resume_window_s = float(resume_window_s)
        self.max_frame_bytes = int(max_frame_bytes)
        self.heartbeat_ms = int(heartbeat_ms)
        self.stt = stt if stt is not None else GatewaySTT()
        self.sessions: dict[str, GatewaySessionState] = {}
        self.sockets: set[web.WebSocketResponse] = set()

    @property
    def active_sessions(self) -> int:
        return self._opening_sessions + len(self.sessions)

    def _on_overflow(self, sess: GatewaySessionState) -> None:
        # The writer may be slow. Do not await its own shutdown from the
        # adapter task that is about to be cancelled.
        self._begin_close(sess, notify=False)

    def _authenticate(self, request: web.Request) -> str | None:
        """Verify Bearer auth using constant-time comparison; returns principal id or None."""
        if not self.auth_tokens:
            return "local-anonymous"
        auth = request.headers.get("Authorization", "").strip()
        if not auth.lower().startswith("bearer "):
            return None
        token = auth[7:].strip()
        if not token:
            return None
        for allowed in self.auth_tokens:
            if hmac.compare_digest(token, allowed):
                return f"token:{hashlib.sha256(allowed.encode('utf-8')).hexdigest()[:16]}"
        return None

    def _detach(self, sess: GatewaySessionState) -> None:
        """Start one fixed resume window. Inference may still emit events."""
        sess.ws = None
        sess.clear_out_queue()
        sess.detached_at = time.monotonic()
        if sess.closed:
            return

        async def expire() -> None:
            await asyncio.sleep(self.resume_window_s)
            if sess.ws is None and sess.expiry_task is asyncio.current_task():
                await self._close_session(sess, notify=False)

        sess.expiry_task = asyncio.create_task(expire(), name=f"openskydive-gw-expire-{sess.session_id}")

    async def _prune_expired_sessions(self) -> None:
        now = time.monotonic()
        expired = [
            sess
            for sess in list(self.sessions.values())
            if (
                (sess.ws is None and sess.detached_at is not None and now - sess.detached_at >= self.resume_window_s)
                or (
                    self.idle_timeout_s > 0
                    and sess.active_turn_task is None
                    and not sess.live
                    and now - sess.last_activity >= self.idle_timeout_s
                )
            )
        ]
        for sess in expired:
            await self._close_session(sess, notify=False)

    async def close_sockets(self) -> None:
        """End open connections before aiohttp waits for their handlers to return."""
        await asyncio.gather(
            *(ws.close(code=WSCloseCode.GOING_AWAY, message=b"Server shutdown") for ws in tuple(self.sockets)),
            return_exceptions=True,
        )

    async def close_all(self) -> None:
        closing = [self._begin_close(sess, notify=False) for sess in list(self.sessions.values())]
        if closing:
            await asyncio.shield(asyncio.gather(*closing))
        self.sessions.clear()

    async def _send_raw(self, ws: web.WebSocketResponse, payload: dict[str, Any]) -> None:
        if not ws.closed:
            try:
                await ws.send_str(json.dumps(payload, ensure_ascii=False))
            except (ConnectionResetError, RuntimeError, OSError):
                pass

    async def ws_handler(self, request: web.Request) -> web.StreamResponse:
        principal = self._authenticate(request)
        if principal is None:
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
        client_platform: str | None = None
        client_actions: set[str] | None = None
        client_max_actions = DEFAULT_MAX_ACTIONS
        attached_sessions: dict[str, GatewaySessionState] = {}
        active_audio_session_id: str | None = None

        self.sockets.add(ws)
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY:
                    if not welcomed:
                        await self._send_raw(ws, ProtocolError(BAD_MESSAGE, "Send hello before media").to_payload())
                        continue
                    if len(msg.data) % 2 != 0:
                        await self._send_raw(
                            ws,
                            ProtocolError(BAD_MESSAGE, "PCM16 audio chunk byte length must be even").to_payload(),
                        )
                        continue
                    target = attached_sessions.get(active_audio_session_id or "")
                    if (target is not None and target.ws is ws and not target.closed
                            and target.audio_active and target.adapter_session is not None):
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
                    try:
                        client_info = data.get("client")
                        if isinstance(client_info, dict) and client_info.get("platform"):
                            client_platform = str(client_info["platform"]).strip().lower() or None
                        caps = data.get("capabilities")
                        require_action_capabilities(caps)
                        client_max_actions = caps.get("max_actions", DEFAULT_MAX_ACTIONS)
                        if type(client_max_actions) is not int or not 1 <= client_max_actions <= MAX_ACTIONS_LIMIT:
                            raise ProtocolError(BAD_MESSAGE, "Invalid hello capabilities.max_actions")
                        raw_actions = caps.get("actions")
                        if raw_actions is not None:
                            if not isinstance(raw_actions, list) or any(
                                not isinstance(item, str) for item in raw_actions
                            ):
                                raise ProtocolError(
                                    BAD_MESSAGE,
                                    "hello capabilities.actions must be an array of action type strings",
                                )
                            if len(set(raw_actions)) != len(raw_actions):
                                raise ProtocolError(
                                    BAD_MESSAGE, "hello capabilities.actions contains duplicate action types"
                                )
                            if not raw_actions:
                                raise ProtocolError(
                                    UNSUPPORTED_CAPABILITY, "hello capabilities.actions must be non-empty"
                                )
                            unknown = sorted(set(raw_actions) - CANONICAL_ACTION_SET)
                            if unknown:
                                raise ProtocolError(
                                    UNSUPPORTED_CAPABILITY,
                                    "Unsupported action type(s) in hello capabilities: " + ", ".join(unknown),
                                )
                            client_actions = set(raw_actions)
                        welcomed, resumed = await self._handle_hello(ws, conn_id, principal, data)
                        if resumed is not None:
                            attached_sessions[resumed.session_id] = resumed
                    except ProtocolError as exc:
                        await self._send_raw(ws, exc.to_payload())
                    continue

                try:
                    if mtype == "session.create":
                        await self._prune_expired_sessions()
                        for dead_sid in [k for k, s in attached_sessions.items() if s.closed]:
                            attached_sessions.pop(dead_sid, None)
                        per_conn_cap = self.max_sessions_per_connection
                        if per_conn_cap is None and self.max_sessions is not None and self.max_sessions >= 2:
                            per_conn_cap = max(1, self.max_sessions // 2)
                        live_attached = sum(1 for s in attached_sessions.values() if not s.closed)
                        if per_conn_cap is not None and live_attached >= per_conn_cap:
                            raise ProtocolError(
                                RATE_LIMITED,
                                "Per-connection session limit reached. Close an existing session first.",
                                retryable=True,
                                request_id=str(data.get("request_id") or "") or None,
                            )
                        sess = await self._handle_session_create(
                            ws, principal, data, client_platform=client_platform,
                            client_actions=client_actions, client_max_actions=client_max_actions,
                        )
                        attached_sessions[sess.session_id] = sess
                    elif mtype == "frame":
                        sess = self._resolve_session(data.get("session_id"), attached_sessions, ws)
                        packet = validate_frame_message(
                            data,
                            expected_session_id=sess.session_id,
                            last_frame_seq=sess.last_frame_seq,
                            max_frame_bytes=self.max_frame_bytes,
                        )
                        sess.push_frame(packet)
                        if sess.adapter_session is not None:
                            await sess.adapter_session.push_frame(packet)
                    elif mtype in ("media.begin", "media.append", "media.end", "goal.set", "goal.clear"):
                        sess = self._resolve_session(data.get("session_id"), attached_sessions, ws)
                        await self._handle_media(sess, data)
                    elif mtype == "turn.request":
                        sess = self._resolve_session(data.get("session_id"), attached_sessions, ws)
                        await self._handle_turn_request(sess, data)
                    elif mtype == "action.result":
                        sess = self._resolve_session(data.get("session_id"), attached_sessions, ws)
                        self._handle_action_result(sess, data)
                    elif mtype == "turn.cancel":
                        sess = self._resolve_session(data.get("session_id"), attached_sessions, ws)
                        await self._handle_turn_cancel(sess, data)
                    elif mtype == "user.message":
                        sess = self._resolve_session(data.get("session_id"), attached_sessions, ws)
                        if sess.live and sess.live.media and (
                            not sess.live.media.active or data.get("revision") != sess.live.media.revision
                        ):
                            continue
                        text = str(data.get("text") or "").strip()
                        if text:
                            if sess.live and sess.live.media:
                                sess.live.media.forget_frames()
                            sess.pending_messages.append(text)
                            sess.last_activity = time.monotonic()
                            if (
                                sess.mode == "realtime"
                                and sess.active_turn_id
                                and sess.active_turn_task is not None
                                and not sess.active_turn_task.done()
                            ):
                                turn_id = sess.active_turn_id
                                await self._cancel_active_turn(sess, turn_id, reason="user_message")
                    elif mtype == "audio.start":
                        sess = self._resolve_session(data.get("session_id"), attached_sessions, ws)
                        if sess.live or not sess.capabilities.get("audio"):
                            raise ProtocolError(
                                UNSUPPORTED_CAPABILITY,
                                "Session was not negotiated with audio capability",
                            )
                        codec = str(data.get("codec") or AUDIO_CODEC_PCM16).strip().lower()
                        sample_rate = data.get("sample_rate", AUDIO_SAMPLE_RATE)
                        channels = data.get("channels", AUDIO_CHANNELS)
                        if (
                            codec != AUDIO_CODEC_PCM16
                            or isinstance(sample_rate, bool)
                            or sample_rate != AUDIO_SAMPLE_RATE
                            or isinstance(channels, bool)
                            or channels != AUDIO_CHANNELS
                        ):
                            raise ProtocolError(
                                UNSUPPORTED_CAPABILITY,
                                f"Unsupported audio format (expected {AUDIO_CODEC_PCM16}/{AUDIO_SAMPLE_RATE}Hz/{AUDIO_CHANNELS}ch)",
                            )
                        sess.audio_active = True
                        active_audio_session_id = sess.session_id
                    elif mtype == "audio.end":
                        sess = self._resolve_session(data.get("session_id"), attached_sessions, ws)
                        if sess.live:
                            raise ProtocolError(BAD_MESSAGE, "Use media.end for continuous speech")
                        sess.audio_active = False
                        if active_audio_session_id == sess.session_id:
                            active_audio_session_id = None
                    elif mtype == "session.close":
                        sess = self._resolve_session(data.get("session_id"), attached_sessions, ws)
                        await self._close_session(sess, notify=True)
                        attached_sessions.pop(sess.session_id, None)
                    else:
                        raise ProtocolError(BAD_MESSAGE, f"Unknown message type '{mtype}'")
                except ProtocolError as exc:
                    await self._send_raw(ws, exc.to_payload())
                    sid = data.get("session_id")
                    affected = attached_sessions.get(sid) if isinstance(sid, str) else None
                    recoverable = exc.code in {STALE_OBSERVATION, INVALID_ACTION, TURN_IN_PROGRESS} or (
                        exc.code == BAD_MESSAGE and bool(exc.turn_id)
                    )
                    if affected and affected.live and not recoverable:
                        # A missing chunk or stale goal invalidates the entire
                        # stream, including any request queued behind the gap.
                        await self._close_session(affected, notify=True)
                        attached_sessions.pop(sid, None)
                except Exception as exc:  # noqa: BLE001
                    logger.exception("gateway message handling failed")
                    await self._send_raw(
                        ws,
                        ProtocolError(INTERNAL, f"{type(exc).__name__}: {exc}").to_payload(),
                    )
        finally:
            self.sockets.discard(ws)
            for sess in attached_sessions.values():
                if sess.ws is ws:
                    if sess.live or sess.audio_active:
                        self._begin_close(sess, notify=False)
                        continue
                    self._detach(sess)
            await self._prune_expired_sessions()
        return ws

    def _resolve_session(
        self,
        session_id: Any,
        attached: dict[str, GatewaySessionState],
        ws: web.WebSocketResponse,
    ) -> GatewaySessionState:
        """Strictly resolve only sessions attached to THIS WebSocket connection."""
        if not isinstance(session_id, str) or not session_id:
            raise ProtocolError(BAD_MESSAGE, "Missing session_id")
        sess = attached.get(session_id)
        if sess is None or sess.closed or sess.overloaded or sess.ws is not ws:
            raise ProtocolError(SESSION_EXPIRED, f"Session '{session_id}' is not attached to this connection or expired")
        return sess

    async def _resume(
        self, ws: web.WebSocketResponse, conn_id: str, sess: GatewaySessionState, last_seq: int,
    ) -> bool:
        """Replay a complete suffix once, before handing new events to the writer."""
        async with sess.send_lock:
            if sess.closed or sess.overloaded or sess.live or sess.audio_active:
                return False
            if sess.detached_at is not None and time.monotonic() - sess.detached_at >= self.resume_window_s:
                return False
            sess.prune_buffer(self.resume_window_s)
            replay = [ev for _, ev in sess.event_buffer if ev["event_seq"] > last_seq]
            if len(replay) != sess.event_seq - last_seq:
                return False
            old_ws = sess.ws
            if sess.expiry_task is not None:
                sess.expiry_task.cancel()
                sess.expiry_task = None
            sess.detached_at = None
            sess.clear_out_queue()
            sess.ws = ws
            try:
                welcome = build_welcome(
                    conn_id, modes=self.registry.supported_modes(),
                    temporal_frames=self.registry.max_temporal_frames(), heartbeat_ms=self.heartbeat_ms,
                    actions=self.registry.supported_actions(),
                    resumed_session_id=sess.session_id, replayed_events=len(replay),
                    **self._welcome_caps(),
                )
                await ws.send_str(json.dumps(welcome, ensure_ascii=False))
                for event in replay:
                    await ws.send_str(json.dumps(event, ensure_ascii=False))
            except (Exception, asyncio.CancelledError):
                self._detach(sess)
                raise
        if (old_ws is not None and old_ws is not ws and not old_ws.closed
                and not any(other.ws is old_ws for other in self.sessions.values())):
            try:
                await old_ws.close(code=4000, message=b"session resumed on another connection")
            except (RuntimeError, OSError):
                pass
        return True

    async def _handle_hello(
        self,
        ws: web.WebSocketResponse,
        conn_id: str,
        principal: str,
        data: dict[str, Any],
    ) -> tuple[bool, GatewaySessionState | None]:
        version = data.get("v", GATEWAY_PROTOCOL_VERSION)
        if isinstance(version, bool) or version != GATEWAY_PROTOCOL_VERSION:
            raise ProtocolError(BAD_MESSAGE, f"Unsupported gateway protocol version {version!r}")
        await self._prune_expired_sessions()
        resume = data.get("resume")
        if isinstance(resume, dict) and resume.get("session_id"):
            sid = str(resume["session_id"])
            raw_last_seq = resume.get("last_event_seq", 0)
            if isinstance(raw_last_seq, bool) or not isinstance(raw_last_seq, int) or raw_last_seq < 0:
                raise ProtocolError(BAD_MESSAGE, "resume.last_event_seq must be a non-negative integer")
            last_seq = raw_last_seq

            sess = self.sessions.get(sid)
            if sess is not None and sess.owner_principal != principal:
                raise ProtocolError(AUTH_FAILED, "Session resume denied for mismatched credentials")
            max_actions = data["capabilities"].get("max_actions", DEFAULT_MAX_ACTIONS)
            if sess is not None and sess.capabilities.get("max_actions", DEFAULT_MAX_ACTIONS) > max_actions:
                raise ProtocolError(UNSUPPORTED_CAPABILITY, "Resumed session requires a larger action limit")
            if sess is not None and await self._resume(ws, conn_id, sess, last_seq):
                return True, sess
            await self._send_raw(
                ws, {"type": "session.expired", "session_id": sid, "reason": "resume_window_expired"},
            )

        await self._send_raw(
            ws,
            build_welcome(
                conn_id,
                modes=self.registry.supported_modes(),
                temporal_frames=self.registry.max_temporal_frames(),
                heartbeat_ms=self.heartbeat_ms,
                actions=self.registry.supported_actions(),
                **self._welcome_caps(),
            ),
        )
        return True, None

    @staticmethod
    def _negotiate_caps(
        adapter: InferenceAdapter,
        requirements: dict[str, Any],
        client_actions: set[str] | None = None,
        client_max_actions: int = DEFAULT_MAX_ACTIONS,
    ) -> dict[str, Any]:
        caps = adapter.capabilities()
        require_action_capabilities({"action_schema": caps.action_schema, "coordinate_space": caps.coordinate_space})
        if type(caps.max_actions) is not int or not 1 <= caps.max_actions <= MAX_ACTIONS_LIMIT:
            raise ProtocolError(UNSUPPORTED_CAPABILITY, "Invalid adapter action count")
        actions = canonical_action_subset(getattr(caps, "actions", None))
        if client_actions is not None:
            actions = tuple(name for name in actions if name in client_actions)
        if not actions:
            raise ProtocolError(
                UNSUPPORTED_CAPABILITY,
                "No common action types between the client and the selected adapter",
            )
        raw_tf = requirements.get("temporal_frames", caps.temporal_frames)
        if isinstance(raw_tf, bool) or not isinstance(raw_tf, int):
            raise ProtocolError(BAD_MESSAGE, "requirements.temporal_frames must be an integer")
        return {
            "streaming_actions": bool(caps.streaming_actions and requirements.get("streaming_actions", True)),
            "temporal_frames": min(caps.temporal_frames, max(1, raw_tf)),
            "audio": bool(caps.audio and requirements.get("audio", False)),
            "max_fps": caps.max_fps,
            "max_frame_width": caps.max_frame_width,
            "coordinate_space": caps.coordinate_space,
            "action_schema": ACTIONS_SCHEMA_VERSION,
            "actions": list(actions),
            "max_actions": min(client_max_actions, caps.max_actions),
            "confidence": bool(getattr(caps, "confidence", False)),
            "mtp": bool(getattr(caps, "mtp", False)),
            "mtp_layers": int(getattr(caps, "mtp_layers", 0)),
        }

    def _welcome_caps(self) -> dict[str, Any]:
        caps_list = [adapter.capabilities() for adapter in self.registry.adapters]
        return {
            "max_actions": max((int(caps.max_actions) for caps in caps_list), default=3),
            "confidence": any(bool(caps.confidence) for caps in caps_list),
            "mtp": any(bool(getattr(caps, "mtp", False)) for caps in caps_list),
            "mtp_layers": max((int(getattr(caps, "mtp_layers", 0)) for caps in caps_list), default=0),
        }

    @staticmethod
    def _adapter_status(adapter: InferenceAdapter) -> dict[str, Any]:
        status_fn = getattr(adapter, "runtime_status", None)
        if callable(status_fn):
            try:
                status = status_fn()
                if isinstance(status, dict):
                    return status
            except Exception:  # noqa: BLE001
                pass
        caps = adapter.capabilities()
        return {
            "route": adapter.route,
            "model": dict(caps.model) if isinstance(caps.model, dict) else None,
            "readiness": {
                "state": "unverified",
                "checked": False,
                "detail": "Adapter did not report runtime status.",
                "checked_at": None,
            },
        }

    async def _handle_session_create(
        self,
        ws: web.WebSocketResponse,
        principal: str,
        data: dict[str, Any],
        *,
        client_platform: str | None = None,
        client_actions: set[str] | None = None,
        client_max_actions: int = DEFAULT_MAX_ACTIONS,
    ) -> GatewaySessionState:
        request_id = str(data.get("request_id") or f"r_{uuid.uuid4().hex[:8]}")
        mode = str(data.get("mode") or "step").strip().lower()
        if mode not in {"step", "realtime"}:
            raise ProtocolError(BAD_MESSAGE, f"Unsupported mode '{mode}'", request_id=request_id)
        task = str(data.get("task") or "").strip()
        instructions = str(data.get("instructions") or "")
        profile = str(data.get("profile") or "auto")
        requirements = data.get("requirements") if isinstance(data.get("requirements"), dict) else {}
        metadata = observation_metadata(data.get("metadata"))
        # Even adapters with a fixed output format must reject incompatible
        # declarations before opening a session or accepting media.
        try:
            if "action_schema" in requirements or "coordinate_space" in requirements:
                require_action_capabilities({
                    "action_schema": requirements.get("action_schema", ACTIONS_SCHEMA_VERSION),
                    "coordinate_space": requirements.get("coordinate_space", COORDINATE_SPACE),
                })
            if "model_profile" in metadata:
                model = validate_model_profile(metadata["model_profile"])
                client_max_actions = min(client_max_actions, model["max_actions"])
            # Adapters negotiate their session profile against metadata
            # client_capabilities. Populate it from the hello limits when the
            # client did not send explicit v2 capabilities, so an adapter that
            # supports more than the 3-action default (e.g. local Qwen4) does
            # not silently renegotiate back down to 3.
            if "client_capabilities" not in metadata and "model_profile" in metadata:
                metadata["client_capabilities"] = default_client_capabilities(max_actions=client_max_actions)
            if "client_capabilities" in metadata:
                client = validate_client_capabilities(metadata["client_capabilities"])
                client_max_actions = min(client_max_actions, client["max_actions"])
        except ProtocolError as exc:
            exc.request_id = request_id
            raise
        if client_platform and "client_platform" not in metadata:
            metadata["client_platform"] = client_platform
        live = profile == "continuous"
        if live:
            if (requirements.get("continuous") != CONTINUOUS_EXTENSION or mode != "realtime"
                    or task or requirements.get("vision") is not True
                    or type(requirements.get("audio")) is not bool):
                raise ProtocolError(UNSUPPORTED_CAPABILITY, "Expected an empty continuous.v1 realtime session",
                                    request_id=request_id)
        elif not task:
            raise ProtocolError(BAD_MESSAGE, "session.create requires non-empty 'task'", request_id=request_id)

        candidates = self.registry.resolve(mode=mode, profile=profile, requirements=requirements)
        if not candidates:
            raise ProtocolError(
                UNSUPPORTED_CAPABILITY,
                f"No registered adapter satisfies mode={mode!r}, profile={profile!r}, requirements={requirements}",
                request_id=request_id,
            )

        sid = f"s_{uuid.uuid4().hex[:10]}"
        primary = candidates[0]
        if "client_capabilities" not in metadata and primary.route == "qwen4":
            metadata["client_capabilities"] = default_client_capabilities(max_actions=client_max_actions)
        cfg = SessionConfig(
            session_id=sid,
            mode=mode,
            task=task,
            instructions=instructions,
            profile=profile,
            requirements=dict(requirements),
            metadata=dict(metadata),
        )
        try:
            negotiated_caps = self._negotiate_caps(primary, requirements, client_actions, client_max_actions)
        except ProtocolError as exc:
            if exc.request_id is None:
                exc.request_id = request_id
            raise
        if live:
            async def progress(values: dict[str, Any]) -> None:
                target = self.sessions.get(sid)
                if target is not None and not target.closed:
                    await target.emit_event({**values, "type": "media.progress"}, window_s=0)

            cfg.media = ContinuousInput(negotiated_caps["audio"], progress,
                                        temporal=negotiated_caps["temporal_frames"] >= 2)
            negotiated_caps.update(continuous=CONTINUOUS_EXTENSION, live_vision=True,
                                   incremental_audio=negotiated_caps["audio"])
        # Reclaim expired or idle slots before checking admission limits.
        await self._prune_expired_sessions()
        # Reserve on this event loop before the first await. Opening an
        # adapter can itself allocate GPU buffers or start a model process.
        if self.max_sessions is not None and self.active_sessions >= self.max_sessions:
            raise ProtocolError(RATE_LIMITED, "Gateway session limit reached. Try again later.",
                                retryable=True, request_id=request_id)
        self._opening_sessions += 1
        try:
            adapter_session = await primary.open(cfg)
        finally:
            self._opening_sessions -= 1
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
            owner_principal=principal,
            adapter_index=0,
            adapter_session=adapter_session,
            capabilities=negotiated_caps,
            client_actions=client_actions,
            client_max_actions=client_max_actions,
            live=cfg if live else None,
            ws=ws,
            on_overflow=self._on_overflow,
        )
        self.sessions[sid] = sess
        created_event: dict[str, Any] = {
            "type": "session.created",
            "request_id": request_id,
            "mode": mode,
            "coordinate_space": COORDINATE_SPACE,
            "action_schema": ACTIONS_SCHEMA_VERSION,
            "capabilities": negotiated_caps,
            "route": primary.route,
        }
        status = self._adapter_status(primary)
        if status.get("model") is not None:
            created_event["model"] = status["model"]
            created_event["readiness"] = status.get("readiness")
        await sess.emit_event(created_event, window_s=self.resume_window_s)
        return sess

    async def _handle_media(self, sess: GatewaySessionState, data: dict[str, Any]) -> None:
        cfg, adapter = sess.live, sess.adapter_session
        if cfg is None or cfg.media is None or adapter is None:
            raise ProtocolError(UNSUPPORTED_CAPABILITY, "Continuous input was not negotiated")
        media = cfg.media
        kind = data["type"]
        if kind == "goal.clear":
            if type(data.get("revision")) is not int or data["revision"] != media.revision:
                raise ProtocolError(BAD_MESSAGE, "Stale goal reset")
            if sess.active_turn_id:
                await self._cancel_active_turn(sess, sess.active_turn_id, "goal_cleared")
            media.clear()
            sess.history.clear()
            sess.pending_messages.clear()
            cfg.task = cfg.instructions = sess.task = sess.instructions = ""
            cfg.metadata.clear()
            await adapter.clear_goal()
        elif kind == "goal.set":
            cfg.task = sess.task = media.activate(data, sess.last_frame_seq or 0)
            cfg.instructions = sess.instructions = str(data.get("instructions") or "")
            cfg.metadata = observation_metadata(data.get("metadata"), vision_only=bool(sess.metadata.get("vision_only")))
        elif media.audio(data):
            await adapter.media_changed()
        sess.last_activity = time.monotonic()
        if kind != "media.append":
            await sess.emit_event({"type": "media.ack", "request_id": data.get("request_id"),
                                   "operation": kind, "revision": media.revision,
                                   "samples": media.samples}, window_s=0)

    async def _handle_turn_request(self, sess: GatewaySessionState, data: dict[str, Any]) -> None:
        turn_id = str(data.get("turn_id") or f"t_{uuid.uuid4().hex[:8]}")
        if sess.active_turn_task is not None and not sess.active_turn_task.done():
            raise ProtocolError(TURN_IN_PROGRESS, f"Turn '{sess.active_turn_id}' is already running", turn_id=turn_id)

        obs_seq = data.get("obs_seq")
        if isinstance(obs_seq, bool) or not isinstance(obs_seq, int):
            raise ProtocolError(BAD_MESSAGE, "turn.request requires integer obs_seq", turn_id=turn_id)
        raw_step = data.get("step", 1)
        if raw_step is None:
            step = 1
        elif isinstance(raw_step, bool) or not isinstance(raw_step, int) or raw_step < 1:
            raise ProtocolError(BAD_MESSAGE, "turn.request 'step' must be a positive integer", turn_id=turn_id)
        else:
            step = raw_step
        include_prev = bool(data.get("include_prev", True)) and sess.capabilities.get("temporal_frames", 1) >= 2

        current_frame, prev_frame = sess.snapshot_frames(obs_seq, include_prev)
        if sess.live and sess.live.media:
            media = sess.live.media
            media.require_goal(data, obs_seq)
            media.pending = None
            prev_frame = media.reference(current_frame) if include_prev else None

        raw_history = data.get("history")
        if raw_history is not None and not isinstance(raw_history, list):
            raise ProtocolError(BAD_MESSAGE, "turn.request 'history' must be a list", turn_id=turn_id)
        if isinstance(raw_history, list) and raw_history:
            merged_history = [item for item in raw_history[-18:] if isinstance(item, dict)]
        else:
            merged_history = list(sess.history[-18:])

        raw_user_messages = data.get("user_messages")
        if raw_user_messages is not None and not isinstance(raw_user_messages, list):
            raise ProtocolError(BAD_MESSAGE, "turn.request 'user_messages' must be a list", turn_id=turn_id)
        user_messages: list[str] = []
        seen_msgs: set[str] = set()
        for msg in list(raw_user_messages or []) + list(sess.pending_messages):
            s = str(msg).strip()
            if s and s not in seen_msgs:
                seen_msgs.add(s)
                user_messages.append(s)
        sess.pending_messages.clear()

        raw_memories = data.get("memories")
        if raw_memories is not None and not isinstance(raw_memories, list):
            raise ProtocolError(BAD_MESSAGE, "turn.request 'memories' must be a list", turn_id=turn_id)
        memories = [str(m) for m in (raw_memories or [])]
        metadata = observation_metadata(
            data.get("metadata"), turn=True,
            vision_only=bool(sess.metadata.get("vision_only") or (sess.live and sess.live.metadata.get("vision_only"))),
        )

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
        sess.active_turn_obs_seq = obs_seq
        sess.completed_turn_id = None
        sess.pinned_frames[obs_seq] = current_frame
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
        drawing = req.metadata.get("drawing") is True and req.metadata.get("read_only") is True
        drawing_actions = []
        try:
            while True:
                if sess.overloaded or req.turn_id in sess.cancel_reasons:
                    raise asyncio.CancelledError()
                adapter_sess = sess.adapter_session
                if adapter_sess is None:
                    raise ProtocolError(MODEL_UNAVAILABLE, "Adapter session is unavailable", turn_id=req.turn_id)

                turn_error: dict[str, Any] | None = None
                completed_payload: dict[str, Any] | None = None

                if drawing:
                    req.limit_drawing(sess.capabilities["max_actions"])
                async for ev in adapter_sess.infer(req):
                    if sess.overloaded or req.turn_id in sess.cancel_reasons:
                        raise asyncio.CancelledError()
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
                        if sess.live and emitted_actions and not drawing:
                            # Later proposals need a fresh post-action observation.
                            continue
                        validated_action = validate_v3_action(ev.data.get("action"))
                        if drawing:
                            drawing_actions.append(validated_action)
                            limit = drawing_action_limit(req.metadata, sess.capabilities["max_actions"])
                            if len(drawing_actions) > 1 and not drawing_sequence(drawing_actions, limit):
                                raise ProtocolError(INVALID_ACTION, "Invalid overlay group", turn_id=req.turn_id)
                        allowed_actions = sess.capabilities.get("actions")
                        if isinstance(allowed_actions, list) and validated_action["type"] not in allowed_actions:
                            raise ProtocolError(
                                UNSUPPORTED_ACTION,
                                f"Action type '{validated_action['type']}' is outside the negotiated "
                                "client/adapter capability set",
                                turn_id=req.turn_id,
                            )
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
                        if ev.data.get("confidence") is not None:
                            payload["confidence"] = ev.data["confidence"]
                        if ev.data.get("response_action_count") is not None:
                            payload["response_action_count"] = ev.data["response_action_count"]
                        if ev.data.get("streaming") is True:
                            payload["streaming"] = True
                        emitted_actions += 1
                        if sess.live and sess.live.media:
                            media = sess.live.media
                            if media.pending is None:
                                media.pending = {}
                            media.pending[req.turn_id, action_id] = req.frame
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

                if sess.overloaded or req.turn_id in sess.cancel_reasons:
                    raise asyncio.CancelledError()

                if turn_error is not None:
                    # Fallback boundary (§3.3): strictly before emitting ANY action and only on retryable errors.
                    if (
                        emitted_actions == 0
                        and not sess.live
                        and not sess.requirements.get("audio")
                        and bool(turn_error.get("retryable", False))
                        and sess.adapter_index + 1 < len(sess.candidates)
                    ):
                        sess.adapter_index += 1
                        next_adapter = sess.candidates[sess.adapter_index]
                        try:
                            new_caps = self._negotiate_caps(
                                next_adapter, sess.requirements, sess.client_actions, sess.client_max_actions
                            )
                        except ProtocolError as exc:
                            await sess.emit_event(
                                {"type": "turn.failed", "turn_id": req.turn_id, "error": exc.to_error_dict()},
                                window_s=self.resume_window_s,
                            )
                            return
                        try:
                            await adapter_sess.close()
                        except Exception:  # noqa: BLE001
                            pass
                        sess.adapter_session = None
                        new_adapter_sess: AdapterSession | None = None
                        try:
                            new_adapter_sess = await next_adapter.open(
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
                        except Exception as exc:  # noqa: BLE001
                            if new_adapter_sess is not None:
                                try:
                                    await new_adapter_sess.close()
                                except Exception:  # noqa: BLE001
                                    pass
                            await sess.emit_event(
                                {
                                    "type": "turn.failed",
                                    "turn_id": req.turn_id,
                                    "error": {
                                        "code": MODEL_UNAVAILABLE,
                                        "message": f"Fallback adapter open failed: {exc}",
                                        "retryable": False,
                                    },
                                },
                                window_s=self.resume_window_s,
                            )
                            return
                        sess.route = next_adapter.route
                        sess.capabilities = new_caps
                        sess.adapter_session = new_adapter_sess
                        await sess.emit_event(
                            {
                                "type": "route.changed",
                                "turn_id": req.turn_id,
                                "route": sess.route,
                                "capabilities": sess.capabilities,
                            },
                            window_s=self.resume_window_s,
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
                sess.completed_turn_id = req.turn_id
                return
        except asyncio.CancelledError:
            reason = sess.cancel_reasons.pop(req.turn_id, CANCELLED)
            if reason == "user_message":
                await sess.emit_event(
                    {"type": "interrupted", "turn_id": req.turn_id, "reason": reason},
                    window_s=self.resume_window_s,
                )
            await sess.emit_event(
                {"type": "turn.cancelled", "turn_id": req.turn_id, "reason": reason},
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
            sess.pinned_frames.pop(req.obs_seq, None)
            sess.cancel_reasons.pop(req.turn_id, None)
            if sess.active_turn_id == req.turn_id:
                sess.active_turn_id = None
                sess.active_turn_obs_seq = None
                sess.active_turn_task = None

    def _handle_action_result(self, sess: GatewaySessionState, data: dict[str, Any]) -> None:
        if sess.live and sess.live.media and not sess.live.media.receipt(data):
            return
        action_id = data.get("action_id")
        if not isinstance(action_id, str) or not action_id:
            raise ProtocolError(BAD_MESSAGE, "action.result requires non-empty action_id")
        raw_latency = data.get("latency_ms", 0.0)
        if raw_latency is None:
            latency_ms = 0.0
        elif isinstance(raw_latency, bool) or not isinstance(raw_latency, (int, float)) or not math.isfinite(float(raw_latency)):
            raise ProtocolError(BAD_MESSAGE, "action.result 'latency_ms' must be a finite number")
        else:
            latency_ms = float(raw_latency)
        entry = {
            "action_id": action_id,
            "turn_id": data.get("turn_id"),
            "ok": bool(data.get("ok", False)),
            "detail": str(data.get("detail") or ""),
            "latency_ms": latency_ms,
            "kind": "denied" if data.get("denied") or data.get("blocked") else "action",
        }
        sess.history.append(entry)
        if len(sess.history) > 18:
            sess.history = sess.history[-18:]
        sess.last_activity = time.monotonic()

    async def _notify_cancel(self, sess: GatewaySessionState, turn_id: str) -> None:
        if sess.adapter_session is not None and turn_id:
            try:
                await sess.adapter_session.cancel(turn_id)
            except Exception:  # noqa: BLE001
                pass

    async def _cancel_active_turn(self, sess: GatewaySessionState, turn_id: str, reason: str) -> None:
        if turn_id:
            sess.cancel_reasons[turn_id] = reason
        task = sess.active_turn_task
        if task is not None and not task.done():
            task.cancel()
        await self._notify_cancel(sess, turn_id)
        if task is not None and not task.done():
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        # Cancellation can win before _run_turn enters its try/finally.
        # Only the still-pending reason permits a second code path to report it.
        if turn_id and turn_id in sess.cancel_reasons:
            sess.cancel_reasons.pop(turn_id, None)
            if sess.active_turn_id == turn_id:
                if sess.active_turn_obs_seq is not None:
                    sess.pinned_frames.pop(sess.active_turn_obs_seq, None)
                    sess.active_turn_obs_seq = None
                sess.active_turn_id = None
                sess.active_turn_task = None
            await sess.emit_event(
                {"type": "turn.cancelled", "turn_id": turn_id, "reason": reason},
                window_s=self.resume_window_s,
            )

    async def _handle_turn_cancel(self, sess: GatewaySessionState, data: dict[str, Any]) -> None:
        turn_id = str(data.get("turn_id") or sess.active_turn_id or "")
        if not turn_id:
            return
        if turn_id != sess.active_turn_id:
            # A safety denial can arrive just after the adapter finished a
            # batch. Notify it once, without cancelling a later turn or
            # appending a second terminal event to the replay stream.
            if (not sess.live and sess.active_turn_id is None and sess.completed_turn_id == turn_id
                    and sess.adapter_session is not None):
                sess.completed_turn_id = None
                await self._notify_cancel(sess, turn_id)
            return
        reason = str(data.get("reason") or "user")
        await self._cancel_active_turn(sess, turn_id, reason)

    def _begin_close(self, sess: GatewaySessionState, *, notify: bool) -> asyncio.Task:
        # aiohttp can cancel the request handler as the peer disconnects.
        # Retire the session immediately but own its cleanup until the worker
        # and writer have released their resources and the slot can be reused.
        if sess.closing is not None:
            return sess.closing
        sess.closed = True
        expiry, sess.expiry_task = sess.expiry_task, None
        if expiry is not None and expiry is not asyncio.current_task():
            expiry.cancel()
        sess.closing = asyncio.create_task(self._release_session(sess, notify=notify),
                                           name=f"openskydive-gw-close-{sess.session_id}")
        return sess.closing

    async def _close_session(self, sess: GatewaySessionState, *, notify: bool) -> None:
        await asyncio.shield(self._begin_close(sess, notify=notify))

    async def _release_session(self, sess: GatewaySessionState, *, notify: bool) -> None:
        if sess.active_turn_task is not None and not sess.active_turn_task.done():
            if sess.active_turn_id:
                sess.cancel_reasons[sess.active_turn_id] = "session_closed"
            sess.active_turn_task.cancel()
            try:
                await sess.active_turn_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        if sess.adapter_session is not None:
            try:
                await sess.adapter_session.close()
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
            sess.adapter_session = None
        if sess.live and sess.live.media:
            sess.live.media.clear()
        sess.frames.clear()
        sess.history.clear()
        sess.pending_messages.clear()
        sess.audio_active = False
        if notify:
            await sess.emit_event({"type": "session.closed"}, window_s=self.resume_window_s)
        writer = sess.writer_task
        if writer is not None and not writer.done() and sess.out_queue is not None:
            try:
                if not sess.overloaded:
                    sess.out_queue.put_nowait(None)
            except asyncio.QueueFull:
                writer.cancel()
            else:
                try:
                    await asyncio.wait_for(asyncio.shield(writer), timeout=1.0)
                except (asyncio.TimeoutError, asyncio.CancelledError, Exception):  # noqa: BLE001
                    writer.cancel()
            if not writer.done():
                await asyncio.gather(writer, return_exceptions=True)
        sess.event_buffer.clear()
        sess.clear_out_queue()
        sess.ws = None
        self.sessions.pop(sess.session_id, None)


def mount_gateway(app: web.Application, gateway: GatewayServer) -> GatewayServer:
    """Attach the openskydive.gateway.v1 WS, STT & health endpoints to an aiohttp app."""

    active_audio_requests = 0

    def count_audio(handler):
        async def counted(request: web.Request) -> web.StreamResponse:
            nonlocal active_audio_requests
            if gateway._authenticate(request) is None:
                return web.json_response({"ok": False, "error": "Unauthorized"}, status=401)
            if gateway.max_audio_requests is not None and active_audio_requests >= gateway.max_audio_requests:
                return web.json_response({"ok": False, "error": "Speech recognition is busy. Try again later."},
                                         status=429)
            active_audio_requests += 1
            try:
                return await handler(request)
            finally:
                active_audio_requests -= 1

        return counted

    async def health(request: web.Request) -> web.Response:
        return web.json_response(
            {
                "ok": True,
                "version": __version__,
                "protocol": GATEWAY_SUBPROTOCOL,
                "modes": gateway.registry.supported_modes() if gateway.registry.adapters else [],
                "action_schema": ACTIONS_SCHEMA_VERSION,
                "actions": gateway.registry.supported_actions(),
                "active_sessions": gateway.active_sessions,
                "active_audio_requests": active_audio_requests,
                "live_vision": any(a.capabilities().live_vision for a in gateway.registry.adapters),
                "incremental_audio": any(
                    a.capabilities().live_vision and a.capabilities().incremental_audio
                    for a in gateway.registry.adapters
                ),
                "stt": gateway.stt.available,
                "stt_streaming": gateway.stt.supports_streaming,
                "stt_backend": gateway.stt.backend_name,
                "adapters": [
                    gateway._adapter_status(adapter)
                    for adapter in gateway.registry.adapters
                ],
            }
        )

    @count_audio
    async def audio_transcribe(request: web.Request) -> web.Response:
        try:
            audio_bytes, filename, content_type, language, model = await read_audio_upload(
                request,
                max_bytes=MAX_AUDIO_FILE_BYTES,
            )
        except AudioUploadError as exc:
            return web.json_response({"ok": False, "error": exc.message}, status=exc.status)

        result = await gateway.stt.transcribe(
            audio_bytes,
            filename=filename,
            content_type=content_type,
            language=language,
            model=model,
        )
        return web.json_response(result, status=200 if result.get("ok") else (result.get("status") or 502))

    @count_audio
    async def audio_stream(request: web.Request) -> web.StreamResponse:
        ws = web.WebSocketResponse(heartbeat=20.0, max_msg_size=2 * 1024 * 1024)
        await ws.prepare(request)
        if not gateway.stt.supports_streaming:
            await ws.send_json(
                {
                    "type": "unavailable",
                    "streaming_unavailable": True,
                    "backend": gateway.stt.backend_name,
                    "error": "Gateway streaming ASR is not enabled (install sherpa-onnx).",
                }
            )
            await ws.close()
            return ws

        language = str(request.query.get("language") or "").strip()
        try:
            asr_session = await asyncio.to_thread(gateway.stt.create_stream_session, language)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to initialize streaming ASR session: %s", exc)
            await ws.send_json(
                {
                    "type": "error",
                    "streaming_unavailable": True,
                    "error": f"Streaming ASR init failed ({type(exc).__name__}). Check local models.",
                }
            )
            await ws.close()
            return ws

        await ws.send_json(
            {
                "type": "ready",
                "backend": gateway.stt.backend_name,
                "sample_rate": AUDIO_SAMPLE_RATE,
            }
        )

        gateway.sockets.add(ws)
        try:
            async for msg in ws:
                if msg.type == WSMsgType.BINARY and msg.data:
                    if len(msg.data) % 2 or len(msg.data) > 2 * AUDIO_SAMPLE_RATE:
                        await ws.send_json({"type": "error", "error": "Expected at most one second of PCM16."})
                        break
                    events = await asyncio.to_thread(asr_session.feed_pcm16, bytes(msg.data))
                    for ev in events:
                        if not ws.closed:
                            await ws.send_json(ev)
                    if any(ev["type"] == "error" for ev in events):
                        break
                elif msg.type == WSMsgType.TEXT:
                    try:
                        payload = json.loads(msg.data)
                    except ValueError:
                        continue
                    if not isinstance(payload, dict):
                        continue
                    cmd = str(payload.get("type") or "").strip().lower()
                    if cmd == "flush":
                        events = await asyncio.to_thread(asr_session.flush)
                        for ev in events:
                            if not ws.closed:
                                await ws.send_json(ev)
                        if not ws.closed:
                            await ws.send_json({"type": "flushed"})
                    elif cmd == "reset":
                        await asyncio.to_thread(asr_session.reset)
                    elif cmd == "mode":
                        setter = getattr(asr_session, "set_agent_active", None)
                        if callable(setter):
                            setter(bool(payload.get("active", False)))
                    elif cmd == "ping":
                        await ws.send_json({"type": "pong", "ts": now_ms()})
                elif msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.warning("Streaming ASR failed (%s)", type(exc).__name__)
            if not ws.closed:
                await ws.send_json({"type": "error", "error": "Speech recognition failed. Repeat the command."})
        finally:
            gateway.sockets.discard(ws)
            if not ws.closed:
                await ws.close()
        return ws

    async def on_shutdown(_app: web.Application) -> None:
        await gateway.close_sockets()

    async def on_cleanup(_app: web.Application) -> None:
        await gateway.close_all()

    if gateway.registry.adapters:
        app.router.add_get(GATEWAY_WS_PATH, gateway.ws_handler)
    app.router.add_get("/gateway/v1/health", health)
    app.router.add_post("/gateway/v1/audio/transcriptions", audio_transcribe)
    app.router.add_get("/gateway/v1/audio/stream", audio_stream)
    app.on_shutdown.append(on_shutdown)
    app.on_cleanup.append(on_cleanup)
    return gateway


GATEWAY_APP_KEY = web.AppKey("gateway", GatewayServer)


def create_gateway_app(
    settings: Settings | None = None,
    *,
    registry: AdapterRegistry | None = None,
    auth_tokens: set[str] | None = None,
    resume_window_s: float = DEFAULT_RESUME_WINDOW_S,
    stt: GatewaySTT | None = None,
    max_sessions: int | None = None,
    max_audio_requests: int | None = None,
    max_sessions_per_connection: int | None = None,
    idle_timeout_s: float = 600.0,
) -> web.Application:
    """Create a standalone Inference Gateway aiohttp application."""
    cfg = settings or load_settings()
    reg = registry or build_default_registry(cfg)
    gateway = GatewayServer(
        reg,
        auth_tokens=auth_tokens,
        resume_window_s=resume_window_s,
        stt=stt,
        max_sessions=max_sessions,
        max_audio_requests=max_audio_requests,
        max_sessions_per_connection=max_sessions_per_connection,
        idle_timeout_s=idle_timeout_s,
    )

    @web.middleware
    async def gateway_origin_guard(request: web.Request, handler):
        if not gateway.auth_tokens and not _gateway_origin_ok(request):
            return web.json_response({"ok": False, "error": "Cross-origin request rejected"}, status=403)
        return await handler(request)

    app = web.Application(
        client_max_size=max(DEFAULT_MAX_MESSAGE_BYTES, MAX_AUDIO_FILE_BYTES + 1024 * 1024),
        middlewares=[gateway_origin_guard],
    )
    app[GATEWAY_APP_KEY] = gateway
    mount_gateway(app, gateway)
    return app
