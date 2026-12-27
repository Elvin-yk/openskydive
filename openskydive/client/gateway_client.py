"""openskydive.gateway.v1 — Client-side WebSocket transport.

The client never holds model provider API keys, base URLs, or model names.
It connects exclusively to a single gateway URL (``/gateway/v1/ws``) using the
``openskydive.gateway.v1`` subprotocol and Bearer authentication.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import uuid
from contextlib import contextmanager
from typing import Any, AsyncIterator, Callable, Iterator
from urllib.parse import urlsplit

import aiohttp
from PIL import Image

from ..config import gateway_health_url, normalize_gateway_url
from ..websocket import handshake_error, websocket_session
from ..protocol.client_v2 import MAX_ACTIONS_LIMIT
from ..protocol.gateway_v1 import CONTINUOUS_EXTENSION, MAX_SPEECH_SAMPLES, require_action_capabilities
from ..protocol import (
    ALL_ERROR_CODES,
    DEFAULT_JPEG_QUALITY,
    DEFAULT_MAX_MESSAGE_BYTES,
    DEFAULT_MAX_WIDTH,
    GATEWAY_SUBPROTOCOL,
    RATE_LIMITED,
    ProtocolError,
    audio_end_message,
    audio_start_message,
    build_action_result,
    build_hello,
    build_session_create,
    build_turn_request,
    encode_frame_message,
    now_ms,
)

logger = logging.getLogger("openskydive.client.gateway")


class GatewayConnectionError(RuntimeError):
    """Raised when the gateway connection or handshake fails."""

    def __init__(self, message: str, *, code: str = "connection_failed") -> None:
        super().__init__(message)
        self.code = code


class GatewayClient:
    """Async client for ``openskydive.gateway.v1``."""

    @classmethod
    def continuous(
        cls,
        gateway_url: str,
        *,
        token: str = "",
        supported_action_types: list[str] | None = None,
        max_width: int | None = None,
    ) -> GatewayClient:
        return cls.desktop(
            gateway_url, profile="continuous", token=token,
            supported_action_types=supported_action_types, max_width=max_width,
        )

    @classmethod
    def desktop(
        cls,
        gateway_url: str,
        *,
        profile: str,
        token: str = "",
        supported_action_types: list[str] | None = None,
        max_width: int | None = None,
    ) -> GatewayClient:
        """The gateway must advertise the larger budget before any wide image is sent.

        ``max_width`` is an explicit client preference (e.g. Qwen4 720p=1280
        or 1080p=1920). It never bypasses the session's advertised
        ``max_frame_width``: ``send_frame`` still takes the minimum.
        """
        client = cls(gateway_url, token=token, supported_action_types=supported_action_types)
        if max_width is not None and max_width > 0:
            client.max_width = int(max_width)
        elif profile in {"step", "continuous", "qwen4"} and client.loopback:
            client.max_width = 1920
        return client

    @property
    def loopback(self) -> bool:
        """Identify the immediate destination of this client's frames."""
        return urlsplit(self.gateway_url).hostname in {"localhost", "127.0.0.1", "::1"}

    def __init__(
        self,
        gateway_url: str,
        *,
        token: str = "",
        client_name: str = "openskydive-desktop",
        max_width: int = DEFAULT_MAX_WIDTH,
        jpeg_quality: int = DEFAULT_JPEG_QUALITY,
        supported_action_types: list[str] | None = None,
    ) -> None:
        self.gateway_url = normalize_gateway_url(gateway_url)
        self.token = token.strip()
        self.client_name = client_name
        self.max_width = max_width
        self.jpeg_quality = jpeg_quality
        self.supported_action_types = (
            list(supported_action_types) if supported_action_types is not None else None
        )

        self._http: aiohttp.ClientSession | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._reader_task: asyncio.Task | None = None
        self._events: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue(maxsize=1024)
        self._send_lock = asyncio.Lock()

        self.connection_id: str | None = None
        self.welcome_capabilities: dict[str, Any] = {}
        self.limits: dict[str, Any] = {}
        self.session_id: str | None = None
        self.session_capabilities: dict[str, Any] = {}
        self.route: str | None = None
        self.frame_seq: int = 0
        self.last_event_seq: int = 0
        self.connected: bool = False
        self._session_lost = False
        self._overflow = False
        self._withdraw: Callable[[], None] | None = None
        self._audio_started: bool = False
        self.media_events: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=8)
        self.media_error = ""
        self.goal_revision = 0
        self._media_waiters: dict[str, asyncio.Future] = {}
        self._media_closed = asyncio.Event()
        self._utterance = self._samples = 0
        self._has_signal = False

    def _invalidate_session(self) -> None:
        self._session_lost = True
        withdraw, self._withdraw = self._withdraw, None
        if withdraw is not None:
            withdraw()

    @contextmanager
    def guard_proposal(self, withdraw: Callable[[], None]) -> Iterator[None]:
        """Retire one pending proposal synchronously when its reader disconnects."""
        if self._withdraw is not None:
            raise GatewayConnectionError("Another gateway proposal is already pending")
        self._withdraw = withdraw
        try:
            if not self.connected or self._session_lost or not self.session_id:
                self._invalidate_session()
            yield
        finally:
            self._withdraw = None

    def _forget_session(self) -> None:
        self.session_id = None
        self.session_capabilities = {}
        self.route = None
        self.last_event_seq = self.frame_seq = self.goal_revision = 0
        self._audio_started = self._has_signal = False
        self._utterance = self._samples = 0
        self.media_events = asyncio.Queue(maxsize=8)

    async def connect(self, *, resume_session_id: str | None = None, last_event_seq: int = 0) -> dict[str, Any]:
        if not self.gateway_url:
            raise GatewayConnectionError("gateway_url is empty")
        if self._overflow and resume_session_id:
            raise GatewayConnectionError("Cannot replay an incomplete event stream", code=RATE_LIMITED)
        await self._close_transport()
        self._events = asyncio.Queue(maxsize=1024)
        self._overflow = False

        headers: dict[str, str] = {}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"

        timeout = aiohttp.ClientTimeout(total=None, sock_connect=15)
        self._http = websocket_session(timeout=timeout)
        try:
            self._ws = await self._http.ws_connect(
                self.gateway_url,
                headers=headers,
                protocols=(GATEWAY_SUBPROTOCOL,),
                max_msg_size=DEFAULT_MAX_MESSAGE_BYTES,
                heartbeat=15.0,
            )

            resume = (
                {"session_id": resume_session_id, "last_event_seq": int(last_event_seq)}
                if resume_session_id
                else None
            )
            hello = build_hello(
                client_name=self.client_name,
                max_width=self.max_width,
                resume=resume,
                actions=self.supported_action_types,
                max_actions=MAX_ACTIONS_LIMIT,
            )
            await self._send_json(hello)

            welcome: dict[str, Any] | None = None
            expired = False
            for _ in range(4):
                raw = await self._ws.receive(timeout=15.0)
                if raw.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.ERROR):
                    raise GatewayConnectionError("Gateway closed connection during handshake")
                if raw.type != aiohttp.WSMsgType.TEXT:
                    continue
                msg = json.loads(raw.data)
                mtype = msg.get("type")
                if mtype == "error":
                    err = msg.get("error") or {}
                    code = err.get("code") if isinstance(err, dict) else None
                    if not isinstance(code, str) or code not in ALL_ERROR_CODES:
                        code = "connection_failed"
                    raise GatewayConnectionError(f"Gateway handshake rejected ({code}).", code=code)
                if mtype == "session.expired":
                    expired = True
                    continue
                if mtype in {"welcome", "welcome.resume"}:
                    welcome = msg
                    break

            if welcome is None:
                raise GatewayConnectionError("Did not receive welcome from gateway")

            try:
                require_action_capabilities(welcome.get("capabilities"))
            except ProtocolError as exc:
                raise GatewayConnectionError(str(exc), code=exc.code) from exc
            if welcome["type"] == "welcome.resume":
                if expired or not resume_session_id or welcome.get("session_id") != resume_session_id:
                    raise GatewayConnectionError("Gateway resumed a different session")
                if resume_session_id != self.session_id:
                    self._forget_session()
                self.session_id = resume_session_id
                self.last_event_seq = int(last_event_seq)
            else:
                self._forget_session()
                expired = expired or bool(resume_session_id)
            self.connection_id = welcome.get("connection_id")
            self.welcome_capabilities = dict(welcome.get("capabilities") or {})
            self.limits = dict(welcome.get("limits") or {})
            self.connected = True
            self._session_lost = False
            self._audio_started = False
            if expired:
                welcome["session_expired"] = True
            self._reader_task = asyncio.create_task(self._read_loop(), name="openskydive-gateway-client-reader")
            return welcome
        except (GatewayConnectionError, asyncio.CancelledError):
            await self._close_transport()
            raise
        except Exception as exc:  # noqa: BLE001
            await self._close_transport()
            raise GatewayConnectionError(handshake_error(exc)) from None

    async def reconnect_and_resume(self) -> dict[str, Any]:
        """Reconnect using the 60-second event_seq replay window."""
        return await self.connect(resume_session_id=self.session_id, last_event_seq=self.last_event_seq)

    async def _read_loop(self) -> None:
        assert self._ws is not None
        try:
            async for msg in self._ws:
                if msg.type == aiohttp.WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except ValueError:
                        continue
                    if isinstance(data, dict):
                        error = data.get("error")
                        overloaded = (data.get("type") == "error" and isinstance(error, dict)
                                      and error.get("code") == RATE_LIMITED)
                        if (self.session_id and data.get("session_id") == self.session_id
                                and (overloaded or data.get("type") in ("session.closed", "session.expired"))):
                            self._invalidate_session()
                        if data.get("type") == "route.changed" and data.get("session_id") == self.session_id:
                            require_action_capabilities(data.get("capabilities"))
                        if self._receive_media(data):
                            continue
                        await self._push_event(data)
                elif msg.type == aiohttp.WSMsgType.BINARY:
                    await self._push_event({"type": "audio.chunk", "data": msg.data})
                elif msg.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break
                if self._overflow:
                    break
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            await self._push_event({"type": "transport.closed", "error": str(exc)})
        finally:
            self.connected = False
            self._invalidate_session()
            self._media_closed.set()
            self._fail_media("Gateway disconnected")
            await self._push_event(None)
            if self._overflow and self._ws is not None and not self._ws.closed:
                await self._ws.close()

    def _fail_media(self, message: str) -> None:
        if self.session_capabilities.get("continuous") and self.session_id:
            self.media_error = message
            self._invalidate_session()
        for waiter in self._media_waiters.values():
            if not waiter.done():
                waiter.set_exception(GatewayConnectionError(message))

    def _receive_media(self, event: dict[str, Any]) -> bool:
        kind = event.get("type")
        if not self.session_capabilities.get("continuous") or not self.session_id:
            return False
        if kind == "error" and event.get("session_id") in (None, self.session_id):
            self._fail_media((event.get("error") or {}).get("message") or "Media session error")
        if event.get("session_id") != self.session_id:
            return False
        if kind == "session.closed":
            self._media_closed.set()
            self._fail_media("Media session closed")
        if kind == "route.changed":
            self._fail_media("Continuous sessions cannot switch routes")
        if kind == "media.ack":
            waiter = self._media_waiters.get(event.get("request_id"))
            if waiter is not None and not waiter.done():
                waiter.set_result(event)
            return True
        if kind == "media.progress":
            if event.get("failed"):
                self._fail_media("Continuous model input failed")
            if self.media_events.full():
                self.media_events.get_nowait()
            self.media_events.put_nowait(event)
            return True
        return False

    async def _push_event(self, item: dict[str, Any] | None) -> None:
        if self._overflow:
            return
        try:
            self._events.put_nowait(item)
        except asyncio.QueueFull:
            # Dropping even one cancellation could expose a queued proposal.
            # Surface a single terminal error, never a partial replay.
            self._overflow = True
            self.connected = False
            self._invalidate_session()
            detail = "Gateway event queue full. Check the target before retrying."
            self._fail_media(detail)
            while not self._events.empty():
                self._events.get_nowait()
            self._events.put_nowait(ProtocolError(RATE_LIMITED, detail).to_payload())

    def _require_binding(self, ws: aiohttp.ClientWebSocketResponse | None, session_id: str | None) -> None:
        if ws is not self._ws or session_id != self.session_id:
            raise GatewayConnectionError("Gateway session changed during transmission")

    async def _send_json(self, payload: dict[str, Any]) -> None:
        expected_ws, expected_id = self._ws, self.session_id
        async with self._send_lock:
            self._require_binding(expected_ws, expected_id)
            ws = self._ws
            if ws is None or ws.closed:
                raise GatewayConnectionError("Gateway WebSocket is not connected")
            await ws.send_str(json.dumps(payload, ensure_ascii=False))

    async def next_event(self, timeout: float | None = None) -> dict[str, Any] | None:
        # A reconnect replaces the reader queue. Unread entries must be replayed.
        queue = self._events
        if self._overflow and queue.empty():
            return None
        event = await queue.get() if timeout is None else await asyncio.wait_for(queue.get(), timeout=timeout)
        if queue is not self._events:
            return None
        if self._overflow and event and event.get("type") != "error":
            return None
        if event and self.session_id and event.get("session_id") == self.session_id:
            seq = event.get("event_seq")
            if type(seq) is int and seq > self.last_event_seq:
                self.last_event_seq = seq
        return event

    async def iter_events(self) -> AsyncIterator[dict[str, Any]]:
        while True:
            ev = await self.next_event()
            if ev is None:
                break
            yield ev

    async def create_session(
        self,
        *,
        task: str,
        mode: str = "step",
        instructions: str = "",
        profile: str = "auto",
        temporal_frames: int = 2,
        streaming_actions: bool = True,
        audio: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        req_id = f"r_{uuid.uuid4().hex[:8]}"
        msg = build_session_create(
            request_id=req_id,
            task=task,
            mode=mode,
            instructions=instructions,
            profile=profile,
            temporal_frames=temporal_frames,
            streaming_actions=streaming_actions,
            audio=audio,
            metadata=metadata,
        )
        await self._send_json(msg)

        deadline = time.monotonic() + 15.0
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise asyncio.TimeoutError("Timed out waiting for session.created")
            ev = await self.next_event(timeout=remaining)
            if ev is None:
                raise GatewayConnectionError("Gateway disconnected while creating session")
            etype = ev.get("type")
            if etype == "session.created" and ev.get("request_id") == req_id:
                require_action_capabilities(ev)
                require_action_capabilities(ev.get("capabilities"))
                self.session_id = str(ev["session_id"])
                self._session_lost = False
                seq = ev.get("event_seq")
                self.last_event_seq = seq if type(seq) is int and seq > 0 else 0
                self.session_capabilities = dict(ev.get("capabilities") or {})
                self.route = ev.get("route")
                self.frame_seq = 0
                self.media_error = ""
                self._media_closed.clear()
                self.goal_revision = self._utterance = self._samples = 0
                self.media_events = asyncio.Queue(maxsize=8)
                if profile == "continuous" and (
                    self.session_capabilities.get("continuous") != CONTINUOUS_EXTENSION
                    or self.session_capabilities.get("live_vision") is not True
                    or self.session_capabilities.get("audio") is not audio
                    or (audio and self.session_capabilities.get("incremental_audio") is not True)
                ):
                    await self.close_session()
                    raise GatewayConnectionError("Gateway did not negotiate continuous media")
                return ev
            if etype == "error":
                ev_req_id = ev.get("request_id")
                ev_sid = ev.get("session_id")
                if (ev_req_id is not None and ev_req_id != req_id) or (ev_sid and ev_req_id is None):
                    continue
                err = ev.get("error") or {}
                raise ProtocolError(
                    str(err.get("code") or "internal"),
                    str(err.get("message") or "session.create failed"),
                    retryable=bool(err.get("retryable", False)),
                    request_id=req_id,
                )

    async def media_control(self, kind: str, **fields: Any) -> None:
        if (not self.session_id or self.session_capabilities.get("continuous") != CONTINUOUS_EXTENSION
                or self.media_error):
            raise GatewayConnectionError(self.media_error or "Continuous input was not negotiated")
        if kind == "goal.clear":
            fields["revision"] = self.goal_revision
        request = uuid.uuid4().hex
        waiter = self._media_waiters[request] = asyncio.get_running_loop().create_future()
        try:
            await self._send_json({"type": kind, "session_id": self.session_id, "request_id": request, **fields})
            ack = await asyncio.wait_for(waiter, timeout=5)
            if ack.get("operation") != kind:
                raise GatewayConnectionError("Unexpected media acknowledgement")
            if kind in {"goal.set", "goal.clear"} and ack.get("revision") != fields["revision"]:
                raise GatewayConnectionError("Goal acknowledgement mismatch")
            if kind == "goal.clear":
                self._samples = 0
                self._audio_started = False
            if kind == "media.end" and ack.get("samples") != self._samples:
                raise GatewayConnectionError("Audio acknowledgement mismatch")
        except (asyncio.TimeoutError, GatewayConnectionError):
            self.media_error = self.media_error or "Media synchronization failed"
            raise GatewayConnectionError(self.media_error) from None
        finally:
            self._media_waiters.pop(request, None)

    async def set_goal(self, text: str, *, instructions: str = "", metadata: dict[str, Any] | None = None,
                       spoken: bool = False) -> None:
        self.goal_revision += 1
        await self.media_control("goal.set", text=text, instructions=instructions, metadata=metadata or {},
                                 revision=self.goal_revision, **({"utterance": self._utterance} if spoken else {}))

    async def begin_speech(self, capture_ms: int) -> None:
        if not self.session_capabilities.get("incremental_audio"):
            raise GatewayConnectionError("Streaming PCM is disabled on this session")
        self._utterance += 1
        self._samples = 0
        self._has_signal = False
        await self.media_control("media.begin", utterance=self._utterance, capture_ms=capture_ms)
        self._audio_started = True

    async def send_frame(
        self,
        image: Image.Image,
        *,
        screen_size: tuple[int, int],
        capture_ts_ms: int | None = None,
        prev_frame_seq: int | None = None,
        telemetry: dict[str, Any] | None = None,
        preserve_color: bool = False,
    ) -> tuple[int, int, bytes]:
        if not self.session_id:
            raise GatewayConnectionError("No active gateway session")
        ts_ms = int(capture_ts_ms if capture_ts_ms is not None else now_ms())
        advertised = int(self.session_capabilities.get("max_frame_width") or DEFAULT_MAX_WIDTH)
        if advertised <= 0:
            raise GatewayConnectionError("Invalid negotiated frame width")
        max_w = min(self.max_width, advertised) if self.max_width > 0 else advertised
        expected_ws, expected_id = self._ws, self.session_id
        # Encode off-loop first, then assign monotonic frame_seq and transmit atomically under _send_lock.
        msg, raw_jpeg = await asyncio.to_thread(
            encode_frame_message,
            image,
            session_id=expected_id,
            frame_seq=0,
            screen_size=screen_size,
            capture_ts_ms=ts_ms,
            max_width=max_w,
            quality=self.jpeg_quality,
            preserve_color=preserve_color,
            prev_frame_seq=None,
            telemetry=telemetry,
        )
        async with self._send_lock:
            self._require_binding(expected_ws, expected_id)
            ws = self._ws
            if ws is None or ws.closed:
                raise GatewayConnectionError("Gateway WebSocket is not connected")
            self.frame_seq += 1
            seq = self.frame_seq
            msg["frame_seq"] = seq
            if prev_frame_seq is not None and prev_frame_seq < seq:
                msg["prev_frame_seq"] = int(prev_frame_seq)
            await ws.send_str(json.dumps(msg, ensure_ascii=False))
        return seq, ts_ms, raw_jpeg

    async def request_turn(
        self,
        *,
        obs_seq: int,
        step: int,
        turn_id: str | None = None,
        include_prev: bool = True,
        history: list[dict[str, Any]] | None = None,
        user_messages: list[str] | None = None,
        memories: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> str:
        if not self.session_id:
            raise GatewayConnectionError("No active gateway session")
        tid = turn_id or f"t_{step}_{uuid.uuid4().hex[:6]}"
        msg = build_turn_request(
            session_id=self.session_id,
            turn_id=tid,
            obs_seq=obs_seq,
            step=step,
            include_prev=include_prev,
            history=history,
            user_messages=user_messages,
            memories=memories,
            metadata=metadata,
        )
        if self.session_capabilities.get("continuous"):
            msg["revision"] = self.goal_revision
        await self._send_json(msg)
        return tid

    async def send_action_result(
        self,
        *,
        turn_id: str,
        action_id: str,
        ok: bool,
        detail: str,
        latency_ms: float = 0.0,
        denied: bool = False,
        blocked: bool = False,
    ) -> None:
        if not self.session_id:
            return
        payload = build_action_result(
            session_id=self.session_id,
            turn_id=turn_id,
            action_id=action_id,
            ok=ok,
            detail=detail,
            latency_ms=latency_ms,
            denied=denied,
            blocked=blocked,
        )
        if self.session_capabilities.get("continuous"):
            payload["revision"] = self.goal_revision
        await self._send_json(payload)

    async def cancel_turn(self, turn_id: str, reason: str = "user") -> None:
        if not self.session_id or not self.connected:
            return
        await self._send_json(
            {
                "type": "turn.cancel",
                "session_id": self.session_id,
                "turn_id": turn_id,
                "reason": reason,
            }
        )

    async def send_user_message(self, text: str) -> None:
        if not self.session_id or not self.connected:
            return
        msg = {"type": "user.message", "session_id": self.session_id, "text": text}
        if self.session_capabilities.get("continuous"):
            msg["revision"] = self.goal_revision
        await self._send_json(msg)

    async def send_audio(self, pcm16: bytes) -> None:
        expected_ws, expected_id = self._ws, self.session_id
        if self.session_capabilities.get("continuous"):
            async with self._send_lock:
                self._require_binding(expected_ws, expected_id)
                if (not self._audio_started or not pcm16 or len(pcm16) % 2 or len(pcm16) > 32000
                        or self._samples + len(pcm16) // 2 > MAX_SPEECH_SAMPLES or self.media_error):
                    self.media_error = self.media_error or "Incomplete, out-of-order or excessive speech"
                    raise GatewayConnectionError(self.media_error)
                ws = self._ws
                if ws is None or ws.closed or not self.connected:
                    raise GatewayConnectionError("Gateway WebSocket is not connected")
                msg = {"type": "media.append", "session_id": self.session_id,
                       "utterance": self._utterance, "offset": self._samples,
                       "pcm": base64.b64encode(pcm16).decode("ascii")}
                await ws.send_str(json.dumps(msg, ensure_ascii=False))
                self._samples += len(pcm16) // 2
                self._has_signal = self._has_signal or any(pcm16)
            return
        if not self.session_id or not pcm16 or len(pcm16) % 2 != 0:
            return
        if not self.session_capabilities.get("audio"):
            return
        async with self._send_lock:
            ws = self._ws
            self._require_binding(expected_ws, expected_id)
            if ws is None or ws.closed or not self.connected:
                return
            if not self._audio_started:
                await ws.send_str(json.dumps(audio_start_message(self.session_id), ensure_ascii=False))
                self._require_binding(expected_ws, expected_id)
                self._audio_started = True
            await ws.send_bytes(pcm16)

    async def end_audio(self) -> None:
        if self.session_capabilities.get("continuous"):
            async with self._send_lock:
                if not self._audio_started:
                    raise GatewayConnectionError("No active speech")
                self._audio_started = False
                if not self._has_signal:
                    self.media_error = "The microphone input was silent. Check the microphone and try again."
                    raise GatewayConnectionError(self.media_error)
                utterance, offset = self._utterance, self._samples
            await self.media_control("media.end", utterance=utterance, offset=offset)
            return
        expected_ws, expected_id = self._ws, self.session_id
        async with self._send_lock:
            self._require_binding(expected_ws, expected_id)
            if not self.session_id or not self._audio_started:
                return
            self._audio_started = False
            ws = self._ws
            if ws is not None and not ws.closed and self.connected:
                await ws.send_str(json.dumps(audio_end_message(self.session_id), ensure_ascii=False))

    async def ping(self) -> None:
        if self.connected:
            await self._send_json({"type": "ping", "ts_ms": now_ms()})

    async def close_session(self) -> None:
        if self.session_id and self.connected:
            try:
                await self._send_json({"type": "session.close", "session_id": self.session_id})
                if self.session_capabilities.get("continuous"):
                    # Acknowledge media eviction before dropping the transport.
                    await asyncio.wait_for(self._media_closed.wait(), timeout=1)
            except Exception:  # noqa: BLE001
                pass
        self.session_id = None
        self._audio_started = False

    async def _close_transport(self) -> None:
        self.connected = False
        self._audio_started = False
        # Let aiohttp release its pending receive and exchange close frames.
        # Cancelling receive first marks a healthy socket as an abnormal close.
        if self._ws is not None and not self._ws.closed:
            try:
                await asyncio.wait_for(self._ws.close(), timeout=1)
            except Exception:  # A dead peer must not hold media shutdown open.
                pass
        if self._reader_task is not None and not self._reader_task.done():
            self._reader_task.cancel()
            try:
                await self._reader_task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self._reader_task = None
        self._ws = None
        if self._http is not None and not self._http.closed:
            try:
                await self._http.close()
            except Exception:  # noqa: BLE001
                pass
        self._http = None

    async def close(self) -> None:
        await self.close_session()
        await self._close_transport()


async def probe_gateway(
    gateway_url: str,
    *,
    token: str = "",
    timeout_s: float = 8.0,
    continuous_audio: bool | None = None,
    profile: str | None = None,
    probe_step_session: bool = False,
) -> dict[str, Any]:
    """Check the handshake. Optionally negotiate an empty session without sending media.

    ``continuous_audio`` negotiates an empty live session (existing behavior).
    ``probe_step_session`` opens and immediately closes an empty step session
    to read adapter-specific capabilities and model identity/readiness without
    sending a frame, task text or audio.
    """
    ws_url = normalize_gateway_url(gateway_url)
    if not ws_url:
        return {
            "ok": False,
            "latency_ms": 0,
            "gateway_url": "",
            "modes": [],
            "error": "Gateway URL is empty.",
        }
    health_url = gateway_health_url(ws_url)
    t0 = time.monotonic()
    version = ""
    modes: list[str] = []
    active_sessions = 0
    health_ok = False
    health_caps: dict[str, Any] = {}
    adapters: list[Any] | None = None

    timeout = aiohttp.ClientTimeout(total=timeout_s, sock_connect=min(5.0, timeout_s))
    try:
        async with aiohttp.ClientSession(timeout=timeout) as http:
            if health_url:
                try:
                    async with http.get(health_url, allow_redirects=False) as resp:
                        if resp.status == 200:
                            data = await resp.json(content_type=None)
                            if isinstance(data, dict) and data.get("ok"):
                                health_ok = True
                                version = str(data.get("version") or "")
                                raw_modes = data.get("modes")
                                if isinstance(raw_modes, list):
                                    modes = [str(m) for m in raw_modes]
                                active_sessions = int(data.get("active_sessions") or 0)
                                # Additive public capability fields. Future
                                # adapters can advertise CrossLink/native audio
                                # or their output format here; missing fields
                                # stay absent so clients fail closed.
                                for key in (
                                    "live_vision", "incremental_audio", "audio", "stt",
                                    "stt_streaming", "stt_backend", "max_frame_width",
                                    "crosslink", "native_audio", "format", "compact_v2", "thought",
                                ):
                                    if key in data:
                                        health_caps[key] = data[key]
                                raw_adapters = data.get("adapters")
                                if isinstance(raw_adapters, list):
                                    adapters = raw_adapters
                except Exception:  # noqa: BLE001
                    pass
    except Exception:  # noqa: BLE001
        pass

    client = GatewayClient(ws_url, token=token, client_name="openskydive-probe")
    route = model = readiness = None
    try:
        welcome = await asyncio.wait_for(client.connect(), timeout=timeout_s)
        caps = welcome.get("capabilities") if isinstance(welcome, dict) else {}
        caps = {**health_caps, **(caps if isinstance(caps, dict) else {})}
        if continuous_audio is not None:
            created = await asyncio.wait_for(client.create_session(
                task="", profile=profile or "continuous", mode="realtime", audio=continuous_audio,
            ), timeout=timeout_s)
            caps = {**caps, **created["capabilities"]}
            route, model, readiness = created.get("route"), created.get("model"), created.get("readiness")
        elif probe_step_session:
            created = await asyncio.wait_for(client.create_session(
                task="Capability probe", profile=profile or "step", mode="step", audio=False,
            ), timeout=timeout_s)
            caps = {**caps, **created["capabilities"]}
            route, model, readiness = created.get("route"), created.get("model"), created.get("readiness")
            await client.close_session()
        latency_ms = int(round((time.monotonic() - t0) * 1000))
        if isinstance(caps, dict) and isinstance(caps.get("modes"), list) and not modes:
            modes = [str(m) for m in caps["modes"]]
        result: dict[str, Any] = {
            "ok": True,
            "latency_ms": latency_ms,
            "gateway_url": ws_url,
            "health_url": health_url,
            "health_ok": health_ok,
            "version": version,
            "modes": modes,
            "active_sessions": active_sessions,
            "capabilities": caps if isinstance(caps, dict) else {},
        }
        if route is not None:
            result["route"] = route
        if model is not None:
            result["model"] = model
        if readiness is not None:
            result["readiness"] = readiness
        if adapters is not None:
            result["adapters"] = adapters
        return result
    except (GatewayConnectionError, ProtocolError) as exc:
        latency_ms = int(round((time.monotonic() - t0) * 1000))
        return {
            "ok": False,
            "latency_ms": latency_ms,
            "gateway_url": ws_url,
            "health_url": health_url,
            "health_ok": health_ok,
            "version": version,
            "modes": modes,
            "code": exc.code,
            "error": str(exc),
            **({"adapters": adapters} if adapters is not None else {}),
        }
    except asyncio.TimeoutError:
        latency_ms = int(round((time.monotonic() - t0) * 1000))
        return {
            "ok": False,
            "latency_ms": latency_ms,
            "gateway_url": ws_url,
            "health_url": health_url,
            "health_ok": health_ok,
            "modes": modes,
            "code": "timeout",
            "error": f"Gateway connection timed out after {int(timeout_s)}s.",
            **({"adapters": adapters} if adapters is not None else {}),
        }
    finally:
        await client.close()
