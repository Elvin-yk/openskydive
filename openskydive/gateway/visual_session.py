"""Bounded, frame-pinned visual sessions for local and HTTP inference workers."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from abc import abstractmethod
from collections import OrderedDict
from contextlib import suppress
from typing import Any, AsyncIterator, Generic, Protocol, TypeVar

from ..protocol import (
    MODEL_UNAVAILABLE, STALE_OBSERVATION, FramePacket, ProtocolError, norm1000_to_pixel, validate_norm1000_action,
)
from .adapters import AdapterEvent, AdapterSession, SessionConfig, TurnRequest
from .qwen_policy import Decision

logger = logging.getLogger(__name__)


class Observation(Protocol):
    thumbnail: bytes


Block = TypeVar("Block", bound=Observation)


def _key(frame: FramePacket) -> bytes:
    return hashlib.blake2b(frame.data, digest_size=20).digest()


def _scene_changed(old: Observation, new: FramePacket, action: dict[str, Any]) -> bool:
    """Discard stale pointer or typing decisions. Never substitute newer pixels."""
    from PIL import Image, ImageChops

    a = Image.frombytes("RGB", (96, 60), old.thumbnail)
    b = new.to_pil().resize(a.size, Image.Resampling.BILINEAR)
    diff = ImageChops.difference(a, b).convert("L")
    if sum(diff.histogram()[20:]) > a.width * a.height * .12:
        return True
    if action["type"] in {"click", "annotate"}:
        x = norm1000_to_pixel(action["x"], a.width)
        y = norm1000_to_pixel(action["y"], a.height)
        local = diff.crop((max(0, x - 3), max(0, y - 3), min(a.width, x + 4), min(a.height, y + 4)))
        return sum(local.histogram()[20:]) > local.width * local.height * .20
    return False


class VisualSession(AdapterSession, Generic[Block]):
    # A cancelled Python thread cannot interrupt a CUDA forward. An HTTP
    # worker can disconnect a speculative request in favor of a pinned turn.
    interruptible_prefetch = False

    def __init__(self, cfg: SessionConfig):
        self.cfg = cfg
        self.frames: OrderedDict[bytes, Block] = OrderedDict()
        self._pending: tuple[bytes, FramePacket] | None = None
        self._latest: tuple[bytes, FramePacket] | None = None
        self._worker: asyncio.Task | None = None
        self._encoding: bytes | None = None
        self._turn: str | None = None
        self._closed = False
        self._corrections: tuple[str, ...] = ()
        self._previous = b""
        self._blocked: frozenset[str] = frozenset()
        self.stats = dict(encoded=0, hits=0, coalesced=0, turns=0)

    async def push_audio(self, pcm16: bytes) -> None:
        # No native audio capability is advertised. Speech is transcribed separately.
        return None

    async def push_frame(self, frame: FramePacket) -> None:
        if self._closed or self.cfg.mode != "realtime":
            return
        if frame.session_id != self.cfg.session_id or (self._latest and frame.frame_seq <= self._latest[1].frame_seq):
            return
        key = _key(frame)
        self._latest = (key, frame)
        if self._pending is not None and self._pending[0] != key:
            self.stats["coalesced"] += 1
        self._pending = None if key in self.frames or key == self._encoding else (key, frame)
        self._schedule()

    def _schedule(self) -> None:
        if not self._closed and self._pending and self._worker is None and self._turn is None:
            self._worker = asyncio.create_task(self._prepare(), name="visual-prefetch")

    @abstractmethod
    async def prepare(self, frame: FramePacket, *, speculative: bool) -> Block:
        """Prepare one observation. Speculative requests must never return actions."""

    @abstractmethod
    async def decide(self, block: Block, req: TurnRequest) -> Decision:
        """Propose one action for the exact requested observation."""

    async def report_vision(self, frame: FramePacket, **details: int) -> None:
        if not self._closed and self.cfg.media:
            await self.cfg.media.report({"stage": "vision", "frame_seq": frame.frame_seq, "samples": 0,
                                         "coalesced": self.stats["coalesced"], **details})

    async def _encode(self, key: bytes, frame: FramePacket, *, speculative: bool = False) -> Block:
        block = await self.prepare(frame, speculative=speculative)
        if not self._closed:
            self.stats["encoded"] += 1
            self.frames[key] = block
            while len(self.frames) > 2:
                self.frames.popitem(last=False)
        return block

    async def _prepare(self) -> None:
        try:
            if not self._closed and self._pending and self._turn is None:
                key, frame = self._pending
                self._pending = None
                self._encoding = key
                if key not in self.frames:
                    await self._encode(key, frame, speculative=True)
        except Exception as exc:  # The foreground request can retry a speculative failure.
            logger.debug("Vision prefetch unavailable (%s)", type(exc).__name__)
        finally:
            self._worker = None
            self._encoding = None
            self._schedule()

    async def _observation(self, frame: FramePacket) -> Block:
        key = _key(frame)
        if self._pending and self._pending[0] == key:
            self._pending = None
        if self._encoding == key and self._worker is not None:
            await asyncio.shield(self._worker)
        elif self.interruptible_prefetch and self._encoding is not None and self._worker is not None:
            worker = self._worker
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        if key in self.frames:
            self.stats["hits"] += 1
            self.frames.move_to_end(key)
            return self.frames[key]
        return await self._encode(key, frame)

    async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
        if self._closed or self._turn is not None:
            raise RuntimeError("The visual session is closed or already inferring")
        if req.session_id != self.cfg.session_id or req.frame.session_id != req.session_id or req.frame.frame_seq != req.obs_seq:
            raise ValueError("Requested observation does not match the session and frame")
        self._turn = req.turn_id
        self._corrections = (self._corrections + tuple(req.user_messages))[-3:]
        start = time.perf_counter()
        try:
            block = await self._observation(req.frame)
            ready = time.perf_counter()
            if self._turn != req.turn_id or self._closed:
                return
            result = await self.decide(block, req)
            if self._turn != req.turn_id or self._closed:
                return
            action = validate_norm1000_action(result.action)
            if self._latest and self._latest[1].frame_seq > req.obs_seq:
                key, recent = self._latest
                different_size = (recent.screen_width, recent.screen_height) != (
                    req.frame.screen_width, req.frame.screen_height,
                )
                stale = different_size or (
                    action["type"] in {"click", "type", "annotate"} and key != _key(req.frame)
                    and await asyncio.to_thread(_scene_changed, block, recent, action)
                )
                if self._turn != req.turn_id or self._closed:
                    return
                if stale:
                    error = ProtocolError(STALE_OBSERVATION, "Screen changed before dispatch", retryable=False)
                    yield AdapterEvent("error", error.to_error_dict())
                    return
            self._previous = block.thumbnail
            self._blocked = result.blocked
            self.stats["turns"] += 1
            logger.debug(
                "Visual turn encode_wait=%.1fms decision=%.1fms tokens=%d",
                (ready - start) * 1000, (time.perf_counter() - ready) * 1000, result.input_tokens,
            )
            yield AdapterEvent("action", {"action": action})
            yield AdapterEvent("usage", {
                "input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
                "total_tokens": result.input_tokens + result.output_tokens,
            })
            finish = action["type"] if action["type"] in {"done", "ask"} else "actions"
            yield AdapterEvent("turn_completed", {"finish_reason": finish, "action_count": 1})
        except ProtocolError as exc:
            if not self._closed and self._turn == req.turn_id:
                yield AdapterEvent("error", exc.to_error_dict())
        except Exception as exc:
            if self._closed or self._turn != req.turn_id:
                return
            logger.warning("Visual inference failed (%s)", type(exc).__name__)
            error = ProtocolError(
                MODEL_UNAVAILABLE,
                f"Local visual inference failed ({type(exc).__name__}). Check gateway model, dependencies and memory.",
                retryable=False,
            )
            yield AdapterEvent("error", error.to_error_dict())
        finally:
            if self._turn == req.turn_id:
                self._turn = None
            self._schedule()

    async def cancel(self, turn_id: str) -> None:
        if self._turn == turn_id:
            self._turn = None

    async def clear_goal(self) -> None:
        self._turn = None
        self._previous = b""
        self._corrections = ()
        self._blocked = frozenset()

    async def close(self) -> None:
        self._closed = True
        self._latest = None
        self._turn = None
        self._pending = None
        if self._worker and not self._worker.done():
            self._worker.cancel()
            with suppress(asyncio.CancelledError):
                await self._worker
        self.frames.clear()
        self._previous = b""
        self._corrections = ()
