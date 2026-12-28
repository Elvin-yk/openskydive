"""Independent perception for an authorized, non-resumable gateway session."""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from ..backends.base import Runtime
from ..backends.windows_display import DisplayUnavailable
from ..config import Settings
from ..protocol import now_ms
from ..routing import ConnectionPlan
from .gateway_client import GatewayClient, GatewayConnectionError
from .turns import GatewayTurns


class ContinuousTurns(GatewayTurns):
    """Keep capture and model progress alive without owning a second action loop."""

    def __init__(self, client: GatewayClient, settings: Settings, plan: ConnectionPlan) -> None:
        super().__init__(client, settings, plan)
        self.listening = self.speaking = self.bound = self.closing = False
        self.capture_paused = False
        self.failure = ""
        self.failure_code = ""
        self.created: dict[str, Any] = {}

    async def start(
        self, runtime: Runtime, suspended: Callable[[], bool], failed: Callable[[str], None],
        *, listening: bool,
    ) -> None:
        self.listening = listening
        self.created = await super().open("", instructions="", transcript=False, has_audio=False, metadata={})
        if self.closing:
            # Stop may have won while connect() was still awaiting hello.
            await self.client.close()
            raise GatewayConnectionError("Media activation was cancelled")
        self._pump = asyncio.create_task(self._capture(runtime, suspended, failed), name="continuous-frames")

    def check(self) -> None:
        problem = getattr(self, "failure", "") or self.client.media_error
        if problem or self.closing or not self.client.connected or not self.client.session_id:
            raise GatewayConnectionError(problem or "Continuous media session is closed")

    async def bind_goal(
        self, task: str, *, spoken: bool, instructions: str, metadata: dict[str, Any],
    ) -> dict:
        self.check()
        if self.bound or self.speaking:
            raise GatewayConnectionError("Finish or interrupt the current instruction first")
        await self.client.set_goal(task, instructions=instructions, metadata=metadata, spoken=spoken)
        self.bound = True
        self.executed.clear()
        return self.created

    async def interrupt_turn(self, turn_id: str | None = None) -> None:
        """Cancel only the in-flight turn without clearing the active goal/session."""
        if self.client.connected and turn_id:
            await self.client.cancel_turn(turn_id, reason="speech_onset")

    async def steer_goal(self, text: str) -> None:
        """Send steering guidance into the active session without calling goal.clear."""
        self.check()
        if self.bound and text.strip():
            await self.client.send_user_message(text.strip())

    async def finish_goal(self) -> None:
        if self.bound and not self.closing and self.client.connected:
            await self.client.media_control("goal.clear")
        self.bound = False
        self.executed.clear()

    async def _capture(
        self, runtime: Runtime, suspended: Callable[[], bool], failed: Callable[[str], None],
    ) -> None:
        interval = 1 / max(1, min(self.settings.fps, self.created["capabilities"].get("max_fps") or 4))
        previous = None
        heartbeat = 0.0
        try:
            while not self.closing:
                self.check()
                start = time.monotonic()
                if not self.frame_lock.locked() and not self.capture_paused and not suspended():
                    async with self.frame_lock:
                        size = runtime.size
                        image = await runtime.capture()
                        if self.closing:
                            return
                        if not self.capture_paused and not suspended() and size == runtime.size:
                            thumbnail = image.resize((128, 80)).tobytes()
                            if previous != thumbnail or start >= heartbeat:
                                await asyncio.wait_for(self.client.send_frame(
                                    image, screen_size=size, capture_ts_ms=max(now_ms(), self.last_action_ms + 1),
                                    telemetry={"stream": True, "capture_mono_ms": int(start * 1000)},
                                ), timeout=3)
                                previous, heartbeat = thumbnail, start + 1
                await asyncio.sleep(max(0, start + interval - time.monotonic()))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if not self.closing:
                if isinstance(exc, DisplayUnavailable):
                    self.failure_code, self.failure = exc.code, exc.message
                else:
                    self.failure = f"Continuous perception stopped ({type(exc).__name__}). Reopen the session."
                failed(self.failure)

    def revoke(self) -> None:
        """Stop accepting media synchronously, before any transport cleanup."""
        self.closing = True
        self.listening = self.speaking = False

    async def close(self) -> None:
        self.revoke()
        await super().close()
        await self.client.close()
