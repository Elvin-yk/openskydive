"""Local TLive-Omni-9B (OpenSkydive v2 S2/S2b/S3) adapter for openskydive.gateway.v1.

Serves a 4-bit (or bf16) ``TaoLiveAIGC/TLive-Omni-9B`` together with the
OpenSkydive v2 post-training checkpoint (S2 SFT LoRA adapter, 3-layer MTP stack,
S3 calibrated confidence head + per-length calibrator) directly on a local GPU.

Each gateway turn builds the exact prompt used by the v2 training/eval bundle
(task + screen size + previous compact actions + ``Next action.``), runs one
greedy generation through :class:`training.train_omni_v2.ModelBundle`, and
streams the resulting ``actions.v3.1`` action (norm1000) back as an AdapterEvent.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import sys
import tempfile
import threading
from pathlib import Path
from typing import Any, AsyncIterator

from ..actions import Action
from ..drawing import (
    MAX_DRAWING_ACTIONS, drawing_sequence, drawing_action_limit, drawing_budget, drawing_history, drawing_instructions,
    drawing_note,
)
from ..providers.base import ActionEnvelopeError
from ..compact_v2 import encode_action_compact_v2
from ..protocol.client_v2 import (
    canonicalize_action_v2,
    default_client_capabilities,
    negotiate_profile,
    sanitize_model_action,
)
from ..protocol import (
    COORDINATE_SPACE,
    INVALID_ACTION,
    MODEL_UNAVAILABLE,
    TERMINAL_ACTION_TYPES,
    FramePacket,
    ProtocolError,
    action_pixel_to_v3,
    validate_v3_action,
)
from ..protocol.errors import (
    INVALID_CONFIDENCE,
    MALFORMED_OUTPUT,
    TOO_MANY_ACTIONS,
    UNSUPPORTED_PROFILE,
)
from .adapters import (
    AdapterCapabilities,
    AdapterEvent,
    AdapterSession,
    InferenceAdapter,
    SessionConfig,
    TurnRequest,
)

logger = logging.getLogger("openskydive.gateway.tlive_omni")


def _repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _history_to_compact(
    history: list[dict[str, Any]] | None,
    screen_size: tuple[int, int],
    *,
    max_items: int = 3,
) -> list[str]:
    """Convert gateway turn history items (pixel-space Action dicts) into v2 compact lines."""
    w, h = int(screen_size[0]), int(screen_size[1])
    out: list[str] = []
    for item in list(history or [])[-max_items:]:
        if not isinstance(item, dict):
            continue
        action = item.get("action")
        if isinstance(action, dict):
            try:
                pixel_action = Action(**{k: v for k, v in action.items() if k in Action.__dataclass_fields__})
                norm = action_pixel_to_v3(pixel_action, w, h)
                out.append(encode_action_compact_v2(norm))
                continue
            except Exception:  # noqa: BLE001
                pass
        desc = str(item.get("describe") or "").strip()
        if desc:
            out.append(desc)
    return out


def _history_feedback_note(history: list[dict[str, Any]] | None) -> str | None:
    """Return a concise objective feedback hint for the latest failed/unchanged turn."""
    if not history:
        return None
    last = history[-1]
    if not isinstance(last, dict):
        return None
    if last.get("ok") is False:
        reason = str(last.get("detail") or "rejected").strip()[:120]
        return f"Previous action failed ({reason}). Try a different action."
    if last.get("ok") is True and last.get("screen_changed") is False:
        action_type = (last.get("action") or {}).get("type") if isinstance(last.get("action"), dict) else None
        if action_type not in {"wait", "move", "annotate"}:
            if last.get("repeat_warning") is True:
                return (
                    "Previous repeated action produced no visible screen change. "
                    "Try a different target, double-click, scroll, or shortcut."
                )
            return "Previous action produced no visible screen change. Verify coordinates or try a different control."
    return None


class _TLiveRuntime:
    """Lazy-loaded TLive-Omni-9B + OpenSkydive v2 checkpoint bundle."""

    def __init__(
        self,
        *,
        model_id: str,
        checkpoint_dir: str | None = None,
        load_in_4bit: bool = True,
        dtype_name: str = "bf16",
        device: str = "cuda",
        image_max_pixels: int = 2359296,
        max_new_tokens: int = 96,
    ) -> None:
        self.model_id = str(model_id)
        self.checkpoint_dir = str(checkpoint_dir) if checkpoint_dir else None
        self.load_in_4bit = bool(load_in_4bit)
        self.dtype_name = str(dtype_name)
        self.device = str(device)
        self.image_max_pixels = int(image_max_pixels)
        self.max_new_tokens = int(max_new_tokens)
        self.bundle: Any = None
        self.calibrator: Any = None
        self._lock = threading.Lock()

    def _load_calibrator(self) -> None:
        if not self.checkpoint_dir:
            return
        cand = Path(self.checkpoint_dir) / "length_calibrator.json"
        if not cand.is_file():
            cand = Path(self.checkpoint_dir).parent / "s3_calibration" / "length_calibrator.json"
        if not cand.is_file():
            return
        try:
            from ..confidence import LengthCalibrator

            self.calibrator = LengthCalibrator.load(cand)
            logger.info("Loaded length calibrator from %s", cand)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load length calibrator %s: %s", cand, exc)

    def ensure_loaded(self) -> None:
        if self.bundle is not None:
            return
        with self._lock:
            if self.bundle is not None:
                return
            root = str(_repo_root())
            if root not in sys.path:
                sys.path.insert(0, root)
            from training.train_omni_v2 import load_v2_bundle

            logger.info(
                "Loading TLive-Omni bundle (model=%s, checkpoint=%s, 4bit=%s, max_pixels=%d)...",
                self.model_id,
                self.checkpoint_dir,
                self.load_in_4bit,
                self.image_max_pixels,
            )
            self.bundle = load_v2_bundle(
                self.model_id,
                output_format="compact",
                adapter=self.checkpoint_dir,
                dtype=self.dtype_name,
                load_in_4bit=self.load_in_4bit,
                trust_remote_code=True,
                image_max_pixels=self.image_max_pixels,
                device=self.device,
                _load_mtp=False,
            )
            # Loading with device_map="auto" leaves a large caching-allocator
            # reservation (bf16 materialization peak) on Windows WDDM; release
            # it so the 16 GB card has room for the forward activations.
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
            except Exception:  # noqa: BLE001
                pass
            self._load_calibrator()

    def generate(
        self,
        *,
        task: str,
        instructions: str,
        screen_size: tuple[int, int],
        frame_bytes: bytes,
        history_lines: list[str],
        user_messages: list[str] | None = None,
        os_platform: str | None = None,
        max_new_tokens: int | None = None,
    ) -> dict[str, Any]:
        self.ensure_loaded()
        assert self.bundle is not None
        task_text = str(task or "").strip()
        instructions_text = str(instructions or "").strip()
        if instructions_text:
            task_text = f"{task_text}\n{instructions_text}" if task_text else instructions_text
        for msg in list(user_messages or []):
            cleaned = str(msg or "").strip()
            if cleaned:
                task_text = f"{task_text}\nUser follow-up: {cleaned}" if task_text else cleaned
        if not task_text:
            task_text = "Continue the task from the screenshot."
        w, h = int(screen_size[0]), int(screen_size[1])
        with tempfile.TemporaryDirectory(prefix="tlive_turn_") as td:
            if os.name != "nt":
                try:
                    os.chmod(td, 0o700)
                except OSError:
                    pass
            image_path = Path(td) / "obs.jpg"
            image_path.write_bytes(frame_bytes)
            record: dict[str, Any] = {
                "task": task_text,
                "instruction": task_text,
                "image": str(image_path),
                "screen_size": [w, h],
                "history": list(history_lines),
                "target_kind": "single",
                "chunk_len": 1,
            }
            if os_platform:
                record["os"] = str(os_platform)
            with self._lock:
                res = self.bundle.generate(
                    record,
                    image_root=None,
                    max_new_tokens=int(max_new_tokens or self.max_new_tokens),
                )
        return res


class _TLiveOmniSession(AdapterSession):
    def __init__(self, cfg: SessionConfig, runtime: _TLiveRuntime) -> None:
        self.cfg = cfg
        self.runtime = runtime
        self._latest_frame: FramePacket | None = None
        self._active_cancels: dict[str, threading.Event] = {}
        self._v2_profile: dict[str, Any] | None = None
        metadata = cfg.metadata or {}
        if metadata.get("model_profile") is not None:
            caps = metadata.get("client_capabilities")
            self._v2_profile = negotiate_profile(
                metadata["model_profile"],
                default_client_capabilities() if caps is None else caps,
            )
            if self._v2_profile["format"] != "compact":
                raise ProtocolError(
                    UNSUPPORTED_PROFILE,
                    "TLive-Omni adapter emits compact model output only",
                )
            if self._v2_profile["coord_space"] != "norm1000":
                raise ProtocolError(
                    UNSUPPORTED_PROFILE,
                    "TLive-Omni adapter emits norm1000 model output only",
                )

    async def push_frame(self, frame: FramePacket) -> None:
        self._latest_frame = frame

    async def push_audio(self, pcm16: bytes) -> None:
        return None

    async def infer(self, req: TurnRequest) -> AsyncIterator[AdapterEvent]:
        frame = req.frame
        screen_w = int(getattr(frame, "screen_width", 0) or frame.width)
        screen_h = int(getattr(frame, "screen_height", 0) or frame.height)
        drawing = req.metadata.get("drawing") is True
        history_lines = (drawing_history(req.history, (screen_w, screen_h), None) if drawing
                         else _history_to_compact(req.history, (screen_w, screen_h)))
        cancel_ev = threading.Event()
        self._active_cancels[req.turn_id] = cancel_ev
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

        if drawing and self._v2_profile:
            req.limit_drawing(self._v2_profile["max_actions"])
        limit = drawing_budget(req.metadata, getattr(self.runtime, "max_new_tokens", 96), compact=True)

        def _worker() -> None:
            try:
                client_os = (
                    (req.metadata or {}).get("client_platform")
                    or (self.cfg.metadata or {}).get("client_platform")
                    or sys.platform
                )
                user_messages = list(req.user_messages or [])
                if not drawing and (req.metadata or {}).get("retry_envelope") is True:
                    user_messages.append(
                        "Previous output was invalid. Reply with one valid compact action only."
                    )
                if not drawing and (note := _history_feedback_note(req.history)):
                    user_messages.append(note)
                instructions = self.cfg.instructions
                if drawing:
                    instructions = drawing_instructions(instructions, compact=True) + "\n" + drawing_note(req.metadata)
                res = self.runtime.generate(
                    task=self.cfg.task,
                    instructions=instructions,
                    **({"max_new_tokens": limit} if drawing else {}),
                    screen_size=(screen_w, screen_h),
                    frame_bytes=frame.data,
                    history_lines=history_lines,
                    user_messages=user_messages,
                    os_platform=str(client_os) if client_os else None,
                )
                loop.call_soon_threadsafe(queue.put_nowait, ("done", res))
            except Exception as exc:  # noqa: BLE001
                loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))

        worker_task = asyncio.create_task(asyncio.to_thread(_worker))
        result: dict[str, Any] | None = None
        cancelled = False
        try:
            while True:
                kind, payload = await queue.get()
                if cancel_ev.is_set():
                    cancelled = True
                    raise asyncio.CancelledError()
                if kind == "error":
                    yield AdapterEvent(
                        "error",
                        {
                            "code": MODEL_UNAVAILABLE,
                            "message": f"TLive-Omni inference failed: {type(payload).__name__}: {payload}",
                            "retryable": False,
                        },
                    )
                    return
                if kind == "done":
                    result = payload
                    break
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            cancel_ev.set()
            if not cancelled:
                try:
                    await worker_task
                except Exception:  # noqa: BLE001
                    pass
            self._active_cancels.pop(req.turn_id, None)

        assert result is not None
        raw_text = str(result.get("text") or "")
        actions = list(result.get("actions") or [])
        parse_ok = bool(result.get("parse_ok"))
        confidence = result.get("raw_confidence")
        if confidence is not None:
            if (
                isinstance(confidence, bool)
                or not isinstance(confidence, (int, float))
                or not math.isfinite(float(confidence))
                or not 0.0 <= float(confidence) <= 100.0
            ):
                yield AdapterEvent(
                    "error",
                    {
                        "code": INVALID_CONFIDENCE,
                        "message": "TLive-Omni produced an invalid confidence scalar",
                        "retryable": False,
                    },
                )
                return
            confidence = float(confidence)
            if self.runtime.calibrator is not None:
                try:
                    # LengthCalibrator.calibrate() returns a [0, 1] joint probability;
                    # the protocol confidence scalar is 0..100 and describes the
                    # complete model response (len(actions) actions).
                    confidence = float(
                        self.runtime.calibrator.calibrate(confidence, max(1, len(actions)))
                    ) * 100.0
                except Exception:  # noqa: BLE001
                    pass
            if not math.isfinite(confidence) or not 0.0 <= confidence <= 100.0:
                yield AdapterEvent(
                    "error",
                    {
                        "code": INVALID_CONFIDENCE,
                        "message": "TLive-Omni confidence calibration returned an invalid scalar",
                        "retryable": False,
                    },
                )
                return
        output_tokens = len(result.get("token_ids") or [])
        if drawing and output_tokens >= limit:
            yield AdapterEvent("error", {
                "code": INVALID_ACTION, "message": str(ActionEnvelopeError("truncated")), "retryable": True,
            })
            return
        logger.info(
            "TLive-Omni step %d: parse_ok=%s actions=%d conf=%s out_tok=%d text=%r",
            req.step,
            parse_ok,
            len(actions),
            None if confidence is None else round(confidence, 1),
            output_tokens,
            "<drawing>" if drawing else raw_text[:160],
        )
        if not parse_ok or not actions:
            if drawing:
                yield AdapterEvent("error", ProtocolError(INVALID_ACTION, str(ActionEnvelopeError("syntax"))).to_error_dict())
                return
            yield AdapterEvent(
                "error",
                {
                    "code": INVALID_ACTION,
                    "message": f"TLive-Omni output did not parse: {result.get('parse_error') or raw_text[:160]}",
                    "retryable": True,
                },
            )
            return
        if (
            self._v2_profile is not None
            and confidence is not None
            and self._v2_profile.get("accept_confidence") is False
        ):
            yield AdapterEvent(
                "error",
                {
                    "code": MALFORMED_OUTPUT,
                    "message": "confidence was not accepted by the negotiated profile",
                    "retryable": False,
                },
            )
            return
        # Only complete groups of overlay marks may share a desktop observation.
        try:
            if self._v2_profile is not None:
                if len(actions) > self._v2_profile["max_actions"]:
                    raise ProtocolError(
                        TOO_MANY_ACTIONS,
                        f"TLive-Omni emitted {len(actions)} actions; negotiated max_actions is "
                        f"{self._v2_profile['max_actions']}",
                    )
                canonical = [
                    canonicalize_action_v2(
                        sanitize_model_action(action), self._v2_profile
                    )
                    for action in actions
                ]
            else:
                canonical = [
                    validate_v3_action(sanitize_model_action(action))
                    for action in actions
                ]
        except ProtocolError as exc:
            yield AdapterEvent("error", ActionEnvelopeError.drawing_error(exc) if drawing else exc.to_error_dict())
            return
        except Exception as exc:  # noqa: BLE001
            yield AdapterEvent(
                "error",
                {"code": INVALID_ACTION, "message": f"invalid action: {exc}", "retryable": True},
            )
            return
        if drawing and len(canonical) > 1 and not drawing_sequence(canonical, drawing_action_limit(req.metadata)):
            yield AdapterEvent("error", ProtocolError(INVALID_ACTION, "Invalid overlay group").to_error_dict())
            return
        proposed = canonical if drawing else canonical[:1]
        for i, norm_action in enumerate(proposed):
            event_data: dict[str, Any] = {
                "action": norm_action,
                "thought": str(result.get("thought") or "") if i == 0 else "",
                "message": "",
                "response_action_count": len(canonical),
            }
            if i == 0 and confidence is not None:
                event_data["confidence"] = confidence
            yield AdapterEvent("action", event_data)
        yield AdapterEvent(
            "usage",
            {"input_tokens": 0, "output_tokens": output_tokens, "total_tokens": output_tokens},
        )
        finish_reason = proposed[-1]["type"] if proposed[-1]["type"] in TERMINAL_ACTION_TYPES else "actions"
        yield AdapterEvent("turn_completed", {"finish_reason": finish_reason, "action_count": len(proposed)})

    async def cancel(self, turn_id: str) -> None:
        ev = self._active_cancels.get(turn_id)
        if ev is not None:
            ev.set()

    async def close(self) -> None:
        for ev in list(self._active_cancels.values()):
            ev.set()
        self._active_cancels.clear()


class TLiveOmniAdapter(InferenceAdapter):
    """Serves a local TLive-Omni-9B OpenSkydive v2 checkpoint over openskydive.gateway.v1."""

    def __init__(
        self,
        *,
        model_id: str = "TaoLiveAIGC/TLive-Omni-9B",
        checkpoint_dir: str | None = None,
        load_in_4bit: bool = True,
        dtype_name: str = "bf16",
        device: str = "cuda",
        image_max_pixels: int = 2359296,
        max_new_tokens: int = 96,
        route: str = "tlive-omni-4bit",
        profiles: tuple[str, ...] = ("auto", "local", "realtime", "low-latency"),
        priority: int = 10,
    ) -> None:
        self.route = route
        self.profiles = profiles
        self.priority = priority
        self._runtime = _TLiveRuntime(
            model_id=model_id,
            checkpoint_dir=checkpoint_dir,
            load_in_4bit=load_in_4bit,
            dtype_name=dtype_name,
            device=device,
            image_max_pixels=image_max_pixels,
            max_new_tokens=max_new_tokens,
        )
        self._caps = AdapterCapabilities(
            vision=True,
            streaming_actions=True,
            temporal_frames=1,
            audio=False,
            # The gateway continuously buffers live frames; each model turn still
            # uses the pinned observation from turn.request. Speech is transcribed
            # separately (gateway/stream ASR), so incremental audio stays disabled.
            live_vision=True,
            incremental_audio=False,
            coordinate_space=COORDINATE_SPACE,
            max_fps=4,
            max_actions=MAX_DRAWING_ACTIONS,
            max_frame_width=1920 if int(image_max_pixels) >= 1920 * 1080 else 1280,
            modes=("step", "realtime"),
            confidence=True,
            mtp=False,
            mtp_layers=0,
        )

    def preload(self) -> None:
        self._runtime.ensure_loaded()

    def capabilities(self) -> AdapterCapabilities:
        return self._caps

    async def open(self, cfg: SessionConfig) -> AdapterSession:
        return _TLiveOmniSession(cfg, self._runtime)
