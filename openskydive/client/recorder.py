"""Opt-in local trajectory recorder for dataset feedback (off by default).

When explicitly enabled by the user, writes each executed step as canonical
``openskydive.actions.v3.1`` (norm1000) records alongside the captured JPEG frame
under ``~/.openskydive/recordings/<session_id>/``.
"""

from __future__ import annotations

import json
import re
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..config import default_home, write_private_file
from ..drawing import DRAWING_GUIDE, drawing_history, drawing_note
from ..protocol import ACTIONS_SCHEMA_VERSION, COORDINATE_SPACE
from .evidence import ActionEvidence

if TYPE_CHECKING:
    from .turns import Turn

_SAFE_ID_RE = re.compile(r"[^a-zA-Z0-9_.-]+")


def _safe_session_id(session_id: str) -> str:
    cleaned = _SAFE_ID_RE.sub("_", str(session_id or "")).strip("._")
    return cleaned or f"session_{int(time.time())}"


def recordings_root() -> Path:
    return default_home() / "recordings"


class TrajectoryRecorder:
    """Writes canonical IR trajectories when opt-in recording is enabled."""

    def __init__(
        self,
        session_id: str,
        *,
        task: str,
        mode: str,
        screen_size: tuple[int, int],
        root: Path | None = None,
        source: str = "text",
    ) -> None:
        self.session_id = _safe_session_id(session_id)
        self.root = (root or recordings_root()) / self.session_id
        self.root.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.frames_dir = self.root / "frames"
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.root / "meta.json"
        self.jsonl_path = self.root / "trajectory.jsonl"
        self.evidence = ActionEvidence(source)
        self.evidence_path = self.root / "evidence.json"
        self.started_at_ms = int(time.time() * 1000)
        self.step_count = 0
        self._revoked = threading.Event()
        self._writer = threading.Lock()
        self._finished = False
        self._meta: dict[str, Any] = {
            "session_id": session_id,
            "task": task,
            "mode": mode,
            "screen_size": list(screen_size),
            "coordinate_space": COORDINATE_SPACE,
            "action_schema": ACTIONS_SCHEMA_VERSION,
            "started_at_ms": self.started_at_ms,
            "steps": 0,
            "status": "recording",
        }
        self._write_meta()

    def _write_meta(self) -> None:
        self.meta_path.write_text(json.dumps(self._meta, indent=2, ensure_ascii=False), encoding="utf-8")

    def revoke(self) -> None:
        """Stop accepting queued writes without waiting on a worker thread."""
        self._revoked.set()

    def save_frame(self, frame_seq: int, jpeg_bytes: bytes) -> str | None:
        with self._writer:
            if self._revoked.is_set() or self._finished:
                return None
            rel = f"frames/frame_{frame_seq:05d}.jpg"
            (self.root / rel).write_bytes(jpeg_bytes)
            return rel

    def record_drawing_turn(
        self, turn: Turn, *, planner: str, provider: str, model: str, spoken: bool, outcome: str, interrupted: bool,
    ) -> None:
        """Link a model request to its proposal and the separate per-step receipts.

        Never serialize the context directly. It can contain private system
        instructions, memories, screen metadata and unrelated desktop history.
        """
        ctx = turn.context
        if not ctx.drawing:
            return
        gateway = planner in {"continuous", "step", "realtime"}
        codec = "gateway_norm1000" if gateway else ctx.coordinate_source or "direct"
        meta = ctx.metadata
        proposal = turn.drawing_proposal or []
        if any(a.get("type") not in ("annotate", "ink", "ask", "done") for a in proposal):
            proposal = []
        entry = {
            "frame_seq": turn.obs_seq, "first_step": ctx.step, "revision": turn.revision,
            "task": ctx.task, "corrections": ctx.corrections, "spoken": spoken,
            "planner": planner, "provider": provider, "codec": codec,
            "model": model if re.fullmatch(r"[a-zA-Z0-9_.-]{1,128}", model) else None,
            "screen_size": list(ctx.screen_size), "pixel_frame": None if gateway else list(ctx.pixel_frame),
            "coordinate_space": COORDINATE_SPACE, "action_schema": ACTIONS_SCHEMA_VERSION,
            "history": drawing_history(ctx.history, ctx.screen_size, None),
            "drawing_marks": meta.get("drawing_marks", 0), "drawing_targets": meta.get("drawing_targets"),
            "instructions": DRAWING_GUIDE,
            "observation": drawing_note(meta, tool_capacity=ctx.draw_limit if codec == "draw_pixel" else None),
            "proposal": proposal, "outcome": outcome, "interrupted": interrupted,
            "rejection": meta.get("rejection"), "retry": meta.get("retry_envelope") is True,
        }
        if turn.drawing_rejection_details:
            entry["rejection_details"] = turn.drawing_rejection_details
        with self._writer:
            if self._revoked.is_set() or self._finished:
                return
            with (self.root / "drawing_turns.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def record_step(
        self,
        *,
        step: int,
        frame_seq: int | None,
        frame_rel: str | None,
        prev_frame_rel: str | None,
        action_norm1000: dict[str, Any],
        thought: str = "",
        message: str = "",
        ok: bool = True,
        detail: str = "",
        latency_ms: float = 0.0,
        safety: dict[str, Any] | None = None,
        interrupted: bool = False,
    ) -> None:
        entry: dict[str, Any] = {
            "ts_ms": int(time.time() * 1000),
            "session_id": self.session_id,
            "step": step,
            "frame_seq": frame_seq,
            "image": frame_rel,
            "prev_image": prev_frame_rel,
            "coordinate_space": COORDINATE_SPACE,
            "thought": thought,
            "message": message,
            "action": action_norm1000,
            "result": {"ok": bool(ok), "detail": detail, "latency_ms": round(float(latency_ms), 2)},
            "interrupted": bool(interrupted),
        }
        if safety:
            entry["safety"] = safety
        with self._writer:
            if self._revoked.is_set() or self._finished:
                return
            with self.jsonl_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self.step_count += 1
            self._meta["steps"] = self.step_count
            self._write_meta()

    def finish(self, status: str) -> Path:
        with self._writer:
            if not self._finished:
                self._finished = True
                self._meta["status"] = "revoked" if self._revoked.is_set() else status
                self._meta["ended_at_ms"] = int(time.time() * 1000)
                self._meta["steps"] = self.step_count
                try:
                    if not self._revoked.is_set():
                        report = self.evidence.report(status)
                        write_private_file(self.evidence_path, json.dumps(report, indent=2).encode("utf-8"))
                        self._meta["evidence"] = self.evidence_path.name
                finally:
                    self._write_meta()
            return self.root


def list_recordings(root: Path | None = None, limit: int = 30) -> list[dict[str, Any]]:
    base = root or recordings_root()
    if not base.exists():
        return []
    items: list[dict[str, Any]] = []
    for meta_file in base.glob("*/meta.json"):
        try:
            data = json.loads(meta_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data["path"] = str(meta_file.parent)
                items.append(data)
        except (OSError, ValueError):
            continue
    items.sort(key=lambda x: int(x.get("started_at_ms") or 0), reverse=True)
    return items[:limit]
