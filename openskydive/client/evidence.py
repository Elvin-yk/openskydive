"""Redacted local links between proposals, inputs, observations and user corrections."""

from __future__ import annotations

from typing import Any

from ..actions import Action
from ..protocol.actions_v3 import ACTIONS_SCHEMA_VERSION, CANONICAL_ACTION_SET, COORDINATE_SPACE, action_pixel_to_v3
from ..protocol.errors import ProtocolError

EVIDENCE_SCHEMA = "openskydive.recording.evidence.v1"
_VERDICTS = ("matched", "mismatch", "unknown")


def _geometry(action: dict[str, Any] | None) -> dict[str, Any] | None:
    """Only canonical kinds and bounded coordinates. Never retain text or keys."""
    if not isinstance(action, dict):
        return None
    kind = action.get("type")
    if not isinstance(kind, str) or kind not in CANONICAL_ACTION_SET:
        return None
    result: dict[str, Any] = {"type": kind}
    if kind not in ("click", "double_click", "middle_click", "right_click", "move", "drag",
                    "annotate", "mouse_down", "mouse_up", "scroll", "inspect", "ink_move", "ink_down", "ink_up"):
        return result
    for key in ("x", "y", "to_x", "to_y"):
        value = action.get(key)
        if type(value) is int and 0 <= value <= 1000:
            result[key] = value
    return result


def _stage(code: object) -> str:
    if code in ("focus", "focus_guard", "foreground_changed", "editor_timeout", "dictation_target",
                "settings_in_front", "document_changed", "window_changed", "entry_focus", "entry_focus_changed"):
        return "focus"
    if code in ("speech_incomplete", "speech_ambiguous", "speech_fragment", "speech_target",
                "dictation_incomplete", "dictation_ambiguous", "dictation_destination"):
        return "transcription"
    if code in ("control_changed", "target_changed", "control_unverified", "stale_observation", "client_obscured",
                "control_state_target", "control_conflict", "dictation_mismatch", "display_unavailable",
                "capture_unavailable", "capture_failed", "capture_moving"):
        return "target"
    if code in ("entry_mismatch", "document_range_mismatch", "input_uncertain", "click_uncertain",
                "control_state_mismatch", "control_state_unknown", "native_input_uncertain", "no_progress",
                "input_release_failed"):
        return "execution"
    if code in ("dictation_declined", "edit_declined", "action_declined"):
        return "confirmation"
    if code in ("held_input_conflict", "protected_screen", "safety_blocked"):
        return "safety"
    if code in ("model_unavailable", "unauthorized", "timeout", "rate_limited", "unsupported_capability", "gateway_lost"):
        return "service"
    if code in ("invalid_action", "step_abstained", "unverified_result", "premature_done", "guide_repeated",
                "guide_only", "read_only_task",
                "control_scope", "selection_scope", "repeated_click"):
        return "decision"
    return "unknown"


class ActionEvidence:
    """Owned by one recorder. Update on the controller loop, persist only after detaching."""

    def __init__(self, source: str):
        self.source = source if source in ("text", "voice") else "other"
        self.rows: list[dict[str, Any]] = []
        self.changes: list[dict[str, Any]] = []
        self.failure = "unknown"
        self.revision = 0
        self._pending: dict[str, Any] | None = None

    def proposal(self, *, step: int, revision: int, frame: int | None, planner: str,
                 action: Action, size: tuple[int, int], original: dict[str, Any] | None) -> None:
        if original is None:
            try:
                original = action_pixel_to_v3(action, *size)
            except (ProtocolError, TypeError, ValueError, ArithmeticError):
                original = None
        self.revision = revision
        self.rows.append({
            "step": step, "revision": revision,
            "planner": planner if planner in ("l0", "direct", "step", "continuous", "realtime", "flash", "mock") else "other",
            "before_frame": frame, "after_frame": None, "model_completion": False,
            "proposal": _geometry(original), "selected": None, "attempted": None,
            "receipt": None, "visual_change": None, "effect": "unknown",
            "verification": "unknown", "failure": "unknown",
        })

    def observed(self, frame: int, revision: int) -> None:
        """Use an existing later frame, never trigger capture to fill a gap."""
        previous, self._pending = self._pending, None
        if (previous is not None and previous["revision"] == revision
                and previous["before_frame"] is not None and frame > previous["before_frame"]):
            previous["after_frame"] = frame

    def receipt(self, step: int, action: dict[str, Any] | None, *, ok: bool, cancelled: bool) -> None:
        if not self.rows or self.rows[-1]["step"] != step:
            return
        row = self.rows[-1]
        row["attempted"] = _geometry(action)
        row["receipt"] = "cancelled" if cancelled else "acknowledged" if ok else "failed"
        if cancelled or not ok:
            row["failure"] = "execution"
        self._pending = row

    def corrected(self, revision: int, kind: str) -> None:
        self._pending = None
        self.revision = revision
        self.failure = "unknown"
        if kind in ("guidance", "point", "text_edited", "text_accepted", "text_declined"):
            self.changes.append({"after": len(self.rows), "revision": revision, "kind": kind})

    def event(self, kind: str, data: dict[str, Any], *, step: int, revision: int) -> None:
        if revision != self.revision or data.get("revision", revision) != revision:
            return
        if kind == "session_end":
            # A refusal or policy block ends the task without an error event.
            if data.get("status") == "stopped" and (stage := _stage(data.get("stop_reason"))) != "unknown":
                self.failure = stage
            return
        if kind == "error" and (stage := _stage(data.get("code"))) != "unknown":
            self.failure = stage
        if not self.rows:
            return
        row = self.rows[-1]
        if row["revision"] != revision or row["step"] != data.get("step", step):
            return
        if kind == "model_completion":
            row["model_completion"] = True
        elif kind in ("safety", "action"):
            row["selected"] = _geometry(data.get("norm_action"))
            if data.get("focus_blocked"):
                row["failure"] = "focus"
            elif data.get("denied"):
                row["failure"] = "confirmation"
            elif data.get("blocked") or data.get("decision") == "block":
                row["failure"] = "safety"
        elif kind == "confirm_result":
            row["approval"] = ("superseded" if data.get("superseded") else
                               "approved" if data.get("approved") is True else "denied")
        elif kind == "ui_settle" and type(data.get("screen_changed")) is bool:
            row["visual_change"] = data["screen_changed"]
        elif kind == "click_effect" and data.get("effect") in ("toggled", "selected", "control_unchanged"):
            row["effect"] = data["effect"]
        elif kind in ("entry_verification", "control_verification") and data.get("status") in _VERDICTS:
            row["verification"] = data["status"]
            row["check"] = "text" if kind == "entry_verification" else "control"
            if data["status"] == "mismatch":
                row["failure"] = "execution"
        elif kind in ("error", "reobserve"):
            failure = _stage(data.get("code") if kind == "error" else data.get("reason"))
            if failure != "unknown":
                row["failure"] = failure

    def report(self, status: str) -> dict[str, Any]:
        state = status if status in ("done", "stopped", "error") else "unknown"
        return {
            "schema": EVIDENCE_SCHEMA, "action_schema": ACTIONS_SCHEMA_VERSION,
            "coordinate_space": COORDINATE_SPACE, "source": self.source, "revision": self.revision,
            "steps": self.rows, "corrections": self.changes,
            "terminal": {"status": state, "verification": "unknown",
                         "failure": self.failure if state in ("error", "stopped") else "unknown"},
        }
