"""Shared examples and one-turn repair hints for the Direct desktop formats."""

from __future__ import annotations

import json
import re

from ..compact_v2 import encode_action_compact_v2
from .base import PlanContext


_CONDITIONAL = re.compile(
    r"\b(?:if|unless|until|once|as soon as|only when|whenever|before|after|while|when)\b"
    r"|如果|除非|一旦|直到|等到|仅当|之后|之前|同时", re.I,
)


def _same_input(a: dict, b: dict) -> bool:
    """Compare delivered inputs without labels or backend-specific receipts."""
    kind = a.get("type")
    if not kind or kind != b.get("type"):
        return False
    if kind in ("click", "double_click", "right_click"):
        return (a.get("button") == b.get("button") and a.get("click_count") == b.get("click_count")
                and all(type(a.get(k)) is type(b.get(k)) is int and abs(a[k] - b[k]) <= 12 for k in ("x", "y")))
    if kind == "type":
        return bool(a.get("text")) and a["text"] == b.get("text")
    if kind == "key":
        return bool(a.get("keys")) and a["keys"] == b.get("keys") and a.get("hold_ms") == b.get("hold_ms")
    return False


def progress_check(ctx: PlanContext) -> str:
    """Flag decision points, never infer application success from changing pixels."""
    if ctx.drawing or ctx.response_types or ctx.metadata.get("retry_envelope"):
        return ""
    if ctx.step == 1 and _CONDITIONAL.search(ctx.task):
        return "condition"
    tail = ctx.history[-13:]
    actions = [(item.get("action") or {}) if item.get("ok") is True else {} for item in tail]
    if not actions:
        return ""
    last = actions[-1]
    if last.get("type") == "type":
        repeats = sum(_same_input(last, a) for a in actions[-7:-1])
        if repeats:
            return "repeated_text" if repeats == 1 else ""
        if _CONDITIONAL.search(ctx.task) and not any(a.get("type") == "type" for a in actions[:-1]):
            return "check_entry"
    # Fire once on entering a cycle. Pure key sequences, waits and scrolling
    # commonly repeat intentionally, including on a rapidly changing screen.
    for n in range(1, min(6, len(actions) // 2) + 1):
        if not any(a.get("type") in {"click", "right_click", "double_click", "type"} for a in actions[-n:]):
            continue
        if all(_same_input(a, b) for a, b in zip(actions[-2 * n:-n], actions[-n:])):
            if len(actions) == 2 * n or not _same_input(actions[-2 * n - 1], actions[-n - 1]):
                return "cycle"
            break
    return ""


PROGRESS_HINTS = {
    "condition": "Identify the trigger, deadline and what must stay unchanged. Check the trigger before acting.",
    "cycle": "A sequence of inputs repeated. Check for an error or a missing prerequisite. Change strategy if stuck.",
    "repeated_text": "The same text was sent earlier. Check for a visible error or duplicate before submitting again.",
    "check_entry": "Check the entered value and the required conditions before submitting.",
}


def action_examples(ctx: PlanContext, *, compact: bool) -> list[str]:
    """Render independent examples as instructions, never as simulated conversation history."""
    allowed = ctx.response_types
    w, h = ctx.pixel_frame
    x, y = min(84, w - 1), min(36, h - 1)
    output = "command line" if compact else "desktop arguments"
    lines = [
        f"Independent examples. Use the {output} after the arrow as a pattern. "
        "Read actual values from the task and image."
    ]

    def show(situation: str, kind: str, **fields) -> None:
        if allowed and kind not in allowed:
            return
        step = {"type": kind, **fields}
        reply = (encode_action_compact_v2(step) if compact else
                 json.dumps({"steps": [step]}, ensure_ascii=False, separators=(",", ":")))
        lines.append(f"{situation} -> {reply}")

    if ctx.metadata.get("entry_stage") == "taskbar":
        show(f"Requested Notes icon centered at ({x},{y})", "click", x=x, y=y, label="Notes")
    else:
        show(f"Requested button centered at ({x},{y})", "click", x=x, y=y)
    show("Enter Pine Hill in the focused empty field", "type", text="Pine Hill")
    if ctx.next_arrow:
        show(f"Next requested direction is {ctx.next_arrow}", "key", keys=ctx.next_arrow)
    else:
        show("Select existing text in the focused field", "key", keys="ctrl+a")
    show("Scroll down two wheel notches", "scroll", amount=2)
    if x > 16:
        show(f"Drag from (16,{y}) to ({x},{y})", "drag", x=16, y=y, to_x=x, to_y=y)
    show("New view is still loading", "wait", duration_ms=1000)
    if allowed:
        show(f"Circle the target at ({x},{y})", "annotate", shape="circle", x=x, y=y)
        show("Two targets fit the request", "ask", text="Which target do you mean?")
    if compact:
        show("Asked for the visible count, which is 4", "done", text="4")
    return lines


def action_repair(ctx: PlanContext, *, compact: bool) -> str:
    """Only send fixed hints. Rejected output and exception strings are untrusted."""
    if not ctx.metadata.get("retry_envelope") or ctx.drawing:
        return ""
    reason = ctx.metadata.get("action_rejection")
    if reason == "extra_fields":
        hint = ("Drop optional flags and trailing words unrelated to the command." if compact else
                "Remove fields belonging to other actions. Omit unused keys and nulls.")
    elif reason == "invalid_step":
        hint = "Check the action name, required arguments, integer pixel bounds and units."
    elif reason == "read_only":
        hint = "Stay within the allowed read-only responses."
    elif reason == "premature_done":
        hint = "The requested sequence is incomplete. Follow the current client count."
    else:
        hint = "Use the exact format of a single example. No comments or second proposal."
    return f"The last proposal was rejected before execution. Recheck this frame. {hint}"
