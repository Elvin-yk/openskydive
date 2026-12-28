"""Shared examples and one-turn repair hints for the Direct desktop formats."""

from __future__ import annotations

import json

from ..compact_v2 import encode_action_compact_v2
from .base import PlanContext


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
