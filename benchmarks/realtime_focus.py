"""Opt-in Tide policy for time-sensitive actions and independent visual checks."""

from collections import deque
import hashlib
import re

from openskydive.providers.base import DIRECT_FRAME_MAX_WIDTH, image_data_url

from .realtime_progress import VisualProgress
from .realtime_strategy import Strategy, repeated_route


_INSTANT = re.compile(r"\b(as soon as|immediately|the moment|right when|instantly)\b", re.I)
_TIMED = re.compile(r"\b(timer|countdown|seconds?|real.time)\b|\b\d{1,2}:\d{2}:\d{2}\b", re.I)
_CONDITIONAL = re.compile(
    r"\b(?:if|when|until|after|as soon as|the moment)\b"
    r"|\bonce\b(?!\s*(?:$|[.,;:!?]|\b(?:and|then)\b))"
    r"|如果|假如|一旦|等到|直到|[当當][^，。！？\n]{1,128}?[时時](?![间間])|[后後]再",
    re.I,
)
_QUOTES = {'"': '"', "'": "'", "“": "”", "‘": "’", "「": "」", "『": "』", "`": "`"}


def _has_condition(text):
    """Conservative completion check, independent of action generation.

    A sentence-final 'once' can count repetitions. Exclude isolated quoted
    words, but keep ambiguous quoted clauses as possible conditions.
    """
    for match in _CONDITIONAL.finditer(text):
        start, end = match.span()
        if not start or end == len(text) or _QUOTES.get(text[start-1]) != text[end]:
            return True
    return False


_AUDIT = (
    " Numbered frames are chronological. The last frame is current. Determine independently "
    "what object was affected, what actually changed, and whether any required trigger occurred "
    "before that change. Check for mistaken identity, effects already present at the start, "
    "unintended changes and unmet constraints. A success banner can be insufficient. "
    "If the outcome cannot be established, leave it unresolved. "
    "Also include these top-level fields: target (exact, different or unknown), effect "
    "(achieved, pending, unchanged, wrong or unknown), condition (observed, absent, "
    "unneeded or unknown), before_frame and after_frame (integer frame numbers showing the "
    "transition, 0 when missing). Use unneeded only for an unconditional request. "
    "For success, both frames must show the affected object in order, with visible evidence "
    "of the requested change. Provide no proposed input."
)


class Focus(Strategy):
    """Keep a short action context and a separate trail of unmarked observations."""

    turn_limit = 5
    image_limit = 2
    checkpoint_limit = 2
    restate_requirements = True
    clock_prompt = (
        "Watch the in-app clock and trigger. Allow for processing delay. "
        "Keep the target ready. Act at the first qualifying event."
    )
    workflow_prompt = (
        "Identify the exact object, required change, trigger, deadline and things to preserve. "
        "Prepare reversible steps now, leaving the final control ready and the trigger visible. "
        "Check which item each control affects before using it. "
        "Near an event use short waits (100-500 ms). Respond immediately once the trigger is visible. "
        "Check the latest positions and identity before committing. A broad change can harm nearby "
        "items. For a new target use the control that adds it, not a repeat on a previous target. "
        "If blocked, find the prerequisite or another entry point. Never guess credentials or alter time. "
        "Verify each requested effect and preservation constraint against the resulting screen."
    )

    def __init__(self, keys):
        super().__init__(keys)
        self.progress = VisualProgress()
        self.frames = deque(maxlen=6)
        self.fast = ""

    def sync(self, ctx):
        if not super().sync(ctx):
            return False
        self.progress.sync(ctx, tuple(ctx.corrections))
        text = "\n".join(self.progress.clauses)
        self.instant = bool(_INSTANT.search(text))
        self.timed = bool(_TIMED.search(text))
        self.conditional = _has_condition(text)
        self.frames.clear()
        self.review_images = []
        self.anchor = None
        self.evidence = None
        self.fast = ""
        self.check_at = len(ctx.history)
        self.think = not self.fast_controls
        return True

    def observe(self, ctx, remaining):
        self.sync(ctx)
        if not self.frames or self.frames[-1][1] is not ctx.screen:
            self.frames.append((remaining, ctx.screen))

    def prepare(self, ctx, remaining, requests, budget):
        """Schedule effort and return a checkpoint trigger, never an action."""
        self.observe(ctx, remaining)
        history = ctx.history[self.start:]
        last = (history[-1].get("action") or {}).get("type") if history else None
        self.fast = ""
        if self.fast_controls:
            self.fast = "controls"
        elif ctx.metadata.get("retry_envelope"):
            self.fast = "retry"
        elif self.instant or (self.timed and (len(history) < 2 or last in ("wait", "move"))):
            self.fast = "event"
        elif (remaining is not None and remaining < 12) or requests < self.progress.urgent_until:
            self.fast = "deadline"
        elif self.progress.last_low == requests and self.progress.low_seconds >= 5:
            self.fast = "slow"
        self.think = not self.fast
        if (self.fast or self.timed or ctx.response_types or ctx.drawing or budget < 8
                or self.progress.checkpoints >= self.checkpoint_limit or last in (None, "move", "wait")
                or (remaining is not None and remaining < 25)):
            return ""
        # Count completed inputs since the previous check. Polling alone
        # must never consume the next checkpoint or cause a review loop.
        recent = ctx.history[self.check_at:]
        active = sum(r.get("ok") is True and (r.get("action") or {}).get("type")
                     in ("click", "right_click", "double_click", "drag", "type") for r in recent)
        if active < 8:
            return ""
        self.check_at = len(ctx.history)
        self.progress.checkpoints += 1
        return "stalled" if repeated_route(history) else "progress"

    def build(self, ctx, messages, pending_call):
        latest = messages[-1]["content"]
        # Direct may prepend a previous frame on the first call. It may
        # belong to an earlier instruction, so keep only the current image.
        images = [p for p in latest if p["type"] == "image_url"]
        if len(images) > 1:
            latest.remove(images[0])
        result = super().build(ctx, messages, pending_call)
        if self.fast_controls:
            return result
        # Direct keeps the first text block on closed turns. Do not carry
        # old task copies, pointer notes or previous progress hints forward.
        latest.insert(0, {"type": "text", "text": f"Observation {ctx.step}."})
        if self.fast:
            self.mode = self.fast
        state = []
        if self.evidence:
            state.append("Last visual check: " + ", ".join(f"{k}={v}" for k, v in self.evidence.items()))
        if self.progress.statuses and self.restate_requirements:
            state.append("Recheck each requirement on this frame:")
            state.extend(f"{i}. [{s}] {goal}" for i, (s, goal) in enumerate(
                zip(self.progress.statuses, self.progress.clauses), 1))
        if (self.timed or self.instant) and self.clock_prompt:
            state.append(self.clock_prompt)
        if state:
            latest.append({"type": "text", "text": "\n".join(state)})
        return result

    def review_timeline(self):
        timeline = list(self.frames)
        if self.anchor and all(self.anchor[1] is not image for _, image in timeline):
            timeline.insert(0, self.anchor)
        self.anchor = self.frames[-1]
        return timeline

    def review_blocks(self, ctx, remaining):
        self.observe(ctx, remaining)
        timeline = self.review_timeline()
        blocks = [{"type": "text", "text": _AUDIT}]
        self.review_images = []
        for index, (clock, image) in enumerate(timeline, 1):
            stamp = f", {clock:.1f} s remaining at capture" if clock is not None else ""
            url = image_data_url(image, max_width=DIRECT_FRAME_MAX_WIDTH, quality=82, subsampling=0)
            self.review_images.append(hashlib.sha256(url.encode("ascii")).digest())
            blocks.extend([{"type": "text", "text": f"Frame {index}{stamp}."},
                           {"type": "image_url", "image_url": {"url": url, "detail": "high"}}])
        return blocks

    def assess(self, data):
        """Only fixed categories cross from the independent review to the actor."""
        def label(key, allowed):
            value = data.get(key)
            return value if value in allowed else "unknown"

        target = label("target", ("exact", "different"))
        effect = label("effect", ("achieved", "pending", "unchanged", "wrong"))
        condition = label("condition", ("observed", "absent", "unneeded"))
        before, after = data.get("before_frame"), data.get("after_frame")
        ordered = (type(before) is int and type(after) is int and 1 <= before < after <= len(self.review_images)
                   and self.review_images[before-1] != self.review_images[after-1])
        self.evidence = dict(target=target, effect=effect, condition=condition, ordered=ordered)
        matches = (target == "exact" and effect == "achieved" and ordered
                   and (condition == "observed" or (not self.conditional and condition == "unneeded")))
        return data if matches or data.get("task_completed") is not True else dict(data, task_completed=False)
