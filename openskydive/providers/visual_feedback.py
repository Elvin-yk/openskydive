"""Short-lived observations for Direct desktop decisions."""

from collections import deque
from itertools import pairwise
from math import isfinite
from statistics import median

from PIL import Image, ImageChops

from .base import PlanContext


def _groups(indices, distance):
    groups = []
    for i in indices:
        if groups and i - groups[-1][-1] <= distance:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def changed_line(delta, size):
    """Find one thin, newly changed strip even when it updates repeatedly.

    Work on a binary difference thumbnail. A short status line can change
    several times in succession and disappear from the motion filter. Omit
    distant islands of motion such as an independently ticking clock.
    """
    width, height = delta.size
    data = delta.tobytes()
    counts = [width - data[i:i+width].count(0) for i in range(0, len(data), width)]
    if sum(counts) > width * height // 15:
        return None
    rows = _groups((y for y, n in enumerate(counts) if n >= max(6, width // 25)), 2)
    lines = [group for group in rows if 2 <= group[-1] - group[0] + 1 <= height // 14]
    if len(lines) != 1:
        return None
    top, bottom = lines[0][0], lines[0][-1]+1
    band = delta.crop((0, top, width, bottom))
    columns = [x for x, changed in enumerate(band.getprojection()[0]) if changed]
    primary = max(_groups(columns, width // 20), key=len)
    left, right = primary[0], primary[-1]+1
    length = right - left
    if length < width // 7 or len(primary) * 2 < len(columns):
        return None
    pixels = length * (bottom - top)
    ink = pixels - band.crop((left, 0, right, bottom-top)).histogram()[0]
    if not width // 6 <= ink < pixels:
        return None
    pad = max(4, bottom - top)
    region = (max(0, left-4*pad), max(0, top-pad), min(width, right+4*pad), min(height, bottom+pad))
    return tuple(round(a*b/c) for a, b, c in zip(region, size*2, delta.size*2))


def _difference(before, after):
    return ImageChops.difference(before, after).convert("L").point([0] * 16 + [144] * 240)


class VisualFeedback:
    """Keep only the preceding thumbnail and the starting view of a click pair."""

    def __init__(self):
        self.identity = None
        self.times = deque(maxlen=6)
        self.step = self.count = 0
        self.previous = self.click = None
        self.hint = ""

    def observe(self, ctx: PlanContext) -> None:
        identity = (ctx.task, tuple(ctx.corrections), ctx.vision_only, ctx.screen.size, ctx.screen_size)
        receipt = ctx.history[-1] if ctx.history else {}
        adjacent = (self.identity == identity and self.step == ctx.step - 1
                    and self.count + 1 == len(ctx.history) and receipt.get("step") == self.step
                    and receipt.get("ok") is True and not receipt.get("kind")
                    and not ctx.metadata.get("retry_envelope"))
        if not adjacent:
            self.times.clear()
            self.click = None
        self.identity, self.step, self.count = identity, ctx.step, len(ctx.history)
        self.hint = ""
        stamp = ctx.observed_at
        if stamp is None or not isfinite(stamp) or (self.times and stamp <= self.times[-1]):
            self.times.clear()
        if stamp is not None and isfinite(stamp):
            self.times.append(stamp)
        if len(self.times) >= 3:
            gaps = [b - a for a, b in pairwise(self.times)]
            self.hint = f"Median interval over the last {len(self.times)} observations: {median(gaps):.2f} s."

        # Reuse the captured pixels. Never take another screenshot or retain a full frame here.
        before = self.previous
        self.previous = ctx.screen.resize((192, 108), Image.Resampling.BOX).convert("RGB")
        if not adjacent or before is None:
            return
        action = receipt.get("action") or {}
        kind = action.get("type")
        previous_click, self.click = self.click, None
        x, y = action.get("x"), action.get("y")
        if kind == "click" and type(x) is int and type(y) is int:
            self.click = x, y, before
            if (previous_click and abs(x - previous_click[0]) <= 16 and abs(y - previous_click[1]) <= 16
                    and _difference(previous_click[2], self.previous).histogram()[144] <= 48):
                self.hint += " Two nearby clicks left a view similar to the starting view. Check for a toggle."
        elif kind in {"move", "wait", "scroll"}:
            delta = _difference(before, self.previous)
            if region := changed_line(delta, ctx.pixel_frame):
                x1, y1, x2, y2 = region
                w, h = ctx.pixel_frame
                self.hint += f" Local visual change near ({x1},{y1}) to ({min(w-1, x2)},{min(h-1, y2)})."
        self.hint = self.hint.strip()
