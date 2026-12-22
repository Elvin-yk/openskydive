"""Local evidence about attempts, separate from receipts and completion claims."""

from __future__ import annotations

from dataclasses import dataclass

from ..actions import Action

CLICKS = frozenset({"click", "double_click", "right_click", "middle_click"})
_POINTER_CHANGES = CLICKS | {"drag", "scroll"}


@dataclass(frozen=True)
class GuideMarker:
    """Local identity after grounding. Ignore label and TTL churn for a drawn shape."""

    surface: tuple
    shape: str | None
    points: tuple[int | None, ...]
    literal: str | None

    @classmethod
    def from_action(cls, action: Action, surface: tuple) -> GuideMarker:
        literal = action.text if action.shape in ("text", "label") else None
        return cls(surface, action.shape, (action.x, action.y, action.to_x, action.to_y), literal)

    def matches(self, other: GuideMarker) -> bool:
        return (self.surface == other.surface and self.shape == other.shape and self.literal == other.literal
                and all(a == b or (a is not None and b is not None and abs(a - b) <= 3)
                        for a, b in zip(self.points, other.points)))


@dataclass
class PointerProgress:
    """Count distinct settled attempts in a single task revision."""

    revision: int = -1
    last_step: int = -1
    unchanged: int = 0

    def observe(self, revision: int, step: int, kind: str, changed: bool | None, control: str = "") -> None:
        if revision < self.revision or (revision == self.revision and step <= self.last_step):
            return
        if revision != self.revision:
            self.unchanged = 0
        self.revision, self.last_step = revision, step
        if kind not in _POINTER_CHANGES:
            self.unchanged = 0
            return
        # A positive state readback outweighs a small visual change. An
        # unrelated animation cannot turn a known unchanged box into progress.
        if control in {"selected", "toggled"}:
            changed = True
        elif control == "control_unchanged":
            changed = False
        self.unchanged = self.unchanged + 1 if changed is False else 0

    def stalled(self, revision: int) -> bool:
        return revision == self.revision and self.unchanged >= 2
