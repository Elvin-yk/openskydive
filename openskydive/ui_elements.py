"""Window-scoped controls. Runtime IDs are local to a single observation."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, replace
from typing import Any

from .actions import Action
from .local_commands import editor_name

WindowId = tuple[int, int]  # HWND and process ID
Box = tuple[int, int, int, int]
ACTIONABLE_ROLES = frozenset({"Button", "CheckBox", "RadioButton", "TabItem", "Hyperlink", "MenuItem", "SplitButton"})
GENERIC_LABELS = frozenset({
    "", "ui element", "button", "element", "target", "icon", "link", "input", "field", "area", "screen",
    "按钮", "控件", "元素", "目标", "图标", "链接", "输入框",
})


@dataclass(frozen=True, repr=False)
class EditorFocus:
    """Ephemeral local evidence. Never serialize handles, IDs or positions."""

    handle: int
    runtime_id: tuple[int, ...] = ()
    # Number of character units before and after a collapsed selection.
    extent: tuple[int, int] | None = None


@dataclass(frozen=True)
class Control:
    runtime_id: tuple[int, ...]
    role: str
    name: str
    box: Box
    enabled: bool
    pattern: str = ""
    state: int | None = None

    @property
    def center(self) -> tuple[int, int]:
        l, t, r, b = self.box
        return (l + r) // 2, (t + b) // 2

    def contains(self, x: int, y: int) -> bool:
        l, t, r, b = self.box
        return l <= x < r and t <= y < b


class TargetConflict(ValueError):
    """A control contradicts the proposed target. Never try a blind click."""

    def __init__(self, message: str, *, feedback: str = "") -> None:
        super().__init__(message)
        self.feedback = feedback


class AmbiguousTarget(TargetConflict):
    """The surface exposes multiple controls with the requested name."""

    def __init__(self, message: str) -> None:
        super().__init__(message, feedback="ambiguous")


def _name(text: str) -> str:
    # Retain punctuation in file names, menu entries, and operators.
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


# Windows decorates task buttons with localized window counts. Do not strip
# arbitrary suffixes such as profile names or titles of additional windows.
_WINDOW_COUNT = re.compile(
    r"\s*[-–—,]\s*(?:\d+\s+(?:running |open )?windows?|"
    r"\d+\s*个(?:正在运行的|打开的|运行中的|已打开的)?窗口|pinned|已固定)$"
)
_PRODUCT_NAMES = {
    "google chrome": "chrome", "谷歌浏览器": "chrome",
    "microsoft edge": "edge", "mozilla firefox": "firefox",
    "visual studio code": "vscode", "vs code": "vscode",
}
_SHELL_NAMES = {"搜索": "search", "开始": "start"}


def _task_button_name(text: str, *, proposal: bool = False) -> str:
    name = _name(text)
    if proposal:
        name = re.sub(r"^(?:the )?(?:taskbar |任务栏(?:上)?的?\s*)", "", name)
        name = re.sub(r"(?: (?:taskbar )?(?:icon|button)|(?:的)?(?:图标|按钮|位置))$", "", name).strip()
    name = _WINDOW_COUNT.sub("", name)
    return _SHELL_NAMES.get(name, _PRODUCT_NAMES.get(name, name))


@dataclass(frozen=True)
class ControlSnapshot:
    window: WindowId
    size: tuple[int, int]
    items: tuple[Control, ...] = ()
    status: str = "ready"
    taskbar: WindowId | None = None

    def at(self, x: int, y: int) -> Control | None:
        return min(
            (c for c in self.items if c.contains(x, y)),
            key=lambda c: (c.box[2] - c.box[0]) * (c.box[3] - c.box[1]),
            default=None,
        )

    def bind(self, action: Action, *, taskbar_editor: str = "", allow_hit: bool = True) -> tuple[Action, Control | None]:
        """A generic left click may bind inside one control, never jump to a neighbor."""
        if taskbar_editor and (not self.taskbar or self.status != "ready" or action.type != "click"
                               or action.x is None or action.y is None):
            raise TargetConflict("A named taskbar click requires a complete shell observation.")
        if action.x is None or action.y is None or action.type not in {
            "click", "right_click", "double_click", "annotate",
        }:
            return action, None
        if action.type == "annotate" and (action.shape not in {"circle", "text"} or action.to_x is not None):
            return action, None
        label = _name(action.label or action.text or "")
        ordinary = allow_hit and not self.taskbar and action.type == "click"
        if ordinary and label in GENERIC_LABELS:
            label = ""
        if self.taskbar:
            label = _task_button_name(label, proposal=True)
            buttons = [c for c in self.items if c.role in {"Button", "ListItem"}]
            if taskbar_editor:
                if not action.label or editor_name(label) != taskbar_editor:
                    raise TargetConflict("The proposed taskbar button differs from the requested editor.")
                matches = [c for c in buttons if editor_name(_task_button_name(c.name)) == taskbar_editor]
                if not matches:
                    raise TargetConflict("The requested editor is missing from the taskbar.")
            else:
                matches = [c for c in buttons if label and _task_button_name(c.name) == label]
        else:
            matches = [c for c in self.items if label and _name(c.name) == label]
        if not self.taskbar and not matches and label:
            # Accommodate common model-added role suffixes without fuzzy substring matches.
            short = re.sub(r"(?: (?:button|tab|link|checkbox|menu item)|按钮|选项卡|复选框)$", "", label).strip()
            matches = [c for c in self.items if short and _name(c.name) == short]
        if len(matches) > 1:
            if self.taskbar:
                raise TargetConflict("Multiple taskbar buttons match the requested name.")
            raise AmbiguousTarget("Multiple controls have that name. Specify the intended target.")
        hit = self.at(action.x, action.y)
        if not matches or self.status != "ready":
            if hit and not hit.enabled and action.type != "annotate":
                raise TargetConflict("The control at the proposed point is disabled.")
            if ordinary and self.status == "ready" and hit and hit.role in ACTIONABLE_ROLES:
                if label:
                    raise TargetConflict("The proposed label differs from the control at the point.", feedback="mismatch")
                if sum(c.contains(action.x, action.y) or c.contains(*hit.center) for c in self.items) != 1:
                    raise AmbiguousTarget("Multiple controls overlap the proposed point or center.")
                return replace(action, x=hit.center[0], y=hit.center[1]), hit
            return action, None
        target = matches[0]
        if not target.enabled and action.type != "annotate":
            raise TargetConflict("The requested control is disabled.")
        x, y = target.center
        if not taskbar_editor and action.type != "annotate" and not target.contains(action.x, action.y):
            # Bound corrections in screen-relative units, including high-DPI screens.
            if abs(action.x - x) > self.size[0] * .10 or abs(action.y - y) > self.size[1] * .10:
                raise TargetConflict("The proposed point is too far from the named control.",
                                     feedback="" if self.taskbar else "distance")
        return replace(action, x=x, y=y), target


def describe_point_from_elements(
    elements: list[dict[str, Any]] | None,
    x: int,
    y: int,
) -> str | None:
    """Return the smallest element containing (x, y), e.g. 'Send (Button)'."""
    best: tuple[int, str] | None = None
    for item in elements or []:
        if not isinstance(item, dict):
            continue
        box = item.get("box") or item.get("rect") or item.get("bounds")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        try:
            x1, y1, x2, y2 = (int(v) for v in box)
        except (TypeError, ValueError):
            continue
        if not (x1 <= x < x2 and y1 <= y < y2):
            continue
        label = str(item.get("label") or item.get("name") or item.get("text") or "").strip()
        if not label:
            continue
        area = max(1, (x2 - x1) * (y2 - y1))
        ctype = str(item.get("control_type") or "").strip()
        desc = f"{label} ({ctype})" if ctype else label
        if best is None or area < best[0]:
            best = (area, desc)
    return best[1] if best is not None else None
