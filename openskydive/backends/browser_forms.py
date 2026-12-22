"""Local checks on plain, explicitly named inputs in an isolated browser."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from ..actions import Action

if TYPE_CHECKING:
    from .browser import BrowserRuntime


@dataclass(frozen=True)
class FormRequest:
    name: str = field(repr=False)
    desired: str | bool = field(repr=False)

    @property
    def checkbox(self) -> bool:
        return type(self.desired) is bool


@dataclass(frozen=True)
class FormTarget:
    request: FormRequest
    navigation: int
    world: int
    element: int


@dataclass(frozen=True)
class FormSample:
    target: FormTarget
    focused: bool
    empty: bool
    matched: bool

    def permits(self, action: Action) -> bool:
        """An additional restriction on a proposed click or one exact paste."""
        if self.target.request.checkbox:
            return action.single_left_click and not self.matched
        return self.empty and (action.single_left_click or (
            action.type == "type" and self.focused and action.text == self.target.request.desired
            and action.mode != "keystrokes" and not action.interval_ms
        ))


# Run in a separate JS world so page scripts do not supply our DOM methods
# or element IDs. Return only identity and facts about one user-named control.
# Page content is still untrusted. Nothing here selects an action or a point.
_INSPECT = r"""function(name, kind, point, expected) {
    const normalize = s => s.normalize("NFC").trim().replace(/\s+/gu, " ").toLowerCase();
    const visible = node => {
        if (node.closest('[hidden],[inert],[aria-hidden="true"],[aria-disabled="true"]') ||
            !node.checkVisibility({checkOpacity: true, checkVisibilityCSS: true})) return false;
        const r = node.getBoundingClientRect();
        return r.width > 0 && r.height > 0 && r.right > 0 && r.bottom > 0 &&
            r.left < innerWidth && r.top < innerHeight;
    };
    const labels = document.getElementsByTagName("label");
    if (labels.length > 256) return null;
    let label = null;
    for (const item of labels) {
        if (normalize(item.innerText) !== normalize(name)) continue;
        if (label) return null;
        label = item;
    }
    if (!label || !visible(label)) return null;
    const input = label.control;
    if (!(input instanceof HTMLInputElement) || input.type !== kind ||
        input.labels.length !== 1 || !visible(input) || input.matches(":disabled") ||
        input.readOnly || input.hasAttribute("aria-labelledby") || input.hasAttribute("role") ||
        (input.hasAttribute("aria-label") && normalize(input.ariaLabel || "") !== normalize(name)) ||
        [...label.children].some(child => child !== input)) return null;
    if (kind === "checkbox" && input.indeterminate) return null;
    if (kind === "text" && !["", "off"].includes(input.autocomplete)) return null;
    if (point) {
        const hit = document.elementFromPoint(...point);
        if (hit !== input && hit !== label) return null;
    }
    const box = input.getBoundingClientRect();
    if (document.elementFromPoint(box.x + box.width / 2, box.y + box.height / 2) !== input) return null;
    const registry = globalThis.controlRegistry ??= { ids: new WeakMap(), next: 1 };
    if (!registry.ids.has(input)) registry.ids.set(input, registry.next++);
    return {
        element: registry.ids.get(input),
        focused: document.hasFocus() && document.activeElement === input,
        empty: kind === "text" && input.value === "",
        matched: kind === "checkbox" ? input.checked === expected :
            typeof expected === "string" && input.value === expected
    };
}"""


class FormChecks:
    """Bind reads to the top document and to one isolated JS world per navigation."""

    def __init__(self, runtime: BrowserRuntime):
        self.runtime = runtime
        self._world: tuple[int, int] | None = None

    async def ready(self, target: FormTarget, action: Action) -> bool:
        point = self.runtime._point(action.x, action.y) if action.single_left_click else None
        sample = await self.inspect(target.request, target=target, point=point)
        return bool(sample and sample.permits(action))

    async def result(self, target: FormTarget, action: Action, *, allowed: Callable[[], bool] = lambda: True) -> str:
        """Require two consistent checks. A focus click alone cannot verify the requested text."""
        if not allowed():
            return "unknown"
        entry = action.type == "type"
        first = await self.inspect(target.request, target=target, after=entry)
        if first is None:
            return "unknown"
        await asyncio.sleep(.08)
        if not allowed():
            return "unknown"
        last = await self.inspect(target.request, target=target, after=entry)
        if last != first:
            return "unknown"
        if not target.request.checkbox:
            if not first.focused:
                return "unknown"
            if not entry:
                return "focused" if first.empty else "mismatch"
        return "matched" if first.matched else "mismatch"

    async def inspect(self, request: FormRequest, *, target: FormTarget | None = None,
                      point: tuple[int, int] | None = None, after: bool = False) -> FormSample | None:
        if (not request.name.strip() or len(request.name) > 128 or not request.name.isprintable()
                or (not request.checkbox and (not request.desired or len(request.desired) > 256))):
            return None
        try:
            return await asyncio.wait_for(self._inspect(request, target, point, after), timeout=.6)
        except Exception:
            # Timeout, lost execution context or navigation. Never send CDP
            # errors, document content or a partial check to the model.
            return None

    async def _inspect(self, request, target, point, after):
        runtime = self.runtime
        runtime._check()
        navigation, cdp = runtime._navigation_id, runtime._session
        if target and (target.request != request or target.navigation != navigation):
            return None
        if not self._world or self._world[0] != navigation:
            frame = (await cdp.send("Page.getFrameTree"))["frameTree"]["frame"]["id"]
            if navigation != runtime._navigation_id:
                return None
            world = await cdp.send("Page.createIsolatedWorld", {
                "frameId": frame, "worldName": "OpenSkydive form checks",
            })
            if navigation != runtime._navigation_id:
                return None
            self._world = navigation, world["executionContextId"]
        context = self._world[1]
        if target and target.world != context:
            return None
        kind = "checkbox" if request.checkbox else "text"
        # Pass structured arguments, never construct executable script from
        # user text. The literal is only needed after a successful receipt.
        expected = request.desired if request.checkbox or after else None
        result = await cdp.send("Runtime.callFunctionOn", {
            "executionContextId": context, "functionDeclaration": _INSPECT,
            "arguments": [{"value": arg} for arg in (request.name, kind, point, expected)],
            "returnByValue": True,
        })
        runtime._check()
        if (runtime._navigation_id != navigation or runtime._session is not cdp
                or "exceptionDetails" in result):
            return None
        item = result["result"].get("value")
        if (not isinstance(item, dict) or type(item.get("element")) is not int
                or not all(type(item.get(k)) is bool for k in ("focused", "empty", "matched"))):
            return None
        current = FormTarget(request, navigation, context, item["element"])
        if target and target != current:
            return None
        return FormSample(current, item["focused"], item["empty"], item["matched"])
