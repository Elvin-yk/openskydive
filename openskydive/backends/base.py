"""Runtime interface shared by the real desktop and the virtual demo desktop."""

from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass

from PIL import Image

from ..actions import Action


@dataclass
class ActionResult:
    ok: bool = True
    detail: str = ""
    cancelled: bool = False
    code: str = ""


def encode_jpeg(image: Image.Image, quality: int = 74) -> bytes:
    """Encode a frame as JPEG for streaming to the browser / model."""
    from io import BytesIO

    buf = BytesIO()
    image.convert("RGB").save(buf, format="JPEG", quality=quality, optimize=False)
    return buf.getvalue()


class Runtime(ABC):
    """A controllable desktop: capture an image, perform actions, describe hits."""

    mode: str = "real"

    # Canonical action types this runtime can actually validate and execute.
    # Subclasses override this; clients must only advertise what they realize.
    SUPPORTED_ACTIONS: frozenset[str] = frozenset({
        "open_app", "click", "double_click", "right_click", "move", "drag",
        "scroll", "type", "key", "wait", "annotate", "ask", "done", "noop",
    })
    SUPPORTED_FORMATS: tuple[str, ...] = ("json", "compact", "action_tokens")
    MAX_ACTIONS: int = 3

    def supported_actions(self) -> list[str]:
        """Return the canonical action types this client can realize."""
        from ..protocol.actions_v3 import CANONICAL_ACTION_TYPES
        supported = set(self.SUPPORTED_ACTIONS)
        return [name for name in CANONICAL_ACTION_TYPES if name in supported]

    def client_capabilities(
        self,
        *,
        supported_action_types: list[str] | None = None,
        accepted_formats: list[str] | None = None,
        max_actions: int | None = None,
        accept_confidence: bool = True,
        allow_grid100: bool = False,
        allow_legacy_aliases: bool = False,
        clamp_policy: str = "reject",
        closed_loop_reobserve: bool = True,
    ) -> dict:
        """Client compatibility protocol v2 capability advertisement."""
        return {
            "protocol": "openskydive.client_compat.v2",
            "accepted_formats": list(accepted_formats or self.SUPPORTED_FORMATS),
            "accepted_coord_spaces": ["norm1000", "unit_float", "pixel"],
            "supported_action_types": list(
                supported_action_types if supported_action_types is not None else self.supported_actions()
            ),
            "allow_grid100": bool(allow_grid100),
            "allow_legacy_aliases": bool(allow_legacy_aliases),
            "clamp_policy": clamp_policy,
            "max_actions": int(self.MAX_ACTIONS if max_actions is None else max_actions),
            "accept_confidence": bool(accept_confidence),
            "closed_loop_reobserve": bool(closed_loop_reobserve),
            "max_frame_width": 4096,
            "max_frame_height": 4096,
        }

    def supports_action(self, action_type: str) -> bool:
        return action_type in self.SUPPORTED_ACTIONS

    @property
    @abstractmethod
    def size(self) -> tuple[int, int]:
        """Logical size of the captured screen in pixels."""

    @abstractmethod
    async def capture(self) -> Image.Image:
        ...

    @abstractmethod
    async def execute(self, action: Action, *, cursor_speed: int = 1800, annotate_ttl_ms: int = 4000) -> ActionResult:
        ...

    def input_obscured(self, action: Action, frame: Image.Image | None = None) -> bool:
        """Is the destination hidden by the client's own controls?"""
        return False

    def describe_point(self, x: int, y: int) -> str | None:
        """Return a human description of a sensitive target at (x, y), if known."""
        return None

    def ui_elements(self) -> list[dict]:
        """Optional list of visible UI elements ({label/name, box/rect}) for anchoring."""
        meta = self.metadata()
        if not isinstance(meta, dict):
            return []
        out: list[dict] = []
        for key in ("elements", "targets", "ui_elements"):
            value = meta.get(key)
            if isinstance(value, list):
                out.extend(item for item in value if isinstance(item, dict))
        return out

    def cursor_pos(self) -> tuple[int, int] | None:
        """Current physical cursor position, if observable (used for takeover)."""
        return None

    def mouse_button_down(self) -> bool:
        """Whether a physical mouse button is currently held down."""
        return False

    def physical_mouse_seq(self) -> int:
        """Monotonic counter bumped only by physical (non-injected) mouse events."""
        return 0

    def pointer_press_count(self) -> int | None:
        """Count physical button presses and wheel events independently of motion."""
        return None

    def approval_click_seq(self, previous_presses: int) -> int | None:
        """Return the exact sequence of one verified shell click, if available."""
        return None

    def foreground_window_id(self) -> int | None:
        """Opaque local input target for detecting focus changes during inference."""
        return None

    def foreground_window_title(self) -> str:
        """Title of the currently focused OS window, if observable."""
        return str(self.metadata().get("active_window") or "")

    def capture_foreground(self) -> tuple[str, bool | None]:
        """Return the local title and whether the launching desktop client owns the window."""
        return self.foreground_window_title(), None

    def metadata(self) -> dict:
        """Extra state handed to the planner (virtual desktop state, targets...)."""
        return {}

    def clear_annotations(self) -> None:
        pass

    def close(self) -> None:
        pass

    async def sleep_interruptible(self, ms: int, is_cancelled) -> bool:
        """Sleep in small slices; returns True if cancelled while waiting."""
        remaining = max(0, ms) / 1000.0
        while remaining > 0:
            if is_cancelled():
                return True
            step = min(0.05, remaining)
            await asyncio.sleep(step)
            remaining -= step
        return is_cancelled()


async def close_runtime(runtime: Runtime) -> None:
    """Async runtimes must release their transport before the event loop exits."""
    close = getattr(runtime, "aclose", None)
    if close is None:
        runtime.close()
    else:
        await close()
