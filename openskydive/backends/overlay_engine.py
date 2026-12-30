"""Renderer-agnostic overlay + ink/canvas scene engine.

This module implements the client-side state and rendering semantics for the
``annotate``, ``ink`` (atomic tools and canvas selection / bg), the low-level
stateful ink family (``stroke``, ``ink_down``, ``ink_move``, ``append``,
``hold``, ``ink_up``, ``fill``), ``canvas``/``canvas_list``/``clear`` and
``release``/``stop``/``hangup`` actions from ``openskydive.actions.v3.1``.

The engine receives :class:`openskydive.actions.Action` objects whose
coordinates are **already in logical screen pixels** (the runtime converts
canonical norm1000 values with ``actions_v3.action_v3_to_pixel`` before
calling :meth:`OverlayEngine.apply`).

Error policy
------------
Invalid state transitions, invalid geometry/style values, unknown canvases,
duplicate canvases, canvas-limit violations and unsupported parameters raise
:class:`OverlayError` (a ``ValueError`` subclass).  Nothing is applied when an
``apply`` call raises.  The client runtime catches ``OverlayError`` and turns
it into a failed ``ActionResult``.  Renderer-facing methods (:meth:`snapshot`,
:meth:`render_pil`) also purge TTL-expired items.

Choice notes (documented behaviour)
-----------------------------------
* Auto ids for canvases are ``c1``, ``c2``, ...; duplicate explicit ids raise.
* ``canvas create`` adds a canvas but does not switch the active canvas;
  only ``canvas select`` switches active.
* Closing the last remaining canvas is rejected (``OverlayError``).  Closing
  the active canvas selects the first remaining canvas (insertion order).
  Closed canvases and their items are removed from state.
* ``snapshot()["items"]`` contains the items of the active canvas only.
  Canvas state is completely isolated per canvas.
* Creating an item with an ``id`` that already exists in the target canvas
  replaces the previous item (the new item is appended on top).
* Erasing removes any intersecting overlay item as a whole (no splitting).
* A low-level ``selection`` with fewer than 3 points is discarded without
  replacing an existing active selection.
* ``selection op=cut`` stores the polygon on the clipboard and removes the
  active selection outline item; it does not remove other overlay items.
* ``selection op=paste`` places the copied polygon with its bounding-box
  top-left at the optional ``(x, y)`` (or at its original position).
* ``fill`` with ``id`` sets/replaces ``fill`` on the addressed closed item;
  without ``id`` it creates a new filled polygon from the active selection
  and keeps the selection active.
* ``bg on`` creates a persistent full-screen semi-transparent tint item
  (no TTL); ``bg off`` removes it.  ``bg down``/``up`` and low-level
  ``ink_down tool=bg`` create ``bg`` marker stroke items.
* TTL resolution order: ``action.ttl_ms`` (when present and non-zero), then
  the ``ttl_ms`` keyword argument of :meth:`apply`, then ``default_ttl_ms``.
  Zero/``None`` values fall through to the next source.  Expired items have
  ``expires_at <= now`` and are purged on snapshot/render/canvas_list.
"""

from __future__ import annotations

import copy
import math
import os
import random
import re
import secrets
import threading
import time
import weakref
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Iterable, Sequence

from PIL import Image, ImageColor, ImageDraw, ImageFont

from ..actions import Action
from ..drawing import MarkChange
from ..protocol.actions_v3 import ANNOTATION_SHAPES

# ---------------------------------------------------------------------------
# Palette / limits / vocabularies
# ---------------------------------------------------------------------------

ACCENT = "#fbbf24"
HALO = "#020617"
PANEL = "#020617"
SELECTION_COLOR = "#38bdf8"

PEN_TOOLS = ("pen", "pen2", "pen3", "pen4", "pen5", "pen6", "pen7")
LOW_LEVEL_INK_TOOLS = (*PEN_TOOLS, "eraser", "selection", "bg")
INK_TOOLS = (*LOW_LEVEL_INK_TOOLS, "text1")
PEN_COLORS = {
    "pen": "#fbbf24",
    "pen2": "#ef4444",
    "pen3": "#3b82f6",
    "pen4": "#22c55e",
    "pen5": "#a855f7",
    "pen6": "#ec4899",
    "pen7": "#f97316",
}
TEXT_STYLES = (
    "largetitle",
    "title1",
    "title2",
    "title3",
    "headline",
    "body",
    "callout",
    "subheadline",
    "footnote",
    "caption1",
    "caption2",
)
INK_SELECTION_OPS = ("select", "copy", "cut", "paste")
INK_BG_OPS = ("on", "off", "move", "down", "up", "lift")
CANVAS_OPS = ("create", "select", "clear", "close")

HANDLED_ACTIONS = frozenset(
    {
        "annotate",
        "ink",
        "ink_move",
        "ink_down",
        "ink_up",
        "stroke",
        "hold",
        "append",
        "fill",
        "canvas",
        "canvas_list",
        "clear",
        "release",
        "stop",
        "hangup",
    }
)

MAX_CANVASES_DEFAULT = 32
MAX_POINTS_PER_ACTION = 512
MAX_TOTAL_POINTS = 4096
MAX_CANVAS_TITLE_LEN = 200
MAX_TEXT_LEN = 500
MAX_FONT_LEN = 120
MAX_FONT_SIZE = 400.0
MAX_DRAW_WIDTH = 1000.0
MIN_INK_SPEED = 1
MAX_INK_SPEED = 10000

DEFAULT_FONT_SIZE = 18.0
DEFAULT_LABEL_SIZE = 16.0
DEFAULT_PEN_WIDTH = 4.0
DEFAULT_ERASER_WIDTH = 12.0
DEFAULT_BG_WIDTH = 8.0
DEFAULT_STROKE_WIDTH = 5.0
DEFAULT_CIRCLE_RADIUS = 68.0
DEFAULT_RECT_WIDTH = 160.0
DEFAULT_RECT_HEIGHT = 80.0
DEFAULT_PLATTER_RADIUS = 14.0
MAX_DRAWING_UNDO = 20
MIN_DRAWING_SIZE = 24.0
PASTE_FILL = "#fbbf246e"  # accent at ~43% alpha

# Default visual style for every overlay/ink scene. ``glass_brush`` renders
# frosted-glass halos, translucent glass bodies, dry-brush bristles and grain;
# ``classic`` keeps the original flat/halo strokes for rollback. The public
# semantics (colors, geometry, widths, hit-testing, TTLs) are identical in both.
OVERLAY_STYLES = ("glass_brush", "classic")
DEFAULT_OVERLAY_STYLE = "glass_brush"
FROST_TINT = (232, 242, 255)

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

_STYLE_SIZES = {
    "largetitle": 34.0,
    "title1": 28.0,
    "title2": 24.0,
    "title3": 20.0,
    "headline": 22.0,
    "body": 18.0,
    "callout": 18.0,
    "subheadline": 16.0,
    "footnote": 13.0,
    "caption1": 12.0,
    "caption2": 11.0,
}
_BOLD_STYLES = {"largetitle", "title1", "title2", "title3", "headline"}

# A small explicit CSS table for common names; Pillow's ImageColor colormap
# (148 names) is used as a fallback for the rest.
_CSS_BASIC = {
    "black": "#000000",
    "white": "#ffffff",
    "red": "#ff0000",
    "green": "#008000",
    "lime": "#00ff00",
    "blue": "#0000ff",
    "yellow": "#ffff00",
    "cyan": "#00ffff",
    "aqua": "#00ffff",
    "magenta": "#ff00ff",
    "fuchsia": "#ff00ff",
    "gray": "#808080",
    "grey": "#808080",
    "silver": "#c0c0c0",
    "maroon": "#800000",
    "olive": "#808000",
    "purple": "#800080",
    "teal": "#008080",
    "navy": "#000080",
    "orange": "#ffa500",
    "pink": "#ffc0cb",
    "brown": "#a52a2a",
    "gold": "#ffd700",
    "limegreen": "#32cd32",
    "skyblue": "#87ceeb",
    "lightblue": "#add8e6",
    "lightgreen": "#90ee90",
    "darkred": "#8b0000",
    "darkblue": "#00008b",
    "darkgreen": "#006400",
    "rebeccapurple": "#663399",
}

_FONT_REGULAR = (
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/System/Library/Fonts/SFNS.ttf",
)
_FONT_BOLD = (
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
)
_FONT_DIRS = (
    "C:/Windows/Fonts",
    "/usr/share/fonts/truetype",
    "/usr/share/fonts/opentype",
    "/Library/Fonts",
    "/System/Library/Fonts",
    "/System/Library/Fonts/Supplemental",
)

# ---------------------------------------------------------------------------
# Public error/result types
# ---------------------------------------------------------------------------


class OverlayError(ValueError):
    """Raised when an overlay action or state transition is invalid."""


@dataclass
class OverlayResult:
    ok: bool = True
    detail: str = ""
    data: dict[str, Any] | None = None


@dataclass
class _DrawingPatch:
    """Only the painted pixels of a held scene, valid against one protected reference."""
    reference: weakref.ReferenceType[Image.Image]
    style: str
    items: list[dict[str, Any]]
    box: tuple[int, int, int, int]
    mask: Image.Image
    pixels: Image.Image

    def intersects(self, boxes: tuple) -> bool:
        x0, y0, x1, y1 = self.box
        return any(x0 < right and left < x1 and y0 < bottom and top < y1 for left, top, right, bottom in boxes)


@dataclass
class _Scene:
    """The finished drawings of one canvas, copied so that undo can bring them back."""

    canvas: str
    items: list[dict[str, Any]]
    focus: int


@dataclass
class _Canvas:
    id: str
    title: str
    created_at: float
    items: list[dict[str, Any]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Validation / color / geometry helpers
# ---------------------------------------------------------------------------


def _clean_num(value: Any, field: str) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OverlayError(f"Field '{field}' must be a finite number")
    f = float(value)
    if not math.isfinite(f):
        raise OverlayError(f"Field '{field}' must be a finite number")
    if isinstance(value, int):
        return value
    return int(f) if f.is_integer() else f


def _require_num(value: Any, field: str) -> int | float:
    if value is None:
        raise OverlayError(f"Field '{field}' is required")
    return _clean_num(value, field)


def _positive_num(value: Any, field: str, *, max_value: float | None = None) -> int | float:
    num = _require_num(value, field)
    if num <= 0:
        raise OverlayError(f"Field '{field}' must be > 0")
    if max_value is not None and num > max_value:
        raise OverlayError(f"Field '{field}' must be <= {max_value}")
    return num


def _nonneg_num(value: Any, field: str) -> int | float:
    num = _require_num(value, field)
    if num < 0:
        raise OverlayError(f"Field '{field}' must be >= 0")
    return num


def _int_range(value: Any, field: str, lo: int, hi: int) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OverlayError(f"Field '{field}' must be an integer in [{lo}, {hi}]")
    f = float(value)
    if not math.isfinite(f) or not f.is_integer():
        raise OverlayError(f"Field '{field}' must be an integer in [{lo}, {hi}]")
    out = int(f)
    if out < lo or out > hi:
        raise OverlayError(f"Field '{field}' must be an integer in [{lo}, {hi}]")
    return out


def _ink_speed(value: Any) -> int | None:
    if value is None:
        return None
    return _int_range(value, "speed", MIN_INK_SPEED, MAX_INK_SPEED)


def _require_points(
    value: Any,
    field: str,
    min_len: int,
    max_len: int,
) -> list[list[int | float]]:
    if value is None or not isinstance(value, (list, tuple)):
        raise OverlayError(f"Field '{field}' must contain {min_len}..{max_len} [x, y] points")
    if not (min_len <= len(value) <= max_len):
        raise OverlayError(f"Field '{field}' must contain {min_len}..{max_len} [x, y] points")
    out: list[list[int | float]] = []
    for idx, pt in enumerate(value):
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise OverlayError(f"Field '{field}[{idx}]' must be [x, y]")
        out.append(
            [
                _clean_num(pt[0], f"{field}[{idx}].x"),
                _clean_num(pt[1], f"{field}[{idx}].y"),
            ]
        )
    return out


def _validate_id_value(value: Any, field: str = "id") -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise OverlayError(f"Field '{field}' must match {_ID_RE.pattern}")
    return value


def _optional_id_value(value: Any, field: str = "id") -> str | None:
    if value is None:
        return None
    return _validate_id_value(value, field)


def _parse_hex_color(text: str, field: str) -> tuple[int, int, int, int]:
    h = text[1:]
    if len(h) not in (6, 8) or any(c not in "0123456789abcdefABCDEF" for c in h):
        raise OverlayError(f"Field '{field}' must be a color name or #RRGGBB/#RRGGBBAA")
    try:
        if len(h) == 6:
            return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255)
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), int(h[6:8], 16))
    except ValueError as exc:  # pragma: no cover - guarded above
        raise OverlayError(f"Field '{field}' is not a valid color") from exc


def _parse_color(value: Any, field: str = "color") -> tuple[int, int, int, int]:
    if not isinstance(value, str):
        raise OverlayError(f"Field '{field}' must be a color name or #RRGGBB/#RRGGBBAA")
    s = value.strip()
    if not s:
        raise OverlayError(f"Field '{field}' must be a color name or #RRGGBB/#RRGGBBAA")
    low = s.lower()
    if low == "transparent":
        return (0, 0, 0, 0)
    if s.startswith("#"):
        return _parse_hex_color(s, field)
    if low in _CSS_BASIC:
        return _parse_hex_color(_CSS_BASIC[low], field)
    try:
        parsed = ImageColor.getrgb(s)
    except ValueError as exc:
        raise OverlayError(f"Field '{field}' is not a valid color: {value!r}") from exc
    if len(parsed) == 4:
        return (int(parsed[0]), int(parsed[1]), int(parsed[2]), int(parsed[3]))
    return (int(parsed[0]), int(parsed[1]), int(parsed[2]), 255)


def _canonical_color(value: Any, field: str = "color") -> str:
    r, g, b, a = _parse_color(value, field)
    if a == 255:
        return f"#{r:02x}{g:02x}{b:02x}"
    return f"#{r:02x}{g:02x}{b:02x}{a:02x}"


def _canonical_optional(value: Any, field: str) -> str | None:
    if value is None:
        return None
    return _canonical_color(value, field)


def _rgba(value: Any, default: str = ACCENT) -> tuple[int, int, int, int]:
    return _parse_color(value if value is not None else default, "color")


# ---------------------------------------------------------------------------
# Fonts and text helpers
# ---------------------------------------------------------------------------

_MEASURE_IMAGE = Image.new("RGBA", (1, 1), (0, 0, 0, 0))
_MEASURE_DRAW = ImageDraw.Draw(_MEASURE_IMAGE)


@lru_cache(maxsize=256)
def _load_font(size: int, family: str | None = None, bold: bool = False):
    px_size = max(1, int(round(size)))
    paths: list[str] = []
    if family:
        base = os.path.basename(str(family).replace("\\", "/"))
        if base:
            names = [base]
            if not base.lower().endswith((".ttf", ".ttc", ".otf")):
                names.extend([base + ".ttf", base + ".ttc", base.replace(" ", "") + ".ttf"])
            for directory in _FONT_DIRS:
                for name in names:
                    paths.append(os.path.join(directory, name))
    paths.extend(_FONT_BOLD if bold else _FONT_REGULAR)
    for path in paths:
        try:
            return ImageFont.truetype(path, size=px_size)
        except (OSError, ValueError):
            continue
    try:
        return ImageFont.load_default(size=px_size)
    except TypeError:  # very old Pillow
        return ImageFont.load_default()


def _text_bbox(text: str, font) -> tuple[int, int, int, int]:
    try:
        if "\n" in text:
            return _MEASURE_DRAW.multiline_textbbox((0, 0), text, font=font)
        return _MEASURE_DRAW.textbbox((0, 0), text, font=font)
    except Exception:  # noqa: BLE001 - fallback estimation
        size = float(getattr(font, "size", 18) or 18)
        lines = text.split("\n") or [""]
        width = max(1, max(len(line) for line in lines)) * size * 0.6
        height = max(1, len(lines)) * size * 1.2
        return (0, 0, int(width), int(height))


def _draw_text_at(
    draw: ImageDraw.ImageDraw,
    x: float,
    y: float,
    text: str,
    font,
    fill: tuple[int, int, int, int],
    *,
    halo: tuple[int, int, int, int] | None = None,
) -> None:
    kwargs: dict[str, Any] = {}
    if halo is not None:
        kwargs["stroke_width"] = 1
        kwargs["stroke_fill"] = halo
    try:
        if "\n" in text:
            draw.multiline_text((x, y), text, font=font, fill=fill, spacing=2, **kwargs)
        else:
            draw.text((x, y), text, font=font, fill=fill, **kwargs)
    except Exception:  # noqa: BLE001
        try:
            draw.text((x, y), text, font=font, fill=fill)
        except Exception:  # noqa: BLE001
            pass


# ---------------------------------------------------------------------------
# Drawing primitives
# ---------------------------------------------------------------------------


def _int_width(value: Any, default: float) -> int:
    try:
        w = float(value) if value is not None else float(default)
    except (TypeError, ValueError):
        w = float(default)
    return max(1, int(round(w)))


def _draw_polyline(
    draw: ImageDraw.ImageDraw,
    pts: Sequence[Sequence[float]],
    color: tuple[int, int, int, int],
    width: float,
    *,
    closed: bool = False,
) -> None:
    if not pts or color[3] == 0:
        return
    seq = [(float(pt[0]), float(pt[1])) for pt in pts]
    wf = max(1.0, float(width))
    w = max(1, int(round(wf)))
    if len(seq) == 1:
        r = max(wf / 2.0, 1.0)
        x, y = seq[0]
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
        return
    line_pts = seq + [seq[0]] if closed else seq
    try:
        draw.line(line_pts, fill=color, width=w, joint="curve")
    except TypeError:
        draw.line(line_pts, fill=color, width=w)
    r = wf / 2.0
    if r >= 0.5:
        for x, y in line_pts:
            draw.ellipse((x - r, y - r, x + r, y + r), fill=color)


def _draw_pen_core(
    draw: ImageDraw.ImageDraw, points: Sequence[Sequence[float]], color: tuple[int, int, int, int], width: float,
) -> None:
    """Lift a solid brush over the last two widths, retaining the exact endpoint."""
    if len(points) < 3 or points[0] == points[-1] or width < 4:
        _draw_polyline(draw, points, color, width)
        return
    length = _polyline_length(points)
    if length < width * 4:
        _draw_polyline(draw, points, color, width)
        return
    # Each inner stroke stops a little earlier. Round caps soften the join.
    lift = min(2 * width, length / 4)
    _draw_polyline(draw, points, color, width * 0.4)
    i, trimmed = len(points) - 1, 0.0
    for band in range(1, 5):
        cut = lift * band / 4
        while i > 0:
            x, y = points[i]
            u, v = points[i - 1]
            segment = math.hypot(u - x, v - y)
            if trimmed + segment >= cut and segment > 0:
                t = (cut - trimmed) / segment
                tip = (x + t * (u - x), y + t * (v - y))
                _draw_polyline(draw, [*points[:i], tip], color, width * (0.4 + 0.15 * band))
                break
            trimmed += segment
            i -= 1


def _draw_dashed_polyline(
    draw: ImageDraw.ImageDraw,
    pts: Sequence[Sequence[float]],
    color: tuple[int, int, int, int],
    width: float,
    *,
    closed: bool = True,
    dash: float = 8.0,
    gap: float = 5.0,
) -> None:
    if not pts:
        return
    seq = [(float(pt[0]), float(pt[1])) for pt in pts]
    if len(seq) == 1:
        _draw_polyline(draw, seq, color, width)
        return
    if closed:
        seq = seq + [seq[0]]
    w = max(1, int(round(width)))
    for i in range(len(seq) - 1):
        ax, ay = seq[i]
        bx, by = seq[i + 1]
        length = math.hypot(bx - ax, by - ay)
        if length <= 0:
            continue
        ux = (bx - ax) / length
        uy = (by - ay) / length
        pos = 0.0
        while pos < length:
            end = min(length, pos + dash)
            p1 = (ax + ux * pos, ay + uy * pos)
            p2 = (ax + ux * end, ay + uy * end)
            draw.line([p1, p2], fill=color, width=w)
            pos = end + gap


def _draw_rounded(
    draw: ImageDraw.ImageDraw,
    box: Sequence[float],
    radius: float,
    *,
    fill: tuple[int, int, int, int] | None = None,
    outline: tuple[int, int, int, int] | None = None,
    width: int = 1,
) -> None:
    xa, xb = sorted((float(box[0]), float(box[2])))
    ya, yb = sorted((float(box[1]), float(box[3])))
    if xb <= xa:
        xb = xa + 1.0
    if yb <= ya:
        yb = ya + 1.0
    bw = xb - xa
    bh = yb - ya
    rad = max(0.0, min(float(radius), bw / 2.0, bh / 2.0))
    kwargs: dict[str, Any] = {}
    if fill is not None:
        kwargs["fill"] = fill
    if outline is not None:
        kwargs["outline"] = outline
        kwargs["width"] = max(1, min(int(width), max(1, int(min(bw, bh) / 2.0))))
    if fill is None and outline is None:
        return
    try:
        draw.rounded_rectangle((xa, ya, xb, yb), radius=rad, **kwargs)
    except Exception:  # noqa: BLE001 - fallback for degenerate shapes
        if fill is not None:
            draw.rectangle((xa, ya, xb, yb), fill=fill)
        if outline is not None:
            draw.rectangle((xa, ya, xb, yb), outline=outline, width=kwargs.get("width", 1))


def _draw_ellipse_outline(
    draw: ImageDraw.ImageDraw,
    box: Sequence[float],
    color: tuple[int, int, int, int],
    width: int,
) -> None:
    xa, xb = sorted((float(box[0]), float(box[2])))
    ya, yb = sorted((float(box[1]), float(box[3])))
    if xb <= xa or yb <= ya:
        return
    w = max(1, int(width))
    maxw = max(1, int(min(xb - xa, yb - ya) / 2.0))
    try:
        draw.ellipse((xa, ya, xb, yb), outline=color, width=min(w, maxw))
    except Exception:  # noqa: BLE001
        pass


def _draw_arc(
    draw: ImageDraw.ImageDraw,
    box: Sequence[float],
    start: float,
    end: float,
    color: tuple[int, int, int, int],
    width: int,
) -> None:
    xa, xb = sorted((float(box[0]), float(box[2])))
    ya, yb = sorted((float(box[1]), float(box[3])))
    if xb <= xa or yb <= ya:
        return
    w = max(1, int(width))
    maxw = max(1, int(min(xb - xa, yb - ya) / 2.0))
    try:
        draw.arc((xa, ya, xb, yb), start=float(start), end=float(end), fill=color, width=min(w, maxw))
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# Frosted-glass / rough-brush decoration (default ``glass_brush`` style)
# ---------------------------------------------------------------------------
#
# The core geometry, colors and widths are still rendered exactly as before
# (tests and hit-testing depend on them).  These helpers add the default
# material treatment around the core strokes: a milky diffuse glass halo, a
# translucent glass body, deterministic dry-brush bristles that follow the
# path, a pale specular filament and fine grain speckles.  All randomness is
# seeded from the item so repeated frames render identically (no flicker).


def _seed_from(*parts: Any) -> int:
    h = 2166136261
    for part in parts:
        for byte in str(part).encode("utf-8"):
            h = ((h ^ byte) * 16777619) & 0xFFFFFFFF
    return h


def _item_seed(item: dict[str, Any], salt: str = "") -> int:
    pts = item.get("points")
    pts_key = ""
    if isinstance(pts, (list, tuple)):
        pts_key = ";".join(
            f"{p[0]:.1f},{p[1]:.1f}" if isinstance(p, (list, tuple)) and len(p) >= 2 else str(p)
            for p in pts[:8]
        )
    return _seed_from(
        salt,
        item.get("id"),
        item.get("kind"),
        item.get("shape"),
        item.get("tool"),
        item.get("color"),
        item.get("fill"),
        item.get("stroke"),
        item.get("x"),
        item.get("y"),
        item.get("to_x"),
        item.get("to_y"),
        item.get("radius"),
        item.get("width"),
        pts_key,
    )


def _mix_rgb(color: Sequence[int], target: Sequence[int], t: float) -> tuple[int, int, int]:
    u = max(0.0, min(1.0, float(t)))
    return (
        int(round(color[0] * (1.0 - u) + target[0] * u)),
        int(round(color[1] * (1.0 - u) + target[1] * u)),
        int(round(color[2] * (1.0 - u) + target[2] * u)),
    )


def _circle_points(cx: float, cy: float, r: float, start_deg: float = 0.0, end_deg: float = 360.0, steps: int = 56) -> list[tuple[float, float]]:
    n = max(2, int(steps))
    span = end_deg - start_deg
    out: list[tuple[float, float]] = []
    for i in range(n + 1):
        ang = math.radians(start_deg + span * (i / n))
        out.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return out


def _ellipse_axes(item: dict[str, Any]) -> tuple[float, float, float, float, float, float]:
    """Center and the two rotated semiaxis vectors, in desktop pixels."""
    x0, y0, x1, y1 = _box_from_item(item)
    rx, ry = (x1 - x0) / 2, (y1 - y0) / 2
    angle = math.radians(item.get("rotation_degrees") or 0)
    c, s = math.cos(angle), math.sin(angle)
    return x0 + rx, y0 + ry, rx * c, rx * s, -ry * s, ry * c


def _ellipse_points(item: dict[str, Any]) -> list[tuple[float, float]]:
    """Sample for the raster overlay and hit tests only. The action retains its box."""
    cx, cy, ux, uy, vx, vy = _ellipse_axes(item)
    radius = max(math.hypot(ux, uy), math.hypot(vx, vy))
    steps = min(512, max(48, 4 * math.ceil(math.sqrt(radius * 2))))
    points = []
    for i in range(steps):
        t = math.tau * i / steps
        c, s = math.cos(t), math.sin(t)
        points.append((cx + ux * c + vx * s, cy + uy * c + vy * s))
    return points


def _smooth_pen(points: list[list[float]]) -> list[list[float]]:
    """Sample monotone cubic Hermite segments without overshooting adjacent knots."""
    knots = []
    for p in points:
        if not knots or p != knots[-1]:
            knots.append(p)
    if len(knots) < 3:
        return knots

    def slope(a: float, b: float) -> float:
        return 2 * a * b / (a + b) if a * b > 0 else 0.0

    closed = knots[0] == knots[-1] and len({tuple(p) for p in knots}) >= 3
    slopes = []
    for i, p in enumerate(knots):
        before = knots[i - 1] if i else (knots[-2] if closed else None)
        after = knots[i + 1] if i + 1 < len(knots) else (knots[1] if closed else None)
        if before is None:
            slopes.append([knots[1][k] - p[k] for k in (0, 1)])
        elif after is None:
            slopes.append([p[k] - before[k] for k in (0, 1)])
        else:
            slopes.append([slope(p[k] - before[k], after[k] - p[k]) for k in (0, 1)])

    # Bound the scene size even when a model supplies hundreds of long segments.
    limit = min(32, 1023 // (len(knots) - 1))
    path = [knots[0]]
    for i, (p, q) in enumerate(zip(knots, knots[1:])):
        steps = min(limit, max(1, math.ceil(math.dist(p, q) / 4)))
        for j in range(1, steps):
            t = j / steps
            u = 1 - t
            a, b = (1 + 2 * t) * u * u, t * u * u
            c, d = (1 + 2 * u) * t * t, -u * t * t
            path.append([
                round(a * p[k] + b * slopes[i][k] + c * q[k] + d * slopes[i + 1][k], 3)
                for k in (0, 1)
            ])
        path.append(q)
    return path


def _rounded_box_points(box: Sequence[float], radius: float, per_corner: int = 5) -> list[tuple[float, float]]:
    xa, xb = sorted((float(box[0]), float(box[2])))
    ya, yb = sorted((float(box[1]), float(box[3])))
    r = max(0.0, min(float(radius), (xb - xa) / 2.0, (yb - ya) / 2.0))
    if r <= 0.5:
        return [(xa, ya), (xb, ya), (xb, yb), (xa, yb)]
    n = max(1, int(per_corner))
    corners = (
        (xa + r, ya + r, 180.0, 270.0),
        (xb - r, ya + r, 270.0, 360.0),
        (xb - r, yb - r, 0.0, 90.0),
        (xa + r, yb - r, 90.0, 180.0),
    )
    pts: list[tuple[float, float]] = []
    for cx, cy, start, end in corners:
        for i in range(n + 1):
            ang = math.radians(start + (end - start) * (i / n))
            pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def _polyline_normals(seq: Sequence[tuple[float, float]], closed: bool) -> list[tuple[float, float]]:
    n = len(seq)
    if n <= 1:
        return [(1.0, 0.0)] * n
    out: list[tuple[float, float]] = []
    for i in range(n):
        if closed:
            prev = seq[(i - 1) % n]
            nxt = seq[(i + 1) % n]
        else:
            prev = seq[max(0, i - 1)]
            nxt = seq[min(n - 1, i + 1)]
        tx = nxt[0] - prev[0]
        ty = nxt[1] - prev[1]
        mag = math.hypot(tx, ty)
        if mag <= 1e-9:
            out.append((0.0, 1.0))
        else:
            out.append((-ty / mag, tx / mag))
    return out


def _offset_polyline(
    seq: Sequence[tuple[float, float]],
    offset: float,
    *,
    closed: bool = False,
    wobble: float = 0.0,
    rng: random.Random | None = None,
) -> list[tuple[float, float]]:
    normals = _polyline_normals(seq, closed)
    out: list[tuple[float, float]] = []
    for (x, y), (nx, ny) in zip(seq, normals):
        off = offset
        if wobble and rng is not None:
            off += (rng.random() * 2.0 - 1.0) * wobble
        out.append((x + nx * off, y + ny * off))
    return out


def _polyline_length(seq: Sequence[Sequence[float]], closed: bool = False) -> float:
    if len(seq) < 2:
        return 0.0
    total = 0.0
    for i in range(len(seq) - 1):
        total += math.hypot(seq[i + 1][0] - seq[i][0], seq[i + 1][1] - seq[i][1])
    if closed:
        total += math.hypot(seq[0][0] - seq[-1][0], seq[0][1] - seq[-1][1])
    return total


def _sample_polyline(
    seq: Sequence[tuple[float, float]], count: int, closed: bool = False
) -> list[tuple[float, float]]:
    n = max(1, int(count))
    if not seq:
        return []
    if len(seq) == 1:
        return [seq[0]] * n
    loop = list(seq) + ([seq[0]] if closed else [])
    total = _polyline_length(seq, closed)
    if total <= 1e-9:
        return [seq[0]] * n
    out: list[tuple[float, float]] = []
    for k in range(n):
        target = total * ((k + 0.5) / n)
        acc = 0.0
        for i in range(len(loop) - 1):
            ax, ay = loop[i]
            bx, by = loop[i + 1]
            seg = math.hypot(bx - ax, by - ay)
            if seg <= 0:
                continue
            if acc + seg >= target:
                t = (target - acc) / seg
                out.append((ax + (bx - ax) * t, ay + (by - ay) * t))
                break
            acc += seg
        else:
            out.append(loop[-1])
    return out


def _draw_rough_polyline(
    draw: ImageDraw.ImageDraw,
    pts: Sequence[tuple[float, float]],
    color: tuple[int, int, int, int],
    width: float,
    *,
    closed: bool = False,
    rng: random.Random | None = None,
    skip: float = 0.22,
) -> None:
    seq = list(pts)
    if closed and len(seq) > 1:
        seq.append(seq[0])
    if len(seq) < 2:
        if seq:
            _draw_polyline(draw, seq, color, width)
        return
    r = rng or random.Random(0)
    run: list[tuple[float, float]] = []
    for i in range(len(seq) - 1):
        if r.random() < skip:
            if len(run) >= 2:
                _draw_polyline(draw, run, color, width)
            run = []
        else:
            if not run:
                run = [seq[i]]
            run.append(seq[i + 1])
    if len(run) >= 2:
        _draw_polyline(draw, run, color, width)


def _draw_glass_stroke(
    draw: ImageDraw.ImageDraw,
    pts: Sequence[Sequence[float]],
    color: tuple[int, int, int, int],
    width: float,
    *,
    closed: bool = False,
    seed: int = 0,
) -> None:
    """Frosted glass + dry-brush decoration drawn *before* the opaque core."""
    if not pts:
        return
    seq = [(float(p[0]), float(p[1])) for p in pts]
    w = max(1.0, float(width))
    rng = random.Random(seed)
    alpha_scale = max(0.25, min(1.0, color[3] / 255.0))
    frost = _mix_rgb(color, FROST_TINT, 0.64)
    body = _mix_rgb(color, FROST_TINT, 0.46)
    length = _polyline_length(seq, closed)
    if len(seq) == 1 or length <= 1e-6:
        x, y = seq[0]
        r = max(1.0, w / 2.0)
        for grow, alpha in ((max(6.0, w * 1.2), 34), (max(2.5, w * 0.45), 62)):
            a = int(alpha * alpha_scale)
            draw.ellipse(
                (x - r - grow, y - r - grow, x + r + grow, y + r + grow),
                fill=(frost[0], frost[1], frost[2], a),
            )
        body_alpha = min(205, max(110, int(color[3] * 0.75)))
        draw.ellipse((x - r - 1, y - r - 1, x + r + 1, y + r + 1),
                     fill=(body[0], body[1], body[2], body_alpha))
        for _ in range(3):
            gx = x + (rng.random() * 2 - 1) * (w * 1.6 + 3.0)
            gy = y + (rng.random() * 2 - 1) * (w * 1.6 + 3.0)
            gr = 0.6 + rng.random() * 1.1
            gc = _mix_rgb(color, FROST_TINT, 0.25 + rng.random() * 0.35)
            draw.ellipse((gx - gr, gy - gr, gx + gr, gy + gr),
                         fill=(gc[0], gc[1], gc[2], int((90 + rng.random() * 80) * alpha_scale)))
        return

    # 1. Milky frosted-glass diffusion: two wide translucent layers.
    _draw_polyline(draw, seq, (frost[0], frost[1], frost[2], int(34 * alpha_scale)),
                   w + max(11.0, w * 2.5), closed=closed)
    _draw_polyline(draw, seq, (frost[0], frost[1], frost[2], int(60 * alpha_scale)),
                   w + max(4.5, w * 1.1), closed=closed)
    # 2. Translucent tinted glass body.
    body_alpha = min(200, max(115, int(color[3] * 0.45) + 52))
    _draw_polyline(draw, seq, (body[0], body[1], body[2], body_alpha), w + max(4.6, w * 0.55), closed=closed)
    # 3. Dry-brush bristles that follow the path with deterministic wobble.
    bristles = 3 if w >= 2.0 else 2
    for i in range(bristles):
        side = -1.0 if i % 2 == 0 else 1.0
        frac = 0.27 + 0.20 * (i // 2) + rng.random() * 0.12
        bpts = _offset_polyline(seq, side * w * frac, closed=closed, wobble=w * 0.12, rng=rng)
        bcol = _mix_rgb(color, FROST_TINT, 0.12 + 0.38 * rng.random())
        bw = max(0.9, w * (0.16 + 0.13 * rng.random()))
        balpha = int((125 + rng.random() * 85) * alpha_scale)
        _draw_rough_polyline(draw, bpts, (bcol[0], bcol[1], bcol[2], balpha), bw,
                             closed=closed, rng=rng)
    # 4. Pale specular frost filament near one edge.
    spec = _offset_polyline(seq, -w * 0.20, closed=closed, wobble=w * 0.05, rng=rng)
    _draw_rough_polyline(draw, spec, (FROST_TINT[0], FROST_TINT[1], FROST_TINT[2],
                                      int(155 * alpha_scale)),
                         max(0.8, w * 0.16), closed=closed, rng=rng, skip=0.12)
    # 5. Frosted grain speckles scattered along the stroke.
    n = min(32, max(4, int(length / max(16.0, w * 6.0))))
    samples = _sample_polyline(seq, n * 2, closed=closed)
    if samples:
        for _ in range(n):
            sx, sy = samples[rng.randrange(len(samples))]
            jitter = w * 0.85 + 2.0
            gx = sx + (rng.random() * 2 - 1) * jitter
            gy = sy + (rng.random() * 2 - 1) * jitter
            gr = 0.5 + rng.random() * 1.2
            gc = _mix_rgb(color, FROST_TINT, 0.22 + rng.random() * 0.38)
            draw.ellipse((gx - gr, gy - gr, gx + gr, gy + gr),
                         fill=(gc[0], gc[1], gc[2], int((80 + rng.random() * 90) * alpha_scale)))


def _draw_glass_box(
    draw: ImageDraw.ImageDraw,
    box: Sequence[float],
    radius: float,
    color: tuple[int, int, int, int],
    width: float,
    *,
    seed: int = 0,
) -> None:
    pts = _rounded_box_points(box, radius)
    _draw_glass_stroke(draw, pts, color, width, closed=True, seed=seed)


def _draw_panel_sheen(
    draw: ImageDraw.ImageDraw,
    box: Sequence[float],
    radius: float,
    fill: tuple[int, int, int, int],
    seed: int,
) -> None:
    """Glassy top sheen, inner rim and grain for filled panels (replacement draw)."""
    xa, xb = sorted((float(box[0]), float(box[2])))
    ya, yb = sorted((float(box[1]), float(box[3])))
    bw = xb - xa
    bh = yb - ya
    if bw < 3.0 or bh < 3.0 or fill[3] <= 0:
        return
    rng = random.Random(seed ^ 0x9E3779B9)
    sheen = _mix_rgb(fill, (255, 255, 255), 0.30)
    sheen_alpha = min(255, max(70, int(fill[3] * 0.72)))
    band = max(3.0, bh * 0.32)
    _draw_rounded(
        draw,
        (xa + 1.5, ya + 1.5, xb - 1.5, min(yb - 1.5, ya + band)),
        max(1.0, min(float(radius) - 1.0, band / 2.0)),
        fill=(sheen[0], sheen[1], sheen[2], sheen_alpha),
    )
    _draw_rounded(
        draw,
        (xa + 2.5, ya + 2.5, xb - 2.5, yb - 2.5),
        max(1.0, float(radius) - 2.0),
        outline=(FROST_TINT[0], FROST_TINT[1], FROST_TINT[2], 105),
        width=1,
    )
    n = min(36, max(4, int(bw * bh / 2600.0)))
    for _ in range(n):
        gx = xa + 3.0 + rng.random() * max(1.0, bw - 6.0)
        gy = ya + 3.0 + rng.random() * max(1.0, bh - 6.0)
        gr = 0.5 + rng.random() * 0.9
        ga = int(42 + rng.random() * 56)
        draw.ellipse((gx - gr, gy - gr, gx + gr, gy + gr),
                     fill=(FROST_TINT[0], FROST_TINT[1], FROST_TINT[2], ga))


def _draw_circle_sheen(
    draw: ImageDraw.ImageDraw,
    cx: float,
    cy: float,
    r: float,
    fill: tuple[int, int, int, int],
    width: float,
) -> None:
    if r <= 3.0 or fill[3] <= 0:
        return
    inner = max(1.0, r - max(2.5, width * 1.4))
    spec = _mix_rgb(fill, (255, 255, 255), 0.58)
    _draw_arc(
        draw,
        (cx - inner, cy - inner, cx + inner, cy + inner),
        205.0,
        318.0,
        (spec[0], spec[1], spec[2], 150),
        max(1, int(round(max(1.0, width * 0.3)))),
    )


# ---------------------------------------------------------------------------
# Geometry helpers (eraser / hit testing)
# ---------------------------------------------------------------------------


def _seg_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    dx = bx - ax
    dy = by - ay
    if dx == 0 and dy == 0:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    cx = ax + t * dx
    cy = ay + t * dy
    return math.hypot(px - cx, py - cy)


def _polyline_min_dist(
    px: float,
    py: float,
    pts: Sequence[Sequence[float]],
    *,
    closed: bool = False,
) -> float:
    if not pts:
        return math.inf
    if len(pts) == 1:
        return math.hypot(px - float(pts[0][0]), py - float(pts[0][1]))
    best = math.inf
    for i in range(len(pts) - 1):
        ax, ay = float(pts[i][0]), float(pts[i][1])
        bx, by = float(pts[i + 1][0]), float(pts[i + 1][1])
        d = _seg_dist(px, py, ax, ay, bx, by)
        if d < best:
            best = d
    if closed and len(pts) > 2:
        ax, ay = float(pts[-1][0]), float(pts[-1][1])
        bx, by = float(pts[0][0]), float(pts[0][1])
        d = _seg_dist(px, py, ax, ay, bx, by)
        if d < best:
            best = d
    return best


def _point_in_polygon(px: float, py: float, pts: Sequence[Sequence[float]]) -> bool:
    if len(pts) < 3:
        return False
    inside = False
    n = len(pts)
    j = n - 1
    for i in range(n):
        xi, yi = float(pts[i][0]), float(pts[i][1])
        xj, yj = float(pts[j][0]), float(pts[j][1])
        if ((yi > py) != (yj > py)) and (
            px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-12) + xi
        ):
            inside = not inside
        j = i
    return inside


def _dist_point_to_box(px: float, py: float, box: Sequence[float]) -> float:
    x0, y0, x1, y1 = box
    dx = max(x0 - px, 0.0, px - x1)
    dy = max(y0 - py, 0.0, py - y1)
    return math.hypot(dx, dy)


def _box_segments(box: Sequence[float]) -> list[tuple[float, float, float, float]]:
    x0, y0, x1, y1 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    return [(x0, y0, x1, y0), (x1, y0, x1, y1), (x1, y1, x0, y1), (x0, y1, x0, y0)]


def _box_from_item(item: dict[str, Any]) -> tuple[float, float, float, float]:
    x = float(item.get("x") or 0.0)
    y = float(item.get("y") or 0.0)
    tx = item.get("to_x")
    ty = item.get("to_y")
    x2 = float(tx) if tx is not None else x + DEFAULT_RECT_WIDTH
    y2 = float(ty) if ty is not None else y + DEFAULT_RECT_HEIGHT
    return (min(x, x2), min(y, y2), max(x, x2), max(y, y2))


def _arc_points(item: dict[str, Any], steps: int = 48) -> list[tuple[float, float]]:
    cx = float(item.get("x") or 0.0)
    cy = float(item.get("y") or 0.0)
    r = float(item.get("radius") or 0.0)
    start = float(item.get("start_degrees") if item.get("start_degrees") is not None else 0.0)
    end = float(item.get("end_degrees") if item.get("end_degrees") is not None else 360.0)
    if end < start:
        end += 360.0
    span = end - start
    n = max(2, int(steps))
    out: list[tuple[float, float]] = []
    for i in range(n + 1):
        ang = math.radians(start + span * (i / n))
        out.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return out


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------


class OverlayEngine:
    """Thread-safe overlay + ink/canvas scene engine (see module docstring)."""

    def __init__(
        self,
        screen_size: tuple[int, int],
        *,
        max_canvases: int = MAX_CANVASES_DEFAULT,
        default_ttl_ms: int = 4000,
        render_style: str | None = None,
    ) -> None:
        if not isinstance(screen_size, (tuple, list)) or len(screen_size) != 2:
            raise OverlayError("screen_size must be a (width, height) pair")
        w, h = screen_size
        if (
            isinstance(w, bool)
            or isinstance(h, bool)
            or not isinstance(w, int)
            or not isinstance(h, int)
            or w <= 0
            or h <= 0
        ):
            raise OverlayError("screen_size dimensions must be positive integers")
        if isinstance(max_canvases, bool) or not isinstance(max_canvases, int) or max_canvases < 1:
            raise OverlayError("max_canvases must be a positive integer")
        if (
            isinstance(default_ttl_ms, bool)
            or not isinstance(default_ttl_ms, (int, float))
            or not math.isfinite(float(default_ttl_ms))
            or default_ttl_ms <= 0
        ):
            raise OverlayError("default_ttl_ms must be a positive number")
        resolved_style = render_style
        if resolved_style is None:
            resolved_style = os.environ.get("OPENSKYDIVE_OVERLAY_STYLE", DEFAULT_OVERLAY_STYLE)
        resolved_style = str(resolved_style).strip().lower() or DEFAULT_OVERLAY_STYLE
        if resolved_style not in OVERLAY_STYLES:
            raise OverlayError(f"render_style must be one of {OVERLAY_STYLES}")

        self.screen_size: tuple[int, int] = (w, h)
        self.width = w
        self.height = h
        self.max_canvases = max_canvases
        self.default_ttl_ms = int(default_ttl_ms) if float(default_ttl_ms).is_integer() else float(default_ttl_ms)
        self.render_style = resolved_style

        self._lock = threading.RLock()
        self._closed = False
        self._canvases: dict[str, _Canvas] = {}
        # New marks of a free sketch show only the requested paint. The dark edge and
        # the frosted brush help a mark on a control stand out from the application.
        self.sketching = False
        self._drawing_items: set[int] | None = None
        self._previous_drawing: set[int] = set()
        self._kept_drawings: set[int] = set()
        self._drawing_patch: _DrawingPatch | None = None
        # Each request to draw gets a number and a name, so the user can refer to it later.
        self._drawing_names: dict[int, str] = {}
        # A pointer gesture refers to one displayed version, never to a model-supplied mark ID.
        self._drawing_groups: dict[int, dict[int | None, str]] = {}
        self._drawing_number = 0
        self._drawing_focus = 0
        self._drawing_before: _Scene | None = None
        self._drawing_edited = False
        self._insert_at: int | None = None
        self._undo: list[_Scene] = []
        self._redo: list[_Scene] = []
        self._active_canvas = "default"
        self._canvases["default"] = _Canvas(id="default", title="Default", created_at=time.monotonic())

        self._id_counter = 0
        self._canvas_counter = 0

        # Low-level ink state machine.
        self.active_tool: str | None = None
        self.tool_down: bool = False
        self.current_points: list[list[int | float]] = []
        self.current_style: dict[str, Any] = {
            "tool": None,
            "color": None,
            "width": None,
            "size": None,
            "speed": None,
            "id": None,
            "canvas_id": None,
        }
        self.active_selection: list[list[int | float]] | None = None
        self.clipboard: list[list[int | float]] | None = None
        self._active_selection_item_id: str | None = None
        self._active_selection_canvas_id: str | None = None
        self._clipboard_canvas_id: str | None = None
        self.bg_state: dict[str, Any] = {
            "active": False,
            "color": None,
            "width": DEFAULT_BG_WIDTH,
            "down": False,
            "tint_item_id": None,
            "tint_canvas_id": None,
        }
        self._anchor: list[int | float] = [w // 2, h // 2]
        self._stroke: dict[str, Any] | None = None
        self.last_hold_ms: int | None = None

    # ------------------------------------------------------------------ public
    @property
    def active_canvas(self) -> str:
        with self._lock:
            return self._active_canvas

    def handles_action(self, action_type: str) -> bool:
        return action_type in HANDLED_ACTIONS

    def apply(
        self,
        action: Action,
        *,
        now: float | None = None,
        ttl_ms: int | None = None,
    ) -> OverlayResult:
        if not isinstance(action, Action):
            raise OverlayError("apply() expects an openskydive.actions.Action")
        ts = time.monotonic() if now is None else float(_clean_num(now, "now"))
        with self._lock:
            self._ensure_open()
            atype = action.type
            if atype not in HANDLED_ACTIONS:
                raise OverlayError(f"Unsupported overlay action '{atype}'")
            if atype == "annotate":
                return self._apply_annotate(action, ts, ttl_ms)
            if atype == "ink":
                return self._apply_ink(action, ts, ttl_ms)
            if atype == "ink_move":
                return self._apply_ink_move(action)
            if atype == "ink_down":
                return self._apply_ink_down(action, ts, ttl_ms)
            if atype == "hold":
                return self._apply_hold(action)
            if atype == "append":
                return self._apply_append(action)
            if atype == "ink_up":
                return self._apply_ink_up(action, ts)
            if atype == "stroke":
                return self._apply_stroke(action)
            if atype == "fill":
                return self._apply_fill(action, ts, ttl_ms)
            if atype == "canvas":
                return self._apply_canvas(action, ts)
            if atype == "canvas_list":
                self._purge_locked(ts)
                return OverlayResult(True, "Listed canvases.", data=self._canvas_list_locked())
            if atype == "clear":
                canvas = self._canvases[self._active_canvas]
                count = self._clear_canvas(canvas)
                return OverlayResult(
                    True,
                    f"Cleared {count} overlay item(s).",
                    data={"canvas_id": canvas.id, "count": count},
                )
            # release / stop / hangup lift the active low-level tool safely.
            res = self._lift_locked(ts)
            return OverlayResult(True, res.detail or "Released ink tool.", data=res.data)

    @property
    def drawing_active(self) -> bool:
        return self._drawing_items is not None

    def begin_drawing(
        self, *, resume: bool = False, name: str = "", join: bool = False, edit: int | None = None,
    ) -> None:
        """Pin new marks and optionally the visible remainder of the last task.

        New marks form a drawing of their own unless they ``join`` the last one.
        ``edit`` holds one finished drawing to change it. Unless that ends with a
        finished drawing, the old one comes back.
        """
        with self._lock:
            self._ensure_open()
            if self._drawing_items is not None:
                return
            self._drawing_items = set()
            self._drawing_before = self._scene_locked()
            self._drawing_edited = edit is not None
            last = self._drawing_focus
            if resume:
                self._purge_locked(time.monotonic())
                for item in self._canvases[self._active_canvas].items:
                    if id(item) in self._previous_drawing:
                        self._drawing_items.add(id(item))
                        item["expires_at"] = None
                        last = item["drawing"]
            shown = {item["drawing"] for item in self._canvases[self._active_canvas].items
                     if id(item) in self._kept_drawings | self._drawing_items}
            if edit in shown:
                self._drawing_number = edit
                self._drawing_items.update(id(item) for item in self._kept_items_locked() if item["drawing"] == edit)
            elif join and last in shown:
                self._drawing_number = last
            else:
                self._drawing_number = max(self._drawing_names, default=0) + 1
                self._drawing_names[self._drawing_number] = name
            self._previous_drawing.clear()

    def drawing_ids(self) -> tuple[str, ...]:
        """Identify the marks held on the active surface in paint order."""
        with self._lock:
            items = self._canvases[self._active_canvas].items
            held = self._drawing_items or set()
            return tuple(item["id"] for item in items if id(item) in held)

    def finish_drawing(self, ttl_ms: int | None, *, now: float | None = None) -> None:
        """Keep a finished drawing until it is cleared, or give the task's marks one timeout.

        A timeout leaves marks from an earlier finished drawing alone, so a failed
        follow-up cannot take that drawing off the screen.
        """
        with self._lock:
            held, self._drawing_items = self._drawing_items, None
            before, self._drawing_before = self._drawing_before, None
            self._drawing_patch = None
            self._insert_at = None
            if self._drawing_edited and held is not None:
                self._drawing_edited = False
                if ttl_ms is not None:
                    # An unfinished change must not leave half of the drawing behind.
                    for canvas in self._canvases.values():
                        for item in [item for item in canvas.items if id(item) in held]:
                            self._remove_item_object(canvas, item)
                    if before is not None:
                        self._restore_locked(before)
                    return
            self._previous_drawing = held or set()
            if ttl_ms is None:
                self._kept_drawings |= held or set()
                if before is not None:
                    self._remember_locked(before)
                if held:
                    self._drawing_focus = self._drawing_number
                    self._drawing_groups.pop(self._drawing_number, None)
                return
            if not held:
                return
            expires = self._expires_at(time.monotonic() if now is None else now, ttl_ms or self.default_ttl_ms)
            for canvas in self._canvases.values():
                for item in canvas.items:
                    if id(item) in held and id(item) not in self._kept_drawings:
                        item["expires_at"] = expires

    def earlier_drawing(self) -> bool:
        """Whether the active surface shows a finished drawing that this task does not hold."""
        with self._lock:
            return bool(self._earlier_items_locked())

    # -- changing finished drawings -------------------------------------------
    def _kept_items_locked(self) -> list[dict[str, Any]]:
        return [item for item in self._canvases[self._active_canvas].items if id(item) in self._kept_drawings]

    def _scene_locked(self) -> _Scene:
        return _Scene(self._active_canvas, copy.deepcopy(self._kept_items_locked()), self._drawing_focus)

    def _remember_locked(self, before: _Scene) -> bool:
        """Make the step since ``before`` one that the user can take back."""
        if before.canvas != self._active_canvas or before.items == self._kept_items_locked():
            return False
        self._undo.append(before)
        del self._undo[:-MAX_DRAWING_UNDO]
        self._redo.clear()
        return True

    def _restore_locked(self, scene: _Scene) -> None:
        canvas = self._canvases[scene.canvas]
        kept = {id(item) for item in canvas.items if id(item) in self._kept_drawings}
        for item in list(canvas.items):
            if id(item) in kept:
                self._handle_removed(canvas, item)
        restored = copy.deepcopy(scene.items)
        # Marks with a timeout belong to later requests and stay on top.
        canvas.items = restored + [item for item in canvas.items if id(item) not in kept]
        self._kept_drawings |= {id(item) for item in restored}
        self._drawing_focus = scene.focus
        self._previous_drawing = {id(item) for item in restored if item["drawing"] == scene.focus}

    def _step_locked(self, source: list[_Scene], target: list[_Scene]) -> bool:
        if self._closed or self._drawing_items is not None or not source or source[-1].canvas != self._active_canvas:
            return False
        target.append(self._scene_locked())
        self._restore_locked(source.pop())
        return True

    def undo_drawing(self) -> bool:
        """Take back the last drawing, change or clear. Marks with a timeout are not affected."""
        with self._lock:
            return self._step_locked(self._undo, self._redo)

    def redo_drawing(self) -> bool:
        with self._lock:
            return self._step_locked(self._redo, self._undo)

    def drawings(self) -> list[tuple[int, str]]:
        """Number and request of each finished drawing on the active surface, the latest in use last."""
        with self._lock:
            numbers = dict.fromkeys(item["drawing"] for item in self._kept_items_locked())
            return sorted(((n, self._drawing_names.get(n, "")) for n in numbers),
                          key=lambda drawing: drawing[0] == self._drawing_focus)

    def drawing_marks(self, number: int) -> list[dict[str, Any]]:
        """Copies of the marks of one finished or held drawing in paint order."""
        with self._lock:
            return copy.deepcopy(self._numbered_locked(number))

    def drawing_box(self, item: dict[str, Any]) -> tuple[float, float, float, float] | None:
        return self._item_bbox(item)

    def _numbered_locked(self, number: int) -> list[dict[str, Any]]:
        shown = self._kept_drawings | (self._drawing_items or set())
        return [item for item in self._canvases[self._active_canvas].items
                if id(item) in shown and item["drawing"] == number]

    def _group_id_locked(self, item: dict[str, Any]) -> str:
        # A standalone text mark has its own handle. Captions attached to a
        # shape move with the shape. Voice and undo still see one drawing.
        groups = self._drawing_groups.setdefault(item["drawing"], {})
        key = id(item) if item["kind"] == "text" or item.get("shape") in ("text", "label") else None
        if key not in groups:
            groups[key] = secrets.token_hex(16)
        return groups[key]

    def edit_group(self, group_id: str, *, dx: int = 0, dy: int = 0, remove: bool = False) -> bool:
        """Commit a pointer gesture only if the same finished drawing is still on this canvas."""
        with self._lock:
            if self._closed or self.drawing_active or not group_id or abs(dx) > self.width or abs(dy) > self.height:
                return False
            number = next((n for n, groups in self._drawing_groups.items() if group_id in groups.values()), None)
            if number is None:
                return False
            marks = tuple(i for i, item in enumerate(self._numbered_locked(number), 1)
                          if self._group_id_locked(item) == group_id)
            previous_focus = self._drawing_focus
            change = MarkChange(marks=marks, dx=dx, dy=dy, remove=remove)
            if not marks or not self.change_drawing(number, (change,)):
                return False
            # A follow-up can resume the drawing moved by the pointer, even if another was drawn last.
            kept = self._kept_items_locked()
            if remove:
                self._drawing_focus = previous_focus if any(item["drawing"] == previous_focus for item in kept) else (
                    kept[-1]["drawing"] if kept else 0)
            self._previous_drawing = {id(item) for item in kept if item["drawing"] == self._drawing_focus}
            return True

    def change_drawing(self, number: int, changes: Sequence[MarkChange]) -> bool:
        """Apply the changes to one drawing as a single step. Return whether anything changed.

        While that drawing is held for an edit, the step ends with :meth:`finish_drawing`.
        """
        with self._lock:
            self._ensure_open()
            held = self._drawing_items is not None
            if held and number != self._drawing_number:
                return False
            before = self._scene_locked()
            # Numbers refer to the drawing as the caller saw it.
            marks = self._numbered_locked(number)
            canvas = self._canvases[self._active_canvas]
            changed = False
            for change in changes:
                chosen = ([marks[i - 1 if i > 0 else i] for i in change.marks if -len(marks) <= i <= len(marks) and i]
                          if change.marks else marks)
                chosen = [item for item in chosen if any(item is other for other in canvas.items)]
                if not chosen:
                    continue
                if change.remove:
                    first = min(i for i, item in enumerate(canvas.items) if any(item is other for other in chosen))
                    for item in chosen:
                        canvas.items = [other for other in canvas.items if other is not item]
                        self._handle_removed(canvas, item)
                    if held:
                        # What replaces a mark takes its place, so a new body cannot cover the face.
                        self._insert_at = first if self._insert_at is None else min(first, self._insert_at)
                    changed = True
                    continue
                changed |= self._reshape_locked(chosen, change)
                changed |= self._repaint_locked(chosen, change)
            if not changed:
                return False
            self._drawing_patch = None
            self._drawing_focus = number
            self._drawing_groups.pop(number, None)
            return held or self._remember_locked(before)

    def _reshape_locked(self, items: list[dict[str, Any]], change: MarkChange) -> bool:
        """Resize around the center and move, without leaving the screen."""
        boxes = [box for item in items if (box := self._item_bbox(item))]
        if not boxes:
            return False
        left, top = min(b[0] for b in boxes), min(b[1] for b in boxes)
        right, bottom = max(b[2] for b in boxes), max(b[3] for b in boxes)
        w, h = max(1.0, right - left), max(1.0, bottom - top)
        scale = change.scale
        if scale > 1:
            scale = max(1.0, min(scale, self.width * 0.96 / w, self.height * 0.96 / h))
        elif scale < 1:
            scale = min(1.0, max(scale, MIN_DRAWING_SIZE / max(w, h)))
        w, h = w * scale, h * scale
        cx, cy = (left + right) / 2, (top + bottom) / 2
        center = [cx + change.dx, cy + change.dy]
        margin = min(self.width, self.height) * 0.04
        for axis, (extent, size) in enumerate(((self.width, w), (self.height, h))):
            where = change.place[axis]
            if where is not None:
                center[axis] = margin + size / 2 + where * max(0.0, extent - 2 * margin - size)
            if size <= extent:
                center[axis] = min(max(center[axis], size / 2), extent - size / 2)
        if abs(scale - 1) < 0.01 and math.dist(center, (cx, cy)) < 1:
            return False
        for item in items:
            self._transform_item(item, scale, (cx, cy), (center[0], center[1]))
        return True

    def _transform_item(
        self, item: dict[str, Any], scale: float, origin: tuple[float, float], center: tuple[float, float],
    ) -> None:
        def at(value: float, axis: int) -> float:
            return round(center[axis] + (float(value) - origin[axis]) * scale, 2)

        if item.get("text") and item.get("x") is None and not item.get("points"):
            # A caption without a position sits in the middle of the screen.
            box = self._item_bbox(item)
            if box:
                item["x"], item["y"] = box[0], box[1]
        for key, axis in (("x", 0), ("y", 1), ("to_x", 0), ("to_y", 1)):
            if item.get(key) is not None:
                item[key] = at(item[key], axis)
        if item.get("points"):
            item["points"] = [[at(x, 0), at(y, 1)] for x, y in item["points"]]
        if scale == 1:
            return
        if item.get("radius"):
            item["radius"] = round(float(item["radius"]) * scale, 2)
        if item["kind"] == "ink" or item.get("shape") in {"circle", "rect", "line", "arrow", "arc", "ellipse", "polyline"}:
            default = DEFAULT_PEN_WIDTH if item["kind"] == "ink" else DEFAULT_STROKE_WIDTH
            item["width"] = round(min(MAX_DRAW_WIDTH, max(1.0, float(item.get("width") or default) * scale)), 2)
        if item.get("text"):
            default = DEFAULT_FONT_SIZE if "text" in (item["kind"], item.get("shape")) else DEFAULT_LABEL_SIZE
            item["size"] = round(min(MAX_FONT_SIZE, max(6.0, self._item_text_size(item, default) * scale)), 2)

    @staticmethod
    def _repaint_locked(items: list[dict[str, Any]], change: MarkChange) -> bool:
        color = _canonical_optional(change.color, "color")
        fill = _canonical_optional(change.fill, "fill")
        width = _positive_num(change.width, "width", max_value=MAX_DRAW_WIDTH) if change.width is not None else None
        if color is None and fill is None and width is None:
            return False
        before = copy.deepcopy(items)
        for item in items:
            line = "stroke" if item.get("stroke") else "color"
            if item.get("fill") and not item.get(line):
                # The mark has no outline, so its only paint is meant.
                item["fill"] = fill or color or item["fill"]
            elif item.get("fill"):
                item["fill"] = fill or item["fill"]
                item[line] = color or item[line]
            else:
                item[line] = color or fill or item.get(line)
            if width is not None and item["kind"] in {"ink", "annotation"}:
                item["width"] = float(width)
        return items != before

    def _earlier_items_locked(self) -> list[dict[str, Any]]:
        earlier = self._kept_drawings - (self._drawing_items or set())
        return [item for item in self._canvases[self._active_canvas].items if id(item) in earlier]

    def _project_marks(self, result: Image.Image, items: list[dict[str, Any]]) -> None:
        """Composite each translucent path once, independent of its sampling density."""
        draw = ImageDraw.Draw(result, "RGBA")
        for item in items:
            color = item.get("stroke") or item.get("color")
            path = item["kind"] == "ink" or item.get("shape") in {"polyline", "line", "arrow", "ellipse"}
            if not path or not color or _rgba(color)[3] == 255:
                self._draw_item(item, draw)
                continue
            # Drawing round joins directly on RGB blends every overlapping dot.
            # Rasterize the stroke on a bounded transparent patch first. Keep
            # the fill underneath it independent of the outline's alpha.
            if item.get("fill") and item.get("shape") in {"ellipse", "polyline"}:
                self._draw_item({**item, "stroke": None, "color": None, "text": None}, draw)
            # A caption can extend outside the geometric bounds.
            bounds = (0, 0, result.width, result.height) if item.get("text") else self._item_bbox(item)
            if not bounds or (_rgba(color)[3] == 0 and not item.get("text")):
                continue
            pad = math.ceil((item.get("width") or DEFAULT_STROKE_WIDTH) / 2) + 2
            if item.get("shape") == "arrow":
                pad += 60
            x = max(0, math.floor(bounds[0]) - pad)
            y = max(0, math.floor(bounds[1]) - pad)
            right = min(result.width, math.ceil(bounds[2]) + pad)
            bottom = min(result.height, math.ceil(bounds[3]) + pad)
            if right <= x or bottom <= y:
                continue
            stroke = {**item, "fill": None}
            for key, offset in (("x", x), ("y", y), ("to_x", x), ("to_y", y)):
                if item.get(key) is not None:
                    stroke[key] -= offset
            if item.get("points"):
                stroke["points"] = [[u - x, v - y] for u, v in item["points"]]
            layer = Image.new("RGBA", (right - x, bottom - y))
            self._draw_item(stroke, ImageDraw.Draw(layer))
            result.paste(layer, (x, y), layer)

    def drawing_frame(
        self, background: Image.Image, *, reference: Image.Image | None = None,
    ) -> Image.Image:
        """Project the held scene even if the shared desktop captured a partial paint."""
        if background.size != (self.width, self.height) or (reference is not None and reference.size != background.size):
            raise OverlayError("Drawing capture size changed")
        with self._lock:
            self._ensure_open()
            canvas = self._canvases[self._active_canvas]
            held = self._drawing_items or set()
            items = [copy.deepcopy(item) for item in canvas.items if id(item) in held]
            # A shared capture already contains the finished drawings.
            earlier = ([] if background.info.get("_client_overlay_visible")
                       else copy.deepcopy(self._earlier_items_locked()))
            patch = self._drawing_patch
            style = self.render_style
        masks = background.info.get("_client_masks", ())
        if not items and not earlier and not masks:
            return background
        result = background.convert("RGB")
        # A flat privacy mask looks like an ideal blank canvas. Distinguish
        # unavailable pixels without disclosing window identities or captions.
        for left, top, right, bottom in masks:
            w, h = right - left, bottom - top
            hatch = Image.new("RGB", (w, h), (40, 40, 40))
            pen = ImageDraw.Draw(hatch)
            spacing = max(12, self.height // 50)
            for x in range(-h, w, spacing):
                pen.line((x, h, x + h, 0), fill=(79, 79, 79), width=max(2, spacing // 5))
            result.paste(hatch, (left, top))
        self._project_marks(result, earlier)
        if not items or reference is None or not background.info.get("_client_overlay_visible"):
            self._project_marks(result, items)
            return result

        # A shared capture can contain any prefix of the last paint. Reuse
        # only pixels whose background is fixed to the protected reference.
        protected = (*masks, *reference.info.get("_client_masks", ()))
        if patch and (patch.reference() is not reference or patch.style != style
                      or items[:len(patch.items)] != patch.items or patch.intersects(protected)):
            patch = None
        pending = items[len(patch.items):] if patch else items
        if not pending:
            result.paste(patch.pixels, patch.box, patch.mask)
            return result

        coverage, brush = self._new_layer()
        for item in pending:
            self._draw_item(item, brush)
        if patch:
            coverage.paste((0, 0, 0, 255), patch.box, patch.mask)
        box = coverage.getbbox()
        if box is None:
            return result
        # A pixel is either restored or untouched. Use a binary mask so
        # translucent strokes are blended only by the actual paint operation.
        mask = coverage.crop(box).getchannel("A").point([0] + [255] * 255, mode="1")
        del brush, coverage
        # Protected regions can move between frames. Always use the current
        # pixels there and avoid retaining any pixels from inside a mask.
        left, top, _, _ = box
        masked = False
        for x0, y0, x1, y1 in protected:
            if x0 < box[2] and left < x1 and y0 < box[3] and top < y1:
                masked = True
                mask.paste(0, (x0 - left, y0 - top, x1 - left, y1 - top))
        result.paste(reference.crop(box), box, mask)
        if patch:
            result.paste(patch.pixels, patch.box, patch.mask)
        self._project_marks(result, pending)
        if not masked:
            pixels = Image.new("RGB", mask.size)
            pixels.paste(result.crop(box), (0, 0), mask)
            updated = _DrawingPatch(weakref.ref(reference), style, items, box, mask, pixels)
            with self._lock:
                if (not self._closed and self._drawing_items is held and self.render_style == style
                        and self.drawing_ids() == tuple(item["id"] for item in items)):
                    self._drawing_patch = updated
        return result

    def snapshot(self, *, now: float | None = None) -> dict[str, Any]:
        ts = time.monotonic() if now is None else float(_clean_num(now, "now"))
        with self._lock:
            self._purge_locked(ts)
            canvas = self._canvases[self._active_canvas]
            return {
                "screen": [self.width, self.height],
                "active_canvas": self._active_canvas,
                "render_style": self.render_style,
                "canvases": self._canvas_list_locked(),
                "items": [{**{key: copy.deepcopy(value) for key, value in item.items() if key != "drawing"},
                           **({"kept": True, "group_id": self._group_id_locked(item)}
                              if id(item) in self._kept_drawings else {})}
                          for item in canvas.items],
            }

    def render_pil(
        self,
        *,
        now: float | None = None,
        background: Image.Image | None = None,
    ) -> Image.Image:
        ts = time.monotonic() if now is None else float(_clean_num(now, "now"))
        with self._lock:
            self._purge_locked(ts)
            if background is not None:
                if not isinstance(background, Image.Image):
                    raise OverlayError("background must be a PIL.Image.Image")
                if background.size != (self.width, self.height):
                    raise OverlayError(
                        f"background size {background.size} does not match screen_size {(self.width, self.height)}"
                    )
            overlay = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))
            canvas = self._canvases[self._active_canvas]
            for item in list(canvas.items):
                overlay = self._render_item(item, overlay)
            if background is None:
                return overlay
            base = background.copy().convert("RGBA")
            return Image.alpha_composite(base, overlay).convert("RGB")

    def lift(self) -> None:
        with self._lock:
            self._lift_locked(time.monotonic())

    def clear(self, canvas_id: str | None = None) -> None:
        with self._lock:
            self._ensure_open()
            if canvas_id is None:
                canvas = self._canvases[self._active_canvas]
            else:
                cid = _validate_id_value(canvas_id, "canvas_id")
                canvas = self._require_canvas(cid)
            before = self._scene_locked()
            self._clear_canvas(canvas)
            self._remember_locked(before)

    def canvas_list(self) -> list[dict[str, Any]]:
        with self._lock:
            self._purge_locked(time.monotonic())
            return self._canvas_list_locked()

    def dismiss_id(self, id: str, *, canvas_id: str | None = None) -> bool:  # noqa: A002
        with self._lock:
            self._ensure_open()
            if not isinstance(id, str):
                return False
            try:
                canvas = (
                    self._require_canvas(_validate_id_value(canvas_id, "canvas_id"))
                    if canvas_id is not None
                    else self._canvases[self._active_canvas]
                )
            except OverlayError:
                return False
            for item in list(canvas.items):
                if item.get("id") == id:
                    self._remove_item_object(canvas, item)
                    return True
            return False

    def dismiss_at(self, x: float, y: float, *, canvas_id: str | None = None) -> bool:
        px = float(_clean_num(x, "x"))
        py = float(_clean_num(y, "y"))
        with self._lock:
            self._ensure_open()
            try:
                canvas = (
                    self._require_canvas(_validate_id_value(canvas_id, "canvas_id"))
                    if canvas_id is not None
                    else self._canvases[self._active_canvas]
                )
            except OverlayError:
                return False
            for item in reversed(list(canvas.items)):
                if item.get("kind") == "bg" and item.get("mode") == "tint":
                    continue
                box = self._item_bbox(item)
                if box is not None and _dist_point_to_box(px, py, box) <= 1.5:
                    self._remove_item_object(canvas, item)
                    return True
            return False

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._lift_locked(time.monotonic())
            self._drawing_patch = None
            self._closed = True

    # ------------------------------------------------------------- internals
    def _ensure_open(self) -> None:
        if self._closed:
            raise OverlayError("OverlayEngine is closed")

    def _resolve_ttl(self, action_ttl: Any, override: Any) -> float:
        for value in (action_ttl, override):
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise OverlayError("ttl_ms must be a finite number")
            f = float(value)
            if not math.isfinite(f):
                raise OverlayError("ttl_ms must be a finite number")
            if f < 0:
                raise OverlayError("ttl_ms must be >= 0")
            if f == 0:
                continue
            return f
        return float(self.default_ttl_ms)

    def _expires_at(self, now: float, ttl_ms: float) -> float:
        return float(now) + float(ttl_ms) / 1000.0

    def _require_canvas(self, canvas_id: str) -> _Canvas:
        canvas = self._canvases.get(canvas_id)
        if canvas is None:
            raise OverlayError(f"Canvas '{canvas_id}' does not exist")
        return canvas

    def _target_canvas(self, canvas_id: Any) -> _Canvas:
        if canvas_id is None:
            return self._canvases[self._active_canvas]
        cid = _validate_id_value(canvas_id, "canvas_id")
        return self._require_canvas(cid)

    def _auto_canvas_id(self) -> str:
        while True:
            self._canvas_counter += 1
            cid = f"c{self._canvas_counter}"
            if cid not in self._canvases:
                return cid

    def _auto_item_id(self, canvas: _Canvas, prefix: str) -> str:
        existing = {item.get("id") for item in canvas.items}
        while True:
            self._id_counter += 1
            iid = f"{prefix}{self._id_counter}"
            if iid not in existing:
                return iid

    def _canvas_list_locked(self) -> list[dict[str, Any]]:
        return [
            {
                "id": c.id,
                "title": c.title,
                "created_at": c.created_at,
                "active": c.id == self._active_canvas,
                "item_count": len(c.items),
            }
            for c in self._canvases.values()
        ]

    def _purge_locked(self, now: float) -> None:
        for canvas in self._canvases.values():
            kept: list[dict[str, Any]] = []
            for item in canvas.items:
                exp = item.get("expires_at")
                if exp is not None and float(exp) <= now:
                    self._handle_removed(canvas, item)
                else:
                    kept.append(item)
            if len(kept) != len(canvas.items):
                canvas.items = kept

    # -- item placement / removal / selection refs ---------------------------
    def _handle_removed(self, canvas: _Canvas, item: dict[str, Any]) -> None:
        self._previous_drawing.discard(id(item))
        if id(item) in self._kept_drawings:
            self._drawing_groups.pop(item["drawing"], None)
        self._kept_drawings.discard(id(item))
        if self._drawing_items is not None and id(item) in self._drawing_items:
            self._drawing_patch = None
            self._drawing_items.discard(id(item))
        iid = item.get("id")
        if (
            iid is not None
            and iid == self._active_selection_item_id
            and canvas.id == self._active_selection_canvas_id
        ):
            self.active_selection = None
            self._active_selection_item_id = None
            self._active_selection_canvas_id = None
        if (
            item.get("kind") == "bg"
            and item.get("mode") == "tint"
            and iid is not None
            and iid == self.bg_state.get("tint_item_id")
            and canvas.id == self.bg_state.get("tint_canvas_id")
        ):
            self.bg_state["active"] = False
            self.bg_state["tint_item_id"] = None
            self.bg_state["tint_canvas_id"] = None

    def _remove_item_object(self, canvas: _Canvas, item: dict[str, Any]) -> bool:
        try:
            idx = canvas.items.index(item)
        except ValueError:
            return False
        canvas.items.pop(idx)
        self._handle_removed(canvas, item)
        return True

    def _place_item(self, canvas: _Canvas, item: dict[str, Any]) -> None:
        iid = item.get("id")
        if iid is not None:
            for old in list(canvas.items):
                if old.get("id") == iid:
                    self._remove_item_object(canvas, old)
        if self._drawing_items is not None and item.get("expires_at") is not None:
            self._drawing_items.add(id(item))
            item["expires_at"] = None
            item["drawing"] = self._drawing_number
            if self.sketching:
                item["sketch"] = True
            if self._insert_at is not None and self._insert_at <= len(canvas.items):
                canvas.items.insert(self._insert_at, item)
                self._insert_at += 1
                return
        canvas.items.append(item)

    def _clear_canvas(self, canvas: _Canvas) -> int:
        count = len(canvas.items)
        items = list(canvas.items)
        for item in items:
            self._handle_removed(canvas, item)
        canvas.items.clear()
        if self._active_selection_canvas_id == canvas.id:
            self.active_selection = None
            self._active_selection_item_id = None
            self._active_selection_canvas_id = None
        if self.bg_state.get("tint_canvas_id") == canvas.id:
            self.bg_state["active"] = False
            self.bg_state["tint_item_id"] = None
            self.bg_state["tint_canvas_id"] = None
        return count

    def _deactivate_active_selection_item(self) -> None:
        if self._active_selection_item_id is None or self._active_selection_canvas_id is None:
            return
        canvas = self._canvases.get(self._active_selection_canvas_id)
        if canvas is None:
            return
        for item in canvas.items:
            if item.get("id") == self._active_selection_item_id:
                item["active"] = False
                break

    def _activate_selection(
        self,
        points: list[list[int | float]],
        canvas: _Canvas,
        item_id: str,
    ) -> None:
        self._deactivate_active_selection_item()
        self.active_selection = [list(pt) for pt in points]
        self._active_selection_canvas_id = canvas.id
        self._active_selection_item_id = item_id
        for item in canvas.items:
            if item.get("id") == item_id:
                item["active"] = True
                break

    # -- eraser ---------------------------------------------------------------
    def _arc_points_for_item(self, item: dict[str, Any]) -> list[tuple[float, float]]:
        return _arc_points(item)

    def _item_bbox(self, item: dict[str, Any]) -> tuple[float, float, float, float] | None:
        kind = item.get("kind")
        if kind == "bg" and item.get("mode") == "tint":
            return (0.0, 0.0, float(self.width), float(self.height))
        if kind == "annotation":
            shape = item.get("shape")
            if shape == "ellipse":
                cx, cy, ux, uy, vx, vy = _ellipse_axes(item)
                dx, dy = math.hypot(ux, vx), math.hypot(uy, vy)
                return (cx - dx, cy - dy, cx + dx, cy + dy)
            if shape == "circle":
                cx = float(item.get("x") or 0.0)
                cy = float(item.get("y") or 0.0)
                r = float(item.get("radius") or 0.0)
                return (cx - r, cy - r, cx + r, cy + r)
            if shape in ("rect", "highlight", "platter"):
                return _box_from_item(item)
            if shape in ("line", "arrow"):
                x1, y1 = float(item.get("x") or 0.0), float(item.get("y") or 0.0)
                x2, y2 = float(item.get("to_x") or 0.0), float(item.get("to_y") or 0.0)
                return (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))
            if shape == "arc":
                cx = float(item.get("x") or 0.0)
                cy = float(item.get("y") or 0.0)
                r = float(item.get("radius") or 0.0)
                return (cx - r, cy - r, cx + r, cy + r)
            if shape == "polyline" or item.get("points"):
                pts = item.get("points") or []
                if not pts:
                    return None
                xs = [float(p[0]) for p in pts]
                ys = [float(p[1]) for p in pts]
                return (min(xs), min(ys), max(xs), max(ys))
            if shape == "text":
                text = str(item.get("text") or "")
                if not text:
                    return None
                img_box = self._text_box(item, text, pad_x=0.0, pad_y=0.0)
                return img_box
            if shape == "label":
                text = str(item.get("text") or "")
                if not text:
                    return None
                return self._text_box(item, text, pad_x=8.0, pad_y=5.0)
        if kind == "text":
            text = str(item.get("text") or "")
            if not text:
                return None
            return self._text_box(item, text, pad_x=0.0, pad_y=0.0, default_size=DEFAULT_FONT_SIZE)
        pts = item.get("points")
        if pts:
            w = float(item.get("width") or 4.0) / 2.0
            xs = [float(p[0]) for p in pts]
            ys = [float(p[1]) for p in pts]
            return (min(xs) - w, min(ys) - w, max(xs) + w, max(ys) + w)
        return None

    def _text_box(
        self,
        item: dict[str, Any],
        text: str,
        *,
        pad_x: float,
        pad_y: float,
        default_size: float | None = None,
    ) -> tuple[float, float, float, float]:
        size = self._item_text_size(item, default_size)
        font = _load_font(size, item.get("font"), self._is_bold(item))
        bx0, by0, bx1, by1 = _text_bbox(text, font)
        tw = float(bx1 - bx0)
        th = float(by1 - by0)
        x = item.get("x")
        y = item.get("y")
        if x is None or y is None:
            x0 = (self.width - tw) / 2.0
            y0 = (self.height - th) / 2.0
        else:
            x0 = float(x)
            y0 = float(y)
        return (x0 - pad_x, y0 - pad_y, x0 + tw + pad_x, y0 + th + pad_y)

    def _item_erased_by(
        self,
        item: dict[str, Any],
        eraser_points: Sequence[Sequence[float]],
        radius: float,
    ) -> bool:
        kind = item.get("kind")
        if kind == "bg" and item.get("mode") == "tint":
            return False
        pts = item.get("points")
        if pts:
            closed = bool(item.get("closed")) or kind in ("fill", "selection")
            for ex, ey in eraser_points:
                if _polyline_min_dist(float(ex), float(ey), pts, closed=closed) <= radius:
                    return True
            if kind in ("fill", "selection") or (
                kind == "annotation" and item.get("fill") is not None
            ):
                if len(pts) >= 3:
                    for ex, ey in eraser_points:
                        if _point_in_polygon(float(ex), float(ey), pts):
                            return True
            return False
        if kind == "annotation":
            shape = item.get("shape")
            width = float(item.get("width") or (2.0 if shape == "highlight" else DEFAULT_STROKE_WIDTH))
            half = width / 2.0
            if shape == "ellipse":
                outline = _ellipse_points(item)
                return any(
                    _polyline_min_dist(ex, ey, outline, closed=True) <= radius + half
                    or (item.get("fill") is not None and _point_in_polygon(ex, ey, outline))
                    for ex, ey in eraser_points
                )
            if shape == "circle":
                cx = float(item.get("x") or 0.0)
                cy = float(item.get("y") or 0.0)
                r = float(item.get("radius") or 0.0)
                filled = item.get("fill") is not None
                for ex, ey in eraser_points:
                    dist = math.hypot(float(ex) - cx, float(ey) - cy)
                    if filled:
                        if dist <= r + radius:
                            return True
                    elif abs(dist - r) <= radius + half:
                        return True
                return False
            if shape in ("rect", "highlight", "platter"):
                box = _box_from_item(item)
                filled = item.get("fill") is not None or shape in ("highlight", "platter")
                if filled:
                    for ex, ey in eraser_points:
                        if _dist_point_to_box(float(ex), float(ey), box) <= radius:
                            return True
                    return False
                segs = _box_segments(box)
                for ex, ey in eraser_points:
                    if min(_seg_dist(float(ex), float(ey), *seg) for seg in segs) <= radius + half:
                        return True
                return False
            if shape in ("line", "arrow"):
                x1, y1 = float(item.get("x") or 0.0), float(item.get("y") or 0.0)
                x2, y2 = float(item.get("to_x") or 0.0), float(item.get("to_y") or 0.0)
                for ex, ey in eraser_points:
                    if _seg_dist(float(ex), float(ey), x1, y1, x2, y2) <= radius + half:
                        return True
                return False
            if shape == "arc":
                arc_pts = _arc_points(item)
                for ex, ey in eraser_points:
                    if _polyline_min_dist(float(ex), float(ey), arc_pts) <= radius + half:
                        return True
                return False
            if shape in ("text", "label"):
                box = self._item_bbox(item)
                if box is None:
                    return False
                for ex, ey in eraser_points:
                    if _dist_point_to_box(float(ex), float(ey), box) <= radius:
                        return True
                return False
            return False
        if kind == "text":
            box = self._item_bbox(item)
            if box is None:
                return False
            for ex, ey in eraser_points:
                if _dist_point_to_box(float(ex), float(ey), box) <= radius:
                    return True
        return False

    def _erase_in_canvas(
        self,
        canvas: _Canvas,
        eraser_points: Sequence[Sequence[float]],
        radius: float,
    ) -> list[str]:
        erased: list[str] = []
        for item in list(canvas.items):
            if self._item_erased_by(item, eraser_points, radius):
                if self._remove_item_object(canvas, item):
                    erased.append(str(item.get("id")))
        return erased

    # -- annotate -------------------------------------------------------------
    def _apply_annotate(
        self,
        action: Action,
        now: float,
        ttl_override: Any,
    ) -> OverlayResult:
        shape = action.shape
        if not isinstance(shape, str) or not shape:
            raise OverlayError("annotate requires a shape")
        if shape == "box":
            shape = "rect"
        if shape not in ANNOTATION_SHAPES:
            raise OverlayError(f"annotate shape must be one of {sorted(ANNOTATION_SHAPES)}")

        text = action.text
        if text is not None:
            if not isinstance(text, str):
                raise OverlayError("annotate.text must be a string")
            if len(text) > MAX_TEXT_LEN:
                raise OverlayError(f"annotate.text exceeds {MAX_TEXT_LEN} characters")
        style = action.style
        if style is not None and style not in TEXT_STYLES:
            raise OverlayError(f"annotate.style must be one of {list(TEXT_STYLES)}")
        font = action.font
        if font is not None:
            if not isinstance(font, str) or not font or len(font) > MAX_FONT_LEN:
                raise OverlayError(f"annotate.font must be a non-empty string <= {MAX_FONT_LEN} characters")
        size = _positive_num(action.size, "size", max_value=MAX_FONT_SIZE) if action.size is not None else None
        width = _positive_num(action.width, "width", max_value=MAX_DRAW_WIDTH) if action.width is not None else None
        if action.emphasized is not None and not isinstance(action.emphasized, bool):
            raise OverlayError("annotate.emphasized must be a boolean")

        color = _canonical_optional(action.color, "color")
        fill = _canonical_optional(action.fill, "fill")
        stroke = _canonical_optional(action.stroke, "stroke")
        tint = _canonical_optional(action.tint, "tint")

        draw_id = _optional_id_value(action.drawing_id, "id")
        canvas = self._target_canvas(action.canvas_id)
        ttl = self._resolve_ttl(action.ttl_ms, ttl_override)
        expires = self._expires_at(now, ttl)

        x: Any = None
        y: Any = None
        to_x: Any = None
        to_y: Any = None
        radius: Any = None
        rotation = action.rotation_degrees
        if rotation is not None:
            rotation = _clean_num(rotation, "rotation_degrees")
            if shape != "ellipse" or not -360 <= rotation <= 360:
                raise OverlayError("rotation_degrees requires an ellipse and an angle in [-360, 360]")
        start_degrees: Any = None
        end_degrees: Any = None
        points: Any = None
        item_text = text

        has_x = action.x is not None
        has_y = action.y is not None
        has_tx = action.to_x is not None
        has_ty = action.to_y is not None
        if has_x != has_y:
            raise OverlayError("annotate x and y must both be provided or both omitted")
        if has_tx != has_ty:
            raise OverlayError("annotate to_x and to_y must both be provided or both omitted")

        if shape == "circle":
            if not (has_x and has_y):
                raise OverlayError("circle annotation requires x and y")
            x = _clean_num(action.x, "x")
            y = _clean_num(action.y, "y")
            if action.radius is not None and (has_tx or has_ty):
                raise OverlayError("circle annotation accepts either radius or to_x/to_y, not both")
            if action.radius is not None:
                radius = _nonneg_num(action.radius, "radius")
            elif has_tx:
                to_x = _clean_num(action.to_x, "to_x")
                to_y = _clean_num(action.to_y, "to_y")
                radius = math.hypot(float(to_x) - float(x), float(to_y) - float(y))
            else:
                radius = DEFAULT_CIRCLE_RADIUS
        elif shape in ("rect", "highlight"):
            if not (has_x and has_y):
                raise OverlayError(f"{shape} annotation requires x and y")
            x = _clean_num(action.x, "x")
            y = _clean_num(action.y, "y")
            if has_tx:
                to_x = _clean_num(action.to_x, "to_x")
                to_y = _clean_num(action.to_y, "to_y")
            else:
                to_x = float(x) + DEFAULT_RECT_WIDTH
                to_y = float(y) + DEFAULT_RECT_HEIGHT
        elif shape in ("arrow", "line", "ellipse"):
            if not (has_x and has_y and has_tx and has_ty):
                raise OverlayError(f"{shape} annotation requires x, y, to_x and to_y")
            x = _clean_num(action.x, "x")
            y = _clean_num(action.y, "y")
            to_x = _clean_num(action.to_x, "to_x")
            to_y = _clean_num(action.to_y, "to_y")
            if shape == "ellipse":
                if x == to_x or y == to_y:
                    raise OverlayError("ellipse requires a nonzero width and height")
                if any(v is not None for v in (action.points, action.radius, action.start_degrees, action.end_degrees)):
                    raise OverlayError("ellipse only accepts box geometry and optional rotation_degrees")
        elif shape == "arc":
            if not (has_x and has_y):
                raise OverlayError("arc annotation requires x and y center coordinates")
            if has_tx or has_ty:
                raise OverlayError("arc annotation does not accept to_x/to_y")
            if action.radius is None or action.start_degrees is None or action.end_degrees is None:
                raise OverlayError("arc annotation requires radius, start_degrees and end_degrees")
            x = _clean_num(action.x, "x")
            y = _clean_num(action.y, "y")
            radius = _positive_num(action.radius, "radius")
            start_degrees = _clean_num(action.start_degrees, "start_degrees")
            end_degrees = _clean_num(action.end_degrees, "end_degrees")
            if not (-360.0 <= float(start_degrees) <= 360.0) or not (-360.0 <= float(end_degrees) <= 360.0):
                raise OverlayError("arc start_degrees/end_degrees must be in [-360, 360]")
        elif shape == "polyline":
            if has_x or has_tx or action.x is not None or action.to_x is not None:
                raise OverlayError("polyline annotation uses points, not x/y or to_x/to_y")
            points = _require_points(action.points, "points", 2, 64)
        elif shape == "label":
            if not (has_x and has_y):
                raise OverlayError("label annotation requires x and y")
            if not isinstance(text, str) or not text:
                raise OverlayError("label annotation requires non-empty text")
            x = _clean_num(action.x, "x")
            y = _clean_num(action.y, "y")
        elif shape == "platter":
            if not (has_x and has_y and has_tx and has_ty):
                raise OverlayError("platter annotation requires x, y, to_x and to_y")
            x = _clean_num(action.x, "x")
            y = _clean_num(action.y, "y")
            to_x = _clean_num(action.to_x, "to_x")
            to_y = _clean_num(action.to_y, "to_y")
            radius = _nonneg_num(action.radius, "radius") if action.radius is not None else DEFAULT_PLATTER_RADIUS
        elif shape == "text":
            if not isinstance(text, str) or not text:
                raise OverlayError("text annotation requires non-empty text")
            if has_x:
                x = _clean_num(action.x, "x")
                y = _clean_num(action.y, "y")

        item_id = draw_id or self._auto_item_id(canvas, "a")
        item: dict[str, Any] = {
            "id": item_id,
            "kind": "annotation",
            "shape": shape,
            "canvas_id": canvas.id,
            "x": x,
            "y": y,
            "to_x": to_x,
            "to_y": to_y,
            "radius": radius,
            "rotation_degrees": rotation,
            "start_degrees": start_degrees,
            "end_degrees": end_degrees,
            "points": points,
            "text": item_text,
            "color": color,
            "fill": fill,
            "stroke": stroke,
            "tint": tint,
            "style": style,
            "font": font,
            "size": size,
            "width": width,
            "emphasized": bool(action.emphasized) if action.emphasized is not None else False,
            "created_at": float(now),
            "expires_at": expires,
        }
        self._place_item(canvas, item)
        return OverlayResult(
            True,
            f"Added {shape} annotation.",
            data={"id": item_id, "canvas_id": canvas.id, "kind": "annotation", "shape": shape},
        )

    # -- atomic ink -----------------------------------------------------------
    def _normalize_ink_tool(self, tool: Any, *, allow_text1: bool) -> str:
        if not isinstance(tool, str):
            raise OverlayError("ink.tool must be a string")
        if tool == "pen1":
            tool = "pen"
        allowed = INK_TOOLS if allow_text1 else LOW_LEVEL_INK_TOOLS
        if tool not in allowed:
            raise OverlayError(f"ink tool must be one of {list(allowed)}")
        return tool

    def _apply_ink(self, action: Action, now: float, ttl_override: Any) -> OverlayResult:
        tool = self._normalize_ink_tool(action.tool, allow_text1=True)
        if tool in PEN_TOOLS:
            return self._apply_ink_pen(action, tool, now, ttl_override)
        if tool == "eraser":
            return self._apply_ink_eraser(action)
        if tool == "selection":
            return self._apply_ink_selection(action, now, ttl_override)
        if tool == "bg":
            return self._apply_ink_bg(action, now, ttl_override)
        return self._apply_ink_text1(action, tool, now, ttl_override)

    def _apply_ink_pen(
        self,
        action: Action,
        tool: str,
        now: float,
        ttl_override: Any,
    ) -> OverlayResult:
        points = _require_points(action.points, "points", 1, MAX_POINTS_PER_ACTION)
        width = _positive_num(action.width, "width", max_value=MAX_DRAW_WIDTH) if action.width is not None else DEFAULT_PEN_WIDTH
        color = _canonical_color(action.color, "color") if action.color is not None else PEN_COLORS[tool]
        speed = _ink_speed(action.speed)
        draw_id = _optional_id_value(action.drawing_id, "id")
        canvas = self._target_canvas(action.canvas_id)
        ttl = self._resolve_ttl(action.ttl_ms, ttl_override)
        item_id = draw_id or self._auto_item_id(canvas, "ink")
        item: dict[str, Any] = {
            "id": item_id,
            "kind": "ink",
            "tool": tool,
            "canvas_id": canvas.id,
            # Only scene geometry is sampled. Actions and low-level pen events keep their input.
            "points": _smooth_pen(points),
            "color": color,
            "width": float(width),
            "speed": speed,
            "created_at": float(now),
            "expires_at": self._expires_at(now, ttl),
        }
        self._place_item(canvas, item)
        return OverlayResult(
            True,
            f"Added {tool} ink stroke.",
            data={"id": item_id, "canvas_id": canvas.id, "kind": "ink", "tool": tool},
        )

    def _apply_ink_eraser(self, action: Action) -> OverlayResult:
        if action.color is not None:
            raise OverlayError("eraser ink does not accept color")
        points = _require_points(action.points, "points", 1, MAX_POINTS_PER_ACTION)
        width = _positive_num(action.width, "width", max_value=MAX_DRAW_WIDTH) if action.width is not None else DEFAULT_ERASER_WIDTH
        _ink_speed(action.speed)
        _optional_id_value(action.drawing_id, "id")
        canvas = self._target_canvas(action.canvas_id)
        radius = max(float(width) / 2.0, 4.0)
        erased = self._erase_in_canvas(canvas, points, radius)
        return OverlayResult(
            True,
            f"Erased {len(erased)} overlay item(s).",
            data={"erased": erased, "canvas_id": canvas.id, "kind": "eraser"},
        )

    def _apply_ink_selection(self, action: Action, now: float, ttl_override: Any = None) -> OverlayResult:
        op = action.op
        if op not in INK_SELECTION_OPS:
            raise OverlayError("ink selection requires op select, copy, cut, or paste")
        if action.color is not None or action.width is not None or action.speed is not None:
            raise OverlayError("selection does not accept color, width or speed")
        draw_id = _optional_id_value(action.drawing_id, "id")
        if action.canvas_id is not None:
            canvas = self._target_canvas(action.canvas_id)
        else:
            canvas = self._canvases[self._active_canvas]

        if op == "select":
            if action.x is not None or action.y is not None:
                raise OverlayError("selection select uses points, not x/y")
            points = _require_points(action.points, "points", 3, MAX_POINTS_PER_ACTION)
            ttl = self._resolve_ttl(action.ttl_ms, ttl_override)
            item_id = draw_id or self._auto_item_id(canvas, "sel")
            self._deactivate_active_selection_item()
            item: dict[str, Any] = {
                "id": item_id,
                "kind": "selection",
                "tool": "selection",
                "canvas_id": canvas.id,
                "points": points,
                "closed": True,
                "color": SELECTION_COLOR,
                "fill": None,
                "width": 2.0,
                "active": True,
                "created_at": float(now),
                "expires_at": self._expires_at(now, ttl),
            }
            self._place_item(canvas, item)
            self._activate_selection(points, canvas, item_id)
            return OverlayResult(
                True,
                "Created selection.",
                data={"id": item_id, "canvas_id": canvas.id, "kind": "selection"},
            )

        if op in ("copy", "cut"):
            if action.x is not None or action.y is not None or action.points is not None:
                raise OverlayError(f"selection {op} does not accept geometry")
            if self.active_selection is None:
                raise OverlayError(f"selection {op} requires an active selection")
            polygon = [list(pt) for pt in self.active_selection]
            self.clipboard = polygon
            self._clipboard_canvas_id = self._active_selection_canvas_id or self._active_canvas
            if op == "copy":
                return OverlayResult(
                    True,
                    "Copied selection.",
                    data={"op": "copy", "points": copy.deepcopy(polygon)},
                )
            # cut: remove the active selection outline item; keep clipboard.
            if self._active_selection_item_id is not None and self._active_selection_canvas_id is not None:
                sel_canvas = self._canvases.get(self._active_selection_canvas_id)
                if sel_canvas is not None:
                    for item in list(sel_canvas.items):
                        if item.get("id") == self._active_selection_item_id:
                            self._remove_item_object(sel_canvas, item)
                            break
            self.active_selection = None
            self._active_selection_item_id = None
            self._active_selection_canvas_id = None
            return OverlayResult(
                True,
                "Cut selection.",
                data={"op": "cut", "points": copy.deepcopy(polygon)},
            )

        # paste
        if action.points is not None:
            raise OverlayError("selection paste does not accept points")
        if self.clipboard is None:
            raise OverlayError("selection paste requires a copied or cut selection")
        has_x = action.x is not None
        has_y = action.y is not None
        if has_x != has_y:
            raise OverlayError("selection paste x and y must both be provided or both omitted")
        new_points = [list(pt) for pt in self.clipboard]
        if has_x:
            px = _clean_num(action.x, "x")
            py = _clean_num(action.y, "y")
            min_x = min(float(pt[0]) for pt in new_points)
            min_y = min(float(pt[1]) for pt in new_points)
            dx = float(px) - min_x
            dy = float(py) - min_y
            new_points = [
                [
                    _clean_num(float(pt[0]) + dx, "x"),
                    _clean_num(float(pt[1]) + dy, "y"),
                ]
                for pt in new_points
            ]
        ttl = self._resolve_ttl(action.ttl_ms, ttl_override)
        item_id = draw_id or self._auto_item_id(canvas, "fill")
        # A paste replaces any existing item with the same id.
        self._deactivate_active_selection_item()
        item = {
            "id": item_id,
            "kind": "fill",
            "op": "paste",
            "tool": "selection",
            "canvas_id": canvas.id,
            "points": new_points,
            "closed": True,
            "fill": PASTE_FILL,
            "color": ACCENT,
            "stroke": ACCENT,
            "width": 2.0,
            "active": False,
            "created_at": float(now),
            "expires_at": self._expires_at(now, ttl),
        }
        self._place_item(canvas, item)
        self._activate_selection(new_points, canvas, item_id)
        return OverlayResult(
            True,
            "Pasted selection.",
            data={"id": item_id, "canvas_id": canvas.id, "kind": "fill", "points": copy.deepcopy(new_points)},
        )

    def _remove_bg_tint(self) -> None:
        tid = self.bg_state.get("tint_item_id")
        cid = self.bg_state.get("tint_canvas_id")
        if tid is not None and cid is not None:
            canvas = self._canvases.get(cid)
            if canvas is not None:
                for item in list(canvas.items):
                    if item.get("id") == tid and item.get("kind") == "bg" and item.get("mode") == "tint":
                        self._remove_item_object(canvas, item)
                        break
        self.bg_state["tint_item_id"] = None
        self.bg_state["tint_canvas_id"] = None

    def _apply_ink_bg(self, action: Action, now: float, ttl_override: Any) -> OverlayResult:
        op = action.op
        if op not in INK_BG_OPS:
            raise OverlayError("ink bg requires op on, off, move, down, up, or lift")
        draw_id = _optional_id_value(action.drawing_id, "id")
        if action.canvas_id is not None:
            canvas = self._target_canvas(action.canvas_id)
        else:
            canvas = self._canvases[self._active_canvas]

        if op == "on":
            color = (
                _canonical_color(action.color, "color")
                if action.color is not None
                else (self.bg_state.get("color") or ACCENT)
            )
            self._remove_bg_tint()
            item_id = draw_id or self._auto_item_id(canvas, "bg")
            item: dict[str, Any] = {
                "id": item_id,
                "kind": "bg",
                "op": "on",
                "mode": "tint",
                "tool": "bg",
                "canvas_id": canvas.id,
                "color": color,
                "width": None,
                "x": 0,
                "y": 0,
                "to_x": self.width,
                "to_y": self.height,
                "created_at": float(now),
                "expires_at": None,
            }
            self._place_item(canvas, item)
            self.bg_state["active"] = True
            self.bg_state["color"] = color
            self.bg_state["tint_item_id"] = item_id
            self.bg_state["tint_canvas_id"] = canvas.id
            return OverlayResult(
                True,
                "Enabled bg overlay.",
                data={"id": item_id, "canvas_id": canvas.id, "kind": "bg", "mode": "tint", "color": color},
            )

        if op == "off":
            if self.tool_down and self.active_tool == "bg":
                self._commit_current_stroke(now)
            self._remove_bg_tint()
            self.bg_state["active"] = False
            self.bg_state["down"] = False
            self.bg_state["color"] = None
            return OverlayResult(True, "Disabled bg overlay.", data={"active": False})

        if op == "move":
            if not self.bg_state.get("active"):
                raise OverlayError("bg is not active; send bg on first")
            x = _require_num(action.x, "x")
            y = _require_num(action.y, "y")
            speed = _ink_speed(action.speed)
            self._anchor = [x, y]
            if self.tool_down and self.active_tool == "bg":
                self._append_points_locked([[x, y]])
                if speed is not None and self._stroke is not None:
                    self._stroke["speed"] = speed
            return OverlayResult(True, "Moved bg marker.", data={"x": x, "y": y})

        if op == "down":
            if not self.bg_state.get("active"):
                raise OverlayError("bg is not active; send bg on first")
            if self.tool_down:
                raise OverlayError("A low-level ink tool is already down; lift it before ink_down")
            if action.speed is not None:
                raise OverlayError("ink_down bg does not accept speed")
            color = (
                _canonical_color(action.color, "color")
                if action.color is not None
                else (self.bg_state.get("color") or ACCENT)
            )
            width = (
                _positive_num(action.width, "width", max_value=MAX_DRAW_WIDTH)
                if action.width is not None
                else (self.bg_state.get("width") or DEFAULT_BG_WIDTH)
            )
            target_canvas = self._target_canvas(action.canvas_id) if action.canvas_id is not None else canvas
            stroke_id = draw_id or _optional_id_value(self.current_style.get("id"), "id")
            ttl = self._resolve_ttl(action.ttl_ms, ttl_override)
            self._stroke = {
                "tool": "bg",
                "color": color,
                "width": float(width),
                "size": None,
                "speed": None,
                "id": stroke_id,
                "canvas_id": target_canvas.id,
                "created_at": float(now),
                "ttl_ms": ttl,
            }
            self.active_tool = "bg"
            self.current_style["tool"] = "bg"
            self.tool_down = True
            self.current_points = [[self._anchor[0], self._anchor[1]]]
            self.bg_state["down"] = True
            self.bg_state["color"] = color
            self.bg_state["width"] = float(width)
            return OverlayResult(
                True,
                "Started bg marker.",
                data={"tool": "bg", "canvas_id": target_canvas.id},
            )

        # up / lift
        if self.tool_down and self.active_tool == "bg":
            return self._commit_current_stroke(now)
        self.bg_state["down"] = False
        return OverlayResult(True, "No active bg marker to lift.")

    def _apply_ink_text1(
        self,
        action: Action,
        tool: str,
        now: float,
        ttl_override: Any,
    ) -> OverlayResult:
        x = _require_num(action.x, "x")
        y = _require_num(action.y, "y")
        if not isinstance(action.text, str) or not action.text:
            raise OverlayError("ink text1 requires non-empty text")
        if len(action.text) > MAX_TEXT_LEN:
            raise OverlayError(f"ink text1 text exceeds {MAX_TEXT_LEN} characters")
        color = _canonical_color(action.color, "color") if action.color is not None else ACCENT
        size = _positive_num(action.size, "size", max_value=MAX_FONT_SIZE) if action.size is not None else DEFAULT_FONT_SIZE
        draw_id = _optional_id_value(action.drawing_id, "id")
        canvas = self._target_canvas(action.canvas_id)
        ttl = self._resolve_ttl(action.ttl_ms, ttl_override)
        item_id = draw_id or self._auto_item_id(canvas, "txt")
        item: dict[str, Any] = {
            "id": item_id,
            "kind": "text",
            "op": "text1",
            "tool": tool,
            "canvas_id": canvas.id,
            "x": x,
            "y": y,
            "text": action.text,
            "color": color,
            "size": float(size),
            "created_at": float(now),
            "expires_at": self._expires_at(now, ttl),
        }
        self._place_item(canvas, item)
        return OverlayResult(
            True,
            "Added text1 overlay.",
            data={"id": item_id, "canvas_id": canvas.id, "kind": "text"},
        )

    # -- low-level ink --------------------------------------------------------
    def _apply_stroke(self, action: Action) -> OverlayResult:
        fields = (
            action.tool,
            action.color,
            action.width,
            action.size,
            action.speed,
            action.drawing_id,
            action.canvas_id,
        )
        if not any(value is not None for value in fields):
            raise OverlayError("stroke requires at least one tool/style field")
        if action.tool is not None:
            tool = self._normalize_ink_tool(action.tool, allow_text1=True)
            if tool == "text1":
                raise OverlayError("text1 is atomic only; use the ink action")
            self.active_tool = tool
            self.current_style["tool"] = tool
        if action.color is not None:
            self.current_style["color"] = _canonical_color(action.color, "color")
        if action.width is not None:
            self.current_style["width"] = float(_positive_num(action.width, "width", max_value=MAX_DRAW_WIDTH))
        if action.size is not None:
            self.current_style["size"] = float(_positive_num(action.size, "size", max_value=MAX_FONT_SIZE))
        if action.speed is not None:
            self.current_style["speed"] = _ink_speed(action.speed)
        if action.drawing_id is not None:
            self.current_style["id"] = _validate_id_value(action.drawing_id, "id")
        if action.canvas_id is not None:
            cid = _validate_id_value(action.canvas_id, "canvas_id")
            self._require_canvas(cid)
            self.current_style["canvas_id"] = cid
        return OverlayResult(True, "Configured ink stroke defaults.")

    def _apply_ink_down(self, action: Action, now: float, ttl_override: Any) -> OverlayResult:
        if self.tool_down:
            raise OverlayError("A low-level ink tool is already down; lift it before ink_down")
        x = _require_num(action.x, "x")
        y = _require_num(action.y, "y")

        if action.tool is not None:
            tool = self._normalize_ink_tool(action.tool, allow_text1=True)
            if tool == "text1":
                raise OverlayError("text1 is atomic only; use the ink action")
        else:
            tool = self.active_tool or "pen"
            if tool == "text1":
                raise OverlayError("text1 is atomic only; use the ink action")

        if tool == "eraser" and action.color is not None:
            raise OverlayError("ink_down color is not valid for eraser")
        if tool == "selection" and (
            action.color is not None or action.width is not None or action.speed is not None
        ):
            raise OverlayError("ink_down selection does not accept color, width or speed")
        if tool == "bg" and action.speed is not None:
            raise OverlayError("ink_down bg does not accept speed (use ink_move/append speed)")

        explicit_color = _canonical_color(action.color, "color") if action.color is not None else None
        explicit_width = (
            float(_positive_num(action.width, "width", max_value=MAX_DRAW_WIDTH))
            if action.width is not None
            else None
        )
        explicit_speed = _ink_speed(action.speed) if action.speed is not None else None
        explicit_id = _optional_id_value(action.drawing_id, "id")
        if action.canvas_id is not None:
            explicit_canvas = _validate_id_value(action.canvas_id, "canvas_id")
            self._require_canvas(explicit_canvas)
        else:
            explicit_canvas = None

        # Persist explicitly configured defaults for subsequent strokes.
        if action.tool is not None:
            self.active_tool = tool
            self.current_style["tool"] = tool
        if explicit_color is not None:
            self.current_style["color"] = explicit_color
        if explicit_width is not None:
            self.current_style["width"] = explicit_width
        if explicit_speed is not None:
            self.current_style["speed"] = explicit_speed
        if explicit_id is not None:
            self.current_style["id"] = explicit_id
        if explicit_canvas is not None:
            self.current_style["canvas_id"] = explicit_canvas

        color_cfg = self.current_style.get("color")
        if explicit_color is not None:
            stroke_color = explicit_color
        elif color_cfg is not None:
            stroke_color = color_cfg
        elif tool in PEN_COLORS:
            stroke_color = PEN_COLORS[tool]
        else:
            stroke_color = ACCENT

        width_cfg = self.current_style.get("width")
        if explicit_width is not None:
            stroke_width: float | None = explicit_width
        elif width_cfg is not None:
            stroke_width = float(width_cfg)
        else:
            if tool == "eraser":
                stroke_width = DEFAULT_ERASER_WIDTH
            elif tool == "bg":
                stroke_width = DEFAULT_BG_WIDTH
            elif tool == "selection":
                stroke_width = None
            else:
                stroke_width = DEFAULT_PEN_WIDTH

        if explicit_speed is not None:
            stroke_speed: int | None = explicit_speed
        elif tool in PEN_TOOLS:
            stroke_speed = self.current_style.get("speed")
        else:
            stroke_speed = None

        canvas_target = explicit_canvas or self.current_style.get("canvas_id")
        canvas = self._target_canvas(canvas_target)
        stroke_id = explicit_id if explicit_id is not None else self.current_style.get("id")
        ttl = self._resolve_ttl(action.ttl_ms, ttl_override)

        if tool == "selection":
            stroke_color = "selection"
            stroke_width = 2.0
            stroke_speed = None
        elif tool == "eraser":
            stroke_color = "eraser"
            stroke_speed = None

        self.active_tool = tool
        self._stroke = {
            "tool": tool,
            "color": stroke_color,
            "width": stroke_width,
            "size": self.current_style.get("size"),
            "speed": stroke_speed,
            "id": stroke_id,
            "canvas_id": canvas.id,
            "created_at": float(now),
            "ttl_ms": ttl,
        }
        self.tool_down = True
        self.current_points = [[x, y]]
        self._anchor = [x, y]
        if tool == "bg":
            self.bg_state["down"] = True
            if tool == "bg":
                if explicit_color is not None:
                    self.bg_state["color"] = explicit_color
                elif self.bg_state.get("color") is None:
                    self.bg_state["color"] = stroke_color
                if explicit_width is not None:
                    self.bg_state["width"] = explicit_width
        return OverlayResult(
            True,
            f"Started {tool} stroke.",
            data={"tool": tool, "canvas_id": canvas.id},
        )

    def _append_points_locked(self, points: Sequence[Sequence[int | float]]) -> None:
        if len(self.current_points) + len(points) > MAX_TOTAL_POINTS:
            raise OverlayError(f"Stroke exceeds {MAX_TOTAL_POINTS} points")
        for pt in points:
            self.current_points.append([pt[0], pt[1]])

    def _apply_ink_move(self, action: Action) -> OverlayResult:
        x = _require_num(action.x, "x")
        y = _require_num(action.y, "y")
        speed = _ink_speed(action.speed) if action.speed is not None else None
        self._anchor = [x, y]
        if self.tool_down:
            self._append_points_locked([[x, y]])
            if speed is not None and self._stroke is not None:
                self._stroke["speed"] = speed
        return OverlayResult(True, f"Moved ink pointer to ({x}, {y}).", data={"x": x, "y": y})

    def _apply_hold(self, action: Action) -> OverlayResult:
        duration = _int_range(action.duration_ms, "duration_ms", 1, 30000)
        has_x = action.x is not None
        has_y = action.y is not None
        if has_x != has_y:
            raise OverlayError("hold x and y must both be provided or both omitted")
        speed = _ink_speed(action.speed) if action.speed is not None else None
        if speed is not None and not has_x:
            raise OverlayError("hold.speed requires x and y")
        if has_x:
            x = _require_num(action.x, "x")
            y = _require_num(action.y, "y")
            self._anchor = [x, y]
            if self.tool_down:
                self._append_points_locked([[x, y]])
                if speed is not None and self._stroke is not None:
                    self._stroke["speed"] = speed
        self.last_hold_ms = duration
        return OverlayResult(True, f"Held for {duration} ms.", data={"duration_ms": duration})

    def _apply_append(self, action: Action) -> OverlayResult:
        if not self.tool_down:
            raise OverlayError("append requires an active ink tool down")
        points = _require_points(action.points, "points", 1, MAX_POINTS_PER_ACTION)
        speed = _ink_speed(action.speed) if action.speed is not None else None
        self._append_points_locked(points)
        if speed is not None and self._stroke is not None:
            self._stroke["speed"] = speed
        last = points[-1]
        self._anchor = [last[0], last[1]]
        return OverlayResult(
            True,
            f"Appended {len(points)} point(s).",
            data={"total_points": len(self.current_points)},
        )

    def _apply_ink_up(self, action: Action, now: float) -> OverlayResult:
        has_x = action.x is not None
        has_y = action.y is not None
        if has_x != has_y:
            raise OverlayError("ink_up x and y must both be provided or both omitted")
        speed = _ink_speed(action.speed) if action.speed is not None else None
        if speed is not None and not has_x:
            raise OverlayError("ink_up.speed requires x and y")
        if not self.tool_down:
            return OverlayResult(True, "No active ink tool to lift.")
        if has_x:
            x = _require_num(action.x, "x")
            y = _require_num(action.y, "y")
            self._append_points_locked([[x, y]])
            self._anchor = [x, y]
            if speed is not None and self._stroke is not None:
                self._stroke["speed"] = speed
        return self._commit_current_stroke(now)

    def _commit_current_stroke(self, now: float) -> OverlayResult:
        stroke = self._stroke
        if stroke is None:
            self.tool_down = False
            self.current_points = []
            self.bg_state["down"] = False
            return OverlayResult(True, "No active ink tool to lift.")
        tool = stroke["tool"]
        points = [[pt[0], pt[1]] for pt in self.current_points]
        canvas = self._canvases.get(stroke["canvas_id"])
        created_at = float(stroke.get("created_at", now))
        ttl = float(stroke.get("ttl_ms") or self._resolve_ttl(None, None))
        expires = self._expires_at(created_at, ttl)
        result = OverlayResult(True, "Lifted ink tool.")
        try:
            if canvas is None:
                result = OverlayResult(True, "Active canvas is no longer available; stroke discarded.")
            elif tool in PEN_TOOLS:
                item_id = stroke.get("id") or self._auto_item_id(canvas, "ink")
                item = {
                    "id": item_id,
                    "kind": "ink",
                    "tool": tool,
                    "canvas_id": canvas.id,
                    "points": points,
                    "color": stroke.get("color") or PEN_COLORS.get(tool, ACCENT),
                    "width": float(stroke.get("width") or DEFAULT_PEN_WIDTH),
                    "speed": stroke.get("speed"),
                    "created_at": created_at,
                    "expires_at": expires,
                }
                self._place_item(canvas, item)
                result = OverlayResult(
                    True,
                    "Committed ink stroke.",
                    data={"id": item_id, "kind": "ink", "canvas_id": canvas.id},
                )
            elif tool == "eraser":
                width = float(stroke.get("width") or DEFAULT_ERASER_WIDTH)
                radius = max(width / 2.0, 4.0)
                erased = self._erase_in_canvas(canvas, points, radius)
                result = OverlayResult(
                    True,
                    f"Erased {len(erased)} overlay item(s).",
                    data={"erased": erased, "kind": "eraser", "canvas_id": canvas.id},
                )
            elif tool == "selection":
                if len(points) >= 3:
                    self._deactivate_active_selection_item()
                    item_id = stroke.get("id") or self._auto_item_id(canvas, "sel")
                    item = {
                        "id": item_id,
                        "kind": "selection",
                        "tool": "selection",
                        "canvas_id": canvas.id,
                        "points": points,
                        "closed": True,
                        "color": SELECTION_COLOR,
                        "fill": None,
                        "width": 2.0,
                        "active": True,
                        "created_at": created_at,
                        "expires_at": expires,
                    }
                    self._place_item(canvas, item)
                    self._activate_selection(points, canvas, item_id)
                    result = OverlayResult(
                        True,
                        "Committed selection.",
                        data={"id": item_id, "kind": "selection", "canvas_id": canvas.id},
                    )
                else:
                    result = OverlayResult(
                        True,
                        "Selection too small; discarded.",
                        data={"kind": "selection", "ignored": True},
                    )
            elif tool == "bg":
                item_id = stroke.get("id") or self._auto_item_id(canvas, "bg")
                item = {
                    "id": item_id,
                    "kind": "bg",
                    "op": "marker",
                    "mode": "marker",
                    "tool": "bg",
                    "canvas_id": canvas.id,
                    "points": points,
                    "color": stroke.get("color") or ACCENT,
                    "width": float(stroke.get("width") or DEFAULT_BG_WIDTH),
                    "speed": stroke.get("speed"),
                    "created_at": created_at,
                    "expires_at": expires,
                }
                self._place_item(canvas, item)
                self.bg_state["down"] = False
                result = OverlayResult(
                    True,
                    "Committed bg marker.",
                    data={"id": item_id, "kind": "bg", "canvas_id": canvas.id},
                )
        finally:
            self.tool_down = False
            self.current_points = []
            self._stroke = None
            self.bg_state["down"] = False
        return result

    def _lift_locked(self, now: float) -> OverlayResult:
        if self.tool_down and self._stroke is not None:
            try:
                result = self._commit_current_stroke(now)
            except Exception:  # noqa: BLE001 - lifting must always be safe
                self.tool_down = False
                self.current_points = []
                self._stroke = None
                self.bg_state["down"] = False
                return OverlayResult(True, "Lifted active ink tool.")
            return result
        self.tool_down = False
        self.current_points = []
        self.bg_state["down"] = False
        return OverlayResult(True, "No active ink tool.")

    # -- fill -----------------------------------------------------------------
    def _default_fill_color(self) -> str:
        color = self.current_style.get("color")
        if color:
            return str(color)
        tool = self.active_tool or "pen"
        if tool in PEN_COLORS:
            return PEN_COLORS[tool]
        if self.bg_state.get("color"):
            return str(self.bg_state["color"])
        return ACCENT

    def _apply_fill(self, action: Action, now: float, ttl_override: Any) -> OverlayResult:
        color = (
            _canonical_color(action.color, "color")
            if action.color is not None
            else self._default_fill_color()
        )
        ttl = self._resolve_ttl(action.ttl_ms, ttl_override)
        if action.drawing_id is not None:
            target_id = _validate_id_value(action.drawing_id, "id")
            canvas = self._target_canvas(action.canvas_id)
            target = None
            for item in canvas.items:
                if item.get("id") == target_id:
                    target = item
                    break
            if target is None:
                raise OverlayError(f"No overlay drawing with id '{target_id}'")
            kind = target.get("kind")
            shape = target.get("shape")
            closed_target = kind in ("selection", "fill") or (
                kind == "annotation" and shape in ("polyline", "rect", "circle", "ellipse", "highlight", "platter")
            )
            if not closed_target:
                raise OverlayError(
                    f"Overlay drawing '{target_id}' is not a closed path, selection, or polygon"
                )
            if id(target) in self._kept_drawings and target.get("fill") != color:
                self._drawing_groups.pop(target["drawing"], None)
            target["fill"] = color
            return OverlayResult(
                True,
                f"Filled drawing '{target_id}'.",
                data={"id": target_id, "fill": color, "canvas_id": canvas.id},
            )

        if self.active_selection is None:
            raise OverlayError("No active selection or drawing id to fill")
        if action.canvas_id is not None:
            canvas = self._target_canvas(action.canvas_id)
        elif self._active_selection_canvas_id is not None:
            canvas = self._target_canvas(self._active_selection_canvas_id)
        else:
            canvas = self._canvases[self._active_canvas]
        points = [list(pt) for pt in self.active_selection]
        item_id = self._auto_item_id(canvas, "fill")
        item = {
            "id": item_id,
            "kind": "fill",
            "op": "fill",
            "tool": "selection",
            "canvas_id": canvas.id,
            "points": points,
            "closed": True,
            "fill": color,
            "color": color,
            "stroke": color,
            "width": 2.0,
            "active": False,
            "created_at": float(now),
            "expires_at": self._expires_at(now, ttl),
        }
        self._place_item(canvas, item)
        return OverlayResult(
            True,
            "Filled active selection.",
            data={"id": item_id, "fill": color, "canvas_id": canvas.id},
        )

    # -- canvas ---------------------------------------------------------------
    def _apply_canvas(self, action: Action, now: float) -> OverlayResult:
        op = action.op
        if op not in CANVAS_OPS:
            raise OverlayError(f"canvas.op must be one of {list(CANVAS_OPS)}")
        if op == "create":
            if len(self._canvases) >= self.max_canvases:
                raise OverlayError(f"Canvas limit of {self.max_canvases} exceeded")
            if action.drawing_id is not None:
                cid = _validate_id_value(action.drawing_id, "id")
                if cid in self._canvases:
                    raise OverlayError(f"Canvas '{cid}' already exists")
            else:
                cid = self._auto_canvas_id()
            title = action.title
            if title is not None:
                if not isinstance(title, str) or not title or len(title) > MAX_CANVAS_TITLE_LEN:
                    raise OverlayError(
                        f"canvas.title must be a non-empty string <= {MAX_CANVAS_TITLE_LEN} characters"
                    )
            else:
                title = cid
            canvas = _Canvas(id=cid, title=title, created_at=float(now))
            self._canvases[cid] = canvas
            return OverlayResult(
                True,
                f"Created canvas '{cid}'.",
                data={"id": cid, "title": title, "created_at": float(now)},
            )

        if action.drawing_id is None:
            raise OverlayError(f"canvas.op '{op}' requires id")
        cid = _validate_id_value(action.drawing_id, "id")
        if action.title is not None:
            raise OverlayError("canvas.title is only valid with op='create'")

        if op == "select":
            self._require_canvas(cid)
            self._active_canvas = cid
            return OverlayResult(True, f"Selected canvas '{cid}'.", data={"id": cid, "active_canvas": cid})
        if op == "clear":
            canvas = self._require_canvas(cid)
            count = self._clear_canvas(canvas)
            return OverlayResult(
                True,
                f"Cleared {count} overlay item(s) in canvas '{cid}'.",
                data={"id": cid, "count": count},
            )
        # close
        canvas = self._require_canvas(cid)
        if len(self._canvases) <= 1:
            raise OverlayError("Cannot close the last remaining canvas")
        if self.tool_down and self._stroke is not None and self._stroke.get("canvas_id") == cid:
            self._commit_current_stroke(now)
        count = self._clear_canvas(canvas)
        del self._canvases[cid]
        if self._active_canvas == cid:
            self._active_canvas = next(iter(self._canvases))
        return OverlayResult(
            True,
            f"Closed canvas '{cid}'.",
            data={"id": cid, "active_canvas": self._active_canvas, "removed_items": count},
        )

    # -------------------------------------------------------------- rendering
    def _new_layer(self) -> tuple[Image.Image, ImageDraw.ImageDraw]:
        layer = Image.new("RGBA", (self.width, self.height), (0, 0, 0, 0))
        return layer, ImageDraw.Draw(layer)

    def _render_item(self, item: dict[str, Any], base_overlay: Image.Image) -> Image.Image:
        layer, d = self._new_layer()
        self._draw_item(item, d)
        return Image.alpha_composite(base_overlay, layer)

    def _draw_item(self, item: dict[str, Any], d: ImageDraw.ImageDraw) -> None:
        kind = item.get("kind")
        if kind == "annotation":
            self._render_annotation(d, item)
        elif kind == "ink":
            self._render_ink(d, item)
        elif kind == "selection":
            self._render_selection(d, item)
        elif kind == "fill":
            self._render_fill(d, item)
        elif kind == "text":
            self._render_text_item(d, item)
        elif kind == "bg":
            self._render_bg(d, item)

    @staticmethod
    def _item_text_size(item: dict[str, Any], default: float | None = None) -> float:
        if item.get("size") is not None:
            return float(item["size"])
        style = item.get("style")
        if style in _STYLE_SIZES:
            return float(_STYLE_SIZES[style])
        return float(default if default is not None else DEFAULT_FONT_SIZE)

    @staticmethod
    def _is_bold(item: dict[str, Any]) -> bool:
        return bool(item.get("emphasized")) or item.get("style") in _BOLD_STYLES

    def _draw_label_pill(
        self,
        d: ImageDraw.ImageDraw,
        x: float,
        y: float,
        text: str,
        color_spec: str,
        *,
        size: float = DEFAULT_LABEL_SIZE,
        font_name: Any = None,
        bold: bool = True,
    ) -> None:
        font = _load_font(size, font_name, bold)
        bx0, by0, bx1, by1 = _text_bbox(text, font)
        tw = float(bx1 - bx0)
        th = float(by1 - by0)
        pad_x, pad_y = 8.0, 5.0
        col = _rgba(color_spec)
        box = (float(x), float(y), float(x) + tw + 2 * pad_x, float(y) + th + 2 * pad_y)
        _draw_rounded(d, box, 9.0, fill=(2, 6, 23, 238), outline=col, width=2)
        if self.render_style == "glass_brush":
            _draw_panel_sheen(d, box, 9.0, (2, 6, 23, 238), _seed_from("label", text, round(float(x)), round(float(y))))
        _draw_text_at(d, float(x) + pad_x - bx0, float(y) + pad_y - by0, text, font, col)

    def _render_annotation(self, d: ImageDraw.ImageDraw, item: dict[str, Any]) -> None:
        shape = item.get("shape")
        color = item.get("color")
        stroke = item.get("stroke")
        fill = item.get("fill")
        width = item.get("width")
        sketch = bool(item.get("sketch"))
        glass = self.render_style == "glass_brush" and not sketch
        seed = _item_seed(item)
        # A translucent stroke is a single wash. A solid backing or frost
        # under it would obscure the desktop and change the requested alpha.
        solid = not sketch and _rgba(stroke or color or ACCENT)[3] == 255

        if shape == "circle":
            cx = float(item.get("x") or 0.0)
            cy = float(item.get("y") or 0.0)
            r = float(item.get("radius") or 0.0)
            box = (cx - r, cy - r, cx + r, cy + r)
            if fill is not None:
                if r > 0:
                    fill_rgba = _rgba(fill)
                    d.ellipse(box, fill=fill_rgba)
                    if glass and fill_rgba[3] == 255:
                        _draw_circle_sheen(d, cx, cy, r, fill_rgba, _int_width(width, DEFAULT_STROKE_WIDTH))
            outline = stroke or color
            if outline is None and fill is None:
                outline = ACCENT
            if r <= 0:
                dot_color = _rgba(fill or outline or ACCENT)
                if glass and dot_color[3] == 255:
                    _draw_glass_stroke(d, [(cx, cy)], dot_color, 2.0, seed=seed)
                d.ellipse((cx - 1, cy - 1, cx + 1, cy + 1), fill=dot_color)
            elif outline is not None:
                w = _int_width(width, DEFAULT_STROKE_WIDTH)
                halo_box = (cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2)
                if solid:
                    _draw_ellipse_outline(d, halo_box, _rgba(HALO), w + 4)
                if glass and solid:
                    _draw_glass_stroke(d, _circle_points(cx, cy, r), _rgba(outline), w, closed=True, seed=seed)
                _draw_ellipse_outline(d, box, _rgba(outline), w)
        elif shape in ("rect", "highlight"):
            box = _box_from_item(item)
            if shape == "highlight":
                fc = _rgba(fill or color or ACCENT)
                a = min(fc[3], 96) if fc[3] > 0 else 0
                fill_rgba = (fc[0], fc[1], fc[2], a)
                _draw_rounded(d, box, 8.0, fill=fill_rgba)
                if glass:
                    _draw_panel_sheen(d, box, 8.0, fill_rgba if a > 0 else (251, 191, 36, 96), seed)
                outline = stroke or color or ACCENT
                w = _int_width(width, 2)
                if glass:
                    _draw_glass_box(d, box, 8.0, _rgba(outline), w, seed=seed)
                _draw_rounded(d, box, 8.0, outline=_rgba(outline), width=w)
            else:
                if fill is not None:
                    fill_rgba = _rgba(fill)
                    _draw_rounded(d, box, 10.0, fill=fill_rgba)
                    if glass:
                        _draw_panel_sheen(d, box, 10.0, fill_rgba, seed)
                outline = stroke or color
                if outline is None and fill is None:
                    outline = ACCENT
                if outline is not None:
                    w = _int_width(width, DEFAULT_STROKE_WIDTH)
                    halo = (box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2)
                    if solid:
                        _draw_rounded(d, halo, 12.0, outline=_rgba(HALO), width=w + 4)
                    if glass and solid:
                        _draw_glass_box(d, box, 10.0, _rgba(outline), w, seed=seed)
                    _draw_rounded(d, box, 10.0, outline=_rgba(outline), width=w)
        elif shape in ("line", "arrow"):
            x1 = float(item.get("x") or 0.0)
            y1 = float(item.get("y") or 0.0)
            x2 = float(item.get("to_x") or 0.0)
            y2 = float(item.get("to_y") or 0.0)
            col = _rgba(stroke or color or ACCENT)
            halo = _rgba(HALO)
            w = _int_width(width, DEFAULT_STROKE_WIDTH)
            seg = [(x1, y1), (x2, y2)]
            if solid:
                _draw_polyline(d, seg, halo, w + 4)
            if glass and solid:
                _draw_glass_stroke(d, seg, col, w, seed=seed)
            _draw_polyline(d, seg, col, w)
            if shape == "arrow":
                dx = x2 - x1
                dy = y2 - y1
                if math.hypot(dx, dy) > 0:
                    ang = math.atan2(dy, dx)
                    head = max(12.0, min(60.0, w * 3.5 + 6.0))
                    for idx, delta in enumerate((math.pi + 0.45, math.pi - 0.45)):
                        hx = x2 + head * math.cos(ang + delta)
                        hy = y2 + head * math.sin(ang + delta)
                        barb = [(x2, y2), (hx, hy)]
                        if solid:
                            _draw_polyline(d, barb, halo, w + 4)
                        if glass and solid:
                            _draw_glass_stroke(d, barb, col, w, seed=seed ^ ((idx + 1) * 0x85EBCA6B))
                        _draw_polyline(d, barb, col, w)
        elif shape == "arc":
            cx = float(item.get("x") or 0.0)
            cy = float(item.get("y") or 0.0)
            r = float(item.get("radius") or 0.0)
            start = float(item.get("start_degrees") if item.get("start_degrees") is not None else 0.0)
            end = float(item.get("end_degrees") if item.get("end_degrees") is not None else 360.0)
            col = _rgba(stroke or color or ACCENT)
            w = _int_width(width, DEFAULT_STROKE_WIDTH)
            if r > 0:
                box = (cx - r, cy - r, cx + r, cy + r)
                if solid:
                    _draw_arc(d, (cx - r - 2, cy - r - 2, cx + r + 2, cy + r + 2), start, end, _rgba(HALO), w + 4)
                if glass and solid:
                    _draw_glass_stroke(
                        d, _circle_points(cx, cy, r, start, end), col, w,
                        closed=(end - start) >= 360.0, seed=seed,
                    )
                _draw_arc(d, box, start, end, col, w)
            else:
                if glass and solid:
                    _draw_glass_stroke(d, [(cx, cy)], col, 2.0, seed=seed)
                d.ellipse((cx - 1, cy - 1, cx + 1, cy + 1), fill=col)
        elif shape in ("ellipse", "polyline"):
            closed = shape == "ellipse"
            pts = _ellipse_points(item) if closed else item.get("points") or []
            if pts:
                if fill is not None and len(pts) >= 3:
                    d.polygon([(float(p[0]), float(p[1])) for p in pts], fill=_rgba(fill))
                outline = stroke or color
                if outline is None and fill is None:
                    outline = ACCENT
                if outline is not None:
                    col = _rgba(outline)
                    w = _int_width(width, DEFAULT_STROKE_WIDTH)
                    if solid:
                        _draw_polyline(d, pts, _rgba(HALO), w + 4, closed=closed)
                    if glass and solid:
                        _draw_glass_stroke(d, pts, col, w, seed=seed, closed=closed)
                    _draw_polyline(d, pts, col, w, closed=closed)
        elif shape == "text":
            text = str(item.get("text") or "")
            if text:
                size = self._item_text_size(item, DEFAULT_FONT_SIZE)
                font = _load_font(size, item.get("font"), self._is_bold(item))
                col = _rgba(color or ACCENT)
                bx0, by0, bx1, by1 = _text_bbox(text, font)
                tw = float(bx1 - bx0)
                th = float(by1 - by0)
                if item.get("x") is None or item.get("y") is None:
                    ox = (self.width - tw) / 2.0 - bx0
                    oy = (self.height - th) / 2.0 - by0
                else:
                    ox = float(item["x"]) - bx0
                    oy = float(item["y"]) - by0
                _draw_text_at(d, ox, oy, text, font, col)
        elif shape == "label":
            text = str(item.get("text") or "")
            if text:
                size = self._item_text_size(item, DEFAULT_LABEL_SIZE)
                self._draw_label_pill(
                    d,
                    float(item.get("x") or 0.0),
                    float(item.get("y") or 0.0),
                    text,
                    color or ACCENT,
                    size=size,
                    font_name=item.get("font"),
                    bold=True,
                )
        elif shape == "platter":
            box = _box_from_item(item)
            radius = float(item.get("radius") if item.get("radius") is not None else DEFAULT_PLATTER_RADIUS)
            fill_spec = item.get("tint") or item.get("fill")
            if fill_spec is not None:
                fc = _rgba(fill_spec)
            else:
                fc = (251, 191, 36, 110)
            _draw_rounded(d, box, radius, fill=fc)
            if glass:
                _draw_panel_sheen(d, box, radius, fc, seed)
            border = stroke or color
            if border is not None:
                w = _int_width(width, 2)
                if glass:
                    _draw_glass_box(d, box, radius, _rgba(border), w, seed=seed)
                _draw_rounded(d, box, radius, outline=_rgba(border), width=w)

        if item.get("text") and shape not in ("text", "label"):
            box = self._item_bbox(item)
            if box is not None:
                text = str(item.get("text"))
                size = self._item_text_size(item, DEFAULT_LABEL_SIZE)
                font = _load_font(size, item.get("font"), self._is_bold(item))
                bx0, by0, bx1, by1 = _text_bbox(text, font)
                th = float(by1 - by0)
                px, py = box[0], max(4.0, box[1] - th - 14.0)
                self._draw_label_pill(
                    d,
                    px,
                    py,
                    text,
                    color or stroke or ACCENT,
                    size=size,
                    font_name=item.get("font"),
                    bold=self._is_bold(item),
                )

    def _render_ink(self, d: ImageDraw.ImageDraw, item: dict[str, Any]) -> None:
        pts = item.get("points") or []
        if not pts:
            return
        col = _rgba(item.get("color") or ACCENT)
        w = float(item.get("width") or DEFAULT_PEN_WIDTH)
        if self.render_style == "glass_brush" and col[3] == 255:
            if not item.get("sketch"):
                _draw_glass_stroke(d, pts, col, max(1.0, w), seed=_item_seed(item))
            _draw_pen_core(d, pts, col, max(1.0, w))
        else:
            _draw_polyline(d, pts, col, max(1.0, w))

    def _render_selection(self, d: ImageDraw.ImageDraw, item: dict[str, Any]) -> None:
        pts = item.get("points") or []
        if not pts:
            return
        col = _rgba(item.get("color") or SELECTION_COLOR)
        fill_spec = item.get("fill")
        if fill_spec is not None:
            if len(pts) >= 3:
                d.polygon([(float(p[0]), float(p[1])) for p in pts], fill=_rgba(fill_spec))
        elif len(pts) >= 3:
            a = max(0, min(col[3], 28))
            d.polygon(
                [(float(p[0]), float(p[1])) for p in pts],
                fill=(col[0], col[1], col[2], a),
            )
        w = max(1, _int_width(item.get("width"), 2))
        if self.render_style == "glass_brush":
            _draw_glass_stroke(d, [tuple(p) for p in pts], col, w, closed=True, seed=_item_seed(item))
        _draw_dashed_polyline(d, pts, col, w, closed=True, dash=8.0, gap=5.0)

    def _render_fill(self, d: ImageDraw.ImageDraw, item: dict[str, Any]) -> None:
        pts = item.get("points") or []
        if not pts:
            return
        fill_spec = item.get("fill") or item.get("color") or ACCENT
        if len(pts) >= 3:
            d.polygon([(float(p[0]), float(p[1])) for p in pts], fill=_rgba(fill_spec))
        outline = item.get("stroke") or item.get("color")
        w = max(1, _int_width(item.get("width"), 2))
        if self.render_style == "glass_brush":
            _draw_glass_stroke(d, [tuple(p) for p in pts], _rgba(outline or fill_spec), w,
                               closed=True, seed=_item_seed(item))
        if outline is not None:
            _draw_polyline(d, pts, _rgba(outline), w, closed=True)

    def _render_text_item(self, d: ImageDraw.ImageDraw, item: dict[str, Any]) -> None:
        text = str(item.get("text") or "")
        if not text:
            return
        size = self._item_text_size(item, DEFAULT_FONT_SIZE)
        font = _load_font(size, item.get("font"), self._is_bold(item))
        col = _rgba(item.get("color") or ACCENT)
        x = float(item.get("x") or 0.0)
        y = float(item.get("y") or 0.0)
        bx0, by0, _, _ = _text_bbox(text, font)
        _draw_text_at(d, x - bx0, y - by0, text, font, col, halo=(2, 6, 23, 230))

    def _render_bg(self, d: ImageDraw.ImageDraw, item: dict[str, Any]) -> None:
        if item.get("mode") == "tint" or item.get("op") == "on":
            col = _rgba(item.get("color") or ACCENT)
            a = col[3] if col[3] < 255 else 80
            d.rectangle((0, 0, self.width, self.height), fill=(col[0], col[1], col[2], a))
            return
        pts = item.get("points") or []
        if not pts:
            return
        col = _rgba(item.get("color") or ACCENT)
        a = col[3] if col[3] < 255 else 170
        w = max(1.0, float(item.get("width") or DEFAULT_BG_WIDTH))
        if self.render_style == "glass_brush":
            _draw_glass_stroke(d, pts, (col[0], col[1], col[2], 255), w, seed=_item_seed(item))
        _draw_polyline(d, pts, (col[0], col[1], col[2], a), w)
