"""Convert fitted primitives into protocol-v2 canonical actions + compact text."""

from __future__ import annotations

from typing import Any

from openskydive.compact_v2 import encode_action_compact_v2, parse_compact_plans_v2
from openskydive.protocol.actions_v3 import validate_v3_action

from .config import PipelineConfig
from .shapes import FittedShape


def pixel_to_norm1000(px: float, extent: int) -> int:
    """Protocol conversion: pixel -> norm1000 integer 0..1000 inclusive."""
    if extent <= 1:
        return 0
    value = int(round(float(px) * 1000.0 / float(extent - 1)))
    return max(0, min(1000, value))


def norm1000_to_pixel(value: int, extent: int) -> int:
    if extent <= 1:
        return 0
    px = int(round(float(value) * float(extent - 1) / 1000.0))
    return max(0, min(extent - 1, px))


def rgb_to_hex(rgb: tuple[int, int, int] | list[int]) -> str:
    r, g, b = (max(0, min(255, int(v))) for v in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def compute_confidence(fit_score: float, color_delta: float, clip_conf: float) -> float:
    """Response-level confidence scalar in 0..100 (protocol v2 optional field).

    Combines geometric fit quality, local colour contrast of the stroke against
    the previous frame, and the frame-level model confidence. Advisory only.
    """
    fit = max(0.0, min(1.0, float(fit_score)))
    contrast = max(0.0, min(1.0, float(color_delta) / 64.0))
    clip = max(0.0, min(1.0, float(clip_conf)))
    value = 100.0 * (0.35 * fit + 0.35 * contrast + 0.30 * clip)
    return round(max(0.0, min(100.0, value)), 1)


def _style_fields(shape: FittedShape, color: str | None, cfg: PipelineConfig, tool: str) -> dict[str, Any]:
    if not cfg.include_style:
        return {}
    style: dict[str, Any] = {}
    if shape.filled and shape.kind != "stroke":
        # Filled vector primitives (rect / circle) use fill colour, no stroke width.
        if color:
            style["fill"] = color
        return style
    if tool == "eraser":
        # Protocol v2: ink eraser rejects colour; width stays useful.
        width = int(round(shape.thickness))
        if width >= 1:
            style["width"] = max(1, min(1000, width))
        return style
    if color:
        style["color"] = color
    width = int(round(shape.thickness))
    if width >= 1:
        style["width"] = max(1, min(1000, width))
    return style


def primitive_to_action(
    shape: FittedShape,
    frame_w: int,
    frame_h: int,
    *,
    color: str | None = None,
    cfg: PipelineConfig,
    tool: str = "pen",
) -> dict[str, Any]:
    """Build a canonical ``openskydive.actions.v3`` dict in norm1000 space."""
    tool = "eraser" if tool == "eraser" else "pen"
    style = _style_fields(shape, color, cfg, tool)
    if shape.kind == "line":
        (x0, y0), (x1, y1) = shape.points[0], shape.points[-1]
        action: dict[str, Any] = {
            "type": "annotate",
            "shape": "line",
            "x": pixel_to_norm1000(x0, frame_w),
            "y": pixel_to_norm1000(y0, frame_h),
            "to_x": pixel_to_norm1000(x1, frame_w),
            "to_y": pixel_to_norm1000(y1, frame_h),
        }
        action.update(style)
    elif shape.kind == "box":
        x0, y0, x1, y1 = shape.bbox or (0, 0, 0, 0)
        action = {
            "type": "annotate",
            "shape": "rect",
            "x": pixel_to_norm1000(min(x0, x1), frame_w),
            "y": pixel_to_norm1000(min(y0, y1), frame_h),
            "to_x": pixel_to_norm1000(max(x0, x1), frame_w),
            "to_y": pixel_to_norm1000(max(y0, y1), frame_h),
        }
        action.update(style)
    elif shape.kind == "circle":
        cx, cy, r = shape.circle or (0, 0, 0)
        action = {
            "type": "annotate",
            "shape": "circle",
            "x": pixel_to_norm1000(cx, frame_w),
            "y": pixel_to_norm1000(cy, frame_h),
            "radius": pixel_to_norm1000(r, frame_w),
        }
        action.update(style)
    elif shape.kind == "stroke":
        pts: list[list[int]] = []
        for px, py in shape.points:
            pt = [pixel_to_norm1000(px, frame_w), pixel_to_norm1000(py, frame_h)]
            if not pts or pts[-1] != pt:
                pts.append(pt)
        if not pts:
            pts = [[0, 0]]
        action = {"type": "ink", "tool": tool, "points": pts}
        action.update(style)
    else:
        raise ValueError(f"unknown primitive kind: {shape.kind}")
    return validate_v3_action(action)


def _fmt_num(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _format_confidence(value: float) -> str:
    return f"{max(0.0, min(100.0, float(value))):.1f}"


def compact_line(action: dict[str, Any]) -> str:
    """Serialize one canonical action as accepted ``openskydive.model_output.v2`` compact text."""
    t = str(action.get("type") or "")
    if t == "annotate":
        shape = str(action.get("shape") or "")
        opts: list[str] = []
        for key in ("color", "fill", "width"):
            if action.get(key) is not None:
                opts.append(f"{key}={_fmt_num(action[key])}")
        opt_s = (" " + " ".join(opts)) if opts else ""
        if shape == "rect":
            return f"box {int(action['x'])} {int(action['y'])} {int(action['to_x'])} {int(action['to_y'])}{opt_s}"
        if shape == "line":
            return f"line {int(action['x'])} {int(action['y'])} {int(action['to_x'])} {int(action['to_y'])}{opt_s}"
        if shape == "circle" and action.get("radius") is not None:
            return f"circle {int(action['x'])} {int(action['y'])} {int(action['radius'])}{opt_s}"
        if shape == "polyline":
            pts = " ".join(f"{int(p[0])},{int(p[1])}" for p in action.get("points", []))
            return f"polyline {pts}{opt_s}".rstrip()
        if shape == "highlight":
            return (f"annotate highlight {int(action['x'])} {int(action['y'])} "
                    f"{int(action['to_x'])} {int(action['to_y'])}{opt_s}")
        if shape == "arrow":
            return (f"annotate arrow {int(action['x'])} {int(action['y'])} "
                    f"{int(action['to_x'])} {int(action['to_y'])}{opt_s}")
    if t == "ink":
        tool = str(action.get("tool") or "pen")
        if tool in {"pen", "pen2", "pen3", "pen4", "pen5", "pen6", "pen7", "eraser"}:
            opts = []
            if action.get("color") is not None and tool != "eraser":
                opts.append(f"color={action['color']}")
            if action.get("width") is not None:
                opts.append(f"width={_fmt_num(action['width'])}")
            opt_s = (" " + " ".join(opts)) if opts else ""
            pts = " ".join(f"{int(p[0])},{int(p[1])}" for p in action.get("points", []))
            return f"{tool}{opt_s} {pts}".rstrip()
    if t == "ink_down":
        line = f"ink_down {int(action.get('x') or 0)} {int(action.get('y') or 0)}"
        if action.get("tool"):
            line += f" tool={action['tool']}"
        for key in ("color", "width", "speed", "id", "canvas_id"):
            if action.get(key) is not None:
                line += f" {key}={_fmt_num(action[key])}"
        return line
    if t == "ink_move":
        line = f"ink_move {int(action.get('x') or 0)} {int(action.get('y') or 0)}"
        if action.get("speed") is not None:
            line += f" speed={int(action['speed'])}"
        return line
    if t == "ink_up":
        line = "ink_up"
        if action.get("x") is not None and action.get("y") is not None:
            line += f" {int(action['x'])} {int(action['y'])}"
            if action.get("speed") is not None:
                line += f" speed={int(action['speed'])}"
        return line
    if t == "append":
        pts = " ".join(f"{int(p[0])},{int(p[1])}" for p in action.get("points", []))
        line = f"append {pts}".rstrip()
        if action.get("speed") is not None:
            line += f" speed={int(action['speed'])}"
        return line
    return encode_action_compact_v2(action)


def compact_with_confidence(compact: str, confidence: float | None) -> str:
    """Append the single response-level ``conf=NN.N`` to the final line."""
    if confidence is None:
        return compact
    return f"{compact} conf={_format_confidence(confidence)}"


def validate_compact_roundtrip(action: dict[str, Any], compact: str, confidence: float | None = None) -> dict[str, Any]:
    """Parse ``compact`` with the reference v2 parser and assert it equals ``action``.

    If ``confidence`` is given, the parsed response-level scalar must match.
    """
    plans = parse_compact_plans_v2(compact, 1001, 1001)
    if len(plans) != 1:
        raise ValueError(f"compact line parsed to {len(plans)} plans, expected 1: {compact!r}")
    parsed_dict = validate_v3_action(plans[0].action.to_dict())
    expected = validate_v3_action(action)
    if parsed_dict != expected:
        raise ValueError(f"compact roundtrip mismatch: {compact!r} -> {parsed_dict} != {expected}")
    if confidence is not None:
        parsed_conf = plans[0].confidence
        if parsed_conf is None or abs(float(parsed_conf) - float(confidence)) > 0.051:
            raise ValueError(f"confidence mismatch in {compact!r}: parsed {parsed_conf} != {confidence}")
    return parsed_dict


def validate_chunk_roundtrip(
    actions: list[dict[str, Any]],
    compact: str,
    confidence: float | None = None,
) -> list[dict[str, Any]]:
    """Parse a multi-line compact chunk and verify all actions + response confidence."""
    plans = parse_compact_plans_v2(compact, 1001, 1001)
    if len(plans) != len(actions):
        raise ValueError(f"chunk compact parsed to {len(plans)} plans, expected {len(actions)}")
    out: list[dict[str, Any]] = []
    for plan, action in zip(plans, actions):
        parsed_dict = validate_v3_action(plan.action.to_dict())
        expected = validate_v3_action(action)
        if parsed_dict != expected:
            raise ValueError(f"chunk compact mismatch: {parsed_dict} != {expected}")
        out.append(parsed_dict)
    if confidence is not None:
        parsed_conf = next((p.confidence for p in plans if p.confidence is not None), None)
        if parsed_conf is None or abs(float(parsed_conf) - float(confidence)) > 0.051:
            raise ValueError(f"chunk confidence mismatch: parsed {parsed_conf} != {confidence}")
    return out
