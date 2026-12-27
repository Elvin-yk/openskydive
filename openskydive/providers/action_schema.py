"""Generation constraints for providers that emit JSON or call a desktop tool.

Validation and the field vocabulary belong to actions_v3. Strict structured
output services require every property in a variant to be required.
"""

from __future__ import annotations

from typing import Any

from ..protocol.actions_v3 import (
    ACTION_FIELDS, ANNOTATION_SHAPES, CANONICAL_ACTION_TYPES, INK_TOOLS,
    MAX_POINTS, MOUSE_BUTTONS, PEN_TOOLS, SCROLL_AXES, TYPE_MODES,
)

INK_GUIDE = (
    'For freehand marks on the assistant overlay use {"type":"ink","tool":"pen",'
    '"points":[[x1,y1],[x2,y2],...]} with 1 to 512 ordered integer pairs in the '
    'same coordinate space as clicks. Optional color "#RRGGBB" and positive width. '
    'Ink never edits the foreground app. Use drag only for an actual mouse drag.'
)
V3_GUIDE = (
    INK_GUIDE + '\n'
    'Other actions.v3 forms include middle_click(x,y), mouse_down, mouse_up, release, '
    'key_down(keys), key_up, move(dx,dy), ink_move, ink_down, ink_up, stroke, hold, '
    'append(points), fill, canvas, canvas_list, clear, inspect, review, confirm, '
    'confirm_cancel, stop, hangup, task_activate, task_dismiss and task_finish. '
    'Only the client can grant permission.'
)


def action_properties(*, frame_size: tuple[int, int] | None = None) -> dict[str, Any]:
    """Describe all v3 fields using the image units declared by the adapter."""
    coord = {"type": "integer", "minimum": 0}
    if frame_size:
        coord["maximum"] = max(frame_size) - 1
    pair = {"type": "array", "items": coord, "minItems": 2, "maxItems": 2}
    props = {
        "type": {"type": "string", "enum": list(CANONICAL_ACTION_TYPES)},
        **dict.fromkeys(("x", "y", "to_x", "to_y"), coord),
        "points": {"type": "array", "items": pair, "minItems": 1, "maxItems": MAX_POINTS},
        "path": {"type": "array", "items": pair, "minItems": 2, "maxItems": 64},
        "keys": {"type": "string", "description": "Key chord such as ctrl+s or enter."},
        "amount": {"type": "integer", "minimum": -50, "maximum": 50,
                   "description": "Non-zero wheel notches, NOT pixels. Positive goes down or right."},
        "fingers": {"type": "integer", "minimum": 1, "maximum": 5},
        "duration_ms": {"type": "integer", "minimum": 0, "maximum": 15000},
        "label": {"type": "string", "description": "Visible target label. Omit if unknown."},
        "emphasized": {"type": "boolean"},
        "click_count": {"type": "integer", "minimum": 1, "maximum": 3},
    }
    if frame_size:
        for key in ("x", "to_x", "y", "to_y"):
            extent = frame_size[0] if key.endswith("x") else frame_size[1]
            props[key] = {**coord, "maximum": extent - 1}
    for name, choices in (("tool", INK_TOOLS), ("shape", ANNOTATION_SHAPES), ("button", MOUSE_BUTTONS),
                          ("mode", TYPE_MODES), ("axis", SCROLL_AXES)):
        props[name] = {"type": "string", "enum": list(choices)}
    for name in ("dx", "dy", "ttl_ms", "hold_ms", "interval_ms", "task_id", "radius"):
        props[name] = {"type": "integer"}
    for name in ("width", "size", "speed", "start_degrees", "end_degrees", "until_monotonic"):
        props[name] = {"type": "number"}
    for name in sorted(set().union(*ACTION_FIELDS.values()) - props.keys()):
        props[name] = {"type": "string"}
    return props


def structured_action_variants(ctx) -> list[dict[str, Any]]:
    """Offer concise complete forms. The v3 validator checks field combinations."""
    fields = action_properties(frame_size=ctx.pixel_frame)
    allowed = set(ctx.response_types or fields["type"]["enum"])
    if ctx.vision_only:
        allowed.discard("open_app")
    options = []

    def add(kinds: str, names: str = "", **choices: tuple[str, ...]) -> None:
        kinds = [name for name in kinds.split() if name in allowed]
        if not kinds:
            return
        props = {"type": {"type": "string", "enum": kinds}}
        for key in names.split():
            props[key] = {"type": "string", "enum": list(choices[key])} if key in choices else fields[key]
        options.append({"type": "object", "properties": props, "required": list(props), "additionalProperties": False})

    add("ask done noop", "text")
    add("open_app type", "text")
    add("annotate", "shape x y text", shape=("circle",) if ctx.metadata.get("requires_annotation") else ("circle", "text", "label"))
    if not ctx.metadata.get("requires_annotation"):
        add("annotate", "shape x y to_x to_y text", shape=("arrow", "rect", "highlight", "line", "platter"))
        add("annotate", "shape points", shape=("polyline",))
        add("annotate", "shape x y radius start_degrees end_degrees", shape=("arc",))
    clicks = "click double_click right_click middle_click"
    if ctx.metadata.get("entry_stage") != "taskbar":
        add(clicks, "x y")
        add("click", "x y button click_count")
    add(clicks, "x y label")
    add("move ink_move ink_down ink_up mouse_down", "x y")
    add("move", "dx dy")
    add("drag", "x y to_x to_y")
    add("drag", "x y to_x to_y label")
    for names in ("amount", "amount axis", "amount fingers", "amount axis fingers", "x y amount axis fingers", "dx dy"):
        add("scroll", names)
    if ctx.next_arrow:
        add("key", "keys", keys=(ctx.next_arrow,))
    else:
        add("key key_down key_up", "keys")
    add("wait hold", "duration_ms")
    add("mouse_down mouse_up release key_up ink_up canvas_list clear inspect review confirm_cancel stop hangup")
    add("confirm", "x y duration_ms")
    add("ink", "tool points", tool=(*PEN_TOOLS, "eraser"))
    add("ink", "tool points color", tool=PEN_TOOLS)
    add("ink", "tool points width", tool=(*PEN_TOOLS, "eraser"))
    add("ink", "tool points color width", tool=PEN_TOOLS)
    add("ink", "tool x y text", tool=("text1",))
    add("ink", "tool op points", tool=("selection",), op=("select",))
    add("ink", "tool op", tool=("selection",), op=("copy", "cut", "paste"))
    add("ink", "tool op x y", tool=("selection",), op=("paste",))
    add("ink", "tool op", tool=("bg",), op=("on", "off", "down", "up", "lift"))
    add("ink", "tool op x y", tool=("bg",), op=("move",))
    add("stroke", "tool color width")
    add("append", "points")
    add("fill", "color")
    add("canvas", "op id", op=("create", "select", "clear", "close"))
    add("task_activate task_dismiss task_finish", "task_id")
    return options
