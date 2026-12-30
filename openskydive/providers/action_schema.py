"""Generation constraints for providers that emit JSON or call a desktop tool.

Validation and the field vocabulary belong to actions_v3. Strict structured
output services require every property in a variant to be required.
"""

from __future__ import annotations

from typing import Any

from ..drawing import drawing_point_limit
from ..protocol.actions_v3 import (
    ACTION_FIELDS, ANNOTATION_SHAPES, CANONICAL_ACTION_TYPES, INK_TOOLS,
    MAX_POINTS, MOUSE_BUTTONS, PEN_TOOLS, SCROLL_AXES, TYPE_MODES,
)

SHAPE_GUIDE = (
    'Use type "annotate" with one shape and its fields.\n'
    'circle uses center x,y and radius. arc adds start_degrees and end_degrees clockwise from the right.\n'
    'line and arrow use endpoints x,y and to_x,to_y. rect, highlight, platter and ellipse use opposite '
    'corners x,y and to_x,to_y. For ellipse give its unrotated box (cx-rx,cy-ry) and (cx+rx,cy+ry). '
    'Only ellipse accepts rotation_degrees in [-360,360], clockwise about the center, default 0.\n'
    'polyline uses at least two points for sharp corners. Repeat the first point to close. '
    'label and text use x,y and text. '
    'Use color and positive width for lines. A closed shape can have fill for the interior and stroke for '
    'the outline. These are color fields on the annotation. Use #RRGGBB or #RRGGBBAA for transparency.'
)
INK_GUIDE = (
    SHAPE_GUIDE + '\n'
    'For a smooth freehand stroke through landmarks use {"type":"ink","tool":"pen",'
    '"points":[[x1,y1],[x2,y2],...]} with a short list of ordered integer pairs. '
    'Use the same point format for polyline. Optional color "#RRGGBB" and positive width. '
    'Ink only marks the assistant overlay.'
)
DRAW_TOOL_GUIDE = (
    "Call draw once with actions in paint order. Omit unused fields, nulls, IDs and notes.\n"
    "Use type=annotate with shape and its fields.\n"
    "circle uses center x,y and radius. arc adds start_degrees and end_degrees.\n"
    "ellipse uses center x,y and positive integer radii rx,ry with optional rotation_degrees.\n"
    "line and arrow use endpoints x,y and to_x,to_y. rect, highlight and platter use opposite corners.\n"
    "polyline uses points [[x,y],...]. Repeat the first pair to close. label and text use x,y and text.\n"
    "For smooth curves use type=ink with tool=pen and points [[x,y],...].\n"
    "Use color and width for lines, fill and stroke for solids. Colors are #RRGGBB or #RRGGBBAA.\n"
    "Append type=done to finish. For clarification send only type=ask with text."
)
V3_GUIDE = (
    INK_GUIDE + '\n'
    'Other actions.v3.1 types with their field names follow. Keep the same JSON format.\n'
    'Input supports middle_click(x,y), mouse_down, mouse_up, release, key_down(keys), key_up, move(dx,dy).\n'
    'For stateful ink, stroke(tool,color,width) sets style. ink_down(x,y) starts a stroke, ink_move(x,y) '
    'or append(points) extends it, hold(duration_ms) pauses it and ink_up ends it.\n'
    'Overlay operations include fill(id,color), canvas(op,id) with op create/select/clear/close, canvas_list, clear.\n'
    'Use inspect, review, confirm(x,y,duration_ms) or confirm_cancel to request review. '
    'Session controls include stop, hangup, task_activate(task_id), task_dismiss(task_id), task_finish(task_id). '
    'Only the client can grant permission.'
)


def action_properties(*, frame_size: tuple[int, int] | None = None, drawing_limit: int | None = None) -> dict[str, Any]:
    """Describe v3 fields, limiting drawing turns to the active overlay and current point budget."""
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
    props["rotation_degrees"] = {"type": "number", "minimum": -360, "maximum": 360}
    for name in sorted(set().union(*ACTION_FIELDS.values()) - props.keys()):
        props[name] = {"type": "string"}
    if drawing_limit is not None:
        # The active overlay allows complete pen strokes, text and annotations.
        props["type"]["enum"] = ["annotate", "ink", "ask", "done"]
        props["tool"]["enum"] = [*PEN_TOOLS, "text1"]
        props["points"]["maxItems"] = drawing_limit
        keys = (ACTION_FIELDS["annotate"] | ACTION_FIELDS["ink"]) - {"canvas_id", "op"}
        return {key: field for key, field in props.items() if key in keys}
    return props


# Keep the direct tool focused on geometry, captions and paint. Adding an
# optional desktop field must not implicitly add it to the drawing tool.
_DRAW_FIELDS = frozenset({
    "type", "shape", "tool", "x", "y", "to_x", "to_y", "radius", "rotation_degrees",
    "start_degrees", "end_degrees", "points", "text", "size", "color", "width", "fill", "stroke",
})


def unexpected_draw_fields(step: dict[str, Any]) -> set[str]:
    """Check the native call before replacing ellipse radii with protocol corners."""
    allowed = ACTION_FIELDS[step["type"]] & _DRAW_FIELDS
    if step["type"] == "annotate" and step.get("shape") == "ellipse":
        allowed = (allowed - {"to_x", "to_y"}) | {"rx", "ry"}
    return step.keys() - allowed


CHANGE_FIELDS = frozenset({"marks", "color", "fill", "width", "scale", "dx", "dy"})


def draw_tool(
    frame_size: tuple[int, int], *, point_limit: int, action_limit: int, marks: int = 0,
) -> dict[str, Any]:
    """A direct model codec. Radius fields exist only inside this function call.

    With ``marks``, the call changes a finished drawing that has that many of them.
    """
    fields = action_properties(frame_size=frame_size, drawing_limit=point_limit)
    props = {key: spec for key, spec in fields.items() if key in _DRAW_FIELDS}
    for key, extent in zip(("rx", "ry"), frame_size):
        props[key] = {"type": "integer", "minimum": 1, "maximum": (extent - 1) // 2}
    item = {"type": "object", "properties": props, "required": ["type"], "additionalProperties": False}
    actions = {"type": "array", "items": item, "minItems": 1, "maxItems": action_limit}
    if marks:
        numbers = {"type": "array", "minItems": 1, "maxItems": marks,
                   "items": {"type": "integer", "minimum": 1, "maximum": marks}}
        w, h = frame_size
        change = {"type": "object", "required": ["marks"], "additionalProperties": False, "properties": {
            "marks": numbers, "color": props["color"], "fill": props["fill"], "width": props["width"],
            "scale": {"type": "number", "minimum": 0.1, "maximum": 10},
            "dx": {"type": "integer", "minimum": -w, "maximum": w}, "dy": {"type": "integer", "minimum": -h, "maximum": h},
        }}
        return {"type": "function", "function": {
            "name": "draw", "description": "Change the finished drawing. Give at least one of remove, change and actions.",
            "parameters": {"type": "object", "additionalProperties": False, "properties": {
                "remove": numbers, "change": {"type": "array", "items": change, "minItems": 1, "maxItems": marks},
                "actions": actions,
            }},
        }}
    return {"type": "function", "function": {
        "name": "draw", "description": "Paint vector marks on the current overlay in list order.",
        "parameters": {"type": "object", "required": ["actions"], "additionalProperties": False,
                       "properties": {"actions": actions}},
    }}


def structured_action_variants(ctx) -> list[dict[str, Any]]:
    """Offer concise complete forms. The v3 validator checks field combinations."""
    limit = drawing_point_limit(ctx.metadata) if ctx.drawing else None
    fields = action_properties(frame_size=ctx.pixel_frame, drawing_limit=limit)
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
        if "annotate" in kinds and "points" in props:
            props["points"] = {**fields["points"], "minItems": 2, "maxItems": min(64, fields["points"]["maxItems"])}
        options.append({"type": "object", "properties": props, "required": list(props), "additionalProperties": False})

    add("ask done noop", "text")
    add("open_app type", "text")
    add("annotate", "shape x y text", shape=("circle",) if ctx.metadata.get("requires_annotation") else ("circle", "text", "label"))
    if not ctx.metadata.get("requires_annotation"):
        add("annotate", "shape x y to_x to_y text", shape=("arrow", "rect", "highlight", "line", "platter"))
        add("annotate", "shape x y radius", shape=("circle",))
        add("annotate", "shape x y to_x to_y", shape=("ellipse", "line", "rect"))
        add("annotate", "shape x y to_x to_y rotation_degrees", shape=("ellipse",))
        add("annotate", "shape points", shape=("polyline",))
        add("annotate", "shape x y radius start_degrees end_degrees", shape=("arc",))
        if ctx.drawing:
            for geometry, shapes in (
                ("x y radius", ("circle",)),
                ("x y to_x to_y", ("rect", "ellipse")),
                ("x y to_x to_y rotation_degrees", ("ellipse",)),
                ("points", ("polyline",)),
            ):
                for style in ("color width", "fill", "fill stroke width"):
                    add("annotate", f"shape {geometry} {style}", shape=shapes)
            add("annotate", "shape x y to_x to_y color width", shape=("line", "arrow"))
            add("annotate", "shape x y radius start_degrees end_degrees color width", shape=("arc",))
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
    path_tools = PEN_TOOLS if ctx.drawing else (*PEN_TOOLS, "eraser")
    add("ink", "tool points", tool=path_tools)
    add("ink", "tool points color", tool=PEN_TOOLS)
    add("ink", "tool points width", tool=path_tools)
    add("ink", "tool points color width", tool=PEN_TOOLS)
    add("ink", "tool x y text", tool=("text1",))
    if ctx.drawing:
        return options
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
