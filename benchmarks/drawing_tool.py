"""One-shot DeepSeek Flash drawing experiment on a synthetic 1080p screen (E1).

Compare --format tool and --format compact with the same --prompt and tasks.
The tool-center variant uses center and radii for ellipses only at the tool
boundary. Try python -m benchmarks.drawing_tool --live --format tool-center
--prompt connected --thinking for the higher-latency layout experiment.

Each task costs one request. Optional positional tasks replace the defaults.
No desktop, controller, task routing, retries, deduplication or visual repairs.
Inspect each PNG alongside the corresponding JSON. Partial renders preserve
valid marks for diagnosis. Neither format_ok nor fits_batch judges the image.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
from PIL import Image

from openskydive.actions import Action
from openskydive.backends.overlay_engine import OverlayEngine
from openskydive.compact_v2 import parse_compact_commands_v2
from openskydive.config import load_settings
from openskydive.protocol.client_v2 import MAX_ACTIONS_LIMIT
from openskydive.providers.action_schema import action_properties
from openskydive.providers.base import ProviderError, image_data_url
from openskydive.providers.catalog import is_official_flash
from openskydive.providers.desktop_stream import load_desktop_json, validate_desktop_step
from openskydive.providers.openai_compat import _chat_url


SIZE = (1920, 1080)
TASKS = ("在屏幕上画一个圆", "在屏幕上画一朵花", "在屏幕上画一辆自行车", "在屏幕上画一个人")
SHAPES = ("circle", "ellipse", "line", "rect", "arc", "polyline", "arrow")
FIELDS = ("type", "shape", "tool", "x", "y", "to_x", "to_y", "radius", "points",
          "rotation_degrees", "start_degrees", "end_degrees", "color", "width", "fill", "stroke")
MODES = ("tool", "compact", "tool-center")
BASE = """Draw the user's request on the pictured screen overlay in one response, in paint order.
The screen is 1920 by 1080 pixels. Origin is top left. X increases right, Y down.
Use integer coordinates and radii. Colors are #RRGGBB. Angles are clockwise degrees from the right.
Use only drawing marks. No words, captions, code fences or explanations."""
TOOL = """Call draw once. Put all marks in actions.
For type=annotate choose shape. circle uses center x,y and radius. arc also needs start_degrees and end_degrees.
line and arrow use x,y to to_x,to_y. {boxes}
Only ellipse accepts rotation_degrees about its center. polyline uses points [[x,y],...] for straight segments.
For a smooth path use type=ink, tool=pen and points [[x,y],...].
Optional color and width set the line. For a solid shape use fill for its interior and stroke for its border."""
COMPACT = """Write plain commands, one mark per line. Use these signatures with numeric values.
circle CX CY R
arc CX CY R START END
line X1 Y1 X2 Y2
annotate arrow X1 Y1 X2 Y2
box X1 Y1 X2 Y2
ellipse X1 Y1 X2 Y2
polyline X1,Y1 X2,Y2 ... for straight segments
pen X1,Y1 X2,Y2 ... for a smooth path
For box and ellipse use opposite corners. Only ellipse accepts rotation_degrees=N about its center.
Append optional color=#RRGGBB width=N for a line. For solid shapes use fill=#RRGGBB stroke=#RRGGBB.
Use bare options with no brackets."""
LAYOUT = """Aim for a recognizable sketch at thumbnail size. Pick the few essential parts and their connections.
For a free sketch, plan the whole silhouette around the screen center with clear space on every side.
For a specified position or visible target, follow that location and leave the target readable.
Reuse exact coordinates where parts meet. Give separate parts distinct positions. Rotating a shape only
turns it around its own center, without moving it. Keep detail inside the intended outline.
Use simple strokes of width 4 to 10. Paint solid areas before fine details. Omit decoration."""
SYNTAX = {
    "tool": """For open strokes and ink use only color and width for style. For a closed solid shape put
fill, stroke and width on that same mark. Use only fields belonging to the chosen primitive.""",
    "compact": """Only pen and polyline take comma pairs. For every other command separate all numbers
with spaces, with no commas. Use color and width for open strokes, never stroke on pen.
For solid shapes put fill, stroke and width on the same line. No other options.""",
}
CONCISE = f"""Make a clear diagram in at most {MAX_ACTIONS_LIMIT} marks. A simple request may need only one.
Show the defining outline and connections, then stop. Combine connected straight segments into one polyline.
Join parts at the same point. Extend connecting lines into the parts they join. Draw each part once.
Center a free sketch with ample margins. For a specific target, follow its position and keep it readable."""
CONNECTED = """Draw a clear simple icon. For a free sketch center the whole object with margins.
For a specified target use its true position and keep it readable.
Start with the main form. Build outward from it. For a connected object, each new part must visibly touch
an existing part. Start a connector at the exact center of the part it joins, well inside the outline.
Reuse that coordinate. Place smaller attachments overlapping their supports. Paint details last.
Prefer a single polyline for joined segments. Use just enough marks to recognize the subject, then stop."""
PROMPTS = {"baseline": "", "tuned": LAYOUT, "concise": CONCISE, "connected": CONNECTED}


def draw_tool(*, center: bool) -> dict:
    fields = action_properties(frame_size=SIZE, drawing_limit=64)
    props = {name: fields[name] for name in FIELDS}
    props["type"]["enum"] = ["annotate", "ink"]
    props["shape"]["enum"] = list(SHAPES)
    props["tool"]["enum"] = ["pen"]
    if center:
        for name in ("rx", "ry"):
            props[name] = {"type": "integer", "minimum": 1, "description": "Ellipse radius in pixels"}
    mark = {"type": "object", "properties": props, "required": ["type"], "additionalProperties": False}
    return {"type": "function", "function": {
        "name": "draw", "description": "Paint vector marks on the overlay in list order.",
        "parameters": {"type": "object", "required": ["actions"], "additionalProperties": False,
                       "properties": {"actions": {"type": "array", "minItems": 1, "items": mark}}},
    }}


def request(model: str, task: str, mode: str, prompt_name: str, *, thinking: bool = False) -> dict:
    center = mode == "tool-center"
    boxes = ("rect uses opposite corners x,y and to_x,to_y. "
             "ellipse uses center x,y and horizontal and vertical radii rx,ry."
             if center else "rect and ellipse use opposite corners x,y and to_x,to_y.")
    codec = "compact" if mode == "compact" else "tool"
    prompt = BASE + "\n" + (COMPACT if codec == "compact" else TOOL.format(boxes=boxes))
    if PROMPTS[prompt_name]:
        prompt += "\n" + PROMPTS[prompt_name] + "\n" + SYNTAX[codec]
    image = image_data_url(Image.new("RGB", SIZE, "white"), max_width=SIZE[0])
    payload = {
        "model": model, "temperature": 0.1, "thinking": {"type": "disabled"}, "max_tokens": 4096,
        "stream": False, "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": [{"type": "text", "text": task},
                                         {"type": "image_url", "image_url": {"url": image}}]},
        ],
    }
    if codec == "tool":
        payload["tools"] = [draw_tool(center=center)]
    if thinking:
        payload.update(thinking={"type": "enabled"}, reasoning_effort="low")
    return payload


def ellipse_corners(mark: dict) -> dict:
    """Map the experimental center/radii tool to exact v3 pixel corners without fitting or clipping."""
    if "to_x" in mark or "to_y" in mark:
        raise ValueError("center-based ellipse does not take corners")
    out = mark.copy()
    x, y = out.get("x"), out.get("y")
    rx, ry = out.pop("rx", None), out.pop("ry", None)
    if any(type(v) is not int for v in (x, y, rx, ry)) or rx <= 0 or ry <= 0:
        raise ValueError("ellipse needs integer x,y and positive integer rx,ry")
    out.update(x=x - rx, y=y - ry, to_x=x + rx, to_y=y + ry)
    return out


def marks(message: dict, mode: str, errors: list[str]):
    """Keep per-mark evidence even when the full answer fails the requested format."""
    calls = message.get("tool_calls") or []
    content = message.get("content") or ""
    if not isinstance(content, str) or not isinstance(calls, list):
        errors.append("Malformed assistant message")
        return
    text = content.strip()
    if mode == "compact":
        if calls or not text:
            errors.append("Expected nonempty command lines without tool calls")
        for line_no, line in enumerate(text.splitlines(), 1):
            if line.strip():
                try:
                    action, = parse_compact_commands_v2(line, width=None, height=None)
                    yield f"line {line_no}", action.to_dict()
                except (ValueError, OverflowError) as exc:
                    errors.append(f"line {line_no}: {exc}")
        return
    if text or len(calls) != 1:
        errors.append("Expected one draw call without prose")
    for index, call in enumerate(calls, 1):
        function = call.get("function") if isinstance(call, dict) else None
        if not isinstance(function, dict) or function.get("name") != "draw" or call.get("type") != "function":
            errors.append(f"call {index}: expected draw")
            continue
        try:
            args = load_desktop_json(function["arguments"])
            if set(args) != {"actions"} or not isinstance(args["actions"], list) or not args["actions"]:
                raise ValueError("expected nonempty actions array")
        except (KeyError, ValueError, ProviderError, TypeError) as exc:
            errors.append(f"call {index}: {exc}")
            continue
        for n, mark in enumerate(args["actions"], 1):
            yield f"call {index} mark {n}", mark


def render(message: dict, mode: str) -> tuple[Image.Image, dict]:
    errors, actions = [], []
    overlay = OverlayEngine(SIZE)
    overlay.begin_drawing()
    try:
        for where, mark in marks(message, mode, errors):
            try:
                if mode == "tool-center" and isinstance(mark, dict) and mark.get("shape") == "ellipse":
                    mark = ellipse_corners(mark)
                if not isinstance(mark, dict):
                    raise ValueError("expected mark object")
                if extra := mark.keys() - FIELDS:
                    raise ValueError(f"unexpected fields {sorted(extra)}")
                if not ((mark.get("type") == "annotate" and mark.get("shape") in SHAPES)
                        or (mark.get("type") == "ink" and mark.get("tool") == "pen")):
                    raise ValueError("expected a drawing primitive")
                action = validate_desktop_step(mark, vision_only=True, frame_size=SIZE)
                outcome = overlay.apply(Action(**action))
                if not outcome.ok:
                    raise ValueError(outcome.detail)
                actions.append(action)
            except (TypeError, ValueError, ProviderError, OverflowError) as exc:
                errors.append(f"{where}: {exc}")
        frame = overlay.drawing_frame(Image.new("RGB", SIZE, "white"))
        return frame, {"actions": actions, "errors": errors, "style": overlay.render_style}
    finally:
        overlay.close()


def evaluate(choice: dict, mode: str) -> tuple[Image.Image, dict]:
    """Measure the returned call separately from the desktop batch budget."""
    message = {k: choice["message"].get(k) for k in ("content", "tool_calls")}
    frame, report = render(message, mode)
    count = len(report["actions"])
    finish = choice["finish_reason"]
    if finish != ("stop" if mode == "compact" else "tool_calls"):
        report["errors"].append(f"Unexpected finish reason {finish}")
    ok = count > 0 and not report["errors"]
    report.update(format_ok=ok, fits_batch=ok and count <= MAX_ACTIONS_LIMIT, finish=finish, message=message)
    return frame, report


async def run(args: argparse.Namespace) -> None:
    settings = load_settings()
    url, model = settings.effective_base_url, settings.effective_model
    if not is_official_flash(url, model) or not settings.effective_api_key:
        raise SystemExit("The selected connection must be official DeepSeek Flash with a configured key.")
    headers = {"Authorization": f"Bearer {settings.effective_api_key}"}
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    folder = args.out / f"{stamp}-{args.format}-{args.prompt}"
    if args.thinking:
        folder = folder.with_name(folder.name + "-low")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    timeout = aiohttp.ClientTimeout(total=100, sock_connect=10)
    async with aiohttp.ClientSession(timeout=timeout, cookie_jar=aiohttp.DummyCookieJar()) as client:
        for n, task in enumerate(args.tasks or TASKS, 1):
            body = request(model, task, args.format, args.prompt, thinking=args.thinking)
            started = time.perf_counter()
            async with client.post(_chat_url(url), json=body, headers=headers, allow_redirects=False) as resp:
                if resp.status != 200:
                    raise SystemExit(f"DeepSeek HTTP {resp.status} on case {n}. No retry.")
                result = await resp.json()
            elapsed = round(1000 * (time.perf_counter() - started))
            frame, report = evaluate(result["choices"][0], args.format)
            report.update(task=task, mode=args.format, variant=args.prompt, model=model, elapsed_ms=elapsed,
                          usage=result.get("usage"),
                          generation={k: body[k] for k in ("thinking", "reasoning_effort", "temperature", "max_tokens")
                                      if k in body},
                          prompt=body["messages"][0]["content"], tools=body.get("tools"))
            frame.save(folder / f"{n:02}.png")
            (folder / f"{n:02}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{n:02} format_ok={report['format_ok']} fits_batch={report['fits_batch']} "
                  f"drawn={len(report['actions'])} errors={len(report['errors'])} "
                  f"finish={report['finish']} ms={elapsed}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True, help="Send paid requests to configured Flash")
    parser.add_argument("--format", choices=MODES, default="tool-center")
    parser.add_argument("--prompt", choices=tuple(PROMPTS), default="connected",
                        help="baseline, extra layout guidance, eight-mark target, or connected parts")
    parser.add_argument("--thinking", action="store_true", help="Enable low reasoning effort for this run only")
    parser.add_argument("--out", type=Path, default=Path(".openskydive/drawing-tool"))
    parser.add_argument("tasks", nargs="*")
    asyncio.run(run(parser.parse_args()))
