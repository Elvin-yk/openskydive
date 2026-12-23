"""Small offline scene router and evidence operators for unlabelled desktop media.

Every output here is a proposal. A visible change cannot establish user intent.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re

import cv2
import numpy as np

from .clean import detect_canvas_rect
from .config import PipelineConfig
from .labels import primitive_to_action
from .shapes import fit_primitive

CATEGORIES = ("os", "browser", "office", "drawing", "daily")
_HINTS = {
    "drawing": r"krita|gimp|photoshop|inkscape|paint(?:\s*tool\s*sai)?|clip studio|drawing|procreate|绘画|画图|画布|图层",
    "office": (r"office|onlyoffice|libreoffice|soffice|excel|powerpoint|powerpnt|word|winword|wps|calc|impress|"
               r"writer|spreadsheet|pdfedit|data table|google (?:docs|sheets|slides)|办公|表格|演示文稿"),
    "browser": r"browser|chrome|chromium|firefox|edge|msedge|safari|brave|浏览器|地址栏",
    "os": r"os|osworld|explorer|finder|task manager|file manager|file dialog|system settings|control panel|任务管理器|资源管理器|系统设置|控制面板",
    "daily": r"daily|wechat|slack|discord|spotify|telegram|日常|微信|聊天",
}

Box = tuple[int, int, int, int]  # x, y, width, height in analysis pixels
Words = list[tuple[str, Box]]


def hint(text: str) -> str | None:
    normalized = re.sub(r"[_-]", " ", text.casefold())
    if normalized.strip() in ("settings", "files", "设置", "文件管理"):
        return "os"
    if re.search(r"(?:https?://|www\.)\S+", normalized):
        return "browser"
    for category, pattern in _HINTS.items():
        if re.search(r"(?<![a-z])(?:" + pattern + r")(?![a-z])", normalized):
            return category
    return None


class TextReader:
    """Optional local OCR. No downloads or service calls at runtime."""

    def __init__(self, mode: str, device: str = "auto"):
        self.engine = None
        self.mode = mode
        self.requested = device
        self.device = "off" if mode == "off" else "unused"

    def _load(self):
        try:
            from rapidocr_onnxruntime import RapidOCR
            import onnxruntime
        except ModuleNotFoundError as exc:
            if exc.name == "rapidocr_onnxruntime" and self.mode == "auto":
                self.device = "off"
                return
            raise RuntimeError("OCR requires rapidocr-onnxruntime or --ocr off") from exc
        # RapidOCR 1.x targets the first visible device. Never send a job
        # pinned to a different GPU to device zero.
        cuda = (self.requested in ("auto", "cuda", "cuda:0")
                and "CUDAExecutionProvider" in onnxruntime.get_available_providers())
        if cuda:
            try:
                import torch  # Also loads bundled CUDA DLLs on Windows.
                cuda = torch.cuda.is_available()
            except ImportError:
                pass
        self.engine = RapidOCR(intra_op_num_threads=2, inter_op_num_threads=1,
                               det_use_cuda=cuda, rec_use_cuda=cuda)
        self.device = "cpu"
        if cuda:
            sessions = (self.engine.text_det.infer.session, self.engine.text_rec.session.session)
            if all(s.get_providers()[0] == "CUDAExecutionProvider" for s in sessions):
                self.device = "cuda:0"

    def __call__(self, rgb: np.ndarray) -> Words:
        if self.device == "unused":
            self._load()
        if self.engine is None:
            return []
        hits, _ = self.engine(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), use_cls=False)
        return [(s.strip(), cv2.boundingRect(np.asarray(points, dtype=np.float32)))
                for points, s, score in hits or [] if score >= 0.85 and s.strip()]


def controls(rgb: np.ndarray) -> list[Box]:
    """Compact rectangular controls, merging inner and outer border contours."""
    h, w = rgb.shape[:2]
    edges = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 40, 120)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    seen = set()
    boxes = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if not (14 <= bw <= w * .92 and 12 <= bh <= min(120, h * .3)):
            continue
        if cv2.contourArea(contour) < .82 * bw * bh:
            continue
        key = ((2 * x + bw) // 10, (2 * y + bh) // 10)
        if key not in seen:
            boxes.append((x, y, bw, bh))
            seen.add(key)
    return boxes


def classify(rgb: np.ndarray, words: Words, name: str = "", app: str = "") -> tuple[str, str]:
    """Prefer application evidence over name hints and generic layout guesses."""
    h, w = rgb.shape[:2]
    header = [s for s, (_, y, _, _) in words if y < .16 * h]
    title = " ".join(header)
    for value, source in ((app, "application"), (title, "header_text"),
                          (header[0] if header else "", "header_text"), (name, "name")):
        category = hint(value)
        if category:
            return category, source
    boxes = controls(rgb)
    if any(y < h * .14 and bw > w * .48 and 14 <= bh <= h * .11 for _, y, bw, bh in boxes):
        return "browser", "address_bar"
    canvas = detect_canvas_rect(rgb, margin=0)
    if canvas and canvas[0] > .015 and canvas[2] < .985 and canvas[3] - canvas[1] > .35:
        return "drawing", "canvas"
    # Require several aligned rows and columns, not just a busy toolbar.
    xs = {x // 5 for x, _, bw, bh in boxes if bw > 1.5 * bh}
    ys = {y // 5 for _, y, bw, bh in boxes if bw > 1.5 * bh}
    cells = {(x // 5, y // 5) for x, y, bw, bh in boxes if bw > 1.5 * bh}
    if len(xs) >= 3 and len(ys) >= 4 and len(cells) >= .65 * len(xs) * len(ys):
        return "office", "grid"
    if len([1 for _, y, bw, bh in boxes if y > .90 * h and .75 < bw / bh < 1.35]) >= 3:
        return "os", "taskbar"
    return "daily", "fallback"


@dataclass
class Proposal:
    operator: str
    action: dict | None = None
    task: str = ""
    box: Box | None = None


def _center(box: Box) -> tuple[int, int]:
    x, y, w, h = box
    return x + w // 2, y + h // 2


def _contains(box: Box, point: tuple[int, int]) -> bool:
    x, y, w, h = box
    return x <= point[0] < x + w and y <= point[1] < y + h


def _click(operator: str, box: Box, title: str = "") -> Proposal:
    x, y = _center(box)
    return Proposal(operator, {"type": "click", "x": x, "y": y}, title, box)


@lru_cache(maxsize=8)
def _pointer_template(height: int) -> np.ndarray:
    """Render a generic outlined arrow, including subpixel edges at small scales."""
    size = height * 10
    polygon = np.array([[0, 0], [.74, .68], [.446, .7], [.58, .94],
                        [.426, 1], [.27, .75], [0, .94]])
    width = round(.74 * height)
    mask = np.zeros((size, width * 10), np.uint8)
    cv2.fillPoly(mask, [np.rint(polygon * size).astype(np.int32)], 255)
    side = 2 * round(size * .055) + 1
    inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (side, side)),
                      borderType=cv2.BORDER_CONSTANT, borderValue=0)
    shade = 190 - mask.astype(np.float32) * .53 + inner.astype(np.float32) * .78
    small = cv2.resize(np.pad(shade, 10, constant_values=190), (width+2, height+2), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(small, (3, 3), .34)


def pointer(rgb: np.ndarray) -> Box | None:
    """Return a distinct visible white arrow. Similar icons or text can defeat this cue."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    best = .60
    result = None
    for h in (12, 13, 14, 17, 22, 28):
        if h + 2 > min(gray.shape):
            break
        kernel = _pointer_template(h)
        scores = cv2.matchTemplate(gray, kernel, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (x, y) = cv2.minMaxLoc(scores)
        if peak <= best:
            continue
        scores[max(0, y-h):y+h, max(0, x-h):x+h] = 0
        patch = gray[y:y + kernel.shape[0], x:x + kernel.shape[1]]
        if peak - scores.max() >= .08 and np.ptp(patch) >= 90:
            best = peak
            result = x + 1, y + 1, kernel.shape[1] - 2, h
    return result


def _text_target(words: Words, boxes: list[Box], task: str) -> Proposal:
    # Prefer an explicit target over incidental mentions such as a window
    # title. Some OCR engines collapse spaces inside a multiword caption.
    command = task.casefold()
    quotes = {re.sub(r"\s+", "", t) for t in re.findall(r"""["'“‘「]([^"'”’」]+)["'”’」]""", command)}
    candidates = []
    for text, box in words:
        term = text.casefold().strip()
        if not term:
            continue
        pattern = r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"
        if re.search(r"(?:\b(?:click(?:ing)?|select|choose|tap|press)\b|(?:^|\bplease |, )open\b|点击|单击|选择|打开)"
                     r"""(?:\s+(?:on|the))*\s*["'“‘「]?""" + pattern, command):
            candidates.append((2, box))
        elif term == command or (re.sub(r"\s+", "", term) in quotes and
                                 re.search(r"\b(?:switch to|change|select|toggle|turn on|turn off)\b|切换|更改|开关", command)):
            candidates.append((1, box))
        elif re.search(r"(?:\bchange\s+(?:the\s+)?|更改)" + pattern + r"(?:\s+to\b|为)", command):
            candidates.append((0, box))
    if not candidates:
        return Proposal("no_text_match")
    best = max(score for score, _ in candidates)
    matches = [b for score, b in candidates if score == best]
    if len(matches) != 1:
        return Proposal("ambiguous_text")
    box = matches[0]
    toggle = re.search(r"\b(?:toggle|turn on|turn off|checkbox)\b|开关|复选框", command)
    if toggle or best == 0:
        x, y = _center(box)
        adjacent = [b for b in boxes if b[0] > x and abs(_center(b)[1] - y) < b[3] * .45
                    and (not toggle or b[2] / b[3] <= 2.6)]
        if len(adjacent) != 1:
            return Proposal("ambiguous_control")
        return _click("row_control", adjacent[0], task)
    return _click("text_grounding", box, task)


def ground(rgb: np.ndarray, words: Words, task: str) -> Proposal:
    """A screenshot can support a grounding example, never an observed click."""
    if re.match(r"(?:please\s+)?(?:type|scroll|drag|press|write)\b|(?:请)?(?:输入|滚动|拖动|按下)", task, re.I):
        return Proposal("non_click_instruction")
    arrow = pointer(rgb)
    if arrow:
        x, y, _, _ = arrow
        return Proposal("visible_pointer", {"type": "click", "x": x, "y": y}, task, arrow)
    boxes = controls(rgb)
    if task:
        return _text_target(words, boxes, task)
    # With no instruction, synthesize a *grounding question* only about a
    # uniquely named visible control. Do not infer an action sequence.
    for s, box in words:
        if not 2 <= len(s) <= 32 or sum(s.casefold() == t.casefold() for t, _ in words) != 1:
            continue
        if any(_contains(b, _center(box)) and b[2] <= rgb.shape[1] * .40 for b in boxes):
            return _click("control_grounding", box, f'Click the control labelled "{s}".')
    if len(boxes) == 1 and boxes[0][2] < rgb.shape[1] * .40:
        return _click("box_grounding", boxes[0], "Click the single outlined control.")
    return Proposal("no_unique_control")


class ChangeMask:
    """The same per-channel integer test on CPU or an explicitly selected CUDA device."""

    def __init__(self, device: str):
        self.device = "cpu"
        if device == "cpu":
            return
        try:
            import torch
        except ImportError:
            if device == "auto":
                return
            raise RuntimeError("CUDA requires PyTorch")
        if not torch.cuda.is_available():
            if device == "auto":
                return
            raise RuntimeError("CUDA is unavailable. Select --device cpu or auto.")
        if device == "auto":
            device = "cuda"
        self.torch = torch
        self.device = str(torch.empty(0, device=device).device)

    def __call__(self, before: np.ndarray, after: np.ndarray, check: np.ndarray) -> np.ndarray:
        # A change must still be visible in a later sample. Both crops and
        # decisions use the pre-change image's original coordinate system.
        if self.device == "cpu":
            def changed(a, b):
                r, g, blue = cv2.split(cv2.absdiff(a, b))
                return cv2.max(cv2.max(r, g), blue) >= 32
            return (changed(before, after) & changed(before, check)).astype(np.uint8)
        torch = self.torch
        frames = torch.as_tensor(np.stack([before, after, check]), device=self.device)
        delta = frames[1:].to(torch.int16) - frames[0]
        return (delta.abs().amax(dim=3) >= 32).all(dim=0).byte().cpu().numpy()


def _scroll(before: np.ndarray, after: np.ndarray, check: np.ndarray) -> Proposal:
    """Measure viewport translation, verifying the overlapping content twice."""
    h, w = before.shape[:2]
    body = np.s_[h // 6:h * 9 // 10, w // 10:w * 9 // 10]
    a, b, c = [cv2.cvtColor(frame[body], cv2.COLOR_RGB2GRAY).astype(np.float32)
               for frame in (before, after, check)]
    (dx, dy), response = cv2.phaseCorrelate(a, b)
    if response < .35 or abs(dx) > 2 or not 6 <= abs(dy) < .45 * a.shape[0]:
        return Proposal("unverified_motion")
    shift = int(round(dy))
    src, dest = (slice(-shift, None), slice(None, shift)) if shift < 0 else (slice(None, -shift), slice(shift, None))
    reference = a[src]
    initial = np.abs(a[dest] - b[dest]).mean()
    if initial < 3 or any(np.abs(reference - crop[dest]).mean() > .32 * initial for crop in (b, c)):
        return Proposal("unstable_scroll")
    return Proposal("viewport_scroll", {"type": "scroll", "dy": -shift},
                    "Scroll down." if shift < 0 else "Scroll up.")


def _stroke(frames: tuple[np.ndarray, ...], mask: np.ndarray, cfg: PipelineConfig) -> Proposal:
    """Share the pilot's fit, protocol conversion and moving-border check."""
    from .quality import _canvas_path_issue

    h, w = mask.shape
    documents = {
        key: {"document": detect_canvas_rect(rgb, margin=0)}
        for key, rgb in zip(("i_obs", "i_act", "i_next"), frames)
    }
    rect = documents["i_act"]["document"]
    if rect is not None:
        x0, y0, x1, y1 = np.rint(np.array(rect) * [w, h, w, h]).astype(int)
        bounded = np.zeros_like(mask)
        bounded[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
        if mask.sum() > 2 * bounded.sum():
            return Proposal("outside_canvas")
        mask = bounded
    _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    candidates = sorted((i for i in range(1, len(stats)) if stats[i, 4] >= max(8, 80 * (w / 1280)**2)),
                        key=lambda i: stats[i, 4], reverse=True)
    if not candidates or len(candidates) > 1 and stats[candidates[1], 4] >= .35 * stats[candidates[0], 4]:
        return Proposal("ambiguous_stroke")
    i = candidates[0]
    x, y, bw, bh, area = map(int, stats[i])
    if max(bw / w, bh / h) > .55 or area > cfg.max_stroke_area_frac * h * w:
        return Proposal("canvas_motion")
    crop = labels[y:y + bh, x:x + bw] == i
    # Keep the original stroke order heuristics. Use subsequent growth only
    # for fitting, never for the observation given to the policy.
    growth = cv2.absdiff(frames[1][y:y + bh, x:x + bw], frames[2][y:y + bh, x:x + bw])
    points = np.argwhere(growth.max(axis=2) >= 32)[:, ::-1] + [x, y]
    shape = fit_primitive(crop, x, y, cfg, frame_width=w, growth_points=points, allow_shapes=False)
    if not shape or shape.path_length < max(8, cfg.min_stroke_length * w / 1280):
        return Proposal("short_stroke")
    action = primitive_to_action(shape, w, h, cfg=cfg)
    row = {"target": {"action": action}, "meta": {"pixel": shape.pixel_dict()}}
    issue = _canvas_path_issue(row, documents, (w, h), {})
    if issue:
        return Proposal(issue)
    return Proposal("persistent_ink", action, "Continue the current stroke on the canvas.", (x, y, bw, bh))


def propose_change(
    frames: tuple[np.ndarray, ...], mask: np.ndarray, category: str, cfg: PipelineConfig,
) -> Proposal:
    """Use scene-specific evidence instead of turning a diff centroid into a click."""
    before, after, check = frames
    h, w = mask.shape
    fraction = cv2.countNonZero(mask) / (h * w)
    if fraction < .00004:
        return Proposal("no_persistent_change")
    if category == "drawing":
        if fraction > cfg.max_change_frac:
            return Proposal("canvas_motion")
        return _stroke(frames, mask, cfg)
    if fraction > .045:
        motion = _scroll(before, after, check)
        if motion.action or fraction > .20:
            return motion
    # Cursor motion alone changes a few pixels at the old and new tip.
    # Require an additional, nearby state change outside the arrow footprint.
    if fraction >= .0005:
        arrow = pointer(before)
        if arrow:
            x, y, bw, bh = arrow
            radius = max(32, bh * 3)
            nearby = mask[max(y-radius, 0):y+radius, max(x-radius, 0):x+radius]
            arrow_pixels = mask[max(y-3, 0):y+bh+3, max(x-3, 0):x+bw+3]
            if cv2.countNonZero(nearby) - cv2.countNonZero(arrow_pixels) >= max(128, 2 * bw * bh):
                return Proposal("pointer_and_change", {"type": "click", "x": x, "y": y}, box=arrow)
    if fraction > .045:
        return motion
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    parts = sorted(stats[1:], key=lambda r: r[4], reverse=True)
    x, y, bw, bh, area = map(int, parts[0])
    if len(parts) > 1 and parts[1][4] >= area * .45:
        return Proposal("competing_targets")
    box = (x, y, bw, bh)
    fill = area / (bw * bh)
    if category == "os" and 24 <= bw <= .25 * w and 24 <= bh <= .35 * h and .6 <= bw / bh <= 1.7:
        # File managers often highlight only the background around an icon.
        # Require four changed sides and pre-existing detail in the stable center.
        region = mask[y:y+bh, x:x+bw]
        inner = np.s_[bh//4:3*bh//4, bw//4:3*bw//4]
        sides = (region[2], region[-3], region[:, 2], region[:, -3])
        prior = cv2.cvtColor(before[y:y+bh, x:x+bw], cv2.COLOR_RGB2GRAY)
        if min(edge.mean() for edge in sides) > .75 and region[inner].mean() < .2 and prior[inner].std() > 12:
            return _click("icon_highlight", box)
    if area < 48 or min(bw, bh) < 8 or bw > .40 * w or bh > .27 * h:
        return Proposal("no_local_target")
    if category == "office" and fill < .58:
        # A selection outline must cover all four edges of a cell.
        edges = mask[y:y + bh, x:x + bw]
        if min(edges[0].mean(), edges[-1].mean(), edges[:, 0].mean(), edges[:, -1].mean()) > .65:
            return _click("cell_selection", box)
    if fill < .55:
        return Proposal("irregular_change")
    for b in controls(before):
        if _contains(b, _center(box)) and .5 <= bw * bh / (b[2] * b[3]) <= 1.6:
            return _click("control_state", b)
    if (category == "os" and fill > .75 and max(bw, bh) <= .20 * w
            and cv2.cvtColor(before[y:y+bh, x:x+bw], cv2.COLOR_RGB2GRAY).std() > 8):
        return _click("icon_selection", box)
    if category == "browser" and fill > .70 and bw >= 2 * bh and y >= .12 * h:
        return _click("page_highlight", box)
    return Proposal("no_control_evidence")
