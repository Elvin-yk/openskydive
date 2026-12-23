"""Small offline scene router and evidence operators for unlabelled desktop media.

Every output here is a proposal. A visible change cannot establish user intent.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import re
from typing import Iterator

import cv2
import numpy as np

from . import CATEGORIES
from .clean import detect_canvas_rect
from .config import PipelineConfig
from .desktop_media import Frame
from .labels import primitive_to_action
from .shapes import fit_primitive

_HINTS = {
    "drawing": (r"krita|gimp|photoshop|inkscape|paint(?:\s*tool\s*sai)?|clip studio|drawing|procreate|"
                r"photo\s*editor|绘画|画图|画布|图层|图像编辑器"),
    "office": (r"office|onlyoffice|libreoffice|soffice|excel|powerpoint|powerpnt|word|winword|wps|calc|impress|"
               r"writer|spreadsheet|pdfedit|data table|google (?:docs|sheets|slides)|办公|表格|演示文稿"),
    "browser": r"(?:web\s*)?browser|chrome|chromium|firefox|edge|msedge|safari|brave|浏览器|地址栏",
    "os": (r"os|osworld|(?:file )?explorer|finder|task manager|file manager|file dialog|system settings|control panel|"
           r"windows terminal|powershell|任务管理器|(?:文件)?资源管理器|系统设置|控制面板|文件对话框"),
    "daily": (r"daily|wechat|slack|discord|spotify|telegram|kdevelop|visual studio(?: code)?|vs\s*code|"
              r"code\s*editor|pycharm|intellij(?: idea)?|sublime text|notepad|日常|微信|聊天|代码编辑器"),
}
_APP_TITLES = {
    "os": {"settings", "files", "terminal", "command prompt", "设置", "文件管理", "终端"},
    "daily": {"mail", "calendar", "maps", "media player", "setup wizard", "邮件", "日历", "地图", "媒体播放器"},
}

Box = tuple[int, int, int, int]  # x, y, width, height in analysis pixels
Words = list[tuple[str, Box]]


def hint(text: str) -> str | None:
    normalized = re.sub(r"[\s_-]+", " ", text.casefold()).strip()
    for category, titles in _APP_TITLES.items():
        if normalized in titles:
            return category
    if re.search(r"(?:https?://|www\.)\S+", normalized):
        return "browser"
    for category, pattern in _HINTS.items():
        if re.search(r"(?<![a-z])(?:" + pattern + r")(?![a-z])", normalized):
            return category
    return None


def _task_app(instruction: str) -> str | None:
    """Read an explicit app context, never search the entire task for app names."""
    text = re.sub(r"""["“‘「][^"”’」]*["”’」]|'[^']*'""", " ", instruction.casefold())
    contexts = re.findall(
        r"\b(?:in|on|using|within)\s+(?:(?:this|the|my)\s+)?([a-z0-9.+ -]{1,48}?)"
        r"(?=\s+(?:app(?:lication)?|window)\b|[,.:;!?]|$)|在\s*([^，。！？\s]{1,24}?)\s*(?:中|里|上|内)",
        text,
    )
    found = set()
    for english, chinese in contexts:
        value = (english or chinese).strip()
        value = re.sub(r"^(?:microsoft|windows) ", "", value).replace("google chrome", "chrome")
        for category, pattern in _HINTS.items():
            if value in _APP_TITLES.get(category, ()) or re.fullmatch(pattern, value):
                found.add(category)
    return found.pop() if len(found) == 1 else None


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


def classify(
    rgb: np.ndarray, words: Words, name: str = "", app: str = "", instruction: str = "",
) -> tuple[str, str]:
    """Prefer application evidence over name hints and generic layout guesses."""
    h, w = rgb.shape[:2]
    header = [s for s, (_, y, _, _) in words if y < .16 * h]
    title = " ".join(header)
    if category := hint(app):
        return category, "application"
    if header:
        if category := hint(header[0]):
            return category, "header_text"
        if _compact(header[0]).rstrip("….") in {"openfile", "savefile", "saveas", "打开文件", "另存为"} and re.search(
            r"\b(?:places|documents|downloads|desktop|this pc)\b|文档|下载|桌面|此电脑", title, re.I
        ):
            return "os", "file_dialog"
    if category := _task_app(instruction):
        return category, "instruction_app"
    # An IDE's embedded Explorer and Terminal describe panels, not windows.
    if (re.search(r"\b(?:run|build)\b", title, re.I) and
            re.search(r"\b(?:terminal|debug|explorer)\b", title, re.I) and
            re.search(r"\b(?:save|project|execute)\b", title, re.I)):
        return "daily", "editor_toolbar"
    if category := hint(title):
        return category, "header_text"
    if category := hint(name):
        return category, "name"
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
    can_request_label: bool = False


def _center(box: Box) -> tuple[int, int]:
    x, y, w, h = box
    return x + w // 2, y + h // 2


def _contains(box: Box, point: tuple[int, int]) -> bool:
    x, y, w, h = box
    return x <= point[0] < x + w and y <= point[1] < y + h


def _click(operator: str, box: Box, title: str = "") -> Proposal:
    x, y = _center(box)
    return Proposal(operator, {"type": "click", "x": x, "y": y}, title, box)


@lru_cache(maxsize=64)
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


def _arrow(gray: np.ndarray, fg: np.ndarray, x: int, y: int) -> Box | None:
    """Verify a tapered, bright component against a local dark-outlined arrow."""
    h, w = fg.shape
    end = round(.76 * h)
    if fg[:end, 0].mean() < .85 or fg[0].sum() > max(2, w // 3):
        return None
    base = int(np.argmax(fg[:, -1])) + 1
    if not .45 * h <= base <= .86 * h or gray[y:y+end, x-2:x].min(1).mean() > 143:
        return None
    wedge = np.arange(w) < (np.arange(base)[:, None] + 1) * w / base
    if np.mean(wedge != fg[:base]) > .20 or fg[-1].mean() > .65:
        return None
    # The white interior can exclude the stem after compression. Search only
    # the nearby pixels for the actual hotspot and full outline.
    best, box = .50, None
    for height in range(round(h * 1.15), round(h * 1.95) + 1):
        kernel = _pointer_template(height)
        left = max(x - 2 - round(.13 * height), 0)
        top = max(y - 3 - round(.2 * height), 0)
        kh, kw = kernel.shape
        patch = gray[top:top+kh+5, left:left+kw+4]
        if patch.shape[0] < kh or patch.shape[1] < kw:
            continue
        scores = cv2.matchTemplate(patch.astype(np.float32), kernel, cv2.TM_CCOEFF_NORMED)
        _, peak, _, (u, v) = cv2.minMaxLoc(scores)
        if peak > best:
            best, box = peak, (left + u + 1, top + v + 1, kw - 2, kh - 2)
    return box


def _hand(gray: np.ndarray, fg: np.ndarray, x: int, y: int) -> Box | None:
    """A raised index finger, separated fingertips and a filled palm."""
    h, w = fg.shape
    tip = int(fg[0].argmax())
    if w < 10 or h < 13 or not .13 * w <= tip <= .45 * w:
        return None
    if fg[0].sum() > .24 * w or fg[:h//5].mean() > .28 or fg[h//2:3*h//4].mean() < .72:
        return None
    if fg[:3*h//4, tip].mean() < .90 or gray[y:y+h//4, x+tip-1].mean() > 180:
        return None
    if np.count_nonzero(np.diff(fg[h//4:h//2], axis=1), axis=1).max() < 4:
        return None
    return x + tip, y - 1, w, h


def _pointer_candidates(gray: np.ndarray, threshold: int) -> Iterator[Box]:
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.compare(gray, threshold, cv2.CMP_GT), connectivity=4)
    widths, heights, areas = stats[1:, 2:].T
    fill = areas / (widths * heights)
    plausible = ((widths >= 5) & (widths <= 36) & (heights >= 6) & (heights <= 55) &
                 (widths <= heights * .95) & (widths >= heights * .44) & (fill > .27) & (fill < .74))
    for i in np.flatnonzero(plausible) + 1:
        x, y, w, h = map(int, stats[i, :4])
        if x < 2 or y < 2 or x+w >= gray.shape[1]-1 or y+h >= gray.shape[0]-1:
            continue
        fg = labels[y:y+h, x:x+w] == i
        candidate = (_arrow if fg[0, 0] else _hand)(gray, fg, x, y)
        if candidate is not None:
            yield candidate


def pointer(rgb: np.ndarray) -> Box | None:
    """Find a single arrow or link hand. The first two values are its hotspot."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    # Light and dark cursor themes share the same geometry. A second pass
    # allows some brightness loss on compressed recordings.
    polarities = (gray, cv2.bitwise_not(gray))
    for level in (225, 210):
        hits = (b for g in polarities for b in _pointer_candidates(g, level))
        first = next(hits, None)
        if first is not None:
            return first if next(hits, None) is None else None
    return None


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text.casefold())


def _row_target(words: Words, command: str, task: str) -> Proposal | None:
    """Resolve repeated buttons only when the named row and the button are unique."""
    quoted = r"""["'“‘「]([^"'”’」]+)["'”’」]"""
    match = re.search(r"\b(?:click|select|choose|tap)(?: on)?(?: the)?\s*" + quoted +
                      r"\s+(?:button\s+)?(?:on|in|for) (?:the )?row (?:for|with|containing) " + quoted, command)
    if match:
        label, anchor = match.groups()
    else:
        match = re.search(quoted + r"(?:所在|这一|这)?行(?:的|中)?\s*" + quoted, command)
        if not match or not re.search(r"点击|单击|选择|双击|右键", command):
            return None
        anchor, label = match.groups()
    rows = [b for s, b in words if _compact(s) == _compact(anchor)]
    if len(rows) == 1 and _compact(anchor) != _compact(label):
        y = _center(rows[0])[1]
        buttons = [b for s, b in words if _compact(s) == _compact(label) and
                   abs(_center(b)[1] - y) <= .6 * min(rows[0][3], b[3])]
        if len(buttons) == 1:
            return _click("row_target", buttons[0], task)
    return Proposal("ambiguous_row")


def _text_target(rgb: np.ndarray, words: Words, task: str, command: str) -> Proposal:
    # Prefer an explicit target over incidental mentions such as a window
    # title. Some OCR engines collapse spaces inside a multiword caption.
    command = re.sub(r"双击|右键(?:单击|点击)?|悬停在?", "点击", command)
    command = re.sub(r"\b(?:hover(?: over)?|(?:double|right)[ -]?click)\b", "click", command)
    if proposal := _row_target(words, command, task):
        return proposal
    quotes = {_compact(t) for t in re.findall(r"""["'“‘「]([^"'”’」]+)["'”’」]""", command)}
    candidates = []
    first, *later = re.split(r"\s+(?:and(?: then)?|then)\s+|(?:然后|接着|再)点击", command, maxsplit=1)
    check = re.match(r"(?:accept|check|tick)\s+|勾选|同意", first)
    if check:
        # A left-hand checkbox must be visible, not merely a later Next button.
        label = _compact(first[check.end():]).strip(' "\'“”‘’「」。.')
        verb = _compact(check.group())
        matches = [b for s, b in words if _compact(s) in (label, verb + label, "i" + verb + label)]
        if len(matches) == 1:
            x, y, _, h = matches[0]
            squares = [b for b in controls(rgb) if .75 < b[2] / b[3] < 1.3
                       and 0 <= x - b[0] - b[2] <= h and abs(_center(b)[1] - y - h/2) < h/2]
            if len(squares) == 1:
                return _click("row_control", squares[0], task)
        return Proposal("ambiguous_control")
    if later and re.match(r"(?:select|choose|click|open)\b|选择|打开|点击", first):
        return Proposal("multiple_steps")
    for text, box in words:
        term = text.casefold().strip()
        if not term or (term not in command and _compact(term) not in quotes):
            continue
        pattern = r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])"
        if re.search(r"(?:\b(?:click(?:ing)?|select|choose|tap|press)\b|(?:^|\bplease |, )open\b|点击|单击|选择|打开)"
                     r"""(?:\s+(?:on|the))*\s*["'“‘「]?""" + pattern, command):
            candidates.append((2, box))
        elif term == command or (_compact(term) in quotes and
                                 re.search(r"\b(?:switch to|change|select|toggle|turn on|turn off|sort\b.*?by)\b"
                                           r"|切换|更改|开关|排序", command)):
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
        y = _center(box)[1]
        adjacent = [b for b in controls(rgb) if abs(_center(b)[1] - y) < b[3] * .45
                    and (b[0] >= box[0] + box[2] or (toggle and 0 <= box[0]-b[0]-b[2] <= 2*b[3]))
                    and (not toggle or .6 <= b[2] / b[3] <= 2.6)]
        if len(adjacent) != 1:
            return Proposal("ambiguous_control")
        return _click("row_control", adjacent[0], task)
    return _click("text_grounding", box, task)


def _completion_notice(words: Words, task: str, height: int) -> bool:
    """A related status message can indicate an after-state. Never label it 'done'."""
    command = _compact(task)
    for text, (_, y, _, _) in words:
        if y < .65 * height:
            continue
        status = _compact(text)
        for verb in ("open", "sort", "save", "export", "load", "change", "finish", "select", "apply"):
            past = "applied" if verb == "apply" else verb.removesuffix("e") + "ed"
            if verb in command and (status.startswith(past) or status.endswith(past)):
                return True
        if any(v in command and ("已" + v in status or v + "成功" in status)
               for v in ("打开", "排序", "保存", "导出", "加载", "修改", "选择", "应用")):
            return True
    return False


def ground(rgb: np.ndarray, words: Words, task: str) -> Proposal:
    """A screenshot can support a grounding example, never an observed click."""
    command = re.sub(r"^(?:(?:in|on|using|within)\b[^,，]{1,60}[,，]\s*|在[^，。]{1,24}?(?:中|里|内)[,，]?\s*)?"
                     r"(?:please\s+|请)?", "", task.strip().casefold()).strip()
    if re.match(r"(?:type|scroll|drag|press|write|wait|do not|don't)\b|输入|滚动|拖动|按下|不要|等待", command):
        return Proposal("non_click_instruction")
    if task and _completion_notice(words, task, rgb.shape[0]):
        return Proposal("possible_after_state")
    # A pointer alone does not identify a button or a click count. Require an
    # explicit instruction for anything other than a default grounding point.
    gesture = "click"
    for pattern, kind in ((r"^(?:right[ -]?click\b|(?:用鼠标)?右键)", "right_click"),
                          (r"^(?:double[ -]?click\b|双击)", "double_click"),
                          (r"^(?:hover\b|悬停)", "move")):
        if re.search(pattern, command):
            gesture = kind
            break
    if gesture != "click" and re.search(r"\b(?:and|then)\s+(?:click|select|open|choose)\b|然后|再点击", command):
        return Proposal("multiple_steps")
    proposal = _text_target(rgb, words, task, command) if task else Proposal("no_unique_control")
    if proposal.action:
        proposal.action["type"] = gesture
        return proposal
    if proposal.operator not in ("ambiguous_row", "ambiguous_control") and (arrow := pointer(rgb)):
        x, y, _, _ = arrow
        return Proposal("visible_pointer", {"type": gesture, "x": x, "y": y}, task, arrow)
    if task:
        return proposal
    boxes = controls(rgb)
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
        self._overlap = None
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

    def __call__(
        self, before: np.ndarray, after: np.ndarray, check: np.ndarray, *, reuse: bool = False,
    ) -> np.ndarray:
        # A change must still be visible in a later sample. Both crops and
        # decisions use the pre-change image's original coordinate system.
        if self.device == "cpu":
            def unchanged(frame):
                return cv2.inRange(cv2.absdiff(before, frame), (0, 0, 0), (31, 31, 31))
            return (cv2.bitwise_or(unchanged(after), unchanged(check)) == 0).astype(np.uint8)
        torch = self.torch

        def upload(frame):
            # Transfer bytes, widen on the GPU before subtraction.
            return torch.as_tensor(frame, device=self.device).to(torch.int16)

        # Only the decoder's rolling windows promise immutable frame objects.
        # Retain their identities so a seek or a new file cannot reuse stale pixels.
        previous, self._overlap = self._overlap, None
        if reuse and previous and before is previous[0] and after is previous[1]:
            first, second = previous[2:]
        else:
            first, second = upload(before), upload(after)
        third = upload(check)
        if reuse:
            self._overlap = after, check, second, third

        def changed(frame):
            return (frame - first).abs().amax(dim=2) >= 32
        return (changed(second) & changed(third)).byte().cpu().numpy()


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


def _stroke(frames: tuple[Frame, ...], mask: np.ndarray, cfg: PipelineConfig) -> Proposal:
    """Share the pilot's fit, protocol conversion and moving-border check."""
    from .quality import _canvas_path_issue

    h, w = mask.shape
    documents = {
        key: {"document": frame.document}
        for key, frame in zip(("i_obs", "i_act", "i_next"), frames)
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
    growth = cv2.absdiff(frames[1].rgb[y:y + bh, x:x + bw], frames[2].rgb[y:y + bh, x:x + bw])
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
    frames: tuple[Frame | np.ndarray, ...], mask: np.ndarray, category: str, cfg: PipelineConfig,
) -> Proposal:
    """Use scene-specific evidence instead of turning a diff centroid into a click."""
    h, w = mask.shape
    fraction = cv2.countNonZero(mask) / (h * w)
    if fraction < .00004:
        return Proposal("no_persistent_change")
    if category == "drawing":
        if fraction > cfg.max_change_frac:
            return Proposal("canvas_motion")
        return _stroke(tuple(f if isinstance(f, Frame) else Frame(f) for f in frames), mask, cfg)
    before, after, check = (f.rgb if isinstance(f, Frame) else f for f in frames)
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
    # A visible component can warrant manual inspection without implying a click.
    visible = area >= 48 and min(bw, bh) >= 8
    if len(parts) > 1 and parts[1][4] >= area * .45:
        return Proposal("competing_targets", can_request_label=visible)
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
    if not visible or bw > .40 * w or bh > .27 * h:
        return Proposal("no_local_target", can_request_label=visible)
    if category == "office" and fill < .58:
        # A selection outline must cover all four edges of a cell.
        edges = mask[y:y + bh, x:x + bw]
        if min(edges[0].mean(), edges[-1].mean(), edges[:, 0].mean(), edges[:, -1].mean()) > .65:
            return _click("cell_selection", box)
    if fill < .55:
        return Proposal("irregular_change", can_request_label=True)
    for b in controls(before):
        if _contains(b, _center(box)) and .5 <= bw * bh / (b[2] * b[3]) <= 1.6:
            return _click("control_state", b)
    if (category == "os" and fill > .75 and max(bw, bh) <= .20 * w
            and cv2.cvtColor(before[y:y+bh, x:x+bw], cv2.COLOR_RGB2GRAY).std() > 8):
        return _click("icon_selection", box)
    if category == "browser" and fill > .70 and bw >= 2 * bh and y >= .12 * h:
        return _click("page_highlight", box)
    return Proposal("no_control_evidence", can_request_label=True)
