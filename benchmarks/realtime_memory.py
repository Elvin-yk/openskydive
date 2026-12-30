"""Small visual history of confirmed pointer inputs for the Tide experiment."""

from collections import deque

from PIL import Image, ImageDraw, ImageFont


_PATCH = (320, 88)
_CLICK_NAMES = {"click": "Click", "double_click": "Double", "right_click": "Right"}


class ClickHistory:
    """Retain local visual evidence, without matching objects or suggesting inputs."""

    def __init__(self, limit):
        self.entries = deque(maxlen=limit)

    def record(self, before, after, receipt, step):
        """Only pair consecutive observations with one delivered click between them."""
        number = receipt.get("step")
        if (receipt.get("ok") is not True or type(number) is not int or number < 1
                or number + 1 != step or before.size != after.size):
            return
        action = receipt.get("action") or {}
        kind = action.get("type")
        x, y = action.get("x"), action.get("y")
        if (kind not in _CLICK_NAMES or type(x) is not int or type(y) is not int
                or not 0 <= x < before.width or not 0 <= y < before.height):
            return
        # Pad with black at edges, keeping the contact centered. No overlays
        # or synthesized pixels on either part of the visible desktop.
        w, h = _PATCH
        box = (x - w//2, y - h//2, x + w//2, y + h//2)
        self.entries.append((number, _CLICK_NAMES[kind], before.crop(box), after.crop(box)))

    def rows(self):
        """Keep recent contacts and sample across the earlier history."""
        n = len(self.entries)
        if n <= 6:
            return tuple(self.entries)
        mid = (n - 4) // 2
        return tuple(self.entries[i] for i in (0, mid, n - 4, n - 3, n - 2, n - 1))

    def render(self):
        rows = self.rows()
        if len(rows) < 2:
            return None
        w, h = _PATCH
        margin, gap, heading = 80, 8, 32
        sheet = Image.new("RGB", (margin + 2*w + 2*gap, heading + (h+gap)*len(rows)), "#222831")
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default(size=17)
        for col, title in enumerate(("Before input", "Next observation")):
            draw.text((margin + col*(w+gap) + w//2, heading//2), title, fill="white", font=font, anchor="mm")
        for i, (number, name, before, after) in enumerate(rows):
            top = heading + i*(h+gap)
            for col, crop in enumerate((before, after)):
                left = margin + col*(w+gap)
                sheet.paste(crop, (left, top))
                # Outside ticks show the center without obscuring the label.
                center = left + w//2
                draw.rectangle((center-2, top-5, center+2, top-1), fill="#ffd460")
                draw.rectangle((center-2, top+h, center+2, top+h+3), fill="#ffd460")
            draw.text((margin//2, top+h//2-12), f"#{number}", font=font, anchor="mm", fill="white")
            draw.text((margin//2, top+h//2+12), name, font=font, anchor="mm", fill="white")
        return sheet
