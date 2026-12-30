"""Conservative screenshot preprocessing for the visual feedback experiment."""

from PIL import Image, ImageChops

from openskydive.providers.split_actions import tool_observations
from openskydive.providers.visual_feedback import changed_line


def notice_area(before, current, size):
    """Find a new, narrow band of red text on an otherwise similar screen.

    A color change is a reason to look, never a verdict. Compute on the
    same thumbnails used for motion. Ignore large patches of background.
    """
    def red(image):
        r, g, b = image.split()
        return ImageChops.subtract(r, ImageChops.lighter(g, b))

    old, now = red(before), red(current)
    new = ImageChops.subtract(now, old).point([0] * 20 + [1] * 236)
    w, h = new.size
    data = new.tobytes()
    rows = [sum(data[i:i+w]) for i in range(0, len(data), w)]
    if max(rows) < w // 8 or sum(n >= w // 24 for n in rows) > h // 12:
        return None
    if sum(now.histogram()[20:]) - sum(old.histogram()[20:]) < w // 6:
        return None
    # Include neighboring labels so a field error retains its context.
    left, top, right, bottom = new.getbbox()
    box = (max(0, left-5), max(0, top-h//6), min(w, right+5), min(h, bottom+5))
    return tuple(round(v*s/n) for v, s, n in zip(box, size*2, new.size*2))


class PageBoundary:
    """Remember a previously verified toolbar across partial occlusion in one episode."""

    def __init__(self):
        self._anchor = None

    @staticmethod
    def _columns(screen, top):
        # Store process-local fingerprints, never browser pixels or text.
        width = screen.width
        return tuple(hash(screen.crop((i*width//32, 0, (i+1)*width//32, top)).tobytes())
                     for i in range(32))

    def locate(self, screen):
        top = page_start(screen)
        if self._anchor:
            size, height, known = self._anchor
            # A covered notice can leave just the shorter toolbar visible.
            if screen.size == size and top < height:
                current = self._columns(screen, height)
                # Compare to the original recognition, never a partial match.
                if 3 * sum(a == b for a, b in zip(known, current)) >= 2 * len(known):
                    return height
        self._anchor = (screen.size, top, self._columns(screen, top)) if top else None
        return top


def page_start(screen):
    """Recognize a light Chromium tab strip, address bar and optional infobar.

    Use their relative layout and palette. Unknown themes or ambiguous
    boundaries return zero. This is a usability hint, never authorization.
    """
    w, h = screen.size
    if w < 480 or h < 300:
        return 0
    height = h // 3
    head = screen.crop((0, 0, w, height)).convert("RGB")
    rows = head.resize((32, height), Image.Resampling.BOX).load()
    # Locate the two blue-gray bands above the viewport. Require a
    # white gap between them and white space around the address field.
    tabs, bar = [], []
    for y in range(height):
        colors = [rows[x, y] for x in range(3, 29)]
        if sum(188 <= r <= 226 and 9 <= g-r <= 24 and 16 <= b-g <= 36
               for r, g, b in colors) >= 16:
            tabs.append(y)
        if sum(225 <= r <= 247 and 2 <= g-r <= 10 and 4 <= b-g <= 15
               for r, g, b in colors) >= 16:
            bar.append(y)
    if not tabs or not bar:
        return 0
    tab_end = next((y for y in tabs if y - tabs[0] >= 16 and y+1 not in tabs), None)
    if tab_end is None:
        return 0
    inside = [y for y in bar if tab_end < y <= tab_end + 100]
    if not inside or not 2 <= inside[0] - tab_end <= 18:
        return 0

    def white(y):
        return sum(min(rows[x, y]) >= 251 for x in range(32)) >= 30

    if not white(tab_end + 1):
        return 0
    for y in range(inside[0] + 16, min(height - 1, inside[0] + 95)):
        color = rows[0, y]
        if not (203 <= min(color) and max(color) <= 240 and max(color) - min(color) <= 6):
            continue
        if not white(y - 1) or not all(rows[x, y] == color for x in range(1, 32)):
            continue
        if len([i for i in inside if i < y]) < (y - inside[0]) * 0.4:
            return 0
        # A browser notice has a centered line of text, blank margins
        # and a matching horizontal divider. Keep ordinary page headers.
        ink = 0
        for j in range(y + 1, min(height, y + 3 * (y - inside[0]))):
            if all(rows[x, j] == color for x in range(32)):
                if ink >= 4 and white(j - 1) and j - y >= 0.9 * (y - inside[0]):
                    return j + 1
                break
            if min(rows[2, j]) < 248 or min(rows[29, j]) < 248:
                break
            if sum(min(rows[x, j]) < 245 for x in range(5, 27)) >= 4:
                ink += 1
        return y + 1
    return 0
