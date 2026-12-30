"""Extract visual details without interpreting labels or assigning actions."""

import hashlib
import re

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont


_RUN = re.compile(rb"\x01+")


def _components(mask):
    """Join overlapping horizontal runs on adjacent rows (four-connectivity)."""
    width, height = mask.size
    pixels = mask.tobytes()
    previous, runs, parents = [], [], []

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for y in range(height):
        start = y*width
        row = []
        cursor = 0
        for match in _RUN.finditer(pixels, start, start+width):
            left, right = match.start()-start, match.end()-start
            i = len(runs)
            parents.append(i)
            runs.append((left, right, y))
            row.append((left, right, i))
            while cursor < len(previous) and previous[cursor][1] <= left:
                cursor += 1
            j = cursor
            while j < len(previous) and previous[j][0] < right:
                a, b = root(i), root(previous[j][2])
                parents[max(a, b)] = min(a, b)
                j += 1
        previous = row

    boxes = {}
    for i, (left, right, y) in enumerate(runs):
        k = root(i)
        count, (x0, top, x1, _) = boxes.get(k, (0, (left, y, right, y+1)))
        boxes[k] = count+right-left, (min(x0, left), top, max(x1, right), y+1)
    yield from boxes.values()


def _scale(box, source, target):
    return tuple(round(a * b / c) for a, b, c in zip(box, target * 2, source * 2))


def _symbols(band):
    """Find isolated high-contrast glyphs, skipping dense pictures and text."""
    side = min(band.size)
    gray = band.convert("L")
    contrast = ImageChops.difference(gray, gray.filter(ImageFilter.BoxBlur(3)))
    threshold = 48
    mask = contrast.point([0]*threshold + [255]*(256-threshold))
    if mask.histogram()[255] > mask.width * mask.height // 8:
        return
    # For a binary image a nonzero 3x3 mean is equivalent to a 3x3 dilation.
    mask = mask.filter(ImageFilter.BoxBlur(1)).point([0] + [1]*255)
    for count, (x, y, right, bottom) in _components(mask):
        w, h = right-x, bottom-y
        if (max(7, side//96) <= min(w, h) and max(w, h) <= side//22
                and 0.58 <= w/h <= 1.65 and 0.20 <= count/(w*h) <= 0.98
                and min(x, band.width-right) >= 3 and min(y, band.height-bottom) >= 2
                and mask.crop((x-4, y-2, right+4, bottom+2)).histogram()[1] <= count+2):
            yield (x+right)//2, (y+bottom)//2, w, h

def icon_groups(screen):
    """Find runs of similar, isolated glyphs anywhere along either axis.

    A single icon or a pair can be punctuation. Use two consecutive
    intervals to check spacing. Apply the same test in both directions.
    """
    candidates = list(_symbols(screen))
    groups = set()
    for vertical in (False, True):
        items = sorted((y, x, h, w) if vertical else (x, y, w, h) for x, y, w, h in candidates)
        for index, (x, y, w, h) in enumerate(items):
            row, pitch = [(x, y)], None
            for u, v, a, b in items[index+1:]:
                gap = u-row[-1][0]
                if gap > max(w, h)*5:
                    break
                if (abs(v-y) <= max(3, h//4) and .6 <= a/w <= 1.7 and .6 <= b/h <= 1.7
                        and gap >= max(w, a)*1.3 and (pitch is None or abs(gap-pitch) <= pitch/4)):
                    row.append((u, v))
                    pitch = gap
            if len(row) >= 3:
                for a, b in row:
                    groups.add((b, a) if vertical else (a, b))
    # Skip dense or ambiguous sets instead of selecting a preferred group.
    return tuple(sorted(groups, key=lambda p: (p[1], p[0]))) if len(groups) <= 16 else ()


def icon_detail(screen, points):
    """Keep the actual image intact. Label each visible location equally."""
    columns = min(4, len(points))
    sheet = Image.new("RGB", (172*columns, 176*((len(points)+columns-1)//columns)), "#202020")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=20)
    for i, (x, y) in enumerate(points):
        gap = min(max(abs(a-x), abs(b-y)) for a, b in points if (x, y) != (a, b))
        pad = min(gap//2, max(12, min(screen.size)//20))
        box = (max(0, x-pad), max(0, y-pad), min(screen.width, x+pad), min(screen.height, y+pad))
        item = screen.crop(box)
        scale = 124/max(item.size)
        tile = item.resize(tuple(max(1, round(n*scale)) for n in item.size), Image.Resampling.BICUBIC)
        cx, top = 172*(i%columns)+86, 176*(i//columns)
        sheet.paste(tile, (cx-tile.width//2, top+68-tile.height//2))
        draw.text((cx, top+149), f"({x},{y})", anchor="mm", fill="white", font=font)
    return sheet


def panel_key(before, current, screen):
    """Use a thumbnail for geometry and original pixels for fine print.

    Restrict detection to a bright rectangle over a dimmed background.
    Ignore panels touching the screen edge and trim their shadows. A miss
    costs a hint. A match alone cannot establish the identity of a record.
    """
    gray = current.convert("L")
    dimmed = ImageChops.subtract(before.convert("L"), gray)
    w, h = gray.size
    if sum(dimmed.histogram()[30:]) < w * h // 4:
        return None
    best, box = 0, None
    for count, (x0, y0, x1, y1) in _components(gray.point([0] * 232 + [1] * 24)):
        if min(x0, y0, w - x1, h - y1) < 1 or min(x1 - x0, y1 - y0) <= 2:
            continue
        area = (x1 - x0) * (y1 - y0)
        if count > best and count >= max(300, area * 0.6) and area <= w * h // 2:
            best = count
            box = (x0 + 1, y0 + 1, x1 - 1, y1 - 1)
    if not box:
        return None
    return panel_signature(screen, box, current.size)


def panel_signature(screen, box, thumbnail_size):
    """Identify a foreground region by its bounds and exact visible pixels."""
    pixels = panel_detail(screen, box, thumbnail_size)
    return box, hashlib.sha256(pixels.tobytes()).digest()


def panel_detail(screen, box, thumbnail_size):
    return screen.crop(_scale(box, thumbnail_size, screen.size))
