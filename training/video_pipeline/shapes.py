"""Rule-based stroke tracing and geometric primitive fitting (CPU).

Input: a boolean mask crop for one changed connected component (newly painted
pixels between two sampled frames, restricted to the canvas ROI).

Output: a :class:`FittedShape` in full-frame pixel coordinates:

* ``line``   - thin straight open stroke -> ``annotate`` ``line`` compact
* ``box``    - axis-aligned rectangle outline (hollow) or solid filled rectangle -> ``box``
* ``circle`` - circular ring / filled disk -> ``circle``
* ``stroke`` - everything else (brush strokes, filled blobs) -> ``ink`` ``pen``/``eraser``

Direction matters: the ordered skeleton path is oriented using temporal cues
(next-frame paint-growth frontier, or proximity to the previous stroke end),
falling back to a deterministic lexicographic start endpoint. Pixel thresholds
are calibrated on a 1280-wide reference frame and scaled by
``frame_width / 1280`` for other resolutions (e.g. native 1080p export).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from .config import PipelineConfig

REFERENCE_WIDTH = 1280.0


@dataclass
class FittedShape:
    kind: str  # "line" | "box" | "circle" | "stroke"
    points: list[tuple[int, int]] = field(default_factory=list)  # full-frame px, start -> end
    bbox: tuple[int, int, int, int] | None = None  # x0, y0, x1, y1 (inclusive)
    circle: tuple[int, int, int] | None = None  # cx, cy, r (full-frame px)
    thickness: float = 0.0
    path_length: float = 0.0
    score: float = 0.0
    area: int = 0
    filled: bool = False
    direction_source: str = "lexicographic"

    def pixel_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "kind": self.kind, "area": self.area, "thickness": round(self.thickness, 2),
            "filled": self.filled, "direction_source": self.direction_source,
        }
        if self.kind == "line":
            out["points"] = [list(self.points[0]), list(self.points[-1])]
        elif self.kind == "box":
            out["box"] = list(self.bbox or (0, 0, 0, 0))
        elif self.kind == "circle":
            out["circle"] = list(self.circle or (0, 0, 0))
        else:
            out["points"] = [list(p) for p in self.points]
        return out


def _try_skeletonize(mask: np.ndarray) -> np.ndarray | None:
    try:
        from skimage.morphology import skeletonize  # type: ignore

        sk = skeletonize(mask.astype(bool))
        if sk.any():
            return sk.astype(np.uint8)
    except Exception:
        pass
    return None


def _choose_orientation(
    a: tuple[int, int],
    b: tuple[int, int],
    growth_points: np.ndarray | None,
    prefer_start: tuple[float, float] | None,
) -> tuple[tuple[int, int], tuple[int, int], str]:
    """Pick (start, end, source) for an unordered pair of stroke endpoints.

    * ``growth``: the endpoint closer to where paint appears on the *next*
      interval is the brush head (end); the other endpoint is the start.
    * ``prev_end``: without future growth, start at the endpoint closer to the
      previous stroke's end.
    * ``lexicographic``: deterministic fallback (top-most, then left-most),
      never dependent on Python set iteration order.
    """
    if a == b:
        return a, b, "lexicographic"
    if growth_points is not None and len(growth_points) > 0:
        pts = np.asarray(growth_points, dtype=np.float64)
        if len(pts) > 4000:
            pts = pts[np.linspace(0, len(pts) - 1, 4000).astype(int)]
        da = float(np.sqrt(((pts - np.array(a, dtype=np.float64)) ** 2).sum(axis=1)).min())
        db = float(np.sqrt(((pts - np.array(b, dtype=np.float64)) ** 2).sum(axis=1)).min())
        if abs(da - db) > 1e-6:
            # The endpoint nearer the future growth is the stroke end.
            return (b, a, "growth") if da < db else (a, b, "growth")
    if prefer_start is not None:
        pa = math.hypot(a[0] - prefer_start[0], a[1] - prefer_start[1])
        pb = math.hypot(b[0] - prefer_start[0], b[1] - prefer_start[1])
        if abs(pa - pb) > 1e-6:
            return (a, b, "prev_end") if pa < pb else (b, a, "prev_end")
    if (a[1], a[0]) <= (b[1], b[0]):
        return a, b, "lexicographic"
    return b, a, "lexicographic"


def _pca_path(
    mask: np.ndarray,
    growth_points: np.ndarray | None = None,
    prefer_start: tuple[float, float] | None = None,
) -> tuple[list[tuple[int, int]], str]:
    """Fallback ordering: project mask pixels onto their principal axis."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return [], "lexicographic"
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    mean = pts.mean(axis=0)
    centered = pts - mean
    try:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        axis = vt[0]
    except Exception:
        axis = np.array([1.0, 0.0])
    proj = centered @ axis
    order = np.argsort(proj)
    ordered = pts[order]
    bins = min(16, max(2, len(ordered) // 4))
    chunks = np.array_split(ordered, bins)
    path = []
    for chunk in chunks:
        if len(chunk) == 0:
            continue
        med = np.median(chunk, axis=0)
        path.append((int(round(med[0])), int(round(med[1]))))
    if len(path) >= 2:
        start, end, source = _choose_orientation(path[0], path[-1], growth_points, prefer_start)
        if start != path[0]:
            path.reverse()
        return path, source
    return path, "lexicographic"


def _neighbors(p: tuple[int, int], coords: set[tuple[int, int]]):
    x, y = p
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            q = (x + dx, y + dy)
            if q in coords:
                yield q


def _bfs(start: tuple[int, int], coords: set[tuple[int, int]]):
    parent: dict[tuple[int, int], tuple[int, int] | None] = {start: None}
    queue = deque([start])
    last = start
    while queue:
        u = queue.popleft()
        last = u
        for v in _neighbors(u, coords):
            if v not in parent:
                parent[v] = u
                queue.append(v)
    return last, parent


def _skeleton_path(
    mask: np.ndarray,
    growth_points: np.ndarray | None = None,
    prefer_start: tuple[float, float] | None = None,
) -> tuple[list[tuple[int, int]], str]:
    """Ordered pixel path (crop coordinates) along a component's centerline,
    oriented start -> end using temporal hints."""
    sk = _try_skeletonize(mask)
    if sk is None:
        return _pca_path(mask, growth_points, prefer_start)
    ys, xs = np.nonzero(sk)
    coords = {(int(x), int(y)) for x, y in zip(xs, ys)}
    if not coords:
        return _pca_path(mask, growth_points, prefer_start)

    endpoints = sorted((p for p in coords if sum(1 for _ in _neighbors(p, coords)) == 1),
                       key=lambda p: (p[1], p[0]))
    source = "lexicographic"
    if len(endpoints) >= 2:
        # Pick the two extremes (farthest euclidean pair among endpoints).
        best_pair = (endpoints[0], endpoints[1])
        if len(endpoints) > 2:
            best_d = -1.0
            for i in range(len(endpoints)):
                for j in range(i + 1, len(endpoints)):
                    d = math.hypot(endpoints[i][0] - endpoints[j][0], endpoints[i][1] - endpoints[j][1])
                    if d > best_d:
                        best_d, best_pair = d, (endpoints[i], endpoints[j])
        start, _end, source = _choose_orientation(best_pair[0], best_pair[1], growth_points, prefer_start)
    elif len(endpoints) == 1:
        start = endpoints[0]
    else:
        # Closed loop (e.g. ring outline): deterministic lexicographic start.
        start = min(coords, key=lambda p: (p[1], p[0]))
    far, parent = _bfs(start, coords)
    path: list[tuple[int, int]] = []
    cur: tuple[int, int] | None = far
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    if len(path) > 2:
        dedup = [path[0]]
        for p in path[1:]:
            if p != dedup[-1]:
                dedup.append(p)
        path = dedup
    return path, source


def polyline_length(points: list[tuple[int, int]] | list[list[int]]) -> float:
    if len(points) < 2:
        return 0.0
    arr = np.asarray(points, dtype=np.float64)
    diffs = np.diff(arr, axis=0)
    return float(np.hypot(diffs[:, 0], diffs[:, 1]).sum())


def simplify_polyline(points: list[tuple[int, int]], max_points: int) -> list[tuple[int, int]]:
    if len(points) <= max_points:
        return list(points)
    arr = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    length = polyline_length(points)
    epsilon = max(0.75, 0.01 * length)
    approx = cv2.approxPolyDP(arr, epsilon, False).reshape(-1, 2)
    out = [(int(round(x)), int(round(y))) for x, y in approx]
    if len(out) <= max_points:
        return out
    # Uniform arc-length resampling fallback.
    src = np.asarray(out, dtype=np.float64)
    seg = np.hypot(*np.diff(src, axis=0).T)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    if cum[-1] <= 0:
        return [out[0]] * max_points
    targets = np.linspace(0.0, cum[-1], max_points)
    res: list[tuple[int, int]] = []
    for target in targets:
        idx = int(np.searchsorted(cum, target, side="right"))
        idx = min(max(idx, 1), len(src) - 1)
        prev = cum[idx - 1]
        span = cum[idx] - prev
        ratio = 0.0 if span <= 0 else (target - prev) / span
        pt = src[idx - 1] * (1 - ratio) + src[idx] * ratio
        res.append((int(round(pt[0])), int(round(pt[1]))))
    return res


def fit_primitive(
    crop_mask: np.ndarray,
    ox: int,
    oy: int,
    cfg: PipelineConfig,
    *,
    frame_width: int = 1280,
    growth_points: np.ndarray | None = None,
    prev_end: tuple[float, float] | None = None,
    allow_shapes: bool = True,
) -> FittedShape | None:
    """Fit the best protocol primitive to a changed-region mask crop.

    ``crop_mask`` is a boolean/uint8 array whose origin is ``(ox, oy)`` in the
    analysis frame. ``frame_width`` scales pixel thresholds; ``growth_points``
    (full-frame x,y pixels changed on the next interval) and ``prev_end``
    orient the stroke. Returns ``None`` when the component is too small/noisy.
    """
    s = float(frame_width) / REFERENCE_WIDTH
    s = max(s, 0.25)
    mask = (crop_mask > 0).astype(np.uint8)
    area = int(mask.sum())
    if area < cfg.min_stroke_area * s * s:
        return None
    ys, xs = np.nonzero(mask)
    bx0, by0, bx1, by1 = int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
    bw, bh = bx1 - bx0 + 1, by1 - by0 + 1

    # Skeleton and PCA endpoints are crop-local. The caller shares full-frame
    # hints across components, so translate without mutating the source array.
    local_growth = None
    if growth_points is not None and len(growth_points):
        local_growth = np.asarray(growth_points, dtype=np.float64) - (ox, oy)
    local_start = None if prev_end is None else (prev_end[0] - ox, prev_end[1] - oy)
    path_local, dir_source = _skeleton_path(mask, growth_points=local_growth, prefer_start=local_start)
    if not path_local:
        return None
    path = [(px + ox, py + oy) for px, py in path_local]
    path_len = polyline_length(path)
    thickness = float(area) / max(path_len, 1.0)
    full_bbox = (bx0 + ox, by0 + oy, bx1 + ox, by1 + oy)
    min_shape = cfg.min_shape_size * s

    # ---- 1. line: thin, straight, open stroke -------------------------------
    if cfg.shape_fit and allow_shapes and path_len > 0:
        a, b = path[0], path[-1]
        chord = math.hypot(b[0] - a[0], b[1] - a[1])
        if chord >= min_shape:
            pts_all = np.stack([xs + ox, ys + oy], axis=1).astype(np.float64)
            cross = np.abs((b[0] - a[0]) * (pts_all[:, 1] - a[1]) - (b[1] - a[1]) * (pts_all[:, 0] - a[0])) / chord
            max_dev = float(cross.max())
            thick_chord = float(area) / chord
            line_tmax = cfg.line_max_thickness * s
            dev_limit = max(1.8 * s, min(line_tmax * 0.85, cfg.line_straightness * chord))
            if thick_chord <= line_tmax and max_dev <= dev_limit:
                score = max(0.0, 1.0 - max_dev / max(dev_limit, 1e-6))
                return FittedShape(
                    kind="line",
                    points=[(int(a[0]), int(a[1])), (int(b[0]), int(b[1]))],
                    bbox=full_bbox,
                    thickness=thick_chord,
                    path_length=chord,
                    score=round(score, 4),
                    area=area,
                    direction_source=dir_source,
                )

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea) if contours else None
    if contour is not None and cfg.shape_fit and allow_shapes:
        peri = float(cv2.arcLength(contour, True))
        contour_area = float(abs(cv2.contourArea(contour)))

        # ---- 2. box: hollow outline OR solid filled axis-aligned rectangle ---
        if peri > 0 and bw >= min_shape and bh >= min_shape:
            fill = float(area) / float(bw * bh)
            approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
            if len(approx) == 4:
                pts = approx.reshape(-1, 2).astype(np.float64)
                aligned = True
                for i in range(4):
                    p, q = pts[i], pts[(i + 1) % 4]
                    dx, dy = abs(q[0] - p[0]), abs(q[1] - p[1])
                    big = max(dx, dy, 1e-6)
                    if min(dx, dy) / big > cfg.box_align_tol:
                        aligned = False
                        break
                if aligned:
                    outline_t = float(area) / max(2.0 * (bw + bh), 1.0)
                    if 0.015 <= fill <= cfg.box_max_fill and outline_t <= min(cfg.box_max_thickness * s, 0.3 * min(bw, bh)):
                        score = max(0.0, 1.0 - fill)
                        return FittedShape(
                            kind="box",
                            bbox=full_bbox,
                            thickness=outline_t,
                            path_length=path_len,
                            score=round(score, 4),
                            area=area,
                            filled=False,
                            direction_source=dir_source,
                        )
                    if cfg.filled_shapes and fill >= cfg.box_filled_min_fill:
                        return FittedShape(
                            kind="box",
                            bbox=full_bbox,
                            thickness=float(min(bw, bh)),
                            path_length=path_len,
                            score=round(min(1.0, fill), 4),
                            area=area,
                            filled=True,
                            direction_source=dir_source,
                        )

        # ---- 3. circle: hollow ring OR solid filled disk ---------------------
        if peri > 0 and contour_area > 0 and bw >= min_shape and bh >= min_shape:
            circularity = 4.0 * math.pi * contour_area / (peri * peri)
            aspect = bw / float(bh)
            (ccx, ccy), cr = cv2.minEnclosingCircle(contour)
            if cr >= min_shape / 2.0:
                disc_area = math.pi * cr * cr
                ring_fill = float(area) / max(disc_area, 1.0)
                ring_t = float(area) / max(2.0 * math.pi * cr, 1.0)
                if (
                    0.80 <= aspect <= 1.28
                    and circularity >= cfg.circle_min_circularity
                    and 0.015 <= ring_fill <= cfg.circle_max_fill
                    and (cfg.circle_min_thickness * s) <= ring_t <= (cfg.circle_max_thickness * s)
                ):
                    score = max(0.0, min(1.0, circularity) * (1.0 - ring_fill))
                    return FittedShape(
                        kind="circle",
                        circle=(int(round(ccx + ox)), int(round(ccy + oy)), int(round(cr))),
                        bbox=full_bbox,
                        thickness=ring_t,
                        path_length=path_len,
                        score=round(score, 4),
                        area=area,
                        filled=False,
                        direction_source=dir_source,
                    )
                if (
                    cfg.filled_shapes
                    and 0.85 <= aspect <= 1.18
                    and circularity >= max(cfg.circle_filled_min_circularity, cfg.circle_min_circularity)
                    and ring_fill >= cfg.circle_filled_min_fill
                    and cr >= min_shape / 2.0
                ):
                    score = max(0.0, min(1.0, circularity * ring_fill))
                    return FittedShape(
                        kind="circle",
                        circle=(int(round(ccx + ox)), int(round(ccy + oy)), int(round(cr))),
                        bbox=full_bbox,
                        thickness=float(cr),
                        path_length=path_len,
                        score=round(score, 4),
                        area=area,
                        filled=True,
                        direction_source=dir_source,
                    )

    # ---- 3b. relaxed filled box/circle on a morphologically opened mask -----
    # Vector editors often fill a shape while a color-palette popup is closing
    # (or draw selection handles over it), so the raw changed mask may include
    # thin UI chrome, cursor rings or a bite. Opening removes thin chrome and
    # leaves the solid shape; side-coverage / disk-fill tests then classify it.
    if cfg.shape_fit and allow_shapes and cfg.filled_shapes and cfg.relaxed_filled_shapes:
        k = max(3, int(round(7.0 * s)) | 1)
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        if int(opened.sum()) >= cfg.min_stroke_area * s * s:
            o_contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            o_contour = max(o_contours, key=cv2.contourArea) if o_contours else None
            if o_contour is not None:
                _n, o_lab, o_st, _c = cv2.connectedComponentsWithStats(opened, 8)
                if _n > 1:
                    j = 1 + int(np.argmax(o_st[1:, cv2.CC_STAT_AREA]))
                    o_area = int(o_st[j, cv2.CC_STAT_AREA])
                    oy0, ox0 = int(o_st[j, cv2.CC_STAT_TOP]), int(o_st[j, cv2.CC_STAT_LEFT])
                    ow, oh = int(o_st[j, cv2.CC_STAT_WIDTH]), int(o_st[j, cv2.CC_STAT_HEIGHT])
                    if ow >= min_shape * 0.85 and oh >= min_shape * 0.85:
                        # relaxed filled circle
                        (ocx, ocy), ocr = cv2.minEnclosingCircle(o_contour)
                        aspect_o = ow / float(oh)
                        bbox_fill_o = o_area / float(ow * oh)
                        disk_fill_o = o_area / max(math.pi * ocr * ocr, 1.0)
                        if (
                            0.88 <= aspect_o <= 1.14
                            and 0.66 <= bbox_fill_o <= 0.88
                            and disk_fill_o >= cfg.circle_filled_min_disk_fill
                            and ocr >= min_shape / 2.0
                        ):
                            return FittedShape(
                                kind="circle",
                                circle=(int(round(ocx + ox)), int(round(ocy + oy)), int(round(ocr))),
                                bbox=(ox0 + ox, oy0 + oy, ox0 + ow - 1 + ox, oy0 + oh - 1 + oy),
                                thickness=float(ocr),
                                path_length=path_len,
                                score=round(min(1.0, disk_fill_o * bbox_fill_o / 0.78), 4),
                                area=o_area,
                                filled=True,
                                direction_source=dir_source,
                            )
                        # relaxed filled box: axis-aligned minAreaRect + straight sides
                        rect = cv2.minAreaRect(o_contour)
                        rw, rh = float(rect[1][0]), float(rect[1][1])
                        angle = abs(float(rect[2]))
                        if angle > 45.0:
                            angle = abs(90.0 - angle)
                        rect_fill = o_area / max(rw * rh, 1.0)
                        if angle <= 8.0 and min(rw, rh) >= min_shape and rect_fill >= 0.55:
                            comp = (o_lab == j).astype(np.uint8)
                            dil = cv2.dilate(comp, np.ones((3, 3), np.uint8))
                            ys_c, xs_c = np.nonzero(comp)
                            cx0, cx1, cy0, cy1 = int(xs_c.min()), int(xs_c.max()), int(ys_c.min()), int(ys_c.max())
                            sides = [
                                [(xx, cy0) for xx in range(cx0, cx1 + 1)],
                                [(xx, cy1) for xx in range(cx0, cx1 + 1)],
                                [(cx0, yy) for yy in range(cy0, cy1 + 1)],
                                [(cx1, yy) for yy in range(cy0, cy1 + 1)],
                            ]
                            covs = [float(np.mean([dil[yy, xx] > 0 for xx, yy in side])) for side in sides]
                            if sum(1 for c in covs if c >= 0.65) >= 3:
                                return FittedShape(
                                    kind="box",
                                    bbox=(cx0 + ox, cy0 + oy, cx1 + ox, cy1 + oy),
                                    thickness=float(min(cx1 - cx0 + 1, cy1 - cy0 + 1)),
                                    path_length=path_len,
                                    score=round(min(1.0, rect_fill), 4),
                                    area=o_area,
                                    filled=True,
                                    direction_source=dir_source,
                                )

    # ---- 4. stroke: freehand ink polyline -----------------------------------
    if path_len < 3.0:
        cx, cy = int(round(xs.mean())), int(round(ys.mean()))
        pts = [(cx + ox, cy + oy)]
        thickness = 2.0 * math.sqrt(float(area) / math.pi)
        score = 0.5
    else:
        pts = simplify_polyline(path, cfg.max_points)
        score = 0.5 + 0.45 * min(1.0, path_len / max(120.0 * s, 1.0))
    clean: list[tuple[int, int]] = []
    for pt in pts:
        if not clean or pt != clean[-1]:
            clean.append(pt)
    if not clean:
        return None
    return FittedShape(
        kind="stroke",
        points=clean,
        bbox=full_bbox,
        thickness=thickness,
        path_length=path_len,
        score=round(min(1.0, score), 4),
        area=area,
        filled=False,
        direction_source=dir_source,
    )
