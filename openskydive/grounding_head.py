"""Region-classification + intra-cell continuous offset grounding head.

Adapted from the audit prototype (``audit/grounding_head.py``) to run on real
Qwen2.5-Omni Thinker hidden states.  The head receives the final prompt token
hidden state as a query and the current-frame visual token hidden states as
keys, outputs a probability over visual grid cells plus a continuous 2-D offset
inside the winning cell.  This preserves sub-cell precision (the audit notes
that grid-center-only selection is geometrically capped at 37/120 on the
stratified GroundCUA set at 262K pixels while continuous coordinates can hit
120/120).

Coordinates are normalized xyxy/xy in [0, 1] relative to the full image frame.
Use ``decode`` + ``rec`` frame size to convert to pixels exactly once.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def current_frame(hidden: torch.Tensor, input_ids: torch.Tensor, grid_thw: Any, image_id: int, merge_size: int):
    """Extract query vector and current-frame visual patch hidden states.

    Supports a single unpadded example with still images (previous frames may
    precede the current frame; the latest image grid is scored).  Hidden states
    must correspond to the prompt only (no answer tokens).
    """
    if hidden.ndim != 3 or hidden.size(0) != 1 or hidden.shape[:2] != input_ids.shape:
        raise ValueError("expected one unpadded prompt with matching token and hidden state counts")
    sizes = grid_thw.tolist() if torch.is_tensor(grid_thw) else list(grid_thw)
    if not sizes or any(t != 1 or min(h, w) <= 0 or h % merge_size or w % merge_size for t, h, w in sizes):
        raise ValueError("expected still-image grids divisible by the merge factor")
    _, h, w = sizes[-1]
    rows, cols = h // merge_size, w // merge_size
    indexes = torch.where(input_ids[0] == image_id)[0]
    if indexes.numel() != sum(h * w // merge_size**2 for _, h, w in sizes):
        raise ValueError("image placeholder count disagrees with processor grid")
    if indexes[-1] >= input_ids.size(1) - 1:
        raise ValueError("expected prompt token after the image")
    return (
        hidden[:, -1],
        hidden.index_select(1, indexes[-rows * cols :]),
        (rows, cols),
    )


def cells(rows: int, cols: int, device: torch.device) -> torch.Tensor:
    y, x = torch.meshgrid(
        torch.arange(rows, device=device), torch.arange(cols, device=device), indexing="ij"
    )
    return torch.stack((x, y), -1).reshape(-1, 2).float()


def box_targets(boxes: torch.Tensor, shape: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Soft target mass per overlapping cell and the center of each intersection."""
    rows, cols = shape
    if (
        boxes.ndim != 2
        or boxes.size(1) != 4
        or not torch.isfinite(boxes).all()
        or boxes.min() < 0
        or boxes.max() > 1
        or (boxes[:, 2:] <= boxes[:, :2]).any()
    ):
        raise ValueError("boxes must have positive area and normalized xyxy coordinates")
    origin = cells(rows, cols, boxes.device)
    scale = origin.new_tensor([cols, rows])
    lo = (boxes[:, None, :2].float() * scale - origin).clamp(0, 1)
    hi = (boxes[:, None, 2:].float() * scale - origin).clamp(0, 1)
    area = (hi - lo).prod(-1)
    if (area.sum(-1) <= 0).any():
        raise ValueError("box too small for the grid precision")
    return area / area.sum(-1, keepdim=True), 0.5 * (lo + hi)


class GroundingHead(nn.Module):
    """Query/key region classifier with per-cell continuous intra-cell offset."""

    def __init__(self, hidden_size: int, latent: int = 128, dropout: float = 0.0):
        super().__init__()
        self.query = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, latent, bias=False),
        )
        self.key = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, latent, bias=False),
        )
        self.local = nn.Sequential(
            nn.Linear(2 * latent, latent),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(latent, 2),
        )

    def forward(
        self, query: torch.Tensor, patches: torch.Tensor, shape: tuple[int, int] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = self.query(query).unsqueeze(1)
        k = self.key(patches)
        logits = (q * k).sum(-1) / math.sqrt(k.size(-1))
        offsets = self.local(torch.cat((k, q.expand_as(k)), -1)).sigmoid()
        return logits, offsets


def cell_position_features(shape: tuple[int, int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Normalized cell-center xy features in [-1, 1] for every visual cell."""
    rows, cols = shape
    origin = cells(rows, cols, device)
    centers = (origin + 0.5) / torch.tensor([cols, rows], device=device, dtype=torch.float32)
    return (centers * 2.0 - 1.0).to(dtype)


class GroundingHeadV2(nn.Module):
    """Position-aware multi-head query/key region classifier + offset head.

    Differences from the audit prototype: multiple query/key heads, explicit
    normalized cell-center position embeddings, and an offset MLP conditioned on
    key, query, and cell position.
    """

    def __init__(self, hidden_size: int, latent: int = 128, heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.heads = max(1, int(heads))
        self.latent = int(latent)
        self.query = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, self.heads * self.latent, bias=False),
        )
        self.key = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, self.heads * self.latent, bias=False),
        )
        self.pos = nn.Sequential(
            nn.Linear(2, self.latent),
            nn.GELU(),
            nn.Linear(self.latent, self.latent),
        )
        self.local = nn.Sequential(
            nn.Linear(3 * self.latent, self.latent),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.latent, 2),
        )

    def forward(
        self, query: torch.Tensor, patches: torch.Tensor, shape: tuple[int, int] | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if shape is None:
            raise ValueError("GroundingHeadV2 requires the visual grid shape")
        rows, cols = shape
        bsz, n, _ = patches.shape
        if n != rows * cols:
            raise ValueError("patch count does not match grid shape")
        qh = self.query(query).view(bsz, self.heads, self.latent)
        kh = self.key(patches).view(bsz, n, self.heads, self.latent).permute(0, 2, 1, 3)
        pos = self.pos(cell_position_features(shape, patches.device, kh.dtype))
        kh = kh + pos.unsqueeze(0).unsqueeze(0)
        logits = (qh.unsqueeze(2) * kh).sum(-1) / math.sqrt(float(self.latent))
        logits = logits.mean(1)
        kmean = kh.mean(1)
        qmean = qh.mean(1).unsqueeze(1).expand_as(kmean)
        pos_b = pos.unsqueeze(0).expand(bsz, -1, -1)
        offsets = self.local(torch.cat((kmean, qmean, pos_b), -1)).sigmoid()
        return logits, offsets


def make_head(arch: str, hidden_size: int, latent: int = 128, heads: int = 4, dropout: float = 0.0) -> nn.Module:
    if arch == "v2":
        return GroundingHeadV2(hidden_size, latent=latent, heads=heads, dropout=dropout)
    if arch != "v1":
        raise ValueError(f"unsupported grounding head architecture: {arch!r}")
    return GroundingHead(hidden_size, latent=latent, dropout=dropout)


def spatial_loss(
    logits: torch.Tensor,
    offsets: torch.Tensor,
    boxes: torch.Tensor,
    shape: tuple[int, int],
) -> torch.Tensor:
    """Area-weighted region classification loss + offset Smooth-L1 loss."""
    mass, target = box_targets(boxes, shape)
    location = -(mass * logits.float().log_softmax(-1)).sum(-1)
    error = F.smooth_l1_loss(offsets.float(), target, reduction="none").sum(-1)
    return (location + (mass * error).sum(-1)).mean()


def decode(logits: torch.Tensor, offsets: torch.Tensor, shape: tuple[int, int]) -> torch.Tensor:
    """Decode continuous normalized xy points in [0, 1] from logits/offsets."""
    rows, cols = shape
    index = logits.argmax(-1)
    origin = cells(rows, cols, logits.device)[index]
    point = origin + offsets[torch.arange(index.numel(), device=logits.device), index]
    return point / point.new_tensor([cols, rows])


def bbox_to_normalized(bbox: Any, width: int, height: int) -> list[float]:
    """Convert pixel xyxy bbox into normalized [0, 1] xyxy."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError(f"invalid bbox {bbox!r}")
    x1, y1, x2, y2 = (float(v) for v in bbox)
    if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
        raise ValueError("bbox coordinates must be finite")
    if width <= 0 or height <= 0:
        raise ValueError("frame dimensions must be positive")
    out = [max(0.0, min(1.0, x1 / width)), max(0.0, min(1.0, y1 / height)),
           max(0.0, min(1.0, x2 / width)), max(0.0, min(1.0, y2 / height))]
    if out[2] <= out[0] or out[3] <= out[1]:
        raise ValueError(f"degenerate bbox after normalization: {bbox!r}")
    return out


def point_hit(point_norm: torch.Tensor, bbox_px: list[float], screen_size: tuple[int, int], *,
              margin_px: float = 4.0, center_tol_px: float = 24.0) -> dict[str, Any]:
    """Evaluate a normalized predicted point against a pixel bbox."""
    x = float(point_norm[0]) * float(screen_size[0])
    y = float(point_norm[1]) * float(screen_size[1])
    x1, y1, x2, y2 = (float(v) for v in bbox_px)
    bbox_hit = (x1 - margin_px) <= x <= (x2 + margin_px) and (y1 - margin_px) <= y <= (y2 + margin_px)
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    center_err = math.hypot(x - cx, y - cy)
    return {
        "x": round(x, 2),
        "y": round(y, 2),
        "bbox_hit": bool(bbox_hit),
        "center_err_px": round(center_err, 2),
        "center_hit": bool(center_err <= center_tol_px),
    }
