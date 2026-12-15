"""Compatibility re-export: canonical implementation lives in openskydive.grounding_head."""

from openskydive.grounding_head import (  # noqa: F401
    GroundingHead,
    GroundingHeadV2,
    bbox_to_normalized,
    box_targets,
    cell_position_features,
    cells,
    current_frame,
    decode,
    make_head,
    point_hit,
    spatial_loss,
)

__all__ = [
    "GroundingHead",
    "GroundingHeadV2",
    "bbox_to_normalized",
    "box_targets",
    "cell_position_features",
    "cells",
    "current_frame",
    "decode",
    "make_head",
    "point_hit",
    "spatial_loss",
]
