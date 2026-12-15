"""Compatibility re-export: canonical implementation lives in openskydive.grounding_head."""

from openskydive.grounding_head import (  # noqa: F401
    GroundingHead,
    GroundingHeadV2,
    GroundingHeadV3,
    GroundingHeadV4,
    GroundingHeadV5,
    bbox_to_normalized,
    box_targets,
    cell_position_features,
    cells,
    current_frame,
    decode,
    extract_prompt_features,
    make_head,
    point_hit,
    post_image_tokens,
    spatial_loss,
)

__all__ = [
    "GroundingHead",
    "GroundingHeadV2",
    "GroundingHeadV3",
    "GroundingHeadV4",
    "GroundingHeadV5",
    "bbox_to_normalized",
    "box_targets",
    "cell_position_features",
    "cells",
    "current_frame",
    "decode",
    "extract_prompt_features",
    "make_head",
    "point_hit",
    "post_image_tokens",
    "spatial_loss",
]
