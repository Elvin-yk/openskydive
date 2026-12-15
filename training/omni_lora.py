"""Select Qwen Thinker LoRA projections before PEFT creates the adapters."""

from __future__ import annotations

import argparse
import re
from typing import Any

_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
_TOWERS = {"vision": r"visual\w*|vision\w*", "audio": "audio_tower"}
_ENABLED = {"none": (), "vision": ("vision",), "both": ("vision", "audio")}


def add_tower_options(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--tower-lora", choices=tuple(_ENABLED), default="none",
                       help="Also train matching vision or vision+audio projections (default: language only)")
    group.add_argument("--keep-frozen-towers", action="store_const", dest="tower_lora", const="none",
                       help="Explicitly keep both towers frozen (same as --tower-lora none)")


def lora_targets(mode: str = "none") -> dict[str, Any]:
    # Freezing individual parameters after injection is insufficient. PEFT can
    # re-enable them when GRPO exits the reference policy's disable_adapter().
    excluded = [pattern for name, pattern in _TOWERS.items() if name not in _ENABLED[mode]]
    options: dict[str, Any] = {"target_modules": list(_PROJECTIONS)}
    if excluded:
        options["exclude_modules"] = rf"(?:.*\.)?(?:{'|'.join(excluded)})\..*"
    return options


def trainable_by_branch(model: Any, mode: str = "none") -> dict[str, int]:
    """Check the requested adapter scope before building the optimizer."""
    counts = {"language": 0, "vision": 0, "audio": 0}
    for path, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        branch = next((name for name, pattern in _TOWERS.items()
                       if re.search(rf"(?:^|\.)(?:{pattern})\.", path)), "language")
        counts[branch] += parameter.numel()
    for name in _TOWERS:
        if bool(counts[name]) != (name in _ENABLED[mode]):
            raise ValueError(f"Unexpected {name} trainable parameter count for tower LoRA {mode}: {counts[name]}")
    return counts
