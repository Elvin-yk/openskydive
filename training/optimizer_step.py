"""Shared gradient accumulation and scheduling for LoRA and GRPO."""

from __future__ import annotations

from typing import Any


def apply_gradients(
    optimizer: Any, scheduler: Any, scaler: Any, *, valid: int, divisor: int,
) -> str | None:
    """Apply one mean gradient, returning a reason if the update was skipped.

    Each backward call divided its loss by divisor. Correct for skipped losses
    and short batches before clipping. Advance the schedule only with the model.
    """
    import torch

    try:
        if not valid:
            return "no_finite_loss"
        params = [p for group in optimizer.param_groups for p in group["params"] if p.grad is not None]
        if not params:
            return "no_gradients"
        if scaler is not None:
            scaler.unscale_(optimizer)
        if valid != divisor:
            for p in params:
                p.grad.mul_(divisor / valid)
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
        if not torch.isfinite(norm):
            if scaler is not None:
                scaler.update()
            return "nonfinite_gradients"
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        return None
    finally:
        optimizer.zero_grad(set_to_none=True)
