"""Ask a model for one click on a drawn picture, through the adapter a task would use."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import replace
from typing import Any
from urllib.parse import urlsplit

import aiohttp
from PIL import Image, ImageDraw, ImageFont

from ..config import Settings
from ..diagnostics import redact
from .base import PlanContext
from .factory import create_provider

logger = logging.getLogger("openskydive.providers.check")

TASK = 'Click the blue "Continue" button.'
BUTTON = (800, 470, 1040, 550)
_REASONS = {401: "key", 403: "key", 402: "credit", 404: "model", 429: "limit"}


def picture() -> Image.Image:
    """A plain dialog. The user's screen is never captured for a connection check."""
    image = Image.new("RGB", (1280, 720), "#e8ebf0")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(28)
    draw.rounded_rectangle((200, 130, 1080, 590), 18, fill="white", outline="#c3cad4", width=2)
    draw.text((250, 180), "Connection check", font=ImageFont.load_default(38), fill="#1b2430")
    draw.text((250, 260), "Choose a button to go on.", font=font, fill="#4a5564")
    draw.rounded_rectangle((530, 470, 770, 550), 12, fill="#dde2ea")
    draw.text((650, 510), "Cancel", font=font, fill="#1b2430", anchor="mm")
    draw.rounded_rectangle(BUTTON, 12, fill="#1769e0")
    draw.text((920, 510), "Continue", font=font, fill="white", anchor="mm")
    return image


def _reason(exc: Exception) -> str:
    if isinstance(exc, asyncio.TimeoutError) or isinstance(exc.__cause__, asyncio.TimeoutError):
        return "timeout"
    if isinstance(exc.__cause__, aiohttp.ClientConnectorCertificateError):
        return "certificate"
    if isinstance(exc.__cause__, aiohttp.ClientError):
        return "network"
    status = getattr(exc, "status", None)
    if status is None:
        return "no_key" if str(exc).startswith("No API key") else "reply"
    return _REASONS.get(status, "service" if status >= 500 else "rejected")


async def try_model(settings: Settings, *, timeout: float = 60.0) -> dict[str, Any]:
    """One request, one proposed action. Nothing is executed."""
    provider = None
    screen = picture()
    started = time.perf_counter()
    result: dict[str, Any] = {"model": settings.effective_model}
    try:
        # Check the selected service itself, never a tier that could answer in its place.
        provider = create_provider(replace(settings, gateway_url="", tier_mode="L3", l2_base_url=""))
        plan = await asyncio.wait_for(
            provider.plan(PlanContext(task=TASK, step=1, screen=screen, screen_size=screen.size,
                                      metadata={"connection_check": True})), timeout)
        action = plan.action
        left, top, right, bottom = BUTTON
        hit = (action.type == "click" and action.x is not None and action.y is not None
               and left <= action.x <= right and top <= action.y <= bottom)
        result.update({"ok": True} if hit else {"ok": False, "reason": "missed"})
        detail = f"{action.type} at {action.x}, {action.y}"
    except Exception as exc:  # noqa: BLE001 - every failure is a result the user can act on
        # Remote text may echo credentials. Report our own category only.
        result.update(ok=False, reason=_reason(exc), status=getattr(exc, "status", None) or 0)
        # These messages are ours. The service's own words are logged where its answer is read.
        detail = redact(f"{type(exc).__name__}: {exc}")
    finally:
        if provider is not None:
            await provider.aclose()
    result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
    logger.log(logging.INFO if result["ok"] else logging.WARNING, "Picture check %s: %s, model %s, %s, %.0f ms, %s",
               "passed" if result["ok"] else "failed (" + result["reason"] + ")", urlsplit(settings.effective_base_url).hostname,
               redact(result["model"]), "tool calls" if settings.openai_tool_calling else settings.openai_json_format,
               result["latency_ms"], detail)
    return result
