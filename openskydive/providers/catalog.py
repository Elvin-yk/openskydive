"""List models using the selected API's authentication and response format."""

from __future__ import annotations

import logging
import time
from typing import Any
from urllib.parse import urlsplit

import aiohttp

from .sse import BAD_KEY

logger = logging.getLogger("openskydive.providers.catalog")


def is_official_flash(base_url: str, model: str) -> bool:
    """Only send Flash-specific request options to the selected official endpoint."""
    url = urlsplit(base_url)
    return (
        model == "deepseek-flash" and url.scheme == "https" and url.hostname == "api.deepseek.com"
        and url.port is None and url.path.rstrip("/") in {"", "/v1"}
        and not url.query and not url.fragment
    )


def _models_url(base_url: str, provider: str = "openai") -> str:
    base = base_url.rstrip("/")
    if provider == "anthropic":
        base = base.removesuffix("/messages")
    else:
        base = base.removesuffix("/chat/completions")
    if not base.endswith(("/v1", "/v1beta")):
        base += "/v1beta" if provider == "gemini" else "/v1"
    return base + "/models"


def _advertised(item: dict[str, Any], provider: str) -> dict[str, bool]:
    """Keep explicit declarations only. Absence is unknown, including on a partial catalog."""
    flags: dict[str, bool] = {}

    def record(field: str, values: object, required: str) -> None:
        if isinstance(values, list) and values and all(isinstance(v, str) and v for v in values):
            flags[field] = required in values

    if provider == "gemini":
        record("generation", item.get("supportedGenerationMethods"), "generateContent")
    elif provider in {"openai", "deepseek"}:
        architecture = item.get("architecture")
        if isinstance(architecture, dict):
            record("vision", architecture.get("input_modalities"), "image")
        record("tools", item.get("supported_parameters"), "tools")
        record("response_format", item.get("supported_parameters"), "response_format")
    return flags


async def probe_provider(
    *, provider: str, base_url: str, api_key: str = "", timeout: float = 12.0,
) -> dict[str, Any]:
    """Probe a model catalog only. No screenshots, tasks or redirect credentials."""
    url = _models_url(base_url, provider)
    headers = {"Accept": "application/json"}
    if provider == "anthropic":
        headers["anthropic-version"] = "2023-06-01"
    if api_key:
        if provider == "anthropic":
            headers["x-api-key"] = api_key
        elif provider == "gemini":
            headers["x-goog-api-key"] = api_key
        else:
            headers["Authorization"] = f"Bearer {api_key}"
    t0 = time.perf_counter()

    def result(ok: bool, status: int, **details: Any) -> dict[str, Any]:
        logger.log(logging.INFO if ok else logging.WARNING, "Model list %s: %s, HTTP %s, %s", "read" if ok else "failed",
                   urlsplit(url).hostname, status or "none", details.get("error") or f"{len(details['models'])} models")
        return {"ok": ok, "status": status, "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "models": [], **details}

    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout, sock_connect=6)) as session:
            async with session.get(url, headers=headers, allow_redirects=False) as resp:
                if not 200 <= resp.status < 300:
                    # Untrusted diagnostics may echo credentials.
                    status = resp.status
                    if status == 400 and BAD_KEY in (await resp.text(errors="replace")).lower():
                        status = 401
                    reason = {401: "Invalid API key", 403: "Access denied", 404: "Model list unavailable"}.get(
                        status, "Model list request failed"
                    )
                    return result(False, status, error=f"{reason} (HTTP {resp.status}).")
                data = await resp.json(content_type=None)
    except aiohttp.ClientConnectorCertificateError:
        return result(False, 0, reason="certificate", error="Could not verify the service's certificate.")
    except Exception as exc:  # noqa: BLE001
        return result(False, 0, error=f"Could not read model list ({type(exc).__name__}).")

    raw_list = data.get("models" if provider == "gemini" else "data") if isinstance(data, dict) else data
    if not isinstance(raw_list, list):
        return result(False, 200, error="Unexpected model list. Check the API protocol and base URL.")
    models = set()
    advertised: dict[str, dict[str, bool]] = {}
    for item in raw_list:
        flags = {}
        if isinstance(item, dict):
            flags = _advertised(item, provider)
            item = item.get("name" if provider == "gemini" else "id")
        if not isinstance(item, str) or not item.isprintable() or len(item) > 512:
            continue
        name = item.removeprefix("models/") if provider == "gemini" else item
        if not name or name != name.strip():
            continue
        if name in models:
            # Different deployments can reuse an ID. Do not combine their claims.
            advertised.pop(name, None)
        elif flags:
            advertised[name] = flags
        models.add(name)
    if raw_list and not models:
        return result(False, 200, error="No recognizable model IDs. Check the API protocol.")
    return result(True, 200, models=sorted(models), advertised=advertised, url=url)
