"""Provider construction from Settings."""

from __future__ import annotations

from ..config import PROVIDER_DEFAULTS, Settings
from .anthropic import AnthropicProvider
from .base import Provider, ProviderError
from .codex_server import CodexAppServer
from .gemini import GeminiProvider
from .mock import MockProvider
from .openai_compat import OpenAICompatProvider


def provider_label(provider: str) -> str:
    return PROVIDER_DEFAULTS.get(provider, {}).get("label", provider)


def _create_external(settings: Settings) -> Provider:
    name = settings.provider
    model = settings.effective_model
    base_url = settings.effective_base_url
    api_key = settings.effective_api_key
    if name == "mock":
        return MockProvider()
    if name in {"openai", "deepseek"}:
        return OpenAICompatProvider(
            model=model,
            base_url=base_url,
            api_key=api_key,
            reuse_connections=True,
            tool_calling=bool(getattr(settings, "openai_tool_calling", True)),
            json_format=settings.openai_json_format,
        )
    if name == "anthropic":
        return AnthropicProvider(model=model, base_url=base_url, api_key=api_key)
    if name == "gemini":
        return GeminiProvider(model=model, base_url=base_url, api_key=api_key)
    raise ProviderError(f"Unknown provider '{name}'")


def create_provider(settings: Settings, *, codex_server: CodexAppServer | None = None) -> Provider:
    """Build the direct model provider for the current settings."""
    if settings.provider == "codex":
        # A separate opt-in connection. Never route these screenshots through
        # an HTTP fallback from a previous configuration.
        from .codex import CodexProvider

        return CodexProvider(model=settings.effective_model, fast=settings.codex_fast, server=codex_server)

    return _create_external(settings)
