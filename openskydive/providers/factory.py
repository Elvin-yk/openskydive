"""Provider construction from Settings."""

from __future__ import annotations

from ..config import PROVIDER_DEFAULTS, Settings
from .anthropic import AnthropicProvider
from .base import Provider, ProviderError
from .gemini import GeminiProvider
from .mock import MockProvider
from .openai_compat import OpenAICompatProvider


def provider_label(provider: str) -> str:
    return PROVIDER_DEFAULTS.get(provider, {}).get("label", provider)


def create_provider(settings: Settings) -> Provider:
    name = settings.provider
    model = settings.effective_model
    base_url = settings.effective_base_url
    api_key = settings.effective_api_key
    if name == "mock":
        return MockProvider()
    if name in {"openai", "deepseek"}:
        return OpenAICompatProvider(model=model, base_url=base_url, api_key=api_key)
    if name == "anthropic":
        return AnthropicProvider(model=model, base_url=base_url, api_key=api_key)
    if name == "gemini":
        return GeminiProvider(model=model, base_url=base_url, api_key=api_key)
    raise ProviderError(f"Unknown provider '{name}'")
