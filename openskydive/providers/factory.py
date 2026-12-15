"""Provider construction from Settings (tiered: L2 local + L3 external)."""

from __future__ import annotations

from ..config import PROVIDER_DEFAULTS, Settings
from .anthropic import AnthropicProvider
from .base import Provider, ProviderError
from .compact_adapter import CompactAdapterProvider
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
        return OpenAICompatProvider(model=model, base_url=base_url, api_key=api_key)
    if name == "anthropic":
        return AnthropicProvider(model=model, base_url=base_url, api_key=api_key)
    if name == "gemini":
        return GeminiProvider(model=model, base_url=base_url, api_key=api_key)
    raise ProviderError(f"Unknown provider '{name}'")


def create_provider(settings: Settings) -> Provider:
    """Build the L3 external provider and optional L2 local provider, wrapped in TieredProvider."""
    # Local import avoids a circular import when openskydive.tiers is imported first.
    from ..tiers import TierPolicy, TieredProvider

    l3 = _create_external(settings)
    l2: Provider | None = None
    if settings.l2_base_url:
        raw_l2 = OpenAICompatProvider(
            model=settings.l2_model or "local-omni",
            base_url=settings.l2_base_url,
            api_key=settings.effective_l2_api_key or "local",
            compact=True,
        )
        l2 = CompactAdapterProvider(raw_l2)
    policy = TierPolicy(mode=settings.tier_mode, latency_budget_ms=settings.tier_latency_budget_ms)
    return TieredProvider(l2=l2, l3=l3, policy=policy)
