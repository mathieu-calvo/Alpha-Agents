"""Resolve a provider by name.

Usage:

    from alpha_agents.providers import get_provider
    provider = get_provider("anthropic")
    provider.chat([Message(role="user", content="Hello")])
"""

from __future__ import annotations

from typing import cast

from alpha_agents.providers.base import LLMProvider
from alpha_agents.settings import ProviderName, settings


def get_provider(name: ProviderName | None = None, **kwargs: object) -> LLMProvider:
    """Instantiate a concrete provider by name.

    Imports are lazy so a missing SDK for one provider doesn't break the others.
    """

    chosen: ProviderName = name or settings.alpha_agents_default_provider
    if chosen == "openai":
        from alpha_agents.providers.openai_provider import OpenAIProvider
        return cast(LLMProvider, OpenAIProvider(**kwargs))
    if chosen == "anthropic":
        from alpha_agents.providers.anthropic_provider import AnthropicProvider
        return cast(LLMProvider, AnthropicProvider(**kwargs))
    if chosen == "google":
        from alpha_agents.providers.google_provider import GoogleProvider
        return cast(LLMProvider, GoogleProvider(**kwargs))
    raise ValueError(f"Unknown provider: {chosen!r}")


def list_providers() -> list[ProviderName]:
    """Return the providers that currently have API keys configured."""
    return settings.available_providers()
