"""Runtime configuration loaded from environment / .env file."""

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ProviderName = Literal["openai", "anthropic", "google"]


class Settings(BaseSettings):
    """Project-wide settings. Reads from environment and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="",
        extra="ignore",
    )

    # LLM providers (at least one must be set at runtime)
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    google_api_key: str | None = None

    # Data sources
    fred_api_key: str | None = None
    news_api_key: str | None = None
    sec_user_agent: str = "Alpha-Agents research"

    # Runtime
    alpha_agents_default_provider: ProviderName = Field(default="anthropic")
    alpha_agents_cache_dir: Path = Field(default=Path("./data/cache"))
    alpha_agents_log_level: str = Field(default="INFO")

    def available_providers(self) -> list[ProviderName]:
        """Return the list of providers that have API keys configured."""
        available: list[ProviderName] = []
        if self.openai_api_key:
            available.append("openai")
        if self.anthropic_api_key:
            available.append("anthropic")
        if self.google_api_key:
            available.append("google")
        return available


settings = Settings()
