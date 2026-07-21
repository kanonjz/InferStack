from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration loaded from ``INFERSTACK_*`` environment variables.

    Validation happens during startup so invalid limits fail fast rather than causing
    surprising queue behavior under load. Secrets remain optional to support trusted
    development networks, but public deployments should configure both API keys.
    """

    model_config = SettingsConfigDict(env_prefix="INFERSTACK_", case_sensitive=False)

    vllm_base_url: str = "http://vllm:8000"
    upstream_api_key: str | None = None
    public_api_key: str | None = None
    max_concurrent_requests: int = Field(default=32, ge=1)
    max_queue_size: int = Field(default=128, ge=0)
    queue_timeout_seconds: float = Field(default=30.0, gt=0)
    upstream_timeout_seconds: float = Field(default=600.0, gt=0)
    connect_timeout_seconds: float = Field(default=10.0, gt=0)
    health_timeout_seconds: float = Field(default=2.0, gt=0)
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    """Construct settings once; environment changes require a process restart."""
    return Settings()


"""Validated environment configuration for the gateway process."""
