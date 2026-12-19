"""Settings read from environment variables, with local-dev defaults."""

import os
from dataclasses import dataclass, field


def _split(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    version: str = "0.1.0"
    cors_origins: list[str] = field(
        default_factory=lambda: _split(os.getenv("CLIPTREAD_CORS_ORIGINS", "http://localhost:3000"))
    )


settings = Settings()
