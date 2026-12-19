"""Settings read from environment variables, with local-dev defaults."""

import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]


def _db_path() -> Path:
    path = Path(os.getenv("CLIPTREAD_DB_PATH", "data/cliptread.db"))
    return path if path.is_absolute() else BACKEND_DIR / path


def _split(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


@dataclass(frozen=True)
class Settings:
    version: str = "0.1.0"
    cors_origins: list[str] = field(
        default_factory=lambda: _split(os.getenv("CLIPTREAD_CORS_ORIGINS", "http://localhost:3000"))
    )
    db_path: Path = field(default_factory=_db_path)


settings = Settings()
