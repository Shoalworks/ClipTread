"""ClipTread API entry point.

Run locally with `uv run fastapi dev` from the backend/ folder.
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.events import EVENT_TYPES

app = FastAPI(title="ClipTread API", version=settings.version)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check used by the frontend and CI."""
    return {"status": "ok", "version": settings.version}


@app.get("/event-types")
def event_types() -> list[str]:
    """The event types a tagger can create. See docs/event-schema.md."""
    return list(EVENT_TYPES)
