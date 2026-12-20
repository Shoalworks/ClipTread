"""ClipTread API entry point.

Run locally with `uv run fastapi dev` from the backend/ folder.
"""

import sqlite3
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Path, Query, Response, status
from fastapi.middleware.cors import CORSMiddleware

from app import drive, store
from app.answer_key import AnswerKey, build_answer_key
from app.config import settings
from app.events import EVENT_TYPES, Event, EventCreate, GameSummary, Source
from app.stats import GameStats, compute_game_stats

app = FastAPI(title="ClipTread API", version=settings.version)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

app.include_router(drive.router)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check used by the frontend and CI."""
    return {"status": "ok", "version": settings.version}


@app.get("/event-types")
def event_types() -> list[str]:
    """The event types a tagger can create. See docs/event-schema.md."""
    return list(EVENT_TYPES)


Db = Annotated[sqlite3.Connection, Depends(store.get_db)]
GameId = Annotated[str, Path(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")]


@app.get("/games")
def list_games(db: Db) -> list[GameSummary]:
    """Games that have tagged events, with event counts, sorted by game_id."""
    return store.list_games(db)


@app.get("/games/{game_id}/events")
def list_events(game_id: GameId, db: Db) -> list[Event]:
    """All events for a game, sorted by time."""
    return store.list_events(db, game_id)


@app.get("/games/{game_id}/stats")
def game_stats(game_id: GameId, db: Db, source: Source | None = None) -> GameStats:
    """Team and per-player stats for a game. `source` limits it to human or model tags."""
    return compute_game_stats(game_id, store.list_events(db, game_id), source)


@app.get("/games/{game_id}/answer-key")
def answer_key(
    game_id: GameId,
    db: Db,
    clip_start_s: Annotated[float, Query(ge=0)],
    clip_end_s: Annotated[float, Query(gt=0)],
    description: Annotated[str, Query(max_length=1000)] = "",
) -> AnswerKey:
    """Human tags in the tagged range, in the label format `cliptread_ml score` reads."""
    try:
        return build_answer_key(
            game_id, store.list_events(db, game_id), clip_start_s, clip_end_s, description
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/games/{game_id}/events", status_code=status.HTTP_201_CREATED)
def create_event(game_id: GameId, body: EventCreate, db: Db) -> Event:
    """Tag a new event. The server assigns the id and marks it as human-made."""
    return store.create_event(db, game_id, body)


@app.delete("/games/{game_id}/events/{event_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_event(game_id: GameId, event_id: str, db: Db) -> Response:
    """Delete one event, e.g. to undo a mistaken tag."""
    if not store.delete_event(db, game_id, event_id):
        raise HTTPException(status_code=404, detail="Event not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)
