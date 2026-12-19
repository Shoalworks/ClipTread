"""SQLite storage for tagged events (stdlib sqlite3, one connection per request)."""

import sqlite3
import uuid
from collections.abc import Iterator
from pathlib import Path

from app.config import settings
from app.events import Event, EventCreate, GameSummary

_SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id TEXT PRIMARY KEY,
    game_id TEXT NOT NULL,
    type TEXT NOT NULL,
    time_s REAL NOT NULL,
    team TEXT NOT NULL,
    cap_number INTEGER,
    source TEXT NOT NULL,
    confidence REAL,
    notes TEXT
);
CREATE INDEX IF NOT EXISTS events_game_time ON events (game_id, time_s);
"""


def connect(db_path: Path) -> sqlite3.Connection:
    """Open the database, creating its folder and the events table if needed."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    # FastAPI may run a sync dependency and its endpoint on different threadpool threads, so
    # allow cross-thread use. Each request still gets its own connection; none is shared.
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    return conn


def get_db() -> Iterator[sqlite3.Connection]:
    """FastAPI dependency: a connection for the duration of one request."""
    conn = connect(settings.db_path)
    try:
        yield conn
    finally:
        conn.close()


def create_event(conn: sqlite3.Connection, game_id: str, data: EventCreate) -> Event:
    event = Event(
        id=f"evt_{uuid.uuid4().hex[:12]}",
        game_id=game_id,
        source="human",
        confidence=None,
        **data.model_dump(),
    )
    with conn:
        conn.execute(
            "INSERT INTO events (id, game_id, type, time_s, team, cap_number, source,"
            " confidence, notes) VALUES (:id, :game_id, :type, :time_s, :team, :cap_number,"
            " :source, :confidence, :notes)",
            event.model_dump(),
        )
    return event


def list_events(conn: sqlite3.Connection, game_id: str) -> list[Event]:
    rows = conn.execute(
        "SELECT * FROM events WHERE game_id = ? ORDER BY time_s, rowid", (game_id,)
    ).fetchall()
    return [Event(**dict(row)) for row in rows]


def delete_event(conn: sqlite3.Connection, game_id: str, event_id: str) -> bool:
    """Delete one event. Returns False if it did not exist in that game."""
    with conn:
        cur = conn.execute("DELETE FROM events WHERE game_id = ? AND id = ?", (game_id, event_id))
    return cur.rowcount > 0


def list_games(conn: sqlite3.Connection) -> list[GameSummary]:
    rows = conn.execute(
        "SELECT game_id, COUNT(*) AS event_count FROM events GROUP BY game_id ORDER BY game_id"
    ).fetchall()
    return [GameSummary(**dict(row)) for row in rows]
