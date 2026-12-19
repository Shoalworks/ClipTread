import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import store
from app.config import Settings
from app.main import app


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    db_path = tmp_path / "sub" / "test.db"

    def get_test_db() -> Iterator[sqlite3.Connection]:
        conn = store.connect(db_path)
        try:
            yield conn
        finally:
            conn.close()

    app.dependency_overrides[store.get_db] = get_test_db
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_create_and_list_sorted(client: TestClient) -> None:
    late = client.post("/games/g1/events", json={"type": "goal", "time_s": 30, "team": "home"})
    assert late.status_code == 201
    body = late.json()
    assert body["id"].startswith("evt_") and len(body["id"]) == 16
    assert body["game_id"] == "g1"
    assert body["source"] == "human"
    assert body["confidence"] is None
    assert body["cap_number"] is None
    early = client.post(
        "/games/g1/events",
        json={"type": "shot", "time_s": 5.5, "team": "away", "cap_number": 7, "notes": "x"},
    )
    assert early.status_code == 201

    events = client.get("/games/g1/events").json()
    assert [e["time_s"] for e in events] == [5.5, 30]
    assert events[0]["cap_number"] == 7
    assert events[0]["notes"] == "x"
    assert client.get("/games/other/events").json() == []


def test_delete(client: TestClient) -> None:
    event_id = client.post(
        "/games/g1/events", json={"type": "exclusion", "time_s": 1, "team": "home"}
    ).json()["id"]
    assert client.delete(f"/games/g2/events/{event_id}").status_code == 404
    res = client.delete(f"/games/g1/events/{event_id}")
    assert res.status_code == 204
    assert res.content == b""
    assert client.get("/games/g1/events").json() == []
    assert client.delete(f"/games/g1/events/{event_id}").status_code == 404


def test_list_games(client: TestClient) -> None:
    assert client.get("/games").json() == []
    for game in ["b", "a", "b"]:
        client.post(f"/games/{game}/events", json={"type": "shot", "time_s": 0, "team": "home"})
    assert client.get("/games").json() == [
        {"game_id": "a", "event_count": 1},
        {"game_id": "b", "event_count": 2},
    ]


def test_create_turnover(client: TestClient) -> None:
    res = client.post(
        "/games/g1/events", json={"type": "turnover", "time_s": 42, "team": "away", "cap_number": 9}
    )
    assert res.status_code == 201
    assert res.json()["type"] == "turnover"
    assert client.get("/games/g1/events").json()[0]["type"] == "turnover"


@pytest.mark.parametrize(
    "payload",
    [
        {"type": "penalty", "time_s": 1, "team": "home"},
        {"type": "shot", "time_s": -1, "team": "home"},
        {"type": "shot", "time_s": 1, "team": "neutral"},
        {"type": "shot", "time_s": 1, "team": "home", "cap_number": 0},
        {"type": "shot", "time_s": 1, "team": "home", "cap_number": 100},
    ],
)
def test_create_rejects_invalid_body(client: TestClient, payload: dict[str, object]) -> None:
    assert client.post("/games/g1/events", json=payload).status_code == 422


@pytest.mark.parametrize("game_id", ["bad.id", "a" * 101, "sp ace"])
def test_rejects_invalid_game_id(client: TestClient, game_id: str) -> None:
    assert client.get(f"/games/{game_id}/events").status_code == 422


def test_cors_allows_delete(client: TestClient) -> None:
    res = client.options(
        "/games/g1/events/evt_1",
        headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "DELETE"},
    )
    assert res.status_code == 200
    assert "DELETE" in res.headers["access-control-allow-methods"]


def test_default_dependency_uses_db_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    db_path = tmp_path / "nested" / "x.db"
    monkeypatch.setenv("CLIPTREAD_DB_PATH", str(db_path))
    monkeypatch.setattr(store, "settings", Settings())
    gen = store.get_db()
    conn = next(gen)
    assert conn.execute("SELECT COUNT(*) FROM events").fetchone()[0] == 0
    gen.close()
    assert db_path.exists()
