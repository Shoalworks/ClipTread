from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import store
from app.answer_key import build_answer_key
from app.events import Event
from app.main import app


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    db_path = tmp_path / "test.db"

    def get_test_db():
        conn = store.connect(db_path)
        try:
            yield conn
        finally:
            conn.close()

    app.dependency_overrides[store.get_db] = get_test_db
    yield TestClient(app)
    app.dependency_overrides.clear()


def _tag(client: TestClient, type_: str, time_s: float, team: str = "home") -> None:
    res = client.post(
        "/games/g1/events", json={"type": type_, "time_s": time_s, "team": team, "cap_number": 7}
    )
    assert res.status_code == 201


def test_answer_key_keeps_tags_in_range(client: TestClient) -> None:
    for type_, t in [("shot", 10.0), ("goal", 65.0), ("turnover", 90.0), ("counterattack", 200.0)]:
        _tag(client, type_, t)
    res = client.get(
        "/games/g1/answer-key",
        params={"clip_start_s": 60, "clip_end_s": 120, "description": "Q1, tagged by Jonathan"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["game_id"] == "g1"
    assert body["clip_start_s"] == 60
    assert body["clip_end_s"] == 120
    assert body["description"] == "Q1, tagged by Jonathan"
    assert body["ambiguous_s"] == []
    assert [(e["type"], e["time_s"]) for e in body["events"]] == [
        ("goal", 65.0),
        ("turnover", 90.0),
    ]


def test_answer_key_rejects_backwards_range(client: TestClient) -> None:
    res = client.get("/games/g1/answer-key", params={"clip_start_s": 100, "clip_end_s": 50})
    assert res.status_code == 422


def test_answer_key_requires_range(client: TestClient) -> None:
    assert client.get("/games/g1/answer-key").status_code == 422


def test_answer_key_drops_model_events() -> None:
    events = [
        Event(id="a", game_id="g", type="shot", time_s=5, team="home", source="model"),
        Event(id="b", game_id="g", type="shot", time_s=6, team="away"),
    ]
    key = build_answer_key("g", events, 0, 10)
    assert [e.id for e in key.events] == ["b"]
