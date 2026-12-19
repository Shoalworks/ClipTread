import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import stats_cli, store
from app.events import Event, EventCreate
from app.main import app
from app.stats import compute_game_stats, format_table

_n = 0


def ev(type_: str, team: str, cap: int | None, source: str = "human", game: str = "g1") -> Event:
    global _n
    _n += 1
    return Event(
        id=f"e{_n}", game_id=game, type=type_, time_s=_n, team=team, cap_number=cap, source=source
    )


SAMPLE = [
    ev("shot", "home", 7),
    ev("goal", "home", 7),
    ev("goal", "home", 7),
    ev("shot", "home", 3),
    ev("shot", "home", None),
    ev("counterattack", "home", None),
    ev("exclusion", "away", 4),
    ev("exclusion", "away", 4),
    ev("exclusion", "home", 3),
    ev("goal", "away", 9),
    ev("goal", "home", 7, source="model"),
    ev("goal", "home", 7, game="other"),
]


def test_team_and_player_totals() -> None:
    stats = compute_game_stats("g1", SAMPLE, source="human")
    assert stats.event_count == 10
    home, away = stats.teams
    assert (home.team, away.team) == ("home", "away")
    assert home.shot_attempts == 5 and home.goals == 2 and home.shooting_pct == 40.0
    assert home.exclusions_committed == 1 and home.exclusions_drawn == 2
    assert away.exclusions_committed == 2 and away.exclusions_drawn == 1
    assert home.counterattacks == 1
    assert [p.cap_number for p in home.players] == [3, 7]
    cap3, cap7 = home.players
    assert cap7.shot_attempts == 3 and cap7.goals == 2 and cap7.shooting_pct == 66.7
    assert cap3.shot_attempts == 1 and cap3.shooting_pct == 0.0 and cap3.exclusions_committed == 1
    assert home.unknown_cap_events == 2
    assert home.unknown_cap.shot_attempts == 1 and home.unknown_cap.counterattacks == 1
    assert away.players[0].cap_number == 4 and away.players[0].shooting_pct is None


def test_source_filter_and_other_games() -> None:
    assert compute_game_stats("g1", SAMPLE).event_count == 11
    assert compute_game_stats("g1", SAMPLE, source="model").teams[0].goals == 1
    assert compute_game_stats("other", SAMPLE).event_count == 1


def test_empty_game() -> None:
    stats = compute_game_stats("nothing", [])
    assert stats.event_count == 0
    assert all(t.shooting_pct is None and t.players == [] for t in stats.teams)
    assert "(no events)" in format_table(stats)


def test_json_has_shooting_pct() -> None:
    data = compute_game_stats("g1", SAMPLE, source="human").model_dump(mode="json")
    assert data["teams"][0]["shooting_pct"] == 40.0
    assert data["teams"][0]["players"][1]["shooting_pct"] == 66.7


def test_table() -> None:
    table = format_table(compute_game_stats("g1", SAMPLE, source="human"))
    assert "HOME: 2 goals on 5 shots (40.0%)" in table
    assert "? = cap unknown (2 events)" in table


def test_cli_events_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "events.json"
    path.write_text(json.dumps([e.model_dump() for e in SAMPLE]))
    assert stats_cli.main(["g1", "--events", str(path), "--json", "--source", "human"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out[0]["game_id"] == "g1" and out[0]["event_count"] == 10


def test_cli_database_all_games(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "t.db"
    conn = store.connect(db)
    store.create_event(conn, "a", EventCreate(type="goal", time_s=1, team="home", cap_number=5))
    store.create_event(conn, "b", EventCreate(type="shot", time_s=1, team="away"))
    conn.close()
    assert stats_cli.main(["--db", str(db)]) == 0
    out = capsys.readouterr().out
    assert "Game a: 1 events" in out and "Game b: 1 events" in out


def test_cli_missing_db(tmp_path: Path) -> None:
    assert stats_cli.main(["--db", str(tmp_path / "none.db")]) == 1


@pytest.fixture
def client(tmp_path: Path) -> Iterator[TestClient]:
    def get_test_db() -> Iterator[sqlite3.Connection]:
        conn = store.connect(tmp_path / "api.db")
        try:
            yield conn
        finally:
            conn.close()

    app.dependency_overrides[store.get_db] = get_test_db
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_stats_route(client: TestClient) -> None:
    client.post(
        "/games/g1/events", json={"type": "goal", "time_s": 1, "team": "home", "cap_number": 2}
    )
    client.post(
        "/games/g1/events", json={"type": "shot", "time_s": 2, "team": "home", "cap_number": 2}
    )
    res = client.get("/games/g1/stats")
    assert res.status_code == 200
    home = res.json()["teams"][0]
    assert home["players"] == [
        {
            "shot_attempts": 2,
            "goals": 1,
            "exclusions_committed": 0,
            "counterattacks": 0,
            "shooting_pct": 50.0,
            "cap_number": 2,
        }
    ]
    assert client.get("/games/g1/stats?source=model").json()["event_count"] == 0
    assert client.get("/games/g1/stats?source=bogus").status_code == 422
