import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import stats_cli, store
from app.events import Event, EventCreate
from app.main import app
from app.stats import PlayerStats, TeamStats, compute_game_stats, format_table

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
    ev("counterattack", "home", None),  # retired type: counts as a fast break
    ev("fast_break", "home", 3),
    ev("exclusion", "away", 4),
    ev("exclusion", "away", 4),
    ev("exclusion", "home", 3),
    ev("goal", "away", 9),
    ev("goal", "home", 7, source="model"),
    ev("goal", "home", 7, game="other"),
]


def test_team_and_player_totals() -> None:
    stats = compute_game_stats("g1", SAMPLE, source="human")
    assert stats.event_count == 11
    home, away = stats.teams
    assert (home.team, away.team) == ("home", "away")
    assert home.shot_attempts == 5 and home.goals == 2 and home.shooting_pct == 40.0
    assert home.exclusions_committed == 1 and home.exclusions_drawn == 2
    assert away.exclusions_committed == 2 and away.exclusions_drawn == 1
    assert home.fast_breaks == 2
    assert [p.cap_number for p in home.players] == [3, 7]
    cap3, cap7 = home.players
    assert cap7.shot_attempts == 3 and cap7.goals == 2 and cap7.shooting_pct == 66.7
    assert cap3.shot_attempts == 1 and cap3.shooting_pct == 0.0 and cap3.exclusions_committed == 1
    assert home.unknown_cap_events == 2
    assert home.unknown_cap.shot_attempts == 1 and home.unknown_cap.fast_breaks == 1
    assert away.players[0].cap_number == 4 and away.players[0].shooting_pct is None


def test_source_filter_and_other_games() -> None:
    assert compute_game_stats("g1", SAMPLE).event_count == 12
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
    assert out[0]["game_id"] == "g1" and out[0]["event_count"] == 11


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
            "fast_breaks": 0,
            "turnovers": 0,
            "shooting_pct": 50.0,
            "cap_number": 2,
        }
    ]
    assert client.get("/games/g1/stats?source=model").json()["event_count"] == 0
    assert client.get("/games/g1/stats?source=bogus").status_code == 422


def test_team_stats_do_not_share_defaults() -> None:
    a, b = TeamStats(team="home"), TeamStats(team="away")
    a.unknown_cap.goals += 1
    a.players.append(PlayerStats(cap_number=1))
    assert b.unknown_cap.goals == 0 and b.players == []


def test_both_teams_player_lists() -> None:
    events = [ev("goal", "away", 9), ev("shot", "home", 2), ev("shot", "away", 1)]
    home, away = compute_game_stats("g1", events).teams
    assert [p.cap_number for p in home.players] == [2]
    assert [p.cap_number for p in away.players] == [1, 9]
    assert away.players[1].goals == 1 and away.players[1].shooting_pct == 100.0


def test_shooting_pct_rounding() -> None:
    events = [ev("goal", "home", 5)] + [ev("shot", "home", 5) for _ in range(2)]
    assert compute_game_stats("g1", events).teams[0].shooting_pct == 33.3


def test_cli_requested_game_without_events(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "events.json"
    path.write_text(json.dumps([e.model_dump() for e in SAMPLE]))
    assert stats_cli.main(["missing", "--events", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Game missing: 0 events" in out and out.count("(no events)") == 2


def test_cli_only_reports_requested_games(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = tmp_path / "events.json"
    path.write_text(json.dumps([e.model_dump() for e in SAMPLE]))
    assert stats_cli.main(["other", "--events", str(path), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert [g["game_id"] for g in out] == ["other"] and out[0]["event_count"] == 1


@pytest.mark.parametrize("content", ["", "not json", '[{"id": "x"}]', '{"a": 1}'])
def test_cli_invalid_events_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str
) -> None:
    path = tmp_path / "events.json"
    path.write_text(content)
    assert stats_cli.main(["--events", str(path)]) == 1
    err = capsys.readouterr().err
    assert err.startswith("Invalid events file") and err.count("\n") == 1


def test_cli_empty_events_list(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "events.json"
    path.write_text("[]")
    assert stats_cli.main(["--events", str(path)]) == 1
    assert "No tagged events found." in capsys.readouterr().err


def test_cli_missing_events_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert stats_cli.main(["--events", str(tmp_path / "nope.json")]) == 1
    assert "No such file" in capsys.readouterr().err


def test_stats_route_nested_shooting_pct_and_empty_game(client: TestClient) -> None:
    client.post("/games/g2/events", json={"type": "goal", "time_s": 1, "team": "away"})
    body = client.get("/games/g2/stats").json()
    home, away = body["teams"]
    assert home["shooting_pct"] is None and home["unknown_cap"]["shooting_pct"] is None
    assert away["shooting_pct"] == 100.0 and away["unknown_cap"]["shooting_pct"] == 100.0
    empty = client.get("/games/none/stats").json()
    assert empty["event_count"] == 0 and all(t["players"] == [] for t in empty["teams"])


def test_turnovers() -> None:
    events = [ev("turnover", "home", 5), ev("turnover", "home", None), ev("turnover", "away", 2)]
    home, away = compute_game_stats("g1", events).teams
    assert home.turnovers == 2 and away.turnovers == 1
    assert home.players[0].cap_number == 5 and home.players[0].turnovers == 1
    assert home.unknown_cap.turnovers == 1
    assert home.shot_attempts == 0
    assert "turnovers 2" in format_table(compute_game_stats("g1", events))
