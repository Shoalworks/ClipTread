import csv
import io
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from app.events import Event
from app.shot_report import (
    load_shots,
    parse_player,
    parse_reviewed,
    player_stats,
    raw_outcome,
    shots_for,
    shots_from_raw,
    track_id_from_notes,
)
from app.shot_report_cli import main


def raw(i: int, t: float, team: str, outcome: str, track: int | None) -> dict:
    shooter = f"shooter: track {track} (red cap, home), 0.40 box from ball, conf 0.80"
    return {
        "id": f"g-shot-{i:04d}",
        "game_id": "g",
        "type": "shot",
        "time_s": t,
        "team": team,
        "cap_number": None,
        "source": "model",
        "confidence": 0.7,
        "notes": f"auto: left goal, {outcome}, peak 1.2 fw/s"
        + (f"; {shooter}" if track is not None else "; shooter: unknown (no ball)"),
    }


RAW = [
    raw(1, 10.0, "home", "reached goal", 4),
    raw(2, 30.0, "home", "did not reach goal (blocked?)", 4),
    raw(3, 50.0, "away", "stopped at goal (saved or blocked?)", 9),
    raw(4, 70.0, "away", "lost near goal", None),
]


def write(path: Path, data: object) -> Path:
    path.write_text(json.dumps(data))
    return path


def reviewed_file() -> dict:
    goal = {**RAW[0], "type": "goal", "cap_number": 7, "outcome": "goal", "shot_type": "skip"}
    blocked = {**RAW[1], "cap_number": 7, "outcome": "blocked", "shot_type": None}
    missed = {**RAW[2], "cap_number": 3, "outcome": "missed"}
    added = {
        "id": "h1",
        "game_id": "g",
        "type": "shot",
        "time_s": 90.0,
        "team": "home",
        "cap_number": 7,
        "source": "human",
        "outcome": "saved",
    }
    # RAW[3] was rejected, so it is left out.
    return {
        "format": "cliptread-shot-review/1",
        "game_id": "g",
        "events": [goal, blocked, missed, added],
        "shots": [{"anything": "ignored"}],
    }


def test_track_id_and_raw_outcome_come_from_notes() -> None:
    shots = shots_from_raw([Event(**r) for r in RAW])
    assert [s.track_id for s in shots] == [4, 4, 9, None]
    assert [s.outcome for s in shots] == [None, "blocked", "saved", None]
    assert track_id_from_notes(None) is None
    assert raw_outcome(shots[0].event.model_copy(update={"type": "goal"})) == "goal"


def test_raw_stats_group_by_track_until_caps_are_set() -> None:
    lines = player_stats(shots_from_raw([Event(**r) for r in RAW]), "raw")
    got = [
        (s.team, s.cap_number, s.track_id, s.shots, s.blocked, s.saved, s.unknown) for s in lines
    ]
    assert got == [
        ("home", None, 4, 2, 1, 0, 1),
        ("away", None, 9, 1, 0, 1, 0),
        ("away", None, None, 1, 0, 0, 1),
    ]
    assert all(s.data == "raw" for s in lines)


def test_reviewed_file_wins_and_keys_players_by_cap(tmp_path: Path) -> None:
    det = write(tmp_path / "g.assigned.events.json", RAW)
    write(tmp_path / "g.reviewed.json", reviewed_file())
    shots, data, src = load_shots(det)
    assert (data, src.name) == ("reviewed", "g.reviewed.json")
    lines = player_stats(shots, data)
    got = [(s.team, s.cap_number, s.shots, s.goals, s.saved, s.blocked, s.missed) for s in lines]
    assert got == [("home", 7, 3, 1, 1, 1, 0), ("away", 3, 1, 0, 0, 0, 1)]
    assert lines[0].shooting_pct == 33.3


def test_reviewed_list_and_goal_outcome_fix_type() -> None:
    row = {**RAW[1], "cap_number": 2, "outcome": "goal"}
    [shot] = parse_reviewed(json.dumps([row]).encode())
    assert shot.event.type == "goal" and shot.outcome == "goal"


def test_falls_back_to_raw_without_a_reviewed_file(tmp_path: Path) -> None:
    det = write(tmp_path / "g.events.json", RAW)
    _, data, src = load_shots(det)
    assert (data, src) == ("raw", det)


def test_parse_player() -> None:
    assert parse_player("home:7").cap_number == 7
    assert parse_player("AWAY:12").team == "away"
    assert parse_player("t15").track_id == 15
    for bad in ("7", "red:7", "home:x"):
        with pytest.raises(ValueError):
            parse_player(bad)


def test_track_matches_on_either_team() -> None:
    flipped = {**RAW[2], "team": "home"}  # same track 9, other goal attacked
    shots = shots_from_raw([Event(**r) for r in [*RAW, flipped]])
    assert len(shots_for(shots, parse_player("t9"))) == 2
    assert shots_for(shots, parse_player("home:7")) == []


def test_stats_cli_writes_csv(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    det = write(tmp_path / "g.events.json", RAW)
    assert main(["stats", str(det)]) == 0
    rows = list(csv.DictReader(io.StringIO(capsys.readouterr().out)))
    assert rows[0]["track_id"] == "4" and rows[0]["cap_number"] == ""
    assert rows[0]["shots"] == "2" and rows[0]["shooting_pct"] == "0.0"

    write(tmp_path / "g.reviewed.json", reviewed_file())
    out = tmp_path / "stats.csv"
    assert main(["stats", str(det), "-o", str(out)]) == 0
    rows = list(csv.DictReader(out.open()))
    assert [(r["team"], r["cap_number"], r["goals"], r["data"]) for r in rows] == [
        ("home", "7", "1", "reviewed"),
        ("away", "3", "0", "reviewed"),
    ]


def test_reel_dry_run_prints_one_ffmpeg_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    det = write(tmp_path / "g.events.json", RAW)
    code = main(["reel", str(det), "t4", "--video", "My Game.mp4", "--dry-run"])
    assert code == 0
    cmd = capsys.readouterr().out.strip()
    assert cmd.startswith("ffmpeg ") and cmd.count("-ss ") == 2
    assert '"My Game.mp4"' in cmd and "g_track4.mp4" in cmd


def test_reel_reports_a_player_with_no_shots(tmp_path: Path) -> None:
    det = write(tmp_path / "g.events.json", RAW)
    assert main(["reel", str(det), "home:99", "--video", "x.mp4", "--dry-run"]) == 1
    assert main(["reel", str(det), "nobody", "--video", "x.mp4", "--dry-run"]) == 2


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_reel_cuts_a_real_video(tmp_path: Path) -> None:
    video = tmp_path / "game.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x90:rate=10:duration=40"]
        + ["-c:v", "libx264", "-pix_fmt", "yuv420p", str(video)],
        check=True,
    )
    rows = [{**RAW[0], "time_s": 10.0}, {**RAW[1], "time_s": 30.0}]
    det = write(tmp_path / "g.events.json", rows)
    out = tmp_path / "reel.mp4"
    argv = ["reel", str(det), "t4", "--video", str(video), "-o", str(out), "--no-audio"]
    assert main([*argv, "--lead-in", "2", "--tail", "1"]) == 0
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0"]
        + [str(out)],
        capture_output=True,
        text=True,
        check=True,
    )
    assert float(probe.stdout) == pytest.approx(6.0, abs=0.3)  # two 3 s clips
