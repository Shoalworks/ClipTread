import json
import shutil
import subprocess
from pathlib import Path

import pytest

from app import store
from app.events import Event, EventCreate
from app.highlights import ClipOptions, build_clips, build_plan, ffmpeg_command, ffmpeg_commands
from app.highlights_cli import main


def ev(
    id: str,
    time_s: float,
    type: str = "shot",
    team: str = "home",
    cap: int | None = 7,
    source: str = "human",
    game_id: str = "g1",
) -> Event:
    return Event.model_validate(
        {
            "id": id,
            "game_id": game_id,
            "type": type,
            "time_s": time_s,
            "team": team,
            "cap_number": cap,
            "source": source,
        }
    )


def test_clip_window_uses_lead_in_and_tail() -> None:
    [clip] = build_clips([ev("a", 100)], ClipOptions(lead_in_s=6, tail_s=2))
    assert (clip.start_s, clip.end_s, clip.duration_s) == (94, 102, 8)
    assert clip.event_ids == ["a"]


def test_start_clamps_to_zero_and_end_to_duration() -> None:
    clips = build_clips(
        [ev("a", 2), ev("b", 99), ev("c", 120)],
        ClipOptions(lead_in_s=5, tail_s=3, video_duration_s=100),
    )
    assert [(c.start_s, c.end_s) for c in clips] == [(0, 5), (94, 100)]  # c is past the end


def test_overlapping_clips_merge_in_time_order() -> None:
    clips = build_clips(
        [ev("goal", 104, "goal"), ev("shot", 100), ev("later", 200)],
        ClipOptions(lead_in_s=5, tail_s=3),
    )
    assert [(c.start_s, c.end_s) for c in clips] == [(95, 107), (195, 203)]
    assert clips[0].event_ids == ["shot", "goal"]
    assert clips[0].event_types == ["shot", "goal"]


def test_touching_clips_merge_and_merge_gap_widens() -> None:
    events = [ev("a", 10), ev("b", 18), ev("c", 30)]  # windows 5-13, 13-21, 25-33
    tight = build_clips(events, ClipOptions(lead_in_s=5, tail_s=3))
    assert [(c.start_s, c.end_s) for c in tight] == [(5, 21), (25, 33)]
    loose = build_clips(events, ClipOptions(lead_in_s=5, tail_s=3, merge_gap_s=4))
    assert [(c.start_s, c.end_s) for c in loose] == [(5, 33)]


def test_plan_has_team_and_player_reels() -> None:
    events = [
        ev("h7a", 50, cap=7),
        ev("h7b", 300, "goal", cap=7),
        ev("h3", 120, cap=3),
        ev("hx", 400, "counterattack", cap=None),
        ev("a2", 200, "exclusion", team="away", cap=2),
        ev("other", 10, game_id="g2"),
    ]
    plan = build_plan("g1", events, ClipOptions())
    assert [r.name for r in plan.teams] == ["home_team", "away_team"]
    assert [r.name for r in plan.players] == ["home_cap03", "home_cap07", "away_cap02"]
    home = plan.teams[0]
    assert home.cap_number is None
    assert [c.event_ids for c in home.clips] == [["h7a"], ["h3"], ["h7b"], ["hx"]]
    assert home.total_s == 32
    cap7 = plan.players[1]
    assert (cap7.team, cap7.cap_number) == ("home", 7)
    assert [c.event_ids for c in cap7.clips] == [["h7a"], ["h7b"]]


def test_plan_filters_by_type_and_source() -> None:
    events = [ev("s", 10), ev("g", 50, "goal"), ev("m", 90, "goal", source="model")]
    plan = build_plan("g1", events, ClipOptions(types=["goal"], source="human"))
    assert [c.event_ids for c in plan.teams[0].clips] == [["g"]]
    assert plan.players[0].name == "home_cap07"


def test_plan_without_events_is_empty() -> None:
    plan = build_plan("g1", [], ClipOptions())
    assert plan.teams == [] and plan.players == []


def test_ffmpeg_command_cuts_and_concats_each_clip() -> None:
    plan = build_plan("g1", [ev("a", 10), ev("b", 100)], ClipOptions())
    cmd = ffmpeg_command(plan.teams[0], "My Game.mp4", "out/home.mp4")
    assert cmd.startswith("ffmpeg ")
    assert '-ss 5.000 -t 8.000 -i "My Game.mp4"' in cmd
    assert '-ss 95.000 -t 8.000 -i "My Game.mp4"' in cmd
    assert '"[0:v][0:a][1:v][1:a]concat=n=2:v=1:a=1[v][a]"' in cmd
    assert cmd.endswith('"out/home.mp4"')

    silent = ffmpeg_command(plan.teams[0], "game.mp4", "o.mp4", audio=False)
    assert '"[0:v][1:v]concat=n=2:v=1:a=0[v]"' in silent
    assert "[a]" not in silent


def test_ffmpeg_commands_file_has_one_line_per_reel() -> None:
    plan = build_plan("g1", [ev("a", 10), ev("b", 20, team="away", cap=None)], ClipOptions())
    text = ffmpeg_commands(plan, "game.mp4", "reels")
    commands = [line for line in text.splitlines() if line.startswith("ffmpeg ")]
    assert len(commands) == 3  # home team, away team, home cap 7
    assert '"reels/g1_home_cap07.mp4"' in text


def test_ffmpeg_rejects_paths_shells_would_expand() -> None:
    plan = build_plan("g1", [ev("a", 10)], ClipOptions())
    with pytest.raises(ValueError, match=r"\$"):
        ffmpeg_command(plan.teams[0], "$HOME/game.mp4", "o.mp4")


def test_cli_reads_events_file_and_writes_outputs(tmp_path: Path) -> None:
    events_file = tmp_path / "events.json"
    events_file.write_text(json.dumps([ev("a", 10).model_dump(), ev("b", 12).model_dump()]))
    out, cmds = tmp_path / "clips.json", tmp_path / "reels.sh"
    code = main(
        ["g1", "--events", str(events_file), "--tail", "1", "-o", str(out), "--ffmpeg", str(cmds)]
    )
    assert code == 0
    plan = json.loads(out.read_text(encoding="utf-8"))
    assert plan["teams"][0]["clips"] == [
        {"start_s": 5, "end_s": 13, "duration_s": 8, "event_ids": ["a", "b"],
         "event_types": ["shot", "shot"]}
    ]  # fmt: skip
    assert plan["options"]["tail_s"] == 1
    assert '-i "game.mp4"' in cmds.read_text(encoding="utf-8")


def test_cli_reads_database(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db = tmp_path / "t.db"
    conn = store.connect(db)
    store.create_event(conn, "g1", EventCreate(type="goal", time_s=40, team="away", cap_number=9))
    conn.close()
    assert main(["g1", "--db", str(db)]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert [r["name"] for r in plan["players"]] == ["away_cap09"]


def test_cli_errors(tmp_path: Path) -> None:
    assert main(["g1", "--db", str(tmp_path / "missing.db")]) == 1
    empty = tmp_path / "e.json"
    empty.write_text("[]")
    assert main(["g1", "--events", str(empty)]) == 1
    assert main(["g1", "--events", str(empty), "--lead-in", "-1"]) == 2


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_generated_command_runs_on_a_synthetic_video(tmp_path: Path) -> None:
    """End to end on a 20 s generated test pattern (no real footage)."""
    video = tmp_path / "pattern.mp4"
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10:duration=20",
         "-f", "lavfi", "-i", "sine=duration=20", "-shortest", str(video)],
        check=True,
    )  # fmt: skip
    plan = build_plan("g1", [ev("a", 5), ev("b", 15)], ClipOptions(lead_in_s=2, tail_s=1))
    out = tmp_path / "reel.mp4"
    cmd = ffmpeg_command(plan.teams[0], str(video), str(out)).replace("ffmpeg ", "ffmpeg -v error ")
    subprocess.run(cmd, shell=True, check=True)
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(out)],
        check=True,
        capture_output=True,
        text=True,
    )
    assert float(probe.stdout) == pytest.approx(6, abs=0.3)  # two 3 s clips
