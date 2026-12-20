"""Shot review page: build it from a synthetic clip, and read an export back."""

import json
import shutil

import cv2
import numpy as np
import pytest

from cliptread_ml.events import Event, save_events
from cliptread_ml.review import (
    FORMAT,
    build_review,
    load_reviewed,
    main,
    model_notes,
    outcome_guess,
    shooter_from_notes,
    summarize,
)
from cliptread_ml.track_players import PlayersFile, PlayerTrack

W, H, FPS = 320, 180, 30


@pytest.fixture
def inputs(tmp_path):
    video = tmp_path / "clip.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(4 * FPS):
        frame = np.full((H, W, 3), (160, 110, 30), np.uint8)
        cv2.circle(frame, (100 + i, 90), 5, (0, 220, 240), -1)
        out.write(frame)
    out.release()

    events = [
        Event(
            "game-x-shot-0001",
            "game-x",
            "shot",
            2.0,
            "home",
            confidence=0.8,
            notes="auto: right goal, reached goal, peak 0.9 fw/s; shooter: track 3 (red cap, home)",
        ),
        Event("game-x-shot-0002", "game-x", "shot", 3.5, "away", confidence=0.3, notes=None),
    ]
    save_events(events, tmp_path / "clip.events.json")
    assignments = [
        {
            "event_id": "game-x-shot-0001",
            "track_id": 3,
            "cap_colour": "red",
            "team": "home",
            "confidence": 0.7,
            "ball_xy": [160.0, 90.0],
            "runner_up": 4,
            "reason": "closest swimmer to the ball",
        }
    ]
    (tmp_path / "assign.json").write_text(json.dumps(assignments))
    boxes = [[round(0.1 * i, 3), 140.0, 70.0, 170.0, 110.0, 0.9] for i in range(41)]
    tracks = [
        PlayerTrack(3, "red", "home", {"red": 40}, 0.0, 4.0, boxes),
        PlayerTrack(
            4,
            "white",
            "away",
            {"white": 40},
            0.0,
            4.0,
            [[b[0], 40, 40, 70, 80, 0.9] for b in boxes],
        ),
    ]
    PlayersFile("clip.mp4", 10.0, W, H, tracks).save(tmp_path / "clip.players.json")
    return tmp_path


def page_data(folder):
    html = (folder / "index.html").read_text(encoding="utf-8")
    start = html.index("const DATA = ") + len("const DATA = ")
    return json.loads(html[start : html.index(";\nconst KEY")])


def test_guesses_from_detector_notes():
    assert outcome_guess("auto: left goal, reached goal, peak") is None
    assert outcome_guess("auto: left goal, camera went to mid-pool (goal?), peak") == "goal"
    assert outcome_guess("auto: stopped at goal (saved or blocked?)") == "saved"
    assert outcome_guess("auto: did not reach goal (blocked?)") == "blocked"
    assert outcome_guess(None) is None
    assert shooter_from_notes("auto: x; shooter: track 13 (red cap, home), 0.2 box") == 13
    assert shooter_from_notes("shooter: unknown (no ball)") is None
    notes = "auto: x; shooter: track 1 (white cap, away); track team away differs from event team"
    assert model_notes(notes) == "auto: x"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_build_cuts_clips_and_stills(inputs):
    out = inputs / "review"
    data = build_review(
        str(inputs / "clip.mp4"),
        str(inputs / "clip.events.json"),
        out,
        str(inputs / "assign.json"),
        str(inputs / "clip.players.json"),
    )
    first, second = data["shots"]
    assert first["src"] == "clips/game-x-shot-0001.mp4"
    assert (out / first["src"]).stat().st_size > 0
    assert (first["clip_start"], first["release"]) == (0.0, 2.0)  # starts at 0 s, clamped
    assert second["clip_end"] == pytest.approx(4.0, abs=0.05)  # clamped to the video end
    assert (out / "stills" / "game-x-shot-0001.jpg").exists()
    assert first["shooter"]["track"] == 3 and first["shooter"]["runner_up"] == 4
    assert [c["track"] for c in first["candidates"]] == [3, 4]
    assert first["outcome_guess"] is None
    assert first["team_check"] is False
    assert first["notes"] == "auto: right goal, reached goal, peak 0.9 fw/s"
    assert data["teams"] == {"home": "home (red caps)", "away": "away (white caps)"}
    assert page_data(out)["shots"][0]["id"] == "game-x-shot-0001"


def test_build_without_clips_plays_the_whole_video(inputs):
    out = inputs / "review"
    video, events = str(inputs / "clip.mp4"), str(inputs / "clip.events.json")
    data = build_review(video, events, out, clips=False)
    first = data["shots"][0]
    assert first["src"] == "../clip.mp4"
    assert (first["clip_start"], first["release"]) == (0.0, 2.0)
    assert data["shots"][1]["clip_end"] == pytest.approx(4.0, abs=0.05)
    assert first["shooter"]["track"] == 3  # from notes when there is no assignments file
    assert "__DATA__" not in (out / "index.html").read_text(encoding="utf-8")


def reviewed() -> dict:
    model = {"team": "home", "shooter_track": 3, "outcome_guess": "goal", "cap_number": None}
    return {
        "format": FORMAT,
        "game_id": "game-x",
        "events": [
            {
                "id": "game-x-shot-0001",
                "game_id": "game-x",
                "type": "goal",
                "time_s": 2.0,
                "team": "home",
                "cap_number": 7,
                "source": "model",
                "confidence": 0.8,
                "notes": "shooter: track 3 (red cap); outcome: goal",
                "outcome": "goal",
                "shot_type": "drive",
            },
            {
                "id": "game-x-added-001",
                "game_id": "game-x",
                "type": "shot",
                "time_s": 3.0,
                "team": "away",
                "cap_number": None,
                "source": "human",
                "confidence": None,
                "notes": None,
                "outcome": "saved",
                "shot_type": None,
            },
        ],
        "shots": [
            {
                "id": "game-x-shot-0001",
                "model": model,
                "review": {"status": "kept", "team": "home", "track": 3, "outcome": "goal"},
                "changed": ["cap_number", "shot_type"],
            },
            {
                "id": "game-x-shot-0002",
                "model": {**model, "team": "away"},
                "review": {"status": "rejected", "team": "away", "track": 3, "outcome": None},
                "changed": None,
            },
            {
                "id": "game-x-added-001",
                "model": None,
                "review": {"status": "kept", "team": "away", "track": None, "outcome": "saved"},
                "changed": None,
            },
        ],
    }


def test_load_reviewed_strips_extra_keys(tmp_path):
    path = tmp_path / "game-x.reviewed.json"
    path.write_text(json.dumps(reviewed()))
    game_id, events, extras = load_reviewed(path)
    assert game_id == "game-x"
    assert [e.type for e in events] == ["goal", "shot"]
    assert events[0].cap_number == 7 and events[1].source == "human"
    assert extras[0] == {"outcome": "goal", "shot_type": "drive"}


def test_summary_counts_what_survived_review(tmp_path, capsys):
    s = summarize(reviewed())
    assert (s["detections"], s["reviewed"], s["kept"], s["rejected"], s["added"]) == (2, 2, 1, 1, 1)
    assert (s["team_right"], s["shooter_right"], s["outcome_guess_right"]) == (1, 1, 1)
    assert s["kept_unchanged"] == 0  # cap number changed; shot type alone wouldn't count
    assert (s["confident"], s["unsure"]) == ((0, 0), (1, 1))
    assert s["outcomes"] == {"goal": 1, "saved": 1}
    path = tmp_path / "r.json"
    path.write_text(json.dumps(reviewed()))
    assert main(["summary", str(path)]) == 0
    assert "kept 1, rejected 1, added by hand 1" in capsys.readouterr().out


def test_flags_a_shooter_whose_cap_says_the_other_team(inputs):
    found = json.loads((inputs / "assign.json").read_text())
    found[0]["team"] = "away"  # event says home
    (inputs / "assign.json").write_text(json.dumps(found))
    video, events = str(inputs / "clip.mp4"), str(inputs / "clip.events.json")
    data = build_review(video, events, inputs / "r", str(inputs / "assign.json"), clips=False)
    assert [s["team_check"] for s in data["shots"]] == [True, False]


def test_summary_ignores_shot_type_and_splits_by_confidence():
    r = reviewed()
    r["shots"][0]["changed"] = ["shot_type"]
    r["shots"][0]["model"]["confidence"] = 0.9
    s = summarize(r)
    assert s["kept_unchanged"] == 1
    assert (s["confident"], s["unsure"]) == ((1, 0), (0, 1))
