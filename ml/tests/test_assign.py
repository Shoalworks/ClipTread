"""Shooter attribution on synthetic tracks: no video, no PyTorch."""

import json
from dataclasses import asdict

from cliptread_ml.assign import (
    AssignParams,
    BallPoint,
    Release,
    apply_assignments,
    assign_shooter,
    box_at,
    colour_near,
    distance_to_upper,
    main,
    read_ball_csv,
    releases_from_evidence,
    releases_from_track,
)
from cliptread_ml.events import Event
from cliptread_ml.track_players import PlayersFile, PlayerTrack


def track(tid: int, colour: str, team: str | None, box: list[float], t0=0.0, t1=2.0):
    """A still swimmer seen every 0.1 s from t0 to t1."""
    n = round((t1 - t0) / 0.1) + 1
    boxes = [[round(t0 + 0.1 * i, 3), *box, 0.8] for i in range(n)]
    return PlayerTrack(tid, colour, team, {colour: n}, t0, t1, boxes)


def players(*tracks: PlayerTrack) -> PlayersFile:
    return PlayersFile("clip.mp4", 10.0, 1920, 1080, list(tracks))


def shot_at(x: float, y: float, t: float = 1.0) -> Release:
    return Release("evt_1", t, [BallPoint(t, x, y)])


def test_distance_is_zero_inside_upper_part_and_grows_below():
    box = [100, 100, 140, 180]  # upper half is y 100..140
    assert distance_to_upper(box, 120, 120, 0.5) == 0.0
    assert distance_to_upper(box, 120, 170, 0.5) == 30.0  # inside the box, but low
    assert distance_to_upper(box, 160, 90, 0.5) == (20**2 + 10**2) ** 0.5


def test_picks_swimmer_holding_ball_over_head():
    pf = players(
        track(1, "white", "away", [100, 100, 140, 180]),
        track(2, "red", "home", [300, 100, 340, 180]),
    )
    a = assign_shooter(shot_at(125, 95), pf)
    assert a.track_id == 1
    assert (a.cap_colour, a.team) == ("white", "away")
    assert a.distance_px == 5.0
    assert a.runner_up is None
    assert a.confidence > 0.8


def test_head_beats_legs_when_ball_sits_between_two_swimmers():
    # Ball at y=185: just under swimmer 1's box (its legs) and just above swimmer 2's cap.
    pf = players(
        track(1, "white", "away", [100, 100, 140, 180]),
        track(2, "red", "home", [100, 195, 140, 275]),
    )
    a = assign_shooter(shot_at(120, 185), pf)
    assert a.track_id == 2
    assert a.runner_up == 1


def test_close_runner_up_lowers_confidence():
    alone = players(track(1, "white", "away", [100, 100, 140, 180]))
    crowded = players(
        track(1, "white", "away", [100, 100, 140, 180]),
        track(2, "red", "home", [145, 100, 185, 180]),
    )
    a = assign_shooter(shot_at(141, 110), alone)
    b = assign_shooter(shot_at(141, 110), crowded)
    assert a.track_id == b.track_id == 1
    assert b.confidence < a.confidence


def test_nobody_close_enough_returns_none():
    pf = players(track(1, "white", "away", [100, 100, 140, 180]))
    a = assign_shooter(shot_at(600, 600), pf)
    assert a.track_id is None
    assert a.confidence == 0.0
    assert "track 1" in a.reason


def test_track_not_seen_near_release_time_is_ignored():
    pf = players(
        track(1, "white", "away", [100, 100, 140, 180], t0=0.0, t1=0.5),  # gone by 1.0 s
        track(2, "red", "home", [200, 100, 240, 180]),
    )
    assert box_at(pf.tracks[0], 1.0, 0.2) is None
    a = assign_shooter(shot_at(120, 110, t=1.0), pf)
    assert a.track_id == 2


def test_lookback_finds_ball_while_still_in_hand():
    pf = players(
        track(1, "white", "away", [100, 100, 140, 180]),
        track(2, "red", "home", [400, 100, 440, 180]),
    )
    # At the logged release the ball is already halfway; 0.1 s earlier it was in the hand.
    ball = [BallPoint(0.9, 120, 95), BallPoint(1.0, 270, 95), BallPoint(1.5, 900, 95)]
    events = [Event("evt_1", "g", "shot", 1.0, "away")]
    (rel,) = releases_from_track(events, ball, AssignParams(lookback=0.2))
    assert [b.time_s for b in rel.ball] == [0.9, 1.0]
    assert assign_shooter(rel, pf).track_id == 1


def test_ball_csv_is_scaled_and_gaps_skipped(tmp_path):
    p = tmp_path / "ball.csv"
    p.write_text("time,x,y,radius,score\n0.000,10,20,4,0.5\n0.033,,,,\n0.067,12,21,4,0.6\n")
    pts = read_ball_csv(p, scale=2.0)
    assert [(b.time_s, b.x, b.y) for b in pts] == [(0.0, 20.0, 40.0), (0.067, 24.0, 42.0)]


def test_evidence_release_xy_used_per_event():
    events = [Event("evt_1", "g", "shot", 1.0, "away"), Event("evt_2", "g", "shot", 5.0, "home")]
    rels = releases_from_evidence(events, [{"id": "evt_1", "release_xy": [50, 60]}], scale=2.0)
    assert rels[0].ball == [BallPoint(1.0, 100, 120)]
    assert rels[1].ball == []


def test_notes_flag_team_disagreement_and_keep_cap_number_null():
    pf = players(track(7, "red", "home", [100, 100, 140, 180]))
    e = Event("evt_1", "g", "shot", 1.0, "away", notes="auto: left goal")
    (out,) = apply_assignments([e], [assign_shooter(shot_at(120, 110), pf)])
    assert out.cap_number is None
    assert out.team == "away"  # the event's team (from the goal attacked) is kept
    assert out.notes.startswith("auto: left goal; shooter: track 7 (red cap, home)")
    assert "differs from event team away" in out.notes


def test_cli_writes_events_with_shooter(tmp_path):
    pf = players(
        track(1, "white", "away", [200, 200, 280, 360]),
        track(2, "red", "home", [600, 200, 680, 360]),
    )
    (tmp_path / "players.json").write_text(json.dumps(asdict(pf)))
    ev = [asdict(Event("evt_1", "g", "shot", 1.0, "away", confidence=0.5))]
    (tmp_path / "events.json").write_text(json.dumps(ev))
    # Detected on a 960 px copy: (120, 98) there is (240, 196) at 1920 px, above swimmer 1.
    (tmp_path / "ball.csv").write_text("time,x,y,radius,score\n1.000,120,98,4,0.5\n")
    rc = main(
        [
            str(tmp_path / "events.json"),
            str(tmp_path / "players.json"),
            "--ball-csv",
            str(tmp_path / "ball.csv"),
            "--ball-width",
            "960",
            "--out",
            str(tmp_path / "out.json"),
            "--assignments",
            str(tmp_path / "assign.json"),
        ]
    )
    assert rc == 0
    (out,) = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert "shooter: track 1 (white cap, away)" in out["notes"]
    assert out["cap_number"] is None
    (a,) = json.loads((tmp_path / "assign.json").read_text(encoding="utf-8"))
    assert a["track_id"] == 1 and a["ball_xy"] == [240.0, 196.0]


def test_shooter_colour_comes_from_votes_near_the_release():
    # A white-cap track whose ID earlier sat on a red cap: the whole-track colour is red,
    # but the boxes around the shot voted white.
    swapped = track(1, "red", "home", [100, 100, 140, 160], 0.0, 6.0)
    swapped.box_votes = ["red" if row[0] < 3.0 else "white" for row in swapped.boxes]
    other = track(2, "white", "away", [600, 100, 640, 160], 0.0, 6.0)
    assert colour_near(swapped, 5.0, 1.5) == "white"
    assert colour_near(swapped, 1.0, 1.5) == "red"
    a = assign_shooter(Release("s1", 5.0, [BallPoint(5.0, 120, 110)]), players(swapped, other))
    assert (a.track_id, a.cap_colour, a.team) == (1, "white", "away")


def test_colour_near_falls_back_to_the_track_colour():
    t = track(1, "red", "home", [100, 100, 140, 160])
    assert colour_near(t, 1.0, 1.5) == "red"  # no per-box votes in the file
