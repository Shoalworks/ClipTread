"""Goalies from where tracks stay: synthetic tracks, no video except one end-to-end clip."""

import cv2
import numpy as np

from cliptread_ml.goalies import (
    GoalFrames,
    GoalieParams,
    TrackPath,
    find_goalies,
    goalie_candidate,
    scale_goals,
)
from cliptread_ml.goals import GoalSetup, GoalZone
from cliptread_ml.track_players import track_video
from tests.test_players import RED_BGR, WHITE_BGR, FakeDetector, pool, swimmer

FW = 1920
LEFT = GoalZone("left", 40, 470, 120, 560, "home")
RIGHT = GoalZone("right", 1800, 470, 1880, 560, "away")
SETUP = GoalSetup([LEFT, RIGHT])
TIMES = [i / 10 for i in range(300)]  # 30 s at 10 fps


def path(tid, xy, times=TIMES):
    """Same points in every goal's frame (fixed camera)."""
    pts = [xy(t) for t in times]
    return TrackPath(tid, list(times), {"left": pts, "right": pts})


def test_stationary_swimmer_in_front_of_goal_is_its_goalie():
    found = find_goalies([path(1, lambda t: (140.0, 540.0 + 5 * np.sin(t)))], SETUP, FW)
    assert set(found) == {1}
    g = found[1]
    assert (g.goal, g.team, g.role) == ("left", "home", "goalie")
    assert g.near_share == 1.0 and g.near_s >= 29


def test_right_goalie_gets_the_away_team_and_ends_switch_at_half_time():
    p = path(2, lambda t: (1780.0, 520.0))
    assert find_goalies([p], SETUP, FW)[2].team == "away"
    later = path(2, lambda t: (1780.0, 520.0), [1300 + t for t in TIMES])
    switched = GoalSetup([LEFT, RIGHT], switch_ends_at_s=1260.0)
    assert find_goalies([later], switched, FW)[2].team == "home"


def test_swimmer_passing_through_goal_area_is_not_a_goalie():
    # swims from the left goal to midfield in 30 s: near the goal only at the start
    p = path(3, lambda t: (80.0 + 30 * t, 520.0))
    assert find_goalies([p], SETUP, FW) == {}


def test_short_track_at_goal_is_not_a_goalie():
    p = path(4, lambda t: (120.0, 520.0), TIMES[:40])  # 4 s
    assert find_goalies([p], SETUP, FW) == {}


def test_field_player_is_not_a_goalie():
    p = path(5, lambda t: (900.0 + 100 * np.sin(t / 3), 500.0))
    assert goalie_candidate(p, LEFT, SETUP, FW) is None
    assert find_goalies([p], SETUP, FW) == {}


def test_one_goalie_per_goal_closest_wins():
    goalie = path(6, lambda t: (110.0, 520.0))  # inside the box
    hole_set = path(7, lambda t: (190.0, 540.0))  # ~2 m out, still within the radius
    found = find_goalies([hole_set, goalie], SETUP, FW)
    assert set(found) == {6}


def test_goalie_handing_over_to_a_new_id_keeps_both():
    first = path(8, lambda t: (110.0, 520.0), TIMES[:150])
    second = path(9, lambda t: (150.0, 520.0), TIMES[150:])
    assert set(find_goalies([first, second], SETUP, FW)) == {8, 9}


def test_panning_offset_is_undone_in_the_goal_reference_frame():
    # The camera pans right 20 px a second, so on screen the goalie drifts left
    # with the background while staying put in front of the right goal.
    ref = GoalSetup([GoalZone("right", 1800, 470, 1880, 560, "away", ref_time_s=0.0)])
    frames = GoalFrames.__new__(GoalFrames)
    frames.setup, frames.refs, frames.by_time = ref, [object()], {}
    rows = []
    for t in TIMES:
        dx = 20 * t  # screen = reference - dx, so frame -> reference adds dx
        frames.by_time[round(t, 3)] = [np.array([[1, 0, dx], [0, 1, 0], [0, 0, 1.0]])]
        x = 1790 - dx
        rows.append([t, x - 15, 500, x + 15, 540, 0.9])
    p = frames.path(10, rows)
    assert p.points["right"][-1][0] == 1790.0
    assert find_goalies([p], ref, FW)[10].goal == "right"
    # Without registration the same screen track would drift out of the goal area.
    raw = TrackPath(10, p.times, {"right": [((r[1] + r[3]) / 2, 520.0) for r in rows]})
    assert find_goalies([raw], ref, FW) == {}


def test_unmatched_frames_count_against_the_share():
    pts = [(110.0, 520.0) if i % 2 else None for i in range(len(TIMES))]
    p = TrackPath(11, TIMES, {"left": pts, "right": [None] * len(TIMES)})
    assert find_goalies([p], SETUP, FW) == {}  # 50% < 70%
    assert find_goalies([p], SETUP, FW, GoalieParams(min_share=0.4))[11].goal == "left"


def test_scale_goals():
    s = scale_goals(GoalSetup([LEFT], 10.0), 2.0)
    assert (s.goals[0].x1, s.goals[0].y2, s.switch_ends_at_s) == (80, 1120, 10.0)


def test_track_video_marks_goalie_team_from_goal(tmp_path):
    video = tmp_path / "clip.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
    boxes = []
    for i in range(20):
        img = pool()
        goalie = swimmer(img, 600, 200, RED_BGR)  # red cap, but in front of the away goal
        field = swimmer(img, 200 + 5 * i, 260, WHITE_BGR)
        out.write(img)
        boxes.append([goalie, field])
    out.release()
    goals = GoalSetup(
        [GoalZone("left", 0, 180, 30, 230, "home"), GoalZone("right", 610, 180, 640, 230, "away")]
    )
    result = track_video(
        str(video),
        FakeDetector(boxes),
        every=1,
        teams={"red": "home", "white": "away"},
        goals=goals,
        goalie_params=GoalieParams(min_near_s=1.0),
        overlay=str(tmp_path / "overlay.mp4"),
    )
    by_role = {(t.cap_colour, t.role, t.goal, t.team) for t in result.tracks}
    assert by_role == {("red", "goalie", "right", "away"), ("white", None, None, "away")}
