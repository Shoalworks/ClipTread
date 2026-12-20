import json

import cv2
import numpy as np
import pytest

from cliptread_ml.events import Event
from cliptread_ml.goals import GoalZone
from cliptread_ml.scoreboard import (
    BoardFinder,
    annotate,
    board_views,
    load_board,
    mark_goals,
    merge_views,
)
from cliptread_ml.shots import ShotCandidate

W, H = 640, 360
BOX = (200, 60, 380, 200)


def _texture(seed: int, h: int, w: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = rng.integers(0, 255, (h // 8, w // 8, 3), dtype=np.uint8)
    return cv2.resize(t, (w, h), interpolation=cv2.INTER_NEAREST)


BOARD = _texture(1, BOX[3] - BOX[1], BOX[2] - BOX[0])


def _scene(board_at: tuple[int, int] | None, seed: int = 2) -> np.ndarray:
    """A plain blue 'pool' frame, with the board pasted at board_at (x, y) if given."""
    f = np.zeros((H, W, 3), np.uint8)
    f[:] = (200, 160, 60)
    f[300:] = _texture(seed, 60, W)  # some other texture at the bottom
    if board_at:
        x, y = board_at
        f[y : y + BOARD.shape[0], x : x + BOARD.shape[1]] = BOARD
    return f


def test_board_found_after_a_pan_and_not_when_absent():
    finder = BoardFinder(_scene(BOX[:2]), BOX)
    assert finder.sees_board(_scene((260, 100)))  # camera panned
    assert not finder.sees_board(_scene(None))
    assert not finder.sees_board(_scene(None, seed=3))


def test_box_without_features_is_rejected():
    flat = np.full((H, W, 3), 128, np.uint8)
    with pytest.raises(ValueError):
        BoardFinder(flat, BOX)


def test_merge_views():
    assert merge_views([1.0, 1.5, 2.0, 9.0, 9.5, 3.5]) == [(1.0, 3.5), (9.0, 9.5)]
    assert merge_views([]) == []


def _shot(t: float) -> ShotCandidate:
    goal = GoalZone("left", 0, 0, 10, 10, "home")
    return ShotCandidate(t, goal, 0.8, (t - 1, t + 2), {})


def test_mark_goals_takes_the_last_shot_before_each_view():
    shots = [_shot(10.0), _shot(13.0), _shot(40.0), _shot(70.0)]
    views = [(19.0, 22.0), (45.0, 46.0), (100.0, 104.0)]  # 6 s after 13, 5 s after 40, none
    assert mark_goals(shots, views) == 2
    assert [s.evidence.get("scoreboard_after_s") for s in shots] == [None, 6.0, 5.0, None]


def test_view_right_after_a_shot_is_not_a_goal_cue():
    shots = [_shot(10.0)]
    assert mark_goals(shots, [(11.0, 12.0)]) == 0  # too soon: the camera was already there


def test_annotate_adds_the_clue_to_notes():
    shots = [_shot(10.0), _shot(20.0)]
    shots[1].evidence["scoreboard_after_s"] = 6.2
    events = [
        Event(
            id=f"g-shot-{i}",
            game_id="g",
            type="shot",
            time_s=s.release_time,
            team="home",
            notes="auto: left goal",
        )
        for i, s in enumerate(shots)
    ]
    annotate(events, shots)
    assert events[0].notes == "auto: left goal"
    assert events[1].notes == "auto: left goal, scoreboard shown 6.2s later (goal?)"


def test_load_board(tmp_path):
    p = tmp_path / "board.json"
    p.write_text(json.dumps({"ref_time_s": 4.5, "box": [1, 2, 30, 40]}))
    spec = load_board(p)
    assert spec.ref_time_s == 4.5 and spec.box == (1, 2, 30, 40)
    p.write_text(json.dumps({"ref_time_s": 1, "box": [30, 2, 1, 40]}))
    with pytest.raises(ValueError):
        load_board(p)


def test_board_views_on_a_video(tmp_path):
    path = str(tmp_path / "clip.avi")
    fps = 10
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H))
    for i in range(80):  # 8 s; board in view from 3.0 to 4.5 s, panning across it
        t = i / fps
        at = (BOX[0] + int(20 * (t - 3)), BOX[1]) if 3.0 <= t <= 4.5 else None
        out.write(_scene(at))
    out.release()
    p = tmp_path / "board.json"
    p.write_text(json.dumps({"ref_time_s": 3.5, "box": list(BOX)}))
    views = board_views(path, load_board(p), every_s=0.5)
    assert views == [(3.0, 4.5)]
