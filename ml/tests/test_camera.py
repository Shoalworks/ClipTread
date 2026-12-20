"""Panning camera: registration to a reference frame and shots measured there."""

import cv2
import numpy as np
import pytest

from cliptread_ml.ball import BallObs, WaterBallDetector
from cliptread_ml.camera import Registrar, map_point
from cliptread_ml.goals import GoalSetup, GoalZone
from cliptread_ml.shots import camera_offset, detect_shots_panning, shots_to_events

W, H = 960, 540


def scene(shift_x: int = 0) -> np.ndarray:
    """A deck with random texture above blue water, the camera panned by shift_x."""
    rng = np.random.default_rng(0)
    world = np.zeros((H, W + 200, 3), np.uint8)
    world[:150] = rng.integers(0, 255, (150, W + 200, 1), dtype=np.uint8)
    world[:150] = cv2.GaussianBlur(world[:150], (5, 5), 0)
    world[150:] = (200, 140, 20)  # BGR blue water
    return world[:, 100 + shift_x : 100 + shift_x + W].copy()


def test_registration_recovers_a_pan():
    reg = Registrar()
    h = reg.homography(reg.features(scene(40)), reg.features(scene(0)))
    assert h is not None
    x, y = map_point(h, 500, 100)
    assert x == pytest.approx(540, abs=2)
    assert y == pytest.approx(100, abs=2)


def test_unrelated_frames_do_not_register():
    reg = Registrar()
    blank = np.full((H, W, 3), (200, 140, 20), np.uint8)
    assert reg.homography(reg.features(blank), reg.features(scene())) is None


def test_water_detector_ignores_yellow_on_the_deck():
    det = WaterBallDetector()
    frame = scene()
    cv2.circle(frame, (300, 60), 7, (0, 220, 255), -1)  # yellow cone on the deck
    cv2.circle(frame, (600, 350), 7, (0, 220, 255), -1)  # ball in the water
    ball = det.detect(frame)
    assert ball is not None
    assert ball.x == pytest.approx(600, abs=2)
    assert ball.y == pytest.approx(350, abs=2)


def test_shot_measured_in_reference_frame_ignores_the_pan():
    # The camera pans right at 0.4 fw/s while the ball sits still in the pool: no shot,
    # even though the ball moves across the picture. Then a real shot into the goal.
    fps, goal = 30, GoalZone("right", 760, 110, 870, 215, "away")
    rows = []
    for i in range(6 * fps):
        t = i / fps
        pan = 0.4 * W * min(t, 2.0)  # picture shift in px
        if t < 4.0:
            ref_x, ref_y = 500.0, 300.0
        else:  # 0.8 fw/s shot into the goal
            f = min((t - 4.0) / 0.4, 1.0)
            ref_x, ref_y = 500 + f * (815 - 500), 300 + f * (160 - 300)
        ball = BallObs(ref_x - pan, ref_y, 6, 0.9)
        to_ref = np.array([[1, 0, pan], [0, 1, 0], [0, 0, 1]], float)
        rows.append((t, ball, [to_ref]))
    shots = detect_shots_panning(rows, [goal], W)
    assert len(shots) == 1
    assert shots[0].release_time == pytest.approx(4.0, abs=0.2)
    assert shots[0].evidence["reached_goal"]


def test_frames_without_registration_count_as_unseen():
    goal = GoalZone("right", 760, 110, 870, 215, "away")
    rows = [(i / 30, BallObs(500 + 20 * i, 300, 6, 0.9), [None]) for i in range(60)]
    assert detect_shots_panning(rows, [goal], W) == []


def test_goals_need_ref_time_for_all_or_none(tmp_path):
    from cliptread_ml.goals import load_goals

    p = tmp_path / "goals.json"
    p.write_text(
        '{"goals": [{"name": "l", "box": [0, 0, 1, 1], "ref_time_s": 4},'
        ' {"name": "r", "box": [5, 5, 6, 6]}]}'
    )
    with pytest.raises(ValueError, match="ref_time_s"):
        load_goals(p)
    p.write_text('{"goals": [{"name": "l", "box": [0, 0, 1, 1], "ref_time_s": 4}]}')
    assert load_goals(p).goals[0].ref_time_s == 4.0


def _shot_rows(pan_after: float, seconds: float = 16.0):
    """A shot into the right goal at 4 s; from 6 s the camera pans `pan_after` fw to the left."""
    fps, rows = 30, []
    for i in range(int(seconds * fps)):
        t = i / fps
        f = min(max((t - 4.0) / 0.4, 0.0), 1.0)
        ref_x, ref_y = 500 + f * (815 - 500), 300 + f * (160 - 300)
        pan = -pan_after * W * min(max(t - 6.0, 0.0) / 2.0, 1.0)  # picture centre moves left
        to_ref = np.array([[1, 0, pan], [0, 1, 0], [0, 0, 1]], float)
        rows.append((t, BallObs(ref_x - pan, ref_y, 6, 0.9) if t < 4.5 else None, [to_ref]))
    return rows


def test_camera_offset_is_where_the_picture_centre_points():
    goal = GoalZone("right", 760, 110, 870, 215, "away")
    rows = _shot_rows(0.5)
    h = 450
    start = camera_offset(rows, 0, goal, 1.0, (W, h))
    later = camera_offset(rows, 0, goal, 14.0, (W, h))
    # right goal: from its left (pool-side) edge to the picture centre, along the pool
    assert start == pytest.approx((760 - W / 2) / W)
    assert later == pytest.approx((760 - (W / 2 - 0.5 * W)) / W)
    left = GoalZone("left", 40, 110, 150, 215, "home")
    assert camera_offset(rows, 0, left, 1.0, (W, h)) == pytest.approx((W / 2 - 150) / W)
    assert camera_offset(rows, 0, goal, 30.0, (W, h)) is None  # no frame near that time
    assert camera_offset([(1.0, None, [None])], 0, goal, 1.0, (W, h)) is None


def test_camera_swinging_to_mid_pool_after_the_shot_says_goal():
    goal = GoalZone("right", 760, 110, 870, 215, "away")
    setup = GoalSetup([goal])
    for pan, says in ((0.35, True), (0.0, False), (0.6, False)):
        shots = detect_shots_panning(_shot_rows(pan), [goal], W, frame_height=450)
        assert len(shots) == 1
        off = shots[0].evidence["camera_offset_fw"]
        assert shots[0].evidence["camera_says_goal"] is says, off
        notes = shots_to_events(shots, "g", setup)[0].notes
        assert ("camera went to mid-pool" in notes) is says
