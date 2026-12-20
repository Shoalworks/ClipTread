"""End-to-end on a small synthetic clip: blue pool, a yellow ball, one shot."""

import json

import cv2
import numpy as np
import pytest

from cliptread_ml.ball import YellowBallDetector
from cliptread_ml.cli import main

W, H, FPS = 640, 360, 30


@pytest.fixture
def clip(tmp_path):
    video = tmp_path / "game.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    assert out.isOpened()

    def pos(i):
        t = i / FPS
        if t < 2.0:  # holding the ball, drifting
            return 430 + 10 * t, 210
        if t < 2.3:  # shot toward the right goal
            f = (t - 2.0) / 0.3
            return 450 + f * (612 - 450), 210 - f * (210 - 180)
        return 612, 180

    for i in range(int(4 * FPS)):
        frame = np.full((H, W, 3), (160, 110, 30), np.uint8)  # pool blue (BGR)
        cv2.rectangle(frame, (600, 160), (630, 200), (255, 255, 255), 2)  # right goal
        cv2.rectangle(frame, (10, 160), (40, 200), (255, 255, 255), 2)  # left goal
        cv2.circle(frame, (200, 250), 6, (40, 40, 200), -1)  # red cap, not a ball
        x, y = pos(i)
        cv2.circle(frame, (int(x), int(y)), 5, (0, 220, 240), -1)  # yellow ball
        out.write(frame)
    out.release()

    goals = tmp_path / "goals.json"
    goals.write_text(
        json.dumps(
            {
                "goals": [
                    {"name": "left", "box": [10, 160, 40, 200], "defended_by": "home"},
                    {"name": "right", "box": [600, 160, 630, 200], "defended_by": "away"},
                ]
            }
        )
    )
    return video, goals


def test_yellow_detector_finds_ball():
    frame = np.full((H, W, 3), (160, 110, 30), np.uint8)
    cv2.circle(frame, (300, 150), 5, (0, 220, 240), -1)
    cv2.circle(frame, (100, 100), 6, (40, 40, 200), -1)
    obs = YellowBallDetector().detect(frame)
    assert obs is not None
    assert abs(obs.x - 300) < 2 and abs(obs.y - 150) < 2


def test_detect_shots_cli(clip, tmp_path):
    video, goals = clip
    out = tmp_path / "events.json"
    assert main(["detect-shots", str(video), "--goals", str(goals), "--out", str(out)]) == 0
    events = json.loads(out.read_text(encoding="utf-8"))
    assert len(events) == 1
    e = events[0]
    assert set(e) == {
        "id",
        "game_id",
        "type",
        "time_s",
        "team",
        "cap_number",
        "source",
        "confidence",
        "notes",
    }
    assert (e["type"], e["team"], e["source"], e["cap_number"]) == ("shot", "home", "model", None)
    assert e["game_id"] == "game"
    assert e["time_s"] == pytest.approx(2.0, abs=0.2)
