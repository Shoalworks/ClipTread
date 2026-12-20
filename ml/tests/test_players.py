"""Swimmer filtering, cap colours, camera motion and tracking, without PyTorch."""

import json

import cv2
import numpy as np
import pytest

from cliptread_ml.caps import cap_colour, cap_vote
from cliptread_ml.motion import IDENTITY, CameraMotion, warp_box
from cliptread_ml.swimmers import Box, dedupe_boxes, find_swimmers, water_around, water_mask
from cliptread_ml.track_players import main, track_video
from cliptread_ml.tracking import MATCHERS, StitchParams, Tracker, TrackParams, stitch_tracks

POOL_BGR = (200, 170, 40)  # cyan-blue water
DECK_BGR = (225, 225, 225)
RED_BGR = (30, 30, 200)
WHITE_BGR = (250, 250, 250)
SKIN_BGR = (150, 180, 220)


def pool(w=640, h=360) -> np.ndarray:
    img = np.full((h, w, 3), POOL_BGR, np.uint8)
    img[:60] = DECK_BGR  # deck along the top
    return img


def swimmer(img, x, y, cap=RED_BGR) -> Box:
    """Draw a skin-coloured body with a cap on top; return its box."""
    cv2.ellipse(img, (x, y + 14), (16, 10), 0, 0, 360, SKIN_BGR, -1)
    cv2.circle(img, (x, y), 7, cap, -1)
    return Box(x - 18, y - 9, x + 18, y + 26, 0.8)


class FakeDetector:
    def __init__(self, boxes_per_call):
        self.calls = iter(boxes_per_call)

    def detect(self, frame):
        return next(self.calls)


def test_water_filter_drops_people_on_deck():
    img = pool()
    in_water = swimmer(img, 300, 200)
    on_deck = Box(100, 5, 130, 50, 0.9)
    assert water_mask(img)[200, 50]
    assert water_around(water_mask(img), in_water) > 0.8
    assert water_around(water_mask(img), on_deck) < 0.3
    found = find_swimmers(img, FakeDetector([[in_water, on_deck]]))
    assert found == [in_water]


def test_head_inside_body_keeps_one_box():
    body = Box(100, 100, 160, 150, 0.6)
    head = Box(120, 95, 140, 115, 0.3)
    other = Box(300, 100, 340, 140, 0.5)
    assert dedupe_boxes([head, body, other]) == [body, other]


def test_box_around_two_swimmers_is_split():
    left, right = Box(100, 100, 150, 150, 0.4), Box(160, 100, 210, 150, 0.35)
    pair = Box(98, 98, 212, 152, 0.6)  # the detector's best guess covers both
    assert dedupe_boxes([pair, left, right]) == [left, right]
    # a weaker pair box around two swimmers already found is dropped
    assert dedupe_boxes([Box(98, 98, 212, 152, 0.3), left, right]) == [left, right]


def test_cap_vote_reads_red_and_white():
    img = pool()
    red = swimmer(img, 200, 200, RED_BGR)
    white = swimmer(img, 400, 200, WHITE_BGR)
    assert cap_vote(img, red, ("red", "white")) == "red"
    assert cap_vote(img, white, ("red", "white")) == "white"


def test_cap_vote_ignores_big_splash():
    img = pool()
    box = swimmer(img, 300, 200, RED_BGR)
    cv2.rectangle(img, (282, 200), (318, 226), WHITE_BGR, -1)  # splash over the body
    assert cap_vote(img, box, ("red", "white")) == "red"


def test_cap_colour_weights_red_over_white_numbers():
    assert cap_colour({"red": 10, "white": 15}, ("red", "white")) == "red"
    assert cap_colour({"red": 2, "white": 30}, ("red", "white")) == "white"
    assert cap_colour({"red": 1}, ("red", "white")) == "unknown"


def test_camera_motion_recovers_a_pan():
    rng = np.random.default_rng(0)
    scene = (rng.random((400, 800)) * 255).astype(np.uint8)
    scene = cv2.cvtColor(cv2.GaussianBlur(scene, (5, 5), 0), cv2.COLOR_GRAY2BGR)
    motion = CameraMotion(scale=1.0)
    np.testing.assert_allclose(motion.update(scene[:, :600]), IDENTITY)
    a = motion.update(scene[:, 20:620])  # camera pans right: content moves 20 px left
    assert abs(a[0, 2] + 20) < 1.5 and abs(a[1, 2]) < 1.5
    np.testing.assert_allclose(
        warp_box(np.array([100, 50, 120, 70]), a), [80, 50, 100, 70], atol=1.5
    )


@pytest.mark.parametrize("matcher", MATCHERS)
def test_tracker_keeps_ids_through_a_pan_and_a_gap(matcher):
    shift = np.array([[1.0, 0, -60], [0, 1.0, 0]])  # camera pans 60 px
    tr = Tracker(TrackParams(max_misses=3, matcher=matcher))
    tr.update(0, [Box(100, 100, 130, 130, 0.9), Box(300, 100, 330, 130, 0.9)])
    tr.update(1, [Box(40, 100, 70, 130, 0.9), Box(240, 100, 270, 130, 0.9)], shift)
    tr.update(2, [Box(240, 100, 270, 130, 0.9)])  # first swimmer hidden for a frame
    tr.update(3, [Box(40, 100, 70, 130, 0.9), Box(240, 100, 270, 130, 0.9)])
    tracks = tr.all_tracks()
    assert [t.id for t in tracks] == [1, 2]
    assert [len(t.observations) for t in tracks] == [3, 4]


@pytest.mark.parametrize("matcher", MATCHERS)
def test_tracker_ends_lost_tracks(matcher):
    tr = Tracker(TrackParams(max_misses=1, matcher=matcher))
    tr.update(0, [Box(100, 100, 130, 130, 0.9)])
    tr.update(1, [])
    tr.update(2, [])
    assert tr.active == [] and len(tr.finished) == 1


@pytest.mark.parametrize("matcher", MATCHERS)
def test_stitch_joins_a_broken_track_after_a_pan(matcher):
    tr = Tracker(TrackParams(max_misses=1, matcher=matcher))
    for i in range(3):
        tr.update(i * 6, [Box(100, 100, 130, 130, 0.9)])
    for i in range(3, 6):
        tr.update(i * 6, [])  # hidden in splash; the track ends
    for i in range(6, 9):
        tr.update(i * 6, [Box(40, 100, 70, 130, 0.9)])  # back, but the camera panned 60 px
    tracks = tr.all_tracks()
    assert len(tracks) == 2
    pan = np.array([[1.0, 0, 60], [0, 1, 0], [0, 0, 1]])  # later frames -> first frame
    to_ref = {i * 6: (np.eye(3) if i < 5 else pan) for i in range(9)}
    joined = stitch_tracks(tracks, to_ref, stitch=StitchParams(max_gap=10))
    assert len(joined) == 1 and len(joined[0].observations) == 6
    # without undoing the pan the swimmer is too far away to join
    far = stitch_tracks(tracks, {k: np.eye(3) for k in to_ref}, stitch=StitchParams(10, 1.0, 0.0))
    assert len(far) == 2


@pytest.mark.parametrize("matcher", MATCHERS)
def test_stitch_never_joins_different_cap_colours(matcher):
    tr = Tracker(TrackParams(max_misses=0, settled_votes=2, matcher=matcher))
    for i in range(3):
        tr.update(i, [Box(100, 100, 130, 130, 0.9)], labels=["red"])
    tr.update(3, [])
    for i in range(4, 7):
        tr.update(i, [Box(100, 100, 130, 130, 0.9)], labels=["white"])
    joined = stitch_tracks(tr.all_tracks(), {i: np.eye(3) for i in range(7)}, tr.params)
    assert len(joined) == 2


@pytest.mark.parametrize("matcher", MATCHERS)
def test_cap_colour_keeps_ids_when_swimmers_cross(matcher):
    p = TrackParams(settled_votes=2, settled_share=0.7, min_iou=0.05, matcher=matcher)
    tr = Tracker(p)
    red, white = Box(100, 100, 130, 130, 0.9), Box(150, 100, 180, 130, 0.9)
    for i in range(3):
        tr.update(i, [red, white], labels=["red", "white"])
    # They cross: the white swimmer's box now overlaps the red track more than the
    # red swimmer's does, so overlap alone would hand the red track to the white cap.
    tr.update(
        3, [Box(118, 100, 148, 130, 0.9), Box(112, 100, 142, 130, 0.9)], labels=["red", "white"]
    )
    red_track = tr.all_tracks()[0]
    assert red_track.observations[-1][1].x1 == 118
    assert red_track.votes == {"red": 4}


def test_track_video_end_to_end(tmp_path):
    video = tmp_path / "clip.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
    boxes = []
    for i in range(20):
        img = pool()
        a = swimmer(img, 150 + 5 * i, 200, RED_BGR)
        b = swimmer(img, 450 - 5 * i, 260, WHITE_BGR)
        out.write(img)
        boxes.append([a, b])
    out.release()

    result = track_video(
        str(video), FakeDetector(boxes), every=1, teams={"red": "home", "white": "away"}
    )
    assert [(t.cap_colour, t.team) for t in result.tracks] == [
        ("red", "home"),
        ("white", "away"),
    ]
    assert all(len(t.boxes) == 20 and t.cap_number is None for t in result.tracks)
    path = tmp_path / "players.json"
    result.save(path)
    assert json.loads(path.read_text(encoding="utf-8"))["tracks"][0]["team"] == "home"


def test_cli_rejects_unknown_colour(capsys):
    try:
        main(["clip.mp4", "--team", "green=home"])
    except SystemExit as e:
        assert e.code == 2
    assert "COLOUR=TEAM" in capsys.readouterr().err
