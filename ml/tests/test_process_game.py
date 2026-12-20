"""One-command pipeline on synthetic clips: outputs, resume, and what reruns when."""

import json

import cv2
import numpy as np
import pytest

from cliptread_ml.ball import YellowBallDetector, scan_video
from cliptread_ml.camera import scan_registered
from cliptread_ml.events import load_events
from cliptread_ml.process_game import (
    SCHEMA_VERSION,
    Settings,
    main,
    process_game,
    track_every,
)
from cliptread_ml.swimmers import Box

W, H, FPS = 640, 360, 30


def holder_xy(t: float) -> tuple[float, float]:
    """Where the shooter is: holding the ball, drifting right, until the shot at 2 s."""
    return 430 + 10 * min(t, 2.0), 210


def ball_xy(t: float) -> tuple[float, float]:
    if t < 2.0:
        return holder_xy(t)
    if t < 2.3:
        f = (t - 2.0) / 0.3
        return 450 + f * (612 - 450), 210 - f * (210 - 180)
    return 612, 180


@pytest.fixture
def clip(tmp_path):
    video = tmp_path / "game.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(int(4 * FPS)):
        frame = np.full((H, W, 3), (160, 110, 30), np.uint8)
        cv2.rectangle(frame, (600, 160), (630, 200), (255, 255, 255), 2)
        cv2.rectangle(frame, (10, 160), (40, 200), (255, 255, 255), 2)
        x, y = ball_xy(i / FPS)
        cv2.circle(frame, (int(x), int(y)), 5, (0, 220, 240), -1)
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


class FakeSwimmers:
    """One swimmer under the ball, found by position instead of a network."""

    def __init__(self) -> None:
        self.frames = 0

    def detect(self, frame: np.ndarray) -> list[Box]:
        self.frames += 1
        # The tracker samples frames in order, so count them to know the time.
        t = (self.frames - 1) * track_every(FPS, 10) / FPS
        x, y = holder_xy(t)
        return [Box(x - 15, y - 10, x + 15, y + 30, 0.9)]


class Counting:
    def __init__(self) -> None:
        self.ball_made = 0
        self.person_made = 0

    def ball(self, s: Settings):
        self.ball_made += 1
        return YellowBallDetector()

    def person(self, s: Settings):
        self.person_made += 1
        return FakeSwimmers()


def run(video, goals, out, counting, **kw):
    s = Settings(game_id="game-x", ball_detector="yellow", chunk_s=1.0, **kw)
    return process_game(
        str(video), str(goals), out, s, make_ball=counting.ball, make_person=counting.person
    )


def test_writes_every_output_and_links_the_shooter(clip, tmp_path):
    video, goals = clip
    out = tmp_path / "results"
    c = Counting()
    res = run(video, goals, out, c)

    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert m["schema"] == "cliptread.results" and m["schema_version"] == SCHEMA_VERSION
    assert m["game_id"] == "game-x" and m["video"]["file"] == "game.mp4"
    assert all(m["stages"][s]["status"] == "done" for s in m["stages"])
    for f in m["files"].values():
        assert (out / f).exists(), f
    assert not list(out.glob(".*tmp*"))

    events = load_events(out / "events.json")
    assert len(events) == 1
    e = events[0]
    assert (e.type, e.team, e.game_id, e.source) == ("shot", "home", "game-x", "model")
    assert e.time_s == pytest.approx(2.0, abs=0.2)
    assert "shooter: track 1" in (e.notes or "")

    shots = json.loads((out / "shots.json").read_text(encoding="utf-8"))
    assert shots[0]["event_id"] == e.id and shots[0]["shooter"]["track_id"] == 1
    assert res.manifest["summary"]["shots_with_shooter"] == 1

    cap = cv2.VideoCapture(str(out / "overlay.mp4"))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 40  # 10 fps, 4 s

    # Fixed camera, no corner zones: the play stage runs and proposes nothing.
    assert load_events(out / "play.events.json") == []
    play = json.loads((out / "possession.json").read_text(encoding="utf-8"))
    assert play == {"panning": False}


def test_second_run_skips_everything(clip, tmp_path):
    video, goals = clip
    out = tmp_path / "results"
    run(video, goals, out, Counting())
    c = Counting()
    run(video, goals, out, c)
    assert (c.ball_made, c.person_made) == (0, 0)


def test_changed_shot_setting_reruns_only_what_depends_on_it(clip, tmp_path):
    video, goals = clip
    out = tmp_path / "results"
    run(video, goals, out, Counting())
    before = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["stages"]
    c = Counting()
    run(video, goals, out, c, shot_speed=5.0)  # too fast for any shot
    after = json.loads((out / "manifest.json").read_text(encoding="utf-8"))["stages"]
    assert (c.ball_made, c.person_made) == (0, 0)
    assert after["ball"] == before["ball"] and after["players"] == before["players"]
    assert after["assign"]["fingerprint"] != before["assign"]["fingerprint"]
    assert load_events(out / "events.json") == []


def test_interrupted_ball_scan_resumes_from_saved_chunks(clip, tmp_path):
    video, goals = clip
    out = tmp_path / "results"

    class StopsAfter:
        def __init__(self, n):
            self.n, self.inner = n, YellowBallDetector()

        def detect(self, frame):
            self.n -= 1
            if self.n < 0:
                raise KeyboardInterrupt
            return self.inner.detect(frame)

    c = Counting()
    c.ball = lambda s: StopsAfter(75)  # 2.5 of 4 one-second chunks
    with pytest.raises(KeyboardInterrupt):
        run(video, goals, out, c)
    m = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert m["stages"]["ball"]["status"] == "interrupted"
    assert len(list((out / "work").glob("ball-*.npz"))) == 2

    seen = []

    class Counts(YellowBallDetector):
        def detect(self, frame):
            seen.append(1)
            return super().detect(frame)

    c2 = Counting()
    c2.ball = lambda s: Counts()
    run(video, goals, out, c2)
    assert len(seen) == 60  # only the two missing chunks
    assert len(load_events(out / "events.json")) == 1


def test_redo_reruns_a_stage_and_the_ones_after_it(clip, tmp_path):
    video, goals = clip
    out = tmp_path / "results"
    run(video, goals, out, Counting())
    c = Counting()
    s = Settings(game_id="game-x", ball_detector="yellow", chunk_s=1.0)
    process_game(
        str(video), str(goals), out, s, redo=["players"],
        make_ball=c.ball, make_person=c.person,
    )  # fmt: skip
    assert (c.ball_made, c.person_made) == (0, 1)


def test_scan_in_chunks_matches_one_scan(clip):
    video, _ = clip
    whole = list(scan_video(str(video), YellowBallDetector()))
    parts = []
    for a in range(0, 120, 45):
        parts += list(
            scan_video(str(video), YellowBallDetector(), start_frame=a, stop_frame=a + 45)
        )
    assert [t for t, _ in parts] == pytest.approx([t for t, _ in whole])
    assert [o is None for _, o in parts] == [o is None for _, o in whole]


def test_registered_scan_in_chunks_matches_one_scan(tmp_path):
    rng = np.random.default_rng(0)
    world = np.zeros((H, W + 200, 3), np.uint8)
    world[:120] = rng.integers(0, 255, (120, W + 200, 1), dtype=np.uint8)
    world[:120] = cv2.GaussianBlur(world[:120], (5, 5), 0)
    world[120:] = (200, 140, 20)
    video = tmp_path / "pan.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(30):
        out.write(world[:, 2 * i : 2 * i + W].copy())
    out.release()
    whole = list(scan_registered(str(video), YellowBallDetector(), [0.0]))
    parts = list(scan_registered(str(video), YellowBallDetector(), [0.0], stop_frame=13))
    parts += list(scan_registered(str(video), YellowBallDetector(), [0.0], start_frame=13))
    assert [r[0] for r in parts] == pytest.approx([r[0] for r in whole])
    # frame 20 panned 40 px: it maps 40 px right onto the reference
    h = parts[20][2][0]
    assert h is not None and h[0, 2] == pytest.approx(40, abs=3)


def test_cli_default_out_folder(clip, tmp_path, monkeypatch):
    video, goals = clip
    monkeypatch.chdir(tmp_path)
    import cliptread_ml.process_game as pg

    monkeypatch.setattr(
        pg, "process_game", _with_factories(pg.process_game, person=lambda s: FakeSwimmers())
    )
    rc = main([str(video), "--goals", str(goals), "--ball-detector", "yellow", "--no-overlay"])
    assert rc == 0
    assert (tmp_path / "data" / "results" / "game" / "events.json").exists()
    assert not (tmp_path / "data" / "results" / "game" / "overlay.mp4").exists()


def _with_factories(fn, person):
    def wrapped(*a, **kw):
        return fn(*a, make_person=person, **kw)

    return wrapped


def test_overlay_without_ffmpeg_falls_back_to_opencv(clip, tmp_path, monkeypatch):
    import cliptread_ml.process_game as pg

    monkeypatch.setattr(pg.shutil, "which", lambda name: None)
    video, goals = clip
    res = run(video, goals, tmp_path / "results", Counting())
    assert res.manifest["overlay"]["codec"] == "mp4v"
    assert cv2.VideoCapture(str(tmp_path / "results" / "overlay.mp4")).isOpened()
