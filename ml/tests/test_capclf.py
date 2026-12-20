"""Crop export, labelling page and the learned cap-colour classifier, on synthetic pools."""

import json

import cv2
import numpy as np
import pytest

import cliptread_ml.track_players as tp
from cliptread_ml.capclf import CapModel, evaluate, features, fit, scores
from cliptread_ml.capset import (
    build_page,
    crop_rect,
    export_crops,
    load_manifest,
    main,
    pick_samples,
)
from cliptread_ml.swimmers import Box
from cliptread_ml.track_players import track_video

from .test_players import RED_BGR, WHITE_BGR, FakeDetector, pool, swimmer

MAROON_BGR = (40, 30, 120)  # red cap after compression
BEIGE_BGR = (170, 200, 215)  # white cap after compression


def noisy_swimmer(rng, cap):
    """A crop of one swimmer with a jittered cap colour, plus its box."""
    img = pool(160, 120)
    jitter = rng.integers(-20, 21, 3)
    colour = tuple(int(np.clip(c + j, 0, 255)) for c, j in zip(cap, jitter, strict=True))
    box = swimmer(img, 80 + int(rng.integers(-10, 11)), 60, colour)
    return img, box


def training_set(rng, n=20):
    x, y = [], []
    for cap, label in ((RED_BGR, 1), (MAROON_BGR, 1), (WHITE_BGR, 0), (BEIGE_BGR, 0)):
        for _ in range(n):
            img, box = noisy_swimmer(rng, cap)
            x.append(features(img, box))
            y.append(label)
    return np.array(x), np.array(y, float)


def test_pick_samples_spreads_over_time_and_skips_tiny_boxes():
    rows = [[t / 10, 100, 100, 140, 130, 0.9] for t in range(100)]  # 10 s of a 40x30 box
    tiny = [[t / 10, 0, 0, 8, 8, 0.9] for t in range(100)]
    picks = pick_samples([{"id": 1, "boxes": rows}, {"id": 2, "boxes": tiny}], per_track=4)
    times = [row[0] for _, row in picks]
    assert [tid for tid, _ in picks] == [1, 1, 1, 1]
    assert all(b - a >= 1.5 for a, b in zip(times, times[1:], strict=False))
    assert times[0] < 2.5 and times[-1] > 7.5


def test_crop_rect_is_square_and_inside_the_frame():
    x1, y1, x2, y2 = crop_rect([1900, 10, 1919, 40], 1920, 1080)
    assert x2 - x1 == y2 - y1 >= 48
    assert x1 >= 0 and y1 >= 0 and x2 <= 1920 and y2 <= 1080


def test_features_and_model_tell_red_from_white():
    rng = np.random.default_rng(0)
    x, y = training_set(rng)
    model = fit(x, y)
    xt, yt = training_set(np.random.default_rng(1), n=10)
    pred = (model.prob_red(xt) >= 0.5).astype(float)
    assert (pred == yt).mean() >= 0.95
    img, box = noisy_swimmer(rng, MAROON_BGR)
    assert model.vote(img, box) == "red"
    img, box = noisy_swimmer(rng, BEIGE_BGR)
    assert model.vote(img, box) == "white"
    assert model.vote(pool(80, 60), Box(10, 10, 40, 40, 1.0)) in (None, "red", "white")


def test_model_round_trips_and_rejects_old_features(tmp_path):
    model = fit(*training_set(np.random.default_rng(0), n=5))
    path = tmp_path / "m.json"
    model.save(path)
    again = CapModel.load(path)
    x = np.ones(len(model.mean))
    assert again.prob_red(x) == pytest.approx(model.prob_red(x))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["features_version"] = 0
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="retrain"):
        CapModel.load(path)


def test_scores_count_abstentions_as_misses():
    s = scores(["red", "red", "white", "white"], ["red", None, "white", "red"])
    assert s["red"]["precision"] == 0.5 and s["red"]["recall"] == 0.5
    assert s["white"]["precision"] == 1.0 and s["white"]["recall"] == 0.5
    assert s["accuracy"]["abstain"] == 0.25


def write_game(tmp_path, name, caps, n_frames=30):
    """A synthetic clip with one swimmer per cap colour, and its players JSON."""
    video = tmp_path / f"{name}.mp4"
    out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (640, 360))
    tracks = {i: [] for i in range(len(caps))}
    for f in range(n_frames):
        img = pool()
        for i, cap in enumerate(caps):
            b = swimmer(img, 100 + 120 * i + f, 150 + 40 * (i % 3), cap)
            tracks[i].append([f / 10, b.x1, b.y1, b.x2, b.y2, 0.9])
        out.write(img)
    out.release()
    players = tmp_path / f"{name}.players.json"
    data = {"tracks": [{"id": i + 1, "boxes": rows} for i, rows in tracks.items()]}
    players.write_text(json.dumps(data))
    return video, players


def test_export_page_and_evaluate_by_game(tmp_path):
    folder = tmp_path / "crops"
    caps = [RED_BGR, WHITE_BGR, MAROON_BGR, BEIGE_BGR]
    labels = {}
    for game in ("game-a", "game-b"):
        video, players = write_game(tmp_path, game, caps)
        export_crops(str(video), str(players), folder, game, "c1", per_track=3, min_gap_s=0.5)
    crops = load_manifest(folder)
    assert {c.game for c in crops} == {"game-a", "game-b"}
    assert len(crops) == 2 * 4 * 3
    assert all((folder / c.file).exists() for c in crops)
    for c in crops:
        labels[c.id] = "red" if c.track_id in (1, 3) else "white"
    labels[crops[0].id] = "unsure"

    # exporting the same clip again replaces its crops instead of adding more
    video, players = write_game(tmp_path, "game-a", caps)
    export_crops(str(video), str(players), folder, "game-a", "c1", per_track=3, min_gap_s=0.5)
    assert len(load_manifest(folder)) == len(crops)

    page = tmp_path / "label.html"
    assert main(["page", str(folder), "--out", str(page)]) == 0
    html = page.read_text(encoding="utf-8")
    assert html.count("data:image/jpeg;base64,") == len(crops)
    assert "__CROPS__" not in html and "localStorage" in html
    assert build_page(folder, page) < 20_000_000

    result = evaluate(folder, labels)
    assert set(result) == {"game-a", "game-b"}
    for r in result.values():
        assert r["model_no_abstain"]["accuracy"]["all"] >= 0.9
        assert {"rule", "model"} <= set(r)


def test_track_video_uses_the_cap_model(monkeypatch):
    model = fit(*training_set(np.random.default_rng(0)))
    boxes, frames = [], []
    for i in range(12):
        img = pool()
        a = swimmer(img, 150 + 5 * i, 200, MAROON_BGR)
        b = swimmer(img, 450 - 5 * i, 260, BEIGE_BGR)
        frames.append(img)
        boxes.append([a, b])

    monkeypatch.setattr(
        tp, "sampled_frames", lambda path, every: ((i, i / 10, f) for i, f in enumerate(frames))
    )
    result = track_video(
        "none.mp4",
        FakeDetector(boxes),
        every=1,
        teams={"red": "home", "white": "away"},
        cap_model=model,
    )
    assert [t.cap_colour for t in result.tracks] == ["red", "white"]
    with pytest.raises(ValueError, match="cap model"):
        track_video("none.mp4", FakeDetector([]), teams={"dark": "x"}, cap_model=model)
