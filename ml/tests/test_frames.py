"""Frame extraction for labelling: timing, names, game-level splits, manifest."""

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from cliptread_ml.cli import main
from cliptread_ml.frames import (
    assign_splits,
    build_dataset,
    extract_frames,
    frame_name,
    game_id_from_path,
)
from cliptread_ml.yolo_data import parse_name

W, H, FPS = 160, 90, 10


def make_video(path: Path, seconds: float) -> Path:
    """Tiny clip whose brightness encodes the frame index, so we can check timing."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    assert out.isOpened()
    for i in range(round(seconds * FPS)):
        out.write(np.full((H, W, 3), min(5 * i, 255), np.uint8))
    out.release()
    return path


def test_frame_name_round_trips_with_yolo_data():
    name = frame_name("game-a", 1140.2671)
    assert name == "game-a_01140_267.jpg"
    f = parse_name(Path(name), "x")
    assert (f.game, f.time_s) == ("game-a", 1140.267)


def test_game_id_from_path():
    assert game_id_from_path(Path("Senior Night vs Clovis.MP4")) == "senior-night-vs-clovis"
    with pytest.raises(ValueError):
        game_id_from_path(Path("___.mp4"))


def test_extract_every_two_seconds(tmp_path):
    video = make_video(tmp_path / "g.mp4", 7)
    rec = extract_frames(video, tmp_path / "out", "g1", every_s=2.0)
    assert [f.time_s for f in rec.frames] == [0.0, 2.0, 4.0, 6.0]
    assert rec.frames[1].file == "g1/images/g1_00002_000.jpg"
    assert rec.video == "g.mp4"
    assert rec.duration_s == pytest.approx(7.0, abs=0.01)
    img = cv2.imread(str(tmp_path / "out" / rec.frames[2].file))
    assert img.shape == (H, W, 3)
    assert abs(int(img.mean()) - 5 * 40) < 6  # frame 40 = 4.0 s, not a neighbour


def test_extract_max_width(tmp_path):
    video = make_video(tmp_path / "g.mp4", 1)
    rec = extract_frames(video, tmp_path / "out", "g", every_s=0.5, max_width=80)
    assert len(rec.frames) == 2
    assert cv2.imread(str(tmp_path / "out" / rec.frames[0].file)).shape == (45, 80, 3)


def test_extract_bad_video(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises((OSError, ValueError)):
        extract_frames(bad, tmp_path / "out", "bad")


def test_splits_hold_out_whole_games():
    games = [f"g{i}" for i in range(10)]
    splits, warnings = assign_splits(games)
    counts = {s: sum(1 for v in splits.values() if v == s) for s in ("train", "val", "test")}
    assert counts == {"train": 6, "val": 2, "test": 2}
    assert warnings == []
    assert assign_splits(list(reversed(games)))[0] == splits  # same on every machine


def test_splits_small_counts():
    assert assign_splits(["a"])[0] == {"a": "train"}
    assert sorted(assign_splits(["a", "b"])[0].values()) == ["test", "train"]
    assert sorted(assign_splits(["a", "b", "c"])[0].values()) == ["test", "train", "val"]


def test_splits_keep_existing_and_obey_flags():
    splits, _ = assign_splits(["a", "b", "c", "d"], existing={"a": "train", "b": "train"})
    assert splits["a"] == splits["b"] == "train"
    splits, _ = assign_splits(["a", "b", "c"], test_games=["a"], val_games=["b"])
    assert splits == {"a": "test", "b": "val", "c": "train"}
    with pytest.raises(ValueError, match="both"):
        assign_splits(["a", "b"], val_games=["a"], test_games=["a"])
    with pytest.raises(ValueError, match="unknown"):
        assign_splits(["a", "b"], test_games=["zzz"])
    with pytest.raises(ValueError, match="nothing left"):
        assign_splits(["a", "b"], val_games=["a"], test_games=["b"])


def test_build_dataset_writes_manifest_and_keeps_splits(tmp_path):
    vids = [make_video(tmp_path / f"Game {c}.mp4", 3) for c in "ABC"]
    out = tmp_path / "frames"
    data = build_dataset(vids, out, every_s=2.0)

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest == data
    assert set(manifest["games"]) == {"game-a", "game-b", "game-c"}
    assert sorted(len(v) for v in manifest["splits"].values()) == [1, 1, 1]
    assert sum(manifest["frame_counts"].values()) == 6
    for rec in manifest["games"].values():
        for f in rec["frames"]:
            assert (out / f["file"]).is_file()
    first = {g: r["split"] for g, r in manifest["games"].items()}

    # Adding a game later never moves an existing one.
    more = make_video(tmp_path / "Game D.mp4", 3)
    data = build_dataset([more], out, every_s=2.0)
    assert {g: data["games"][g]["split"] for g in first} == first
    assert data["games"]["game-d"]["split"] == "train"

    # Re-extracting a game at a new rate replaces its frames.
    data = build_dataset([more], out, every_s=1.0)
    assert len(data["games"]["game-d"]["frames"]) == 3
    assert len(list((out / "game-d" / "images").glob("*.jpg"))) == 3


def test_cli_extract_frames(tmp_path, capsys):
    a = make_video(tmp_path / "a.mp4", 2)
    b = make_video(tmp_path / "b.mp4", 2)
    out = tmp_path / "frames"
    rc = main(["extract-frames", str(a), str(b), "--out", str(out), "--test-game", "a"])
    assert rc == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["splits"] == {"train": ["b"], "val": [], "test": ["a"]}
    assert "manifest ->" in capsys.readouterr().err
