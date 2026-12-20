import importlib.util
from pathlib import Path

import pytest

from cliptread_ml.yolo_data import Frame, find_frames, parse_name, split_frames, write_dataset

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def frames(game, times):
    return [Frame(Path(f"/d/{game}/images/{game}_{t}.jpg"), game, t) for t in times]


def make_game(root, game, times):
    (root / game / "images").mkdir(parents=True)
    (root / game / "labels").mkdir()
    for t in times:
        stem = f"{game}_{int(t):05d}_{round((t % 1) * 1000):03d}"
        (root / game / "images" / f"{stem}.jpg").write_bytes(b"")
        (root / game / "labels" / f"{stem}.txt").write_text("0 0.5 0.5 0.01 0.02\n")
    return root / game


def test_parse_name_reads_game_and_time():
    f = parse_name(Path("game-a_01140_267.jpg"), "x")
    assert (f.game, f.time_s) == ("game-a", pytest.approx(1140.267))
    assert parse_name(Path("odd.jpg"), "folder").game == "folder"


def test_split_by_game_never_mixes():
    fs = frames("game-a", range(10)) + frames("game-b", range(5)) + frames("game-c", range(3))
    s = split_frames(fs, val_games=["game-b"], test_games=["game-c"])
    assert {f.game for f in s.train} == {"game-a"}
    assert {f.game for f in s.val} == {"game-b"}
    assert {f.game for f in s.test} == {"game-c"}
    assert not s.warnings


def test_split_defaults_val_to_last_game_with_warning():
    s = split_frames(frames("game-a", range(4)) + frames("game-b", range(4)))
    assert {f.game for f in s.val} == {"game-b"} and s.warnings


def test_split_rejects_bad_choices():
    fs = frames("game-a", range(4)) + frames("game-b", range(4))
    with pytest.raises(ValueError):
        split_frames(fs, val_games=["game-z"])
    with pytest.raises(ValueError):
        split_frames(fs, val_games=["game-a"], test_games=["game-b"])


def test_one_game_splits_by_time_with_gap_and_warns():
    s = split_frames(frames("game-a", range(0, 101)), val_frac=0.2, gap_s=5)
    assert min(f.time_s for f in s.val) == 80
    assert max(f.time_s for f in s.train) < 75  # contiguous blocks, gap dropped
    assert "only one game" in s.warnings[0]
    with pytest.raises(ValueError):
        split_frames(frames("game-a", range(10)), test_games=["game-a"])


def test_script_writes_yaml_and_lists(tmp_path, capsys):
    a = make_game(tmp_path / "in", "game-a", [1.5, 2.25, 3.0])
    b = make_game(tmp_path / "in", "game-b", [10.0, 11.0])
    out = tmp_path / "ds"
    mod = load_script("make_yolo_dataset")
    assert mod.main([str(a), str(b), "--val-game", "game-b", "--out", str(out)]) == 0
    yaml = (out / "data.yaml").read_text(encoding="utf-8")
    assert "train: train.txt" in yaml and "val: val.txt" in yaml and "0: ball" in yaml
    assert len((out / "train.txt").read_text(encoding="utf-8").splitlines()) == 3
    assert all("game-b" in p for p in (out / "val.txt").read_text(encoding="utf-8").splitlines())
    assert "3 with a ball" in capsys.readouterr().out
    assert [f.time_s for f in find_frames([a])] == [1.5, 2.25, 3.0]


def test_write_dataset_skips_empty_test(tmp_path):
    s = split_frames(frames("game-a", range(4)) + frames("game-b", range(4)), ["game-b"])
    write_dataset(s, tmp_path)
    assert "test:" not in (tmp_path / "data.yaml").read_text(encoding="utf-8")


def test_train_args_small_object_defaults():
    mod = load_script("train_ball")
    kw = mod.train_kwargs(mod.build_parser().parse_args(["--data", "d.yaml", "--epochs", "5"]))
    assert kw["imgsz"] == 1280 and kw["epochs"] == 5 and kw["device"] == 0
    assert kw["flipud"] == 0.0 and kw["mosaic"] == 1.0
    cpu = mod.build_parser().parse_args(["--data", "d.yaml", "--device", "cpu", "--model", "s"])
    assert mod.train_kwargs(cpu)["device"] == "cpu"
