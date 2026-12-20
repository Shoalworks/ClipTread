"""Build an Ultralytics dataset (YAML + file lists) from labelled frames, split by game.

Input folders look like `<game>/images/*.jpg` with `<game>/labels/*.txt` beside
them (YOLO format, class 0 = ball). Frame names encode the game and the video
time: `game-a_01140_267.jpg` is game `game-a` at 1140.267 s. An image without a
label file is a frame with no ball (a background example).

Train and evaluation frames must come from different games (CLAUDE.md): frames
a few seconds apart are near copies, so a frame split measures memory, not
skill. With only one game the fallback is a time split into contiguous blocks,
with a gap between them, which is weaker and says so.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
_NAME = re.compile(r"^(?P<game>.+)_(?P<sec>\d+)_(?P<frac>\d+)$")


@dataclass(frozen=True)
class Frame:
    path: Path
    game: str
    time_s: float


@dataclass
class Split:
    train: list[Frame] = field(default_factory=list)
    val: list[Frame] = field(default_factory=list)
    test: list[Frame] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def parse_name(path: Path, fallback_game: str) -> Frame:
    """`game-a_01140_267.jpg` -> Frame(game='game-a', time_s=1140.267)."""
    m = _NAME.match(path.stem)
    if m is None:
        return Frame(path, fallback_game, 0.0)
    return Frame(path, m["game"], float(f"{int(m['sec'])}.{m['frac']}"))


def find_frames(folders: list[Path]) -> list[Frame]:
    frames = []
    for folder in folders:
        images = folder / "images"
        if not images.is_dir():
            raise FileNotFoundError(f"{folder} has no images/ folder")
        for p in sorted(images.iterdir()):
            if p.suffix.lower() in IMAGE_EXTS:
                frames.append(parse_name(p.resolve(), folder.name))
    return frames


def split_frames(
    frames: list[Frame],
    val_games: list[str] | None = None,
    test_games: list[str] | None = None,
    val_frac: float = 0.2,
    gap_s: float = 5.0,
) -> Split:
    """By game when there are two or more games, else by time within the one game."""
    games = sorted({f.game for f in frames})
    if not games:
        raise ValueError("no frames found")
    val_games, test_games = list(val_games or []), list(test_games or [])
    for g in val_games + test_games:
        if g not in games:
            raise ValueError(f"unknown game {g!r}; found {', '.join(games)}")
    if set(val_games) & set(test_games):
        raise ValueError("a game cannot be in both val and test")

    out = Split()
    if len(games) == 1:
        if test_games:
            raise ValueError("only one game: cannot hold a game out for test")
        frames = sorted(frames, key=lambda f: f.time_s)
        t0, t1 = frames[0].time_s, frames[-1].time_s
        cut = t1 - val_frac * (t1 - t0)
        out.train = [f for f in frames if f.time_s < cut - gap_s]
        out.val = [f for f in frames if f.time_s >= cut]
        out.warnings.append(
            f"only one game ({games[0]}): val is the last {val_frac:.0%} of its timeline"
            f" (from {cut:.1f} s, {gap_s:g} s gap dropped). Same game, same light and"
            " players, so scores will look better than on a new game. Label a second"
            " game and use --val-game."
        )
        if not out.train or not out.val:
            raise ValueError("time split left train or val empty; label more of the game")
        return out

    if not val_games:
        val_games = [g for g in games if g not in test_games][-1:]
        out.warnings.append(f"no --val-game given, using {val_games[0]}")
    held = set(val_games) | set(test_games)
    if held >= set(games):
        raise ValueError("every game is held out; nothing left to train on")
    for f in frames:
        if f.game in val_games:
            out.val.append(f)
        elif f.game in test_games:
            out.test.append(f)
        else:
            out.train.append(f)
    return out


def write_dataset(split: Split, out_dir: Path) -> Path:
    """Write train.txt / val.txt (/ test.txt) and data.yaml; return the YAML path.

    Lists hold absolute image paths; Ultralytics finds each label by swapping
    `/images/` for `/labels/` in the path, which matches the input layout.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [f"path: {out_dir.resolve().as_posix()}"]
    for name in ("train", "val", "test"):
        part: list[Frame] = getattr(split, name)
        if not part:
            continue
        (out_dir / f"{name}.txt").write_text(
            "".join(f"{f.path.as_posix()}\n" for f in part), encoding="utf-8"
        )
        lines.append(f"{name}: {name}.txt")
    lines += ["names:", "  0: ball", ""]
    yaml = out_dir / "data.yaml"
    yaml.write_text("\n".join(lines), encoding="utf-8")
    return yaml


def count_labelled(frames: list[Frame]) -> int:
    """Frames whose label file exists and has at least one box."""
    n = 0
    for f in frames:
        label = f.path.parent.parent / "labels" / f"{f.path.stem}.txt"
        if label.is_file() and label.read_text(encoding="utf-8").strip():
            n += 1
    return n
