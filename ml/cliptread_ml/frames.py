"""Pull frames out of game video for labelling, split by game, and write a manifest.

One JPEG every N seconds (default 2) per game, in the layout `yolo_data.py` and
`scripts/make_yolo_dataset.py` already read:

    OUT/<game>/images/<game>_01140_267.jpg   # game id, then video time 1140.267 s
    OUT/manifest.json                        # games, split, every frame and its time

Whole games go to train, val or test, never single frames (CLAUDE.md): frames
seconds apart are near copies, so a frame split would leak. A game keeps its
split once it is in the manifest, so adding a new game later never moves an
old one into a model's training set after the fact.

CPU only: frames are decoded in order with `grab()` and only the kept ones are
converted to images, which is faster than seeking in long H.264 files.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2

MANIFEST_VERSION = 1
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class FrameRecord:
    file: str  # relative to the output folder, POSIX slashes
    time_s: float


@dataclass
class GameRecord:
    game: str
    video: str  # file name only: full paths can name people and folders
    split: str
    fps: float
    width: int
    height: int
    duration_s: float
    every_s: float
    frames: list[FrameRecord] = field(default_factory=list)


def game_id_from_path(path: Path) -> str:
    """`Senior Night vs Clovis.MP4` -> `senior-night-vs-clovis`."""
    slug = re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")
    if not slug:
        raise ValueError(f"cannot make a game id from {path.name!r}; pass one")
    return slug


def frame_name(game: str, time_s: float) -> str:
    """`frame_name('game-a', 1140.2671)` -> `game-a_01140_267.jpg`."""
    ms = round(time_s * 1000)
    return f"{game}_{ms // 1000:05d}_{ms % 1000:03d}.jpg"


def extract_frames(
    video: Path,
    out_dir: Path,
    game: str,
    every_s: float = 2.0,
    max_width: int | None = None,
    quality: int = 92,
) -> GameRecord:
    """Save one frame every `every_s` seconds of `video` under OUT/<game>/images/."""
    if every_s <= 0:
        raise ValueError("every_s must be > 0")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise OSError(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    images = out_dir / game / "images"
    images.mkdir(parents=True, exist_ok=True)
    rec = GameRecord(game, video.name, "", round(fps, 3), width, height, 0.0, every_s)

    index, next_t, last_t = 0, 0.0, 0.0
    try:
        while cap.grab():
            # Decoder timestamps follow variable frame rate phone video; fall back
            # to index / fps when the backend does not report them.
            ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            t = ms / 1000.0 if ms > 0 or index == 0 else index / fps
            last_t = t
            index += 1
            if t + 0.5 / fps < next_t:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            if max_width and frame.shape[1] > max_width:
                h = round(frame.shape[0] * max_width / frame.shape[1])
                frame = cv2.resize(frame, (max_width, h), interpolation=cv2.INTER_AREA)
            name = frame_name(game, t)
            if not cv2.imwrite(str(images / name), frame, [cv2.IMWRITE_JPEG_QUALITY, quality]):
                raise OSError(f"cannot write {images / name}")
            rec.frames.append(FrameRecord(f"{game}/images/{name}", round(t, 3)))
            # Next target on the fixed grid 0, N, 2N... so drift never builds up.
            next_t = (math.floor(t / every_s + 1e-9) + 1) * every_s
    finally:
        cap.release()
    if not rec.frames:
        raise ValueError(f"no frames could be read from {video}")
    rec.duration_s = round(last_t + 1.0 / fps, 3)
    return rec


def assign_splits(
    games: list[str],
    existing: dict[str, str] | None = None,
    val_games: list[str] | None = None,
    test_games: list[str] | None = None,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
) -> tuple[dict[str, str], list[str]]:
    """Map every game to train, val or test; return (splits, warnings).

    Existing assignments and --val-game / --test-game win. Other new games fill
    test first, then val, until each holds its share of games (at least one
    each once there are three games), and the rest train. Order is sorted by
    game id so the result is the same on every machine.
    """
    existing = dict(existing or {})
    val_games, test_games = list(val_games or []), list(test_games or [])
    if set(val_games) & set(test_games):
        raise ValueError("a game cannot be in both val and test")
    known = set(games) | set(existing)
    for g in val_games + test_games:
        if g not in known:
            raise ValueError(f"unknown game {g!r}; known: {', '.join(sorted(known))}")
    out: dict[str, str] = {}
    warnings: list[str] = []
    for g in sorted(known):
        forced = "val" if g in val_games else "test" if g in test_games else None
        if g in existing and forced and existing[g] != forced:
            warnings.append(f"{g} moved from {existing[g]} to {forced} on request")
        out[g] = forced or existing.get(g, "")

    n = len(out)
    want = {
        "test": max(1 if n >= 2 else 0, round(test_frac * n)),
        "val": max(1 if n >= 3 else 0, round(val_frac * n)),
    }
    for g in sorted(k for k, v in out.items() if not v):
        counts = {s: sum(1 for v in out.values() if v == s) for s in SPLITS}
        if counts["test"] < want["test"]:
            out[g] = "test"
        elif counts["val"] < want["val"]:
            out[g] = "val"
        else:
            out[g] = "train"

    if not any(v == "train" for v in out.values()):
        raise ValueError("every game is held out; nothing left to train on")
    if n == 1:
        warnings.append(
            "only one game: it is all train. Add a second game so one can be held out;"
            " make_yolo_dataset.py falls back to a time split meanwhile."
        )
    elif n == 2:
        warnings.append("two games: one train, one test, no val game yet")
    return out, warnings


def load_manifest(path: Path) -> dict:
    if not path.is_file():
        return {"version": MANIFEST_VERSION, "games": {}}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("version") != MANIFEST_VERSION:
        raise ValueError(f"{path}: unsupported manifest version {data.get('version')!r}")
    return data


def write_manifest(path: Path, games: dict[str, GameRecord], warnings: list[str]) -> dict:
    ordered = {g: asdict(games[g]) for g in sorted(games)}
    data = {
        "version": MANIFEST_VERSION,
        "splits": {s: [g for g, r in ordered.items() if r["split"] == s] for s in SPLITS},
        "frame_counts": {
            s: sum(len(r["frames"]) for r in ordered.values() if r["split"] == s) for s in SPLITS
        },
        "warnings": warnings,
        "games": ordered,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return data


def _record_from_dict(d: dict) -> GameRecord:
    frames = [FrameRecord(**f) for f in d.get("frames", [])]
    return GameRecord(**{**d, "frames": frames})


def build_dataset(
    videos: list[Path],
    out_dir: Path,
    game_ids: list[str] | None = None,
    every_s: float = 2.0,
    val_games: list[str] | None = None,
    test_games: list[str] | None = None,
    max_width: int | None = None,
    quality: int = 92,
) -> dict:
    """Extract frames from each video, assign splits, write OUT/manifest.json.

    Games already in the manifest stay; re-running a game replaces its frames.
    """
    if game_ids and len(game_ids) != len(videos):
        raise ValueError("give one --game-id per video, or none")
    ids = game_ids or [game_id_from_path(v) for v in videos]
    if len(set(ids)) != len(ids):
        raise ValueError(f"two videos map to the same game id: {ids}")

    manifest_path = out_dir / "manifest.json"
    old = load_manifest(manifest_path)
    games = {g: _record_from_dict(r) for g, r in old["games"].items()}

    for video, game in zip(videos, ids, strict=True):
        old_imgs = out_dir / game / "images"
        if old_imgs.is_dir():
            for p in old_imgs.glob(f"{game}_*.jpg"):
                p.unlink()
        games[game] = extract_frames(video, out_dir, game, every_s, max_width, quality)

    existing = {g: r["split"] for g, r in old["games"].items()}
    splits, warnings = assign_splits(list(games), existing, val_games, test_games)
    for g, rec in games.items():
        rec.split = splits[g]
    return write_manifest(manifest_path, games, warnings)
