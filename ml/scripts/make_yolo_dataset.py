"""Write an Ultralytics dataset YAML + train/val file lists from labelled frame folders.

    python scripts/make_yolo_dataset.py data/frames/game-a data/frames/game-b \
        --val-game game-b --out data/yolo-ball

Each folder holds images/*.jpg and labels/*.txt (YOLO format, class 0 = ball).
Splits by game; with a single game it falls back to a time split and warns.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cliptread_ml.yolo_data import count_labelled, find_frames, split_frames, write_dataset


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folders", nargs="+", type=Path, help="<game>/ folders with images/, labels/")
    ap.add_argument("--out", type=Path, default=Path("data/yolo-ball"), help="output folder")
    ap.add_argument("--val-game", action="append", default=[], help="game id(s) for validation")
    ap.add_argument("--test-game", action="append", default=[], help="game id(s) kept for test")
    ap.add_argument(
        "--val-frac", type=float, default=0.2, help="one-game fallback: share of timeline for val"
    )
    ap.add_argument(
        "--gap", type=float, default=5.0, help="one-game fallback: seconds dropped between blocks"
    )
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    frames = find_frames(args.folders)
    split = split_frames(frames, args.val_game, args.test_game, args.val_frac, args.gap)
    for w in split.warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    yaml = write_dataset(split, args.out)
    for name in ("train", "val", "test"):
        part = getattr(split, name)
        if part:
            games = ", ".join(sorted({f.game for f in part}))
            print(
                f"{name:5}: {len(part):5} images, {count_labelled(part):5} with a ball  ({games})"
            )
    print(f"dataset -> {yaml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
