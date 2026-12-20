"""Cut swimmer crops from a video for hand-labelling cap colour, and build the labelling page.

    # crops from each clip of each game into one folder (ids continue across runs)
    uv run python -m cliptread_ml.capset export data/clipA.mp4 data/clipA.players.json \\
        --game game-a --clip a1 --dir data/capset
    uv run python -m cliptread_ml.capset export data/clipB.mp4 data/clipB.players.json \\
        --game game-b --clip b1 --dir data/capset
    # one self-contained HTML page with every crop in it, shuffled
    uv run python -m cliptread_ml.capset page data/capset --out data/capset/label.html

Crops are spread over tracks and time: a few per track, at least `min_gap_s` apart,
skipping tiny boxes. Each crop is the swimmer's box with context around it, saved as
a JPG; `manifest.json` records the game, clip, time, track and both boxes. Use neutral
game ids (game-a, game-b) and clip names: the page and labels travel, names of
schools must not. Crops show minors: keep the folder out of git and off the web.
"""

from __future__ import annotations

import argparse
import base64
import json
import random
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

MANIFEST = "manifest.json"


@dataclass
class CropInfo:
    id: str
    game: str
    clip: str
    time_s: float
    track_id: int
    box: list[float]  # swimmer box in frame pixels, x1 y1 x2 y2
    crop: list[int]  # crop rectangle in frame pixels, x1 y1 x2 y2
    file: str  # JPG name inside the crop folder
    scale: float = 1.0  # JPG pixels per frame pixel (big crops are shrunk)

    def box_in_crop(self) -> tuple[float, float, float, float]:
        """The swimmer box in the JPG's pixels."""
        cx, cy = self.crop[0], self.crop[1]
        x1, y1, x2, y2 = self.box
        s = self.scale
        return (x1 - cx) * s, (y1 - cy) * s, (x2 - cx) * s, (y2 - cy) * s


def pick_samples(
    tracks: list[dict],
    per_track: int = 6,
    min_gap_s: float = 1.5,
    min_side: float = 16.0,
    max_side: float = 360.0,
) -> list[tuple[int, list[float]]]:
    """Choose (track_id, box row) pairs spread over each track's life.

    Rows are [time_s, x1, y1, x2, y2, score]. Boxes whose shorter side is below
    `min_side` pixels, or whose longer side is above `max_side` (usually a box
    around several swimmers), are skipped; picks are evenly spaced in time and at least
    `min_gap_s` apart, so one track does not give near-identical crops.
    """
    out: list[tuple[int, list[float]]] = []
    for tr in tracks:
        rows = [
            r
            for r in tr["boxes"]
            if min(r[3] - r[1], r[4] - r[2]) >= min_side
            and max(r[3] - r[1], r[4] - r[2]) <= max_side
        ]
        if not rows:
            continue
        t0, t1 = rows[0][0], rows[-1][0]
        n = max(1, min(per_track, int((t1 - t0) / min_gap_s) + 1))
        targets = [t0 + (t1 - t0) * (k + 0.5) / n for k in range(n)]
        chosen: list[list[float]] = []
        for t in targets:
            row = min(rows, key=lambda r: abs(r[0] - t))
            if all(abs(row[0] - c[0]) >= min_gap_s for c in chosen):
                chosen.append(row)
        out += [(int(tr["id"]), row) for row in chosen]
    return out


def crop_rect(
    box: list[float], width: int, height: int, scale: float = 2.2, min_px: int = 48
) -> list[int]:
    """A square around the box, `scale` times its longer side, kept inside the frame."""
    x1, y1, x2, y2 = box
    side = int(max(min_px, scale * max(x2 - x1, y2 - y1)))
    side = min(side, width, height)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    left = int(round(min(max(0, cx - side / 2), width - side)))
    top = int(round(min(max(0, cy - side / 2), height - side)))
    return [left, top, left + side, top + side]


def read_frames(video: str, times: list[float]) -> dict[float, np.ndarray]:
    """Frames nearest to each time (seconds from clip start), read in one pass."""
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise FileNotFoundError(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    want: dict[int, list[float]] = {}
    for t in times:
        want.setdefault(int(round(t * fps)), []).append(t)
    out: dict[float, np.ndarray] = {}
    i, last = 0, max(want, default=-1)
    try:
        while i <= last:
            ok, frame = cap.read()
            if not ok:
                break
            for t in want.get(i, []):
                out[t] = frame
            i += 1
    finally:
        cap.release()
    return out


def load_manifest(folder: str | Path) -> list[CropInfo]:
    path = Path(folder) / MANIFEST
    if not path.exists():
        return []
    return [CropInfo(**c) for c in json.loads(path.read_text(encoding="utf-8"))["crops"]]


def save_manifest(folder: str | Path, crops: list[CropInfo]) -> None:
    data = {"crops": [asdict(c) for c in crops]}
    (Path(folder) / MANIFEST).write_text(json.dumps(data, indent=1) + "\n")


def export_crops(
    video: str,
    players_json: str,
    folder: str | Path,
    game: str,
    clip: str,
    per_track: int = 6,
    min_gap_s: float = 1.5,
    min_side: float = 16.0,
    quality: int = 92,
    max_px: int = 224,
) -> list[CropInfo]:
    """Cut crops for one clip into `folder`, adding them to its manifest."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    crops = [c for c in load_manifest(folder) if not (c.game == game and c.clip == clip)]
    used = {c.id for c in crops}
    players = json.loads(Path(players_json).read_text(encoding="utf-8"))
    picks = pick_samples(players["tracks"], per_track, min_gap_s, min_side)
    frames = read_frames(video, [row[0] for _, row in picks])
    n = 0
    for track_id, row in picks:
        frame = frames.get(row[0])
        if frame is None:
            continue
        h, w = frame.shape[:2]
        box = [round(float(v), 1) for v in row[1:5]]
        rect = crop_rect(box, w, h)
        while (cid := f"{game}-{clip}-{n:04d}") in used:
            n += 1
        used.add(cid)
        name = f"{cid}.jpg"
        img = frame[rect[1] : rect[3], rect[0] : rect[2]]
        scale = 1.0
        if img.shape[0] > max_px:
            scale = max_px / img.shape[0]
            img = cv2.resize(img, (max_px, max_px), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(folder / name), img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        info = CropInfo(cid, game, clip, round(row[0], 3), track_id, box, rect, name, scale)
        crops.append(info)
    save_manifest(folder, crops)
    return crops


def load_crop(folder: str | Path, info: CropInfo) -> np.ndarray:
    img = cv2.imread(str(Path(folder) / info.file))
    if img is None:
        raise FileNotFoundError(Path(folder) / info.file)
    return img


PAGE_TEMPLATE = Path(__file__).with_name("capset_page.html")


def build_page(folder: str | Path, out: str | Path, seed: int = 0) -> int:
    """Write the labelling page with every crop embedded; returns its size in bytes."""
    folder = Path(folder)
    crops = load_manifest(folder)
    random.Random(seed).shuffle(crops)
    items = []
    for c in crops:
        data = base64.b64encode((folder / c.file).read_bytes()).decode()
        side = (c.crop[2] - c.crop[0]) * c.scale
        bx = c.box_in_crop()
        items.append(
            {
                "id": c.id,
                "src": "data:image/jpeg;base64," + data,
                "box": [round(v / side, 4) for v in bx],
            }
        )
    html = PAGE_TEMPLATE.read_text(encoding="utf-8").replace("__CROPS__", json.dumps(items))
    Path(out).write_text(html)
    return len(html.encode())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cliptread_ml.capset", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="cut crops from one clip")
    ex.add_argument("video")
    ex.add_argument("players", help="tracks JSON from track_players")
    ex.add_argument("--dir", required=True, help="crop folder (manifest.json lives here)")
    ex.add_argument("--game", required=True, help="neutral game id, e.g. game-a")
    ex.add_argument("--clip", required=True, help="neutral clip id, e.g. a1")
    ex.add_argument("--per-track", type=int, default=6)
    ex.add_argument("--min-gap", type=float, default=1.5, help="seconds between crops of a track")
    ex.add_argument("--min-side", type=float, default=16, help="skip boxes smaller than this (px)")
    pg = sub.add_parser("page", help="build the labelling page")
    pg.add_argument("dir")
    pg.add_argument("--out", required=True)
    pg.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    if args.cmd == "export":
        crops = export_crops(
            args.video,
            args.players,
            args.dir,
            args.game,
            args.clip,
            args.per_track,
            args.min_gap,
            args.min_side,
        )
        mine = sum(c.game == args.game and c.clip == args.clip for c in crops)
        print(
            f"{mine} crops for {args.game}/{args.clip}; {len(crops)} in {args.dir}", file=sys.stderr
        )
    else:
        size = build_page(args.dir, args.out, args.seed)
        print(f"wrote {args.out} ({size / 1e6:.1f} MB)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
