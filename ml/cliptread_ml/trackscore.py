"""Score swimmer tracks on real film against hand-labelled cap crops.

    uv run python -m cliptread_ml.trackscore data/capset cap-labels.json \\
        data/a08.players.json:a08 data/b18.players.json:b18

Each labelled crop from `capset export` is a moment where a person said which cap
colour one swimmer wears: a clip, a time and a box. Any tracker's output for that clip
can be scored against those moments, even though the crops came from another run:
each labelled box is matched to the track box at the same time with IoU >= 0.5.

- tracks with both colours: tracks holding two or more labels where the labels
  disagree. A swimmer keeps one cap all game, so this is an ID swap (or a label slip).
- purity: share of matched labels that agree with their track's majority label.
- colour right: share of matched labels equal to the track's `cap_colour`. This is
  what a stats page would get right: swaps and colour mistakes both count against it.

Labels come from the labelling page; crops and labels show minors: keep them out of git.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .capset import CropInfo, load_manifest
from .swimmers import Box, iou

COLOURS = ("red", "white")


@dataclass
class TrackScore:
    tracks: int  # tracks in the players file
    labelled: int  # labelled crops of this clip
    matched: int  # labelled crops matched to a track box
    multi: int  # tracks holding two or more labels
    mixed: int  # of those, tracks whose labels disagree
    purity: float
    colour_right: float


def _box(xyxy: list[float]) -> Box:
    return Box(xyxy[0], xyxy[1], xyxy[2], xyxy[3], 1.0)


def score_tracks(
    tracks: list[dict],
    crops: list[CropInfo],
    labels: dict[str, str],
    clip: str,
    min_iou: float = 0.5,
    max_dt: float = 0.06,
) -> TrackScore:
    """Score one clip's tracks (players JSON `tracks`) against its labelled crops."""
    points = [c for c in crops if c.clip == clip and labels.get(c.id) in COLOURS]
    by_time: dict[int, list[tuple[dict, float, list[float]]]] = defaultdict(list)
    for t in tracks:
        for b in t["boxes"]:
            by_time[round(b[0] * 10)].append((t, b[0], b[1:5]))
    held: dict[int, list[str]] = defaultdict(list)
    right = 0
    for c in points:
        key = round(c.time_s * 10)
        best, best_track = 0.0, None
        for k in (key - 1, key, key + 1):
            for t, t_s, b in by_time.get(k, []):
                if abs(t_s - c.time_s) > max_dt:
                    continue
                s = iou(_box(c.box), _box(b))
                if s > best:
                    best, best_track = s, t
        if best_track is None or best < min_iou:
            continue
        lab = labels[c.id]
        held[best_track["id"]].append(lab)
        right += best_track.get("cap_colour") == lab
    matched = sum(len(v) for v in held.values())
    multi = [v for v in held.values() if len(v) >= 2]
    majority = sum(Counter(v).most_common(1)[0][1] for v in held.values())
    return TrackScore(
        tracks=len(tracks),
        labelled=len(points),
        matched=matched,
        multi=len(multi),
        mixed=sum(len(set(v)) > 1 for v in multi),
        purity=majority / matched if matched else 0.0,
        colour_right=right / matched if matched else 0.0,
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cliptread_ml.trackscore", description=__doc__)
    ap.add_argument("crops", help="crop folder from `capset export` (has manifest.json)")
    ap.add_argument("labels", help="labels JSON from the labelling page")
    ap.add_argument("players", nargs="+", help="PLAYERS_JSON:CLIP, one per clip")
    args = ap.parse_args(argv)
    crops = load_manifest(args.crops)
    labels = json.loads(Path(args.labels).read_text())
    total = Counter()
    for item in args.players:
        path, _, clip = item.rpartition(":")
        if not path:
            ap.error(f"expected PLAYERS_JSON:CLIP, got {item!r}")
        tracks = json.loads(Path(path).read_text())["tracks"]
        s = score_tracks(tracks, crops, labels, clip)
        print(
            f"{clip}: {s.tracks} tracks, matched {s.matched}/{s.labelled} labels, "
            f"both colours {s.mixed}/{s.multi}, purity {s.purity:.0%}, "
            f"colour right {s.colour_right:.0%}"
        )
        total.update(
            tracks=s.tracks,
            matched=s.matched,
            multi=s.multi,
            mixed=s.mixed,
            pure=round(s.purity * s.matched),
            right=round(s.colour_right * s.matched),
        )
    if len(args.players) > 1 and total["matched"]:
        print(
            f"all: {total['tracks']} tracks, both colours {total['mixed']}/{total['multi']}, "
            f"purity {total['pure'] / total['matched']:.1%}, "
            f"colour right {total['right'] / total['matched']:.1%}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
