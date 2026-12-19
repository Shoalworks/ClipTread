"""Track every swimmer in a game video and name their team by cap colour.

    uv sync --extra players
    uv run python -m cliptread_ml.track_players data/clip.mp4 \\
        --team red=home --team white=away --overlay data/clip.players.mp4

Writes VIDEO.players.json: one entry per track with its boxes over time, cap
colour, team and an empty `cap_number` for a person to fill in. The optional
overlay video draws the boxes and IDs so a person can check the tracking by
eye. Keep both files out of git: they come from game film.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .caps import COLOURS, cap_colour, cap_vote
from .motion import CameraMotion
from .swimmers import PersonDetector, find_swimmers
from .tracking import Tracker, TrackParams

DRAW = {"red": (40, 40, 230), "white": (245, 245, 245), "dark": (60, 60, 60)}


@dataclass
class PlayerTrack:
    id: int
    cap_colour: str
    team: str | None
    colour_votes: dict[str, int]
    start_s: float
    end_s: float
    # [time_s, x1, y1, x2, y2, score] per sampled frame where the swimmer was seen
    boxes: list[list[float]]
    cap_number: int | None = None  # filled in by hand until number reading lands


@dataclass
class PlayersFile:
    video: str
    sample_fps: float
    frame_width: int
    frame_height: int
    tracks: list[PlayerTrack] = field(default_factory=list)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1) + "\n")


def sampled_frames(path: str, every: int) -> Iterator[tuple[int, float, np.ndarray]]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            if i % every == 0:
                yield i, i / fps, frame
            i += 1
    finally:
        cap.release()


def track_video(
    video: str,
    detector: PersonDetector,
    every: int = 6,
    teams: dict[str, str] | None = None,
    params: TrackParams | None = None,
    min_seen: int = 5,
    overlay: str | None = None,
    log: bool = False,
) -> PlayersFile:
    teams = teams or {}
    colours = tuple(teams) or COLOURS
    tracker = Tracker(params)
    motion = CameraMotion()
    times: dict[int, float] = {}
    writer = None
    width = height = 0
    fps = cv2.VideoCapture(video).get(cv2.CAP_PROP_FPS) or 30.0

    for n, (idx, t, frame) in enumerate(sampled_frames(video, every)):
        height, width = frame.shape[:2]
        times[idx] = t
        cam = motion.update(frame)
        boxes = find_swimmers(frame, detector)
        tracker.update(idx, boxes, cam, [cap_vote(frame, b, colours) for b in boxes])
        if overlay:
            if writer is None:
                writer = cv2.VideoWriter(
                    overlay, cv2.VideoWriter_fourcc(*"mp4v"), fps / every, (width, height)
                )
            _draw(frame, tracker, colours, t)
            writer.write(frame)
        if log and n % 50 == 0:
            print(
                f"  {t:7.1f}s  {len(boxes)} swimmers, {len(tracker.active)} tracks", file=sys.stderr
            )
    if writer is not None:
        writer.release()

    out = []
    for tr in tracker.all_tracks():
        if len(tr.observations) < min_seen:
            continue
        v = {c: tr.votes.get(c, 0) for c in colours}
        colour = cap_colour(v, colours)
        out.append(
            PlayerTrack(
                id=tr.id,
                cap_colour=colour,
                team=teams.get(colour),
                colour_votes=v,
                start_s=round(times[tr.observations[0][0]], 3),
                end_s=round(times[tr.observations[-1][0]], 3),
                boxes=[
                    [round(times[i], 3), *(round(c, 1) for c in b.as_array()), round(b.score, 3)]
                    for i, b in tr.observations
                ],
            )
        )
    return PlayersFile(
        video=Path(video).name,
        sample_fps=round(fps / every, 3),
        frame_width=width,
        frame_height=height,
        tracks=out,
    )


def _draw(frame, tracker, colours, t) -> None:
    for tr in tracker.active:
        if tr.misses:
            continue
        colour = cap_colour(tr.votes, colours)
        bgr = DRAW.get(colour, (0, 200, 255))
        x1, y1, x2, y2 = (int(v) for v in tr.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, 2)
        cv2.putText(frame, str(tr.id), (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(frame, str(tr.id), (x1, y1 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, bgr, 2)
    cv2.putText(frame, f"{t:6.1f}s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)


def _parse_team(s: str) -> tuple[str, str]:
    colour, _, team = s.partition("=")
    if colour not in COLOURS or not team:
        raise argparse.ArgumentTypeError(f"expected COLOUR=TEAM with COLOUR in {COLOURS}")
    return colour, team


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cliptread_ml.track_players", description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--out", help="tracks JSON (default: VIDEO.players.json)")
    ap.add_argument("--overlay", help="also write a video with boxes and IDs drawn")
    ap.add_argument("--every", type=int, default=6, help="analyse every Nth frame (default 6)")
    ap.add_argument(
        "--team",
        action="append",
        type=_parse_team,
        default=[],
        help="cap colour to team, e.g. --team red=home --team white=away",
    )
    ap.add_argument("--model", default="medium", help="RF-DETR size (default medium)")
    ap.add_argument("--threshold", type=float, default=0.2, help="detector score threshold")
    args = ap.parse_args(argv)

    from .swimmers import RFDETRPersonDetector

    detector = RFDETRPersonDetector(args.model, args.threshold)
    result = track_video(
        args.video,
        detector,
        every=args.every,
        teams=dict(args.team),
        overlay=args.overlay,
        log=True,
    )
    out = args.out or str(Path(args.video).with_suffix(".players.json"))
    result.save(out)
    long = [t for t in result.tracks if t.end_s - t.start_s >= 5]
    print(f"{len(result.tracks)} tracks ({len(long)} last 5 s or more) -> {out}", file=sys.stderr)
    by_colour: dict[str, int] = {}
    for t in result.tracks:
        by_colour[t.cap_colour] = by_colour.get(t.cap_colour, 0) + 1
    print(f"  by cap colour: {by_colour}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
