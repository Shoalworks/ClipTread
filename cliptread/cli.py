"""Command line: python -m cliptread detect-shots VIDEO --goals goals.json"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from .ball import YellowBallDetector, open_video, scan_video
from .events import GameEvents
from .goals import load_goals
from .shots import ShotParams, detect_shots


def _detect_shots(args: argparse.Namespace) -> int:
    goals = load_goals(args.goals)
    cap, info = open_video(args.video)
    cap.release()

    obs = list(scan_video(args.video, YellowBallDetector(), every=args.every))
    seen = sum(1 for _, o in obs if o is not None)
    print(f"scanned {len(obs)} frames, ball found in {seen}", file=sys.stderr)

    if args.track_csv:
        with open(args.track_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "x", "y", "radius", "score"])
            for t, o in obs:
                w.writerow([f"{t:.3f}", *(("", "", "", "") if o is None else (o.x, o.y, o.radius, o.score))])

    params = ShotParams(shot_speed=args.shot_speed, min_alignment=args.min_alignment)
    shots = detect_shots(obs, goals, info.width, params)
    game = GameEvents(
        video=str(Path(args.video).name),
        fps=info.fps,
        frame_width=info.width,
        frame_height=info.height,
        duration=round(info.duration, 3),
        events=shots,
    )
    out = args.out or str(Path(args.video).with_suffix(".events.json"))
    game.save(out)
    print(f"{len(shots)} shot candidates -> {out}", file=sys.stderr)
    for e in shots:
        ev = e.evidence
        print(
            f"  {_mmss(ev['release_time'])}  conf {e.confidence:.2f}  goal={ev['goal']}"
            f"  speed={ev['peak_speed_fw_s']:.2f}fw/s  reached={ev['reached_goal']}",
            file=sys.stderr,
        )
    return 0


def _mmss(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:05.2f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cliptread")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("detect-shots", help="propose shot events from game video")
    d.add_argument("video", help="constant frame rate video (see README for ffmpeg)")
    d.add_argument("--goals", required=True, help="goals.json with a box per goal mouth")
    d.add_argument("--out", help="events JSON (default: VIDEO.events.json)")
    d.add_argument("--every", type=int, default=1, help="analyse every Nth frame (default 1)")
    d.add_argument("--track-csv", help="also write the raw ball track for debugging")
    d.add_argument("--shot-speed", type=float, default=ShotParams.shot_speed,
                   help="peak ball speed in frame widths per second (default %(default)s)")
    d.add_argument("--min-alignment", type=float, default=ShotParams.min_alignment,
                   help="cosine between ball direction and goal direction (default %(default)s)")
    d.set_defaults(func=_detect_shots)

    args = ap.parse_args(argv)
    return args.func(args)
