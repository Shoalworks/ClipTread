"""Command line: python -m cliptread_ml detect-shots VIDEO --goals goals.json"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .ball import YellowBallDetector, open_video, scan_video
from .events import save_events
from .goals import load_goals
from .shots import ShotParams, detect_shots, shots_to_events


def _detect_shots(args: argparse.Namespace) -> int:
    setup = load_goals(args.goals)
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
                row = ("", "", "", "") if o is None else (o.x, o.y, o.radius, o.score)
                w.writerow([f"{t:.3f}", *row])

    params = ShotParams(shot_speed=args.shot_speed, min_alignment=args.min_alignment)
    shots = detect_shots(obs, setup.goals, info.width, params)
    game_id = args.game_id or Path(args.video).stem
    events = shots_to_events(shots, game_id, setup)

    out = args.out or str(Path(args.video).with_suffix(".events.json"))
    save_events(events, out)
    if args.evidence:
        Path(args.evidence).write_text(
            json.dumps(
                [
                    {"id": e.id, "goal": s.goal.name, "window": s.window, **s.evidence}
                    for e, s in zip(events, shots, strict=True)
                ],
                indent=2,
            )
            + "\n"
        )

    print(f"{len(events)} shot candidates -> {out}", file=sys.stderr)
    for e in events:
        print(
            f"  {_mmss(e.time_s)}  {e.team:4}  conf {e.confidence:.2f}  {e.notes}", file=sys.stderr
        )
    return 0


def _mmss(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:05.2f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cliptread_ml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("detect-shots", help="propose shot events from game video")
    d.add_argument("video", help="constant frame rate video (see ml/README.md for ffmpeg)")
    d.add_argument("--goals", required=True, help="goals.json with a box per goal mouth")
    d.add_argument("--game-id", help="game_id for the events (default: video file name)")
    d.add_argument("--out", help="events JSON (default: VIDEO.events.json)")
    d.add_argument("--evidence", help="also write the evidence behind each call as JSON")
    d.add_argument("--every", type=int, default=1, help="analyse every Nth frame (default 1)")
    d.add_argument("--track-csv", help="also write the raw ball track for debugging")
    d.add_argument(
        "--shot-speed",
        type=float,
        default=ShotParams.shot_speed,
        help="peak ball speed in frame widths per second (default %(default)s)",
    )
    d.add_argument(
        "--min-alignment",
        type=float,
        default=ShotParams.min_alignment,
        help="cosine between ball direction and goal direction (default %(default)s)",
    )
    d.set_defaults(func=_detect_shots)

    args = ap.parse_args(argv)
    return args.func(args)
