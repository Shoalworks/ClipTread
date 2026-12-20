"""Command line: python -m cliptread_ml detect-shots | score | extract-frames (see --help)"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .ball import BallDetector, WaterBallDetector, YellowBallDetector, open_video, scan_video
from .camera import scan_registered
from .evaluate import load_labels, score_type
from .events import load_events, save_events
from .frames import build_dataset
from .goals import load_goals
from .shots import ShotParams, detect_shots, detect_shots_panning, shots_to_events


def make_detector(args: argparse.Namespace) -> BallDetector:
    if args.detector == "yolo":
        from .yolo_ball import YoloBallDetector

        return YoloBallDetector(args.weights, conf=args.conf, imgsz=args.imgsz)
    return WaterBallDetector() if args.detector == "water" else YellowBallDetector()


def _detect_shots(args: argparse.Namespace) -> int:
    setup = load_goals(args.goals)
    cap, info = open_video(args.video)
    cap.release()

    detector = make_detector(args)
    params = ShotParams(shot_speed=args.shot_speed, min_alignment=args.min_alignment)
    panning = setup.goals[0].ref_time_s is not None
    if panning:
        # Panning camera: every frame is mapped onto each goal's reference frame.
        refs = [g.ref_time_s or 0.0 for g in setup.goals]
        rows = list(scan_registered(args.video, detector, refs))
        obs = [(t, o) for t, o, _ in rows]
        for k, g in enumerate(setup.goals):
            n = sum(1 for _, _, hs in rows if hs[k] is not None)
            print(
                f"{g.name} goal in view in {n / max(len(rows), 1):.0%} of frames", file=sys.stderr
            )
    else:
        obs = list(scan_video(args.video, detector, every=args.every))
    seen = sum(1 for _, o in obs if o is not None)
    print(f"scanned {len(obs)} frames, ball found in {seen}", file=sys.stderr)

    if args.track_csv:
        with open(args.track_csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "x", "y", "radius", "score"])
            for t, o in obs:
                row = ("", "", "", "") if o is None else (o.x, o.y, o.radius, o.score)
                w.writerow([f"{t:.3f}", *row])

    if panning:
        shots = detect_shots_panning(rows, setup.goals, info.width, params)
    else:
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


def _score(args: argparse.Namespace) -> int:
    labels = load_labels(args.labels)
    events = load_events(args.events)
    for conf in args.min_confidence:
        s = score_type(events, labels, args.type, args.tolerance, conf, args.offset)
        print(
            f"confidence >= {conf:.2f}: {s.tp} of {s.tp + s.fn} {args.type}s found, {s.fp} false"
            f" | precision {s.precision:.2f} recall {s.recall:.2f} F1 {s.f1:.2f}"
        )
        if args.verbose:
            print("  missed:", ", ".join(_mmss(t) for t in s.misses) or "none")
            print("  false: ", ", ".join(_mmss(t) for t in s.false) or "none")
    return 0


def _extract_frames(args: argparse.Namespace) -> int:
    videos = [Path(v) for v in args.videos]
    data = build_dataset(
        videos,
        Path(args.out),
        game_ids=args.game_id,
        every_s=args.every,
        val_games=args.val_game,
        test_games=args.test_game,
        max_width=args.max_width,
        quality=args.quality,
    )
    for w in data["warnings"]:
        print(f"warning: {w}", file=sys.stderr)
    for split in ("train", "val", "test"):
        games = ", ".join(data["splits"][split]) or "none"
        print(f"{split:5}  {data['frame_counts'][split]:5} frames  {games}", file=sys.stderr)
    print(f"manifest -> {Path(args.out) / 'manifest.json'}", file=sys.stderr)
    return 0


def _mmss(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:05.2f}"


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cliptread_ml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("detect-shots", help="propose shot events from game video")
    d.add_argument("video", help="constant frame rate video (see ml/README.md for ffmpeg)")
    d.add_argument("--goals", required=True, help="goals.json with a box per goal mouth")
    d.add_argument("--game-id", help="game_id for the events (default: video file name)")
    d.add_argument("--out", help="events JSON (default: VIDEO.events.json)")
    d.add_argument("--evidence", help="also write the evidence behind each call as JSON")
    d.add_argument("--every", type=int, default=1, help="analyse every Nth frame (default 1)")
    d.add_argument(
        "--detector",
        choices=["water", "yellow", "yolo"],
        default="water",
        help="ball finder: yellow inside the water (default), any yellow (the first baseline)"
        " or a trained YOLO model (needs --weights)",
    )
    d.add_argument("--weights", help="YOLO weights (best.pt) for --detector yolo")
    d.add_argument(
        "--conf", type=float, default=0.25, help="YOLO box confidence (default %(default)s)"
    )
    d.add_argument(
        "--imgsz", type=int, default=1280, help="YOLO inference size (default %(default)s)"
    )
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

    sc = sub.add_parser("score", help="precision and recall of proposed events against labels")
    sc.add_argument("events", help="events JSON from detect-shots")
    sc.add_argument("labels", help="labels JSON, see examples/labels/")
    sc.add_argument(
        "--type",
        default="shot",
        help="event type to score, e.g. turnover or counterattack (default %(default)s)",
    )
    sc.add_argument("--tolerance", type=float, default=1.5, help="seconds (default %(default)s)")
    sc.add_argument(
        "--min-confidence", type=float, nargs="+", default=[0.0, 0.5], help="one score per value"
    )
    sc.add_argument("--offset", type=float, help="clip start in the game (default: from labels)")
    sc.add_argument("-v", "--verbose", action="store_true", help="list misses and false calls")
    sc.set_defaults(func=_score)

    ef = sub.add_parser(
        "extract-frames", help="save one frame every N seconds for labelling, split by game"
    )
    ef.add_argument("videos", nargs="+", help="one video per game")
    ef.add_argument("--out", required=True, help="output folder, e.g. data/frames")
    ef.add_argument(
        "--every", type=float, default=2.0, help="seconds between frames (default %(default)s)"
    )
    ef.add_argument(
        "--game-id", action="append", help="game id per video, in order (default: file name)"
    )
    ef.add_argument("--val-game", action="append", help="put this game in val (repeatable)")
    ef.add_argument("--test-game", action="append", help="put this game in test (repeatable)")
    ef.add_argument("--max-width", type=int, help="shrink wider frames to this width")
    ef.add_argument("--quality", type=int, default=92, help="JPEG quality (default %(default)s)")
    ef.set_defaults(func=_extract_frames)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if getattr(args, "detector", None) == "yolo" and not args.weights:
        ap.error("--detector yolo needs --weights PATH (best.pt from scripts/train_ball.py)")
    return args.func(args)
