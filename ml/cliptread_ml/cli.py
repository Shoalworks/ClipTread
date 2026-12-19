"""Command line: python -m cliptread_ml detect-shots VIDEO --goals goals.json"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from .accuracy import check_accuracy, format_report, load_event_set, report_to_dict
from .ball import BallDetector, WaterBallDetector, YellowBallDetector, open_video, scan_video
from .camera import scan_registered
from .evaluate import load_labels, score_shots
from .events import load_events, save_events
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
        s = score_shots(events, labels, args.tolerance, conf, args.offset)
        print(
            f"confidence >= {conf:.2f}: {s.tp} of {s.tp + s.fn} shots found, {s.fp} false"
            f" | precision {s.precision:.2f} recall {s.recall:.2f} F1 {s.f1:.2f}"
        )
        if args.verbose:
            print("  missed:", ", ".join(_mmss(t) for t in s.misses) or "none")
            print("  false: ", ", ".join(_mmss(t) for t in s.false) or "none")
    return 0


def _check(args: argparse.Namespace) -> int:
    report = check_accuracy(
        load_event_set(args.predicted),
        load_event_set(args.truth),
        tolerance=args.tolerance,
        match_team=not args.ignore_team,
        min_confidence=args.min_confidence,
        offset=args.offset,
        start_s=args.start,
        end_s=args.end,
    )
    print(format_report(report, verbose=not args.quiet))
    if args.json:
        Path(args.json).write_text(json.dumps(report_to_dict(report), indent=2) + "\n")
        print(f"\nreport -> {args.json}", file=sys.stderr)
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

    sc = sub.add_parser("score", help="precision and recall of proposed shots against labels")
    sc.add_argument("events", help="events JSON from detect-shots")
    sc.add_argument("labels", help="labels JSON, see examples/labels/")
    sc.add_argument("--tolerance", type=float, default=1.5, help="seconds (default %(default)s)")
    sc.add_argument(
        "--min-confidence", type=float, nargs="+", default=[0.0, 0.5], help="one score per value"
    )
    sc.add_argument("--offset", type=float, help="clip start in the game (default: from labels)")
    sc.add_argument("-v", "--verbose", action="store_true", help="list misses and false calls")
    sc.set_defaults(func=_score)

    ck = sub.add_parser(
        "check",
        help="precision, recall and F1 per event type: predicted events against manual tags",
    )
    ck.add_argument("predicted", help="events JSON from the detector (e.g. detect-shots)")
    ck.add_argument(
        "truth",
        help="manual tags: the tagging tool's GET /games/{id}/events, or a labels file",
    )
    ck.add_argument(
        "--tolerance", type=float, default=3.0, help="seconds either side (default %(default)s)"
    )
    ck.add_argument("--ignore-team", action="store_true", help="match on time and type only")
    ck.add_argument("--min-confidence", type=float, default=0.0, help="drop predictions below this")
    ck.add_argument(
        "--offset",
        type=float,
        help="seconds added to predicted times (default: truth's clip_start_s, else 0)",
    )
    ck.add_argument("--start", type=float, help="only score from this video time (seconds)")
    ck.add_argument("--end", type=float, help="only score up to this video time (seconds)")
    ck.add_argument("--json", help="also write the full report to this JSON file")
    ck.add_argument("-q", "--quiet", action="store_true", help="table only, no event lists")
    ck.set_defaults(func=_check)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if getattr(args, "detector", None) == "yolo" and not args.weights:
        ap.error("--detector yolo needs --weights PATH (best.pt from scripts/train_ball.py)")
    return args.func(args)
