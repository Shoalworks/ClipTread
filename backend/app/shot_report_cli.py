"""Per-player shot stats (CSV) and a one-player highlight reel from detected shots.

    uv run python -m app.shot_report_cli stats data/game-a.assigned.events.json -o stats.csv
    uv run python -m app.shot_report_cli reel data/game-a.assigned.events.json home:7 \\
        --video game-a.mp4
    uv run python -m app.shot_report_cli reel DETECTIONS home:t15 --video game-a.mp4 --dry-run

Input is the events JSON from `cliptread_ml.assign` (shots with the shooter's track id).
A reviewed file (`<game_id>.reviewed.json` from the review page, in the same folder, or
`--reviewed PATH`) wins over the raw detections when it exists. A player is `home:7` /
`away:12` (cap number) or `home:t15` (track id, for shots no one has assigned a cap yet).
"""

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

from pydantic import ValidationError

from app.highlights import ClipOptions, build_clips
from app.shot_report import (
    csv_rows,
    default_output,
    ffmpeg_argv,
    load_shots,
    parse_player,
    player_stats,
    reel_summary,
    shots_for,
)


def _stats(args: argparse.Namespace) -> int:
    shots, data, src = load_shots(args.detections, args.reviewed)
    print(f"{len(shots)} shots from {src} ({data})", file=sys.stderr)
    rows = csv_rows(player_stats(shots, data))
    if args.output:
        with args.output.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows(rows)
        print(f"Wrote {len(rows) - 1} player lines to {args.output}", file=sys.stderr)
    else:
        csv.writer(sys.stdout, lineterminator="\n").writerows(rows)
    return 0


def _reel(args: argparse.Namespace) -> int:
    try:
        player = parse_player(args.player)
    except ValueError as err:
        print(err, file=sys.stderr)
        return 2
    shots, data, src = load_shots(args.detections, args.reviewed)
    mine = shots_for(shots, player)
    if args.outcomes:
        wanted = {o.strip() for o in args.outcomes.split(",")}
        mine = [s for s in mine if (s.outcome or "unknown") in wanted]
    if not mine:
        print(f"No shots for {player.label} in {src} ({data}).", file=sys.stderr)
        return 1
    print(f"{player.label}: {len(mine)} shots from {src} ({data})", file=sys.stderr)
    print("\n".join(reel_summary(mine)), file=sys.stderr)

    options = ClipOptions(lead_in_s=args.lead_in, tail_s=args.tail)
    clips = build_clips([s.event for s in mine], options)
    game_id = mine[0].event.game_id
    output = args.output or default_output(game_id, player, args.out_dir)
    argv = ffmpeg_argv(
        [(c.start_s, c.duration_s) for c in clips], str(args.video), str(output), not args.no_audio
    )
    total = sum(c.duration_s for c in clips)
    print(f"{len(clips)} clips, {total:.1f} s -> {output}", file=sys.stderr)
    if args.dry_run:
        print(subprocess.list2cmdline(argv))
        return 0
    if not args.video.exists():
        print(f"No video at {args.video}", file=sys.stderr)
        return 1
    if shutil.which("ffmpeg") is None:
        print("ffmpeg is not on PATH. Install it or use --dry-run.", file=sys.stderr)
        return 1
    output.parent.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(argv, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stderr[-2000:], file=sys.stderr)
        return result.returncode
    print(f"Wrote {output}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("detections", type=Path, help="Shots JSON from cliptread_ml.assign")
        p.add_argument("--reviewed", type=Path, help="Reviewed shots JSON (default: look nearby)")

    s = sub.add_parser("stats", help="per-player shots, goals, saved, blocked, missed as CSV")
    common(s)
    s.add_argument("-o", "--output", type=Path, help="CSV file (default: stdout)")
    s.set_defaults(run=_stats)

    r = sub.add_parser("reel", help="cut one player's shots into one video with ffmpeg")
    common(r)
    r.add_argument("player", help="home:7 or away:12 (cap number), t15 (track id)")
    r.add_argument("--video", type=Path, required=True, help="The game video the shots came from")
    r.add_argument("-o", "--output", type=Path, help="Reel file (default: OUT_DIR/GAME_PLAYER.mp4)")
    r.add_argument("--out-dir", type=Path, default=Path("highlights"), help="Folder for reels")
    r.add_argument("--lead-in", type=float, default=4.0, help="Seconds before each release")
    r.add_argument("--tail", type=float, default=3.0, help="Seconds after each release")
    r.add_argument("--outcomes", help="Only these, e.g. goal,saved (unknown = not reviewed)")
    r.add_argument("--no-audio", action="store_true", help="Video has no audio track")
    r.add_argument("--dry-run", action="store_true", help="Print the ffmpeg command, don't run")
    r.set_defaults(run=_reel)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.run(args)
    except (OSError, ValueError) as err:
        # ValidationError is a ValueError: a bad file reads as one line, not a traceback.
        if isinstance(err, ValidationError):
            first = err.errors()[0]
            where = ".".join(str(part) for part in first["loc"])
            print(f"Invalid shots file: {where}: {first['msg']}", file=sys.stderr)
        else:
            print(err, file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
