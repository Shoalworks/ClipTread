"""Write highlight clip lists (JSON) and an optional ffmpeg command file for one game.

    uv run python -m app.highlights_cli 2027-01-10-vs-boulder
    uv run python -m app.highlights_cli 2027-01-10-vs-boulder --lead-in 6 --tail 2 -o clips.json
    uv run python -m app.highlights_cli GAME --events events.json --ffmpeg reels.sh --video game.mp4

Text only: it reads tags and writes text. Run the ffmpeg file yourself, on your own machine.
"""

import argparse
import sys
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from app import store
from app.config import settings
from app.events import Event
from app.highlights import ClipOptions, build_plan, ffmpeg_commands


def load_events(game_id: str, events_file: Path | None, db_path: Path) -> list[Event]:
    if events_file is not None:
        return TypeAdapter(list[Event]).validate_json(events_file.read_bytes())
    if not db_path.exists():
        raise FileNotFoundError(f"No database at {db_path}. Tag a game first or pass --events.")
    conn = store.connect(db_path)
    try:
        return store.list_events(conn, game_id)
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("game_id", help="Game to build reels for")
    parser.add_argument("--db", type=Path, default=settings.db_path, help="SQLite database path")
    parser.add_argument("--events", type=Path, help="Events JSON file instead of the database")
    parser.add_argument("--lead-in", type=float, default=5.0, help="Seconds before each event")
    parser.add_argument("--tail", type=float, default=3.0, help="Seconds after each event")
    parser.add_argument(
        "--merge-gap", type=float, default=0.0, help="Also merge clips this close (seconds)"
    )
    parser.add_argument("--types", help="Comma-separated event types, e.g. goal,shot")
    parser.add_argument("--source", choices=["human", "model"], help="Use only this source")
    parser.add_argument("--duration", type=float, help="Video length in seconds, to clamp ends")
    parser.add_argument("-o", "--output", type=Path, help="Write the JSON here (default: stdout)")
    parser.add_argument("--ffmpeg", type=Path, help="Also write an ffmpeg command file here")
    parser.add_argument("--video", default="game.mp4", help="Video path used in ffmpeg commands")
    parser.add_argument("--out-dir", default="highlights", help="Folder for the reel files")
    parser.add_argument("--no-audio", action="store_true", help="Video has no audio track")
    args = parser.parse_args(argv)

    try:
        options = ClipOptions(
            lead_in_s=args.lead_in,
            tail_s=args.tail,
            merge_gap_s=args.merge_gap,
            types=[t.strip() for t in args.types.split(",") if t.strip()] if args.types else None,
            source=args.source,
            video_duration_s=args.duration,
        )
    except ValidationError as err:
        print(f"Invalid option: {err.errors()[0]['msg']}", file=sys.stderr)
        return 2

    try:
        events = load_events(args.game_id, args.events, args.db)
    except OSError as err:
        print(err, file=sys.stderr)
        return 1
    except ValidationError as err:
        first = err.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        print(f"Invalid events file {args.events}: {where}: {first['msg']}", file=sys.stderr)
        return 1

    plan = build_plan(args.game_id, events, options)
    if not plan.teams:
        print(f"No matching events for game {args.game_id}.", file=sys.stderr)
        return 1

    text = plan.model_dump_json(indent=2) + "\n"
    if args.output:
        args.output.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)

    if args.ffmpeg:
        try:
            commands = ffmpeg_commands(plan, args.video, args.out_dir, audio=not args.no_audio)
        except ValueError as err:
            print(err, file=sys.stderr)
            return 1
        args.ffmpeg.write_text(commands, encoding="utf-8")
        reels = len(plan.teams) + len(plan.players)
        print(f"Wrote {reels} ffmpeg commands to {args.ffmpeg}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
