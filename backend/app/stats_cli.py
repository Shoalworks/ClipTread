"""Print game stats from the tagging database or a saved events JSON file.

    uv run python -m app.stats_cli                       # every game in the database
    uv run python -m app.stats_cli 2027-01-10-vs-boulder # one game
    uv run python -m app.stats_cli --events events.json  # a file from GET /games/{id}/events
    uv run python -m app.stats_cli --json --source human

Runs on any machine: it only reads tags, never video.
"""

import argparse
import json
import sys
from pathlib import Path

from pydantic import TypeAdapter, ValidationError

from app import store
from app.config import settings
from app.events import Event
from app.stats import GameStats, compute_game_stats, format_table


def load_events(events_file: Path | None, db_path: Path) -> list[Event]:
    if events_file is not None:
        return TypeAdapter(list[Event]).validate_json(events_file.read_bytes())
    if not db_path.exists():
        raise FileNotFoundError(f"No database at {db_path}. Tag a game first or pass --events.")
    conn = store.connect(db_path)
    try:
        return [e for g in store.list_games(conn) for e in store.list_events(conn, g.game_id)]
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("game_ids", nargs="*", help="Games to report (default: all)")
    parser.add_argument("--db", type=Path, default=settings.db_path, help="SQLite database path")
    parser.add_argument("--events", type=Path, help="Events JSON file instead of the database")
    parser.add_argument("--source", choices=["human", "model"], help="Count only this source")
    parser.add_argument("--json", action="store_true", help="Print JSON instead of a table")
    args = parser.parse_args(argv)

    try:
        events = load_events(args.events, args.db)
    except OSError as err:
        print(err, file=sys.stderr)
        return 1
    except ValidationError as err:
        first = err.errors()[0]
        where = ".".join(str(part) for part in first["loc"])
        detail = f"{where}: {first['msg']}" if where else first["msg"]
        print(f"Invalid events file {args.events}: {detail}", file=sys.stderr)
        return 1
    game_ids = args.game_ids or sorted({e.game_id for e in events})
    if not game_ids:
        print("No tagged events found.", file=sys.stderr)
        return 1

    results: list[GameStats] = [compute_game_stats(g, events, args.source) for g in game_ids]
    if args.json:
        print(json.dumps([r.model_dump(mode="json") for r in results], indent=2))
    else:
        print("\n\n".join(format_table(r) for r in results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
