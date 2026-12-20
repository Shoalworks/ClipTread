"""Link each shot to the swimmer who took it: the track closest to the ball at release.

    uv run python -m cliptread_ml.assign data/game.events.json data/game.players.json \\
        --ball-csv data/ball.csv --out data/game.assigned.events.json

Inputs are output files only: the events (and, optionally, the ball track CSV
or the evidence JSON) from `detect-shots`, and the tracks from
`track_players`. Ball and swimmer boxes are both in the pixels of the frame
seen at that moment, so no camera registration is needed: the camera may pan.

For each shot the ball is looked up over a short stretch just before and at
the release time (it may already have left the hand at the logged release).
Each swimmer is measured from its box at the nearest sampled time, and only
from the upper part of the box, since the ball leaves from above the head. The
distance is divided by the box size so near and far swimmers compare fairly,
and a swimmer further than `max_rel_distance` box sizes away is not a
candidate. The schema has no field for a track ID, so the shooter goes into
`notes`; `cap_number` stays null for a person to fill in.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from .events import Event, load_events, save_events
from .track_players import PlayersFile, PlayerTrack


@dataclass(frozen=True)
class AssignParams:
    max_dt: float = 0.2  # s between the ball sample and the nearest box of a track
    lookback: float = 0.2  # s before release where the ball may still be in the hand
    upper_fraction: float = 0.5  # top part of the box the ball is measured to
    max_rel_distance: float = 1.0  # gate, in box sizes (max of width and height)
    # The shooter's cap colour comes from this many seconds around the release, not the
    # whole track: an ID that swapped swimmers earlier would otherwise outvote the shooter.
    colour_window: float = 1.5


@dataclass(frozen=True)
class BallPoint:
    time_s: float
    x: float  # pixels of the frame the swimmer tracks were made on
    y: float


@dataclass(frozen=True)
class Release:
    event_id: str
    time_s: float
    ball: list[BallPoint]  # ball positions just before and at the release


@dataclass
class Assignment:
    event_id: str
    time_s: float
    track_id: int | None
    cap_colour: str | None
    team: str | None
    distance_px: float | None  # from the ball to the upper part of the box
    distance_rel: float | None  # distance_px divided by the box size
    confidence: float
    ball_xy: list[float] | None  # where the ball was when that distance was measured
    box: list[float] | None  # [time_s, x1, y1, x2, y2, score] of the chosen track
    runner_up: int | None  # next closest track inside the gate, for checking by eye
    reason: str


def load_players(path: str | Path) -> PlayersFile:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    tracks = [PlayerTrack(**t) for t in data.pop("tracks")]
    return PlayersFile(**data, tracks=tracks)


def box_at(track: PlayerTrack, t: float, max_dt: float) -> list[float] | None:
    """The track's box at the sampled time nearest `t`, if within `max_dt`."""
    if not track.boxes or t < track.start_s - max_dt or t > track.end_s + max_dt:
        return None
    best = min(track.boxes, key=lambda b: abs(b[0] - t))
    return best if abs(best[0] - t) <= max_dt else None


def colour_near(track: PlayerTrack, t: float, window: float) -> str:
    """Majority cap vote of the track's boxes within `window` s of `t`.

    Falls back to the whole track's colour when the file has no per-box votes,
    or no box near `t` voted.
    """
    counts: dict[str, int] = {}
    for row, v in zip(track.boxes, track.box_votes, strict=False):
        if v and abs(row[0] - t) <= window:
            counts[v] = counts.get(v, 0) + 1
    if not counts:
        return track.cap_colour
    return max(counts, key=lambda c: counts[c])


def _team_of(players: PlayersFile, colour: str) -> str | None:
    """The team other tracks of this colour belong to, if the file says."""
    teams = {t.team for t in players.tracks if t.cap_colour == colour and t.team}
    return teams.pop() if len(teams) == 1 else None


def distance_to_upper(box: Sequence[float], x: float, y: float, upper_fraction: float) -> float:
    """Pixels from (x, y) to the top part of a [x1, y1, x2, y2] box; 0 inside it."""
    x1, y1, x2, y2 = box
    y_low = y1 + upper_fraction * (y2 - y1)
    dx = max(x1 - x, 0.0, x - x2)
    dy = max(y1 - y, 0.0, y - y_low)
    return math.hypot(dx, dy)


def assign_shooter(
    release: Release, players: PlayersFile, params: AssignParams | None = None
) -> Assignment:
    """Pick the swimmer closest to the ball at release, or none if nobody is close enough."""
    p = params or AssignParams()
    # Per track: the smallest relative distance over the ball samples.
    best: dict[int, tuple[float, float, BallPoint, list[float]]] = {}
    for ball in release.ball:
        for tr in players.tracks:
            b = box_at(tr, ball.time_s, p.max_dt)
            if b is None:
                continue
            d = distance_to_upper(b[1:5], ball.x, ball.y, p.upper_fraction)
            size = max(b[3] - b[1], b[4] - b[2], 1.0)
            rel = d / size
            if tr.id not in best or rel < best[tr.id][0]:
                best[tr.id] = (rel, d, ball, b)

    ranked = sorted(best.items(), key=lambda kv: kv[1][0])
    inside = [(tid, v) for tid, v in ranked if v[0] <= p.max_rel_distance]
    if not release.ball:
        return _none(release, "no ball position at release")
    if not inside:
        why = "no swimmer box near the release time"
        if ranked:
            tid, (rel, *_) = ranked[0]
            why = f"nearest swimmer (track {tid}) is {rel:.2f} box sizes away"
        return _none(release, why)

    tid, (rel, d, ball, box) = inside[0]
    track = next(t for t in players.tracks if t.id == tid)
    colour = colour_near(track, release.time_s, p.colour_window)
    team = _team_of(players, colour) if colour != track.cap_colour else track.team
    closeness = 1.0 - rel / p.max_rel_distance
    if len(inside) > 1:
        # A second swimmer almost as close makes the pick a coin toss.
        margin = min(1.0, (inside[1][1][0] - rel) / p.max_rel_distance)
    else:
        margin = 1.0
    conf = closeness * (0.5 + 0.5 * margin)
    return Assignment(
        event_id=release.event_id,
        time_s=release.time_s,
        track_id=tid,
        cap_colour=colour,
        team=team,
        distance_px=round(d, 1),
        distance_rel=round(rel, 3),
        confidence=round(conf, 3),
        ball_xy=[round(ball.x, 1), round(ball.y, 1)],
        box=[round(v, 3) for v in box],
        runner_up=inside[1][0] if len(inside) > 1 else None,
        reason="closest swimmer to the ball",
    )


def _none(release: Release, reason: str) -> Assignment:
    return Assignment(
        event_id=release.event_id,
        time_s=release.time_s,
        track_id=None,
        cap_colour=None,
        team=None,
        distance_px=None,
        distance_rel=None,
        confidence=0.0,
        ball_xy=None,
        box=None,
        runner_up=None,
        reason=reason,
    )


def read_ball_csv(path: str | Path, scale: float = 1.0) -> list[BallPoint]:
    """The `--track-csv` of detect-shots (time, x, y, radius, score), rows with a ball only."""
    out: list[BallPoint] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["x"] and row["y"]:
                out.append(
                    BallPoint(float(row["time"]), float(row["x"]) * scale, float(row["y"]) * scale)
                )
    return out


def releases_from_track(
    events: Sequence[Event], ball: Sequence[BallPoint], params: AssignParams | None = None
) -> list[Release]:
    """Ball positions from `lookback` s before each shot's time up to just after it."""
    p = params or AssignParams()
    out = []
    for e in events:
        pts = [b for b in ball if e.time_s - p.lookback <= b.time_s <= e.time_s + 0.05]
        out.append(Release(e.id, e.time_s, pts))
    return out


def releases_from_evidence(
    events: Sequence[Event], evidence: Sequence[dict], scale: float = 1.0
) -> list[Release]:
    """The single `release_xy` per shot from the --evidence file.

    Only right for a fixed camera: with a panning camera (goals with
    `ref_time_s`) detect-shots stores release_xy in the goal's reference
    frame, not the frame on screen. Use the ball CSV then.
    """
    by_id = {d["id"]: d for d in evidence}
    out = []
    for e in events:
        xy = by_id.get(e.id, {}).get("release_xy")
        pts = [] if xy is None else [BallPoint(e.time_s, xy[0] * scale, xy[1] * scale)]
        out.append(Release(e.id, e.time_s, pts))
    return out


def apply_assignments(events: Sequence[Event], found: Sequence[Assignment]) -> list[Event]:
    """Copies of the events with the shooter written into `notes`."""
    by_id = {a.event_id: a for a in found}
    out = []
    for e in events:
        a = by_id.get(e.id)
        if a is None or e.type not in ("shot", "goal"):
            out.append(e)
            continue
        if a.track_id is None:
            note = f"shooter: unknown ({a.reason})"
        else:
            note = (
                f"shooter: track {a.track_id} ({a.cap_colour} cap, {a.team or 'team unknown'}),"
                f" {a.distance_rel:.2f} box from ball, conf {a.confidence:.2f}"
            )
            if a.team is not None and a.team != e.team:
                note += f"; track team {a.team} differs from event team {e.team}, check"
        notes = f"{e.notes}; {note}" if e.notes else note
        out.append(Event(**{**asdict(e), "notes": notes}))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cliptread_ml.assign", description=__doc__)
    ap.add_argument("events", help="events JSON from detect-shots")
    ap.add_argument("players", help="tracks JSON from track_players")
    ap.add_argument("--ball-csv", help="ball track from detect-shots --track-csv (preferred)")
    ap.add_argument(
        "--evidence", help="evidence JSON from detect-shots; release_xy is used without a ball CSV"
    )
    ap.add_argument(
        "--ball-width",
        type=float,
        help="frame width of the video the shots were detected on, if it was scaled"
        " (e.g. 960); ball positions are scaled to the tracks' frame width",
    )
    ap.add_argument("--max-rel-distance", type=float, default=AssignParams.max_rel_distance)
    ap.add_argument("--out", required=True, help="events JSON with the shooter in notes")
    ap.add_argument("--assignments", help="also write the full assignment per shot as JSON")
    args = ap.parse_args(argv)

    events = load_events(args.events)
    players = load_players(args.players)
    params = AssignParams(max_rel_distance=args.max_rel_distance)
    scale = players.frame_width / args.ball_width if args.ball_width else 1.0
    shots = [e for e in events if e.type in ("shot", "goal")]
    if args.ball_csv:
        releases = releases_from_track(shots, read_ball_csv(args.ball_csv, scale), params)
    elif args.evidence:
        releases = releases_from_evidence(
            shots, json.loads(Path(args.evidence).read_text(encoding="utf-8")), scale
        )
    else:
        ap.error("give --ball-csv or --evidence for the ball position at release")

    found = [assign_shooter(r, players, params) for r in releases]
    save_events(apply_assignments(events, found), args.out)
    if args.assignments:
        Path(args.assignments).write_text(json.dumps([asdict(a) for a in found], indent=2) + "\n")
    for a in found:
        who = (
            f"track {a.track_id} {a.cap_colour} ({a.distance_rel:.2f} box, conf {a.confidence:.2f})"
            if a.track_id is not None
            else f"nobody: {a.reason}"
        )
        print(f"  {a.time_s:8.2f}s  {a.event_id}  {who}", file=sys.stderr)
    print(f"{len(found)} shots -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
