"""Exclusion (ejection) candidates: a swimmer who goes into a re-entry corner.

An excluded player must swim to the re-entry area at their own goal line and
wait there (20 s, or until a goal or a change of possession). Their own goal
is the end play is already at, so the corner is usually in the picture. On
the swimmer tracks that looks like: a track that comes from the pool and then
stays in, or ends in, a corner zone at the goal line.

    uv run python -m cliptread_ml.exclusions data/game.mp4 data/game.players.json \\
        --goals data/goals.json --views data/game.views.csv \\
        --game-id game-c --out data/game.exclusions.events.json

Corner zones go in goals.json next to each goal, drawn on that goal's
reference frame like the goal box:

    {"name": "left", "box": [...], "defended_by": "home", "ref_time_s": 66.0,
     "reentry": [[560, 90, 760, 190]]}

Steps:

1. Homographies from each sampled frame to each goal's reference frame
   (`camera.Registrar`, 2 fps), cached to .npz with `--homographies`.
2. Each swimmer box's centre is mapped into the reference frame and tested
   against that goal's corner zones.
3. A **corner stay** is at least `min_dwell_s` inside a zone (or the track
   ending inside after `min_end_dwell_s`), by a track first seen outside the
   zone at least `min_outside_s` before: someone who came from play, not a
   person who was sitting there all along.
4. If a possession timeline is given (`--views`), the stay must start while
   play is at that end. A phase at that end that carries on 10 s or more after
   the entry (man-up) raises the confidence.
5. The excluded team is the team defending that goal: almost all exclusions
   are on the defence. Stays at one corner within `merge_s` are one event.

Weak spots: players setting up near the far post can drift into a generous
zone; a track that breaks in the swim to the corner fails the "came from
play" test; corners off the edge of the picture are never seen. Every
threshold is a first guess, not tuned on labels.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .events import Event, Team, save_events
from .goals import GoalSetup, load_goals
from .possession import Phase, find_phases, load_views
from .track_players import PlayerTrack

Zone = tuple[float, float, float, float]


@dataclass(frozen=True)
class ExclusionParams:
    max_h_dt: float = 0.6  # s between a box and the nearest homography
    min_dwell_s: float = 3.0  # in the corner this long counts as a stay
    min_end_dwell_s: float = 1.0  # ... or this long if the track ends there (out of the water)
    min_outside_s: float = 2.0  # the track was out in the pool this long before
    max_gap_s: float = 1.0  # a few missed boxes inside the zone don't break a stay
    lead_s: float = 3.0  # the whistle comes about this long before the corner is reached
    man_up_s: float = 10.0  # play stays at that end this long after: man-up
    merge_s: float = 20.0  # stays at one corner within this are one exclusion


@dataclass
class CornerStay:
    track_id: int
    goal: int
    zone: int
    enter_s: float
    leave_s: float
    ended_inside: bool
    came_from: list[float]  # reference-frame point where the track was first seen


@dataclass
class ExclusionCandidate:
    time_s: float
    goal: int
    team: Team  # the excluded (defending) team
    confidence: float
    stays: list[CornerStay] = field(default_factory=list)
    evidence: dict[str, object] = field(default_factory=dict)


def load_reentry(path: str | Path) -> list[list[Zone]]:
    """Corner zones per goal from goals.json (empty list where none are drawn)."""
    data = json.loads(Path(path).read_text())
    out = []
    for g in data["goals"]:
        zones = []
        for x1, y1, x2, y2 in g.get("reentry", []):
            zones.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
        out.append(zones)
    return out


def _inside(z: Zone, x: float, y: float) -> bool:
    return z[0] <= x <= z[2] and z[1] <= y <= z[3]


class Homographies:
    """Frame -> reference homographies per goal at sampled times."""

    def __init__(self, times: np.ndarray, hs: np.ndarray):
        self.times = times  # (n,)
        self.hs = hs  # (n, goals, 3, 3), NaN where the frame didn't match

    def at(self, t: float, goal: int, max_dt: float) -> np.ndarray | None:
        if not len(self.times):
            return None
        i = int(np.argmin(np.abs(self.times - t)))
        if abs(self.times[i] - t) > max_dt:
            return None
        h = self.hs[i, goal]
        return None if np.isnan(h).any() else h

    def save(self, path: str | Path) -> None:
        np.savez_compressed(path, times=self.times, hs=self.hs)

    @classmethod
    def load(cls, path: str | Path) -> Homographies:
        d = np.load(path)
        return cls(d["times"], d["hs"])


def scan_homographies(
    path: str, setup: GoalSetup, every_s: float = 0.5, end_s: float | None = None
) -> Homographies:
    import cv2

    from .ball import open_video
    from .camera import Registrar

    reg = Registrar()
    cap, info = open_video(path)
    refs = []
    for g in setup.goals:
        if g.ref_time_s is None:
            raise ValueError("goals.json needs ref_time_s for every goal (panning camera)")
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(g.ref_time_s * info.fps))
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"{path}: no frame at reference time {g.ref_time_s}s")
        refs.append(reg.features(frame))
    step = max(1, round(every_s * info.fps))
    last = info.frame_count if end_s is None else min(info.frame_count, round(end_s * info.fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    times, hs = [], []
    i = 0
    try:
        while i < last:
            ok, frame = cap.read()
            if not ok:
                break
            f = reg.features(frame)
            row = []
            for r in refs:
                h = reg.homography(f, r)
                row.append(np.full((3, 3), np.nan) if h is None else h)
            times.append(i / info.fps)
            hs.append(row)
            for _ in range(step - 1):
                if not cap.grab():
                    break
            i += step
    finally:
        cap.release()
    return Homographies(np.array(times), np.array(hs).reshape(len(times), len(refs), 3, 3))


def corner_stays(
    tracks: Sequence[PlayerTrack],
    reentry: Sequence[Sequence[Zone]],
    homs: Homographies,
    p: ExclusionParams | None = None,
) -> list[CornerStay]:
    p = p or ExclusionParams()
    stays = []
    for tr in tracks:
        for g, zones in enumerate(reentry):
            pts: list[tuple[float, float, float]] = []  # (t, x, y) in goal g's reference frame
            for t, x1, y1, x2, y2, _ in tr.boxes:
                h = homs.at(t, g, p.max_h_dt)
                if h is None:
                    continue
                q = h @ np.array([(x1 + x2) / 2, (y1 + y2) / 2, 1.0])
                pts.append((t, float(q[0] / q[2]), float(q[1] / q[2])))
            if not pts:
                continue
            for zi, z in enumerate(zones):
                stays += _stays_in_zone(tr.id, g, zi, z, pts, p)
    return stays


def _stays_in_zone(
    track_id: int,
    goal: int,
    zone_i: int,
    z: Zone,
    pts: list[tuple[float, float, float]],
    p: ExclusionParams,
) -> list[CornerStay]:
    out = []
    runs: list[list[float]] = []  # [enter, leave]
    for t, x, y in pts:
        if not _inside(z, x, y):
            continue
        if runs and t - runs[-1][1] <= p.max_gap_s:
            runs[-1][1] = t
        else:
            runs.append([t, t])
    last_t = pts[-1][0]
    for enter, leave in runs:
        before = [pt for pt in pts if pt[0] < enter and not _inside(z, pt[1], pt[2])]
        if not before or enter - before[0][0] < p.min_outside_s:
            continue
        ended = leave >= last_t
        dwell = leave - enter
        if dwell >= p.min_dwell_s or (ended and dwell >= p.min_end_dwell_s):
            out.append(
                CornerStay(
                    track_id,
                    goal,
                    zone_i,
                    round(enter, 2),
                    round(leave, 2),
                    ended,
                    [round(before[0][1], 1), round(before[0][2], 1)],
                )
            )
    return out


def _phase_at(phases: Sequence[Phase], t: float) -> Phase | None:
    for ph in phases:
        if ph.start_s - 1.0 <= t <= ph.end_s + 1.0:
            return ph
    return None


def exclusion_candidates(
    stays: Sequence[CornerStay],
    setup: GoalSetup,
    phases: Sequence[Phase] | None = None,
    p: ExclusionParams | None = None,
) -> list[ExclusionCandidate]:
    p = p or ExclusionParams()
    out: list[ExclusionCandidate] = []
    for s in sorted(stays, key=lambda s: s.enter_s):
        goal = setup.goals[s.goal]
        attackers = setup.shooting_team(goal, s.enter_s)
        team: Team = "home" if attackers == "away" else "away"
        conf = 0.3 + (0.1 if s.ended_inside else 0.0)
        ev: dict[str, object] = {"corner": f"{goal.name} #{s.zone + 1}"}
        if phases is not None:
            ph = _phase_at(phases, s.enter_s)
            if ph is None or ph.goal != s.goal:
                continue  # play isn't at this end: not someone going to their own corner
            after = ph.end_s - s.enter_s
            ev["play_at_end_after_s"] = round(after, 1)
            if after >= p.man_up_s:
                conf += 0.2
        prev = out[-1] if out else None
        if (
            prev is not None
            and prev.goal == s.goal
            and s.enter_s - prev.stays[-1].enter_s <= p.merge_s
        ):
            prev.stays.append(s)
            prev.confidence = round(min(1.0, max(prev.confidence, conf) + 0.05), 2)
            continue
        out.append(
            ExclusionCandidate(
                time_s=round(max(0.0, s.enter_s - p.lead_s), 2),
                goal=s.goal,
                team=team,
                confidence=round(conf, 2),
                stays=[s],
                evidence=ev,
            )
        )
    return out


def candidates_to_events(cands: Sequence[ExclusionCandidate], game_id: str) -> list[Event]:
    """`exclusion` events; team is the excluded player's team (see backend/app/stats.py)."""
    events = []
    for i, c in enumerate(cands, start=1):
        tracks = ", ".join(str(s.track_id) for s in c.stays)
        events.append(
            Event(
                id=f"{game_id}-ex-{i:03d}",
                game_id=game_id,
                type="exclusion",
                time_s=c.time_s,
                team=c.team,
                confidence=c.confidence,
                notes=f"track {tracks} went into the {c.evidence['corner']} re-entry corner",
            )
        )
    return events


def main(argv: list[str] | None = None) -> int:
    from .assign import load_players

    ap = argparse.ArgumentParser(prog="cliptread_ml.exclusions", description=__doc__)
    ap.add_argument("video", help="game video (only read if --homographies isn't cached)")
    ap.add_argument("players", help="tracks JSON from track_players")
    ap.add_argument("--goals", required=True, help="goals.json with ref_time_s and reentry zones")
    ap.add_argument("--homographies", help=".npz cache: read it if it exists, else scan and write")
    ap.add_argument("--views", help="views CSV from possession.py, to require play at that end")
    ap.add_argument("--end", type=float, help="last second to scan")
    ap.add_argument(
        "--track-offset", type=float, default=0.0, help="add to track times (tracks of a clip)"
    )
    ap.add_argument("--game-id", default="game")
    ap.add_argument("--out", help="exclusion events JSON")
    ap.add_argument("--report", help="corner stays and candidates as JSON")
    args = ap.parse_args(argv)

    setup = load_goals(args.goals)
    reentry = load_reentry(args.goals)
    if not any(reentry):
        ap.error("goals.json has no reentry zones")
    if args.homographies and Path(args.homographies).exists():
        homs = Homographies.load(args.homographies)
    else:
        homs = scan_homographies(args.video, setup, end_s=args.end)
        if args.homographies:
            homs.save(args.homographies)
    players = load_players(args.players)
    for tr in players.tracks:
        for b in tr.boxes:
            b[0] += args.track_offset
    p = ExclusionParams()
    stays = corner_stays(players.tracks, reentry, homs, p)
    phases = find_phases(load_views(args.views), setup) if args.views else None
    cands = exclusion_candidates(stays, setup, phases, p)
    if args.out:
        save_events(candidates_to_events(cands, args.game_id), args.out)
    if args.report:
        Path(args.report).write_text(
            json.dumps(
                {"stays": [asdict(s) for s in stays], "candidates": [asdict(c) for c in cands]},
                indent=2,
            )
            + "\n"
        )
    print(f"{len(stays)} corner stays, {len(cands)} exclusion candidates", file=sys.stderr)
    for c in cands:
        m, s = divmod(c.time_s, 60)
        tracks = [st.track_id for st in c.stays]
        print(
            f"  {int(m)}:{s:04.1f} {c.team} excluded? {c.evidence['corner']} tracks {tracks}"
            f" conf {c.confidence}",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
