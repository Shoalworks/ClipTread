"""Possession from where the camera points, then turnovers and counterattacks.

Game film from the stands follows the ball, so the end of the pool in view
says which team has the ball: play sits at one goal while a team attacks it,
then the camera swings to the other end when possession changes. That gives a
possession timeline without seeing the ball or reading caps, both of which are
still unreliable.

    uv run python -m cliptread_ml.possession data/game.mp4 --goals data/goals.json \\
        --shots data/game.events.json --game-id game-c --out data/game.possession.events.json

Steps:

1. Views (`scan_views`): a few times a second, register the frame to each
   goal's reference frame (`camera.Registrar`) and project that goal's centre
   into the frame. The result is where each goal sits across the picture
   (0 left edge, 1 right edge), or None when the frame doesn't match.
   Saved to CSV so tuning doesn't need the video again (`--views`).
2. End of play (`end_of_play`): the one goal in the picture; if both are in,
   the one nearer the middle, unless it's close; if neither, unknown.
3. Phases (`find_phases`): stretches of at least `min_phase_s` at one end,
   bridging short unknown gaps (the camera glancing at the scoreboard). The
   attacking team of a phase comes from goals.json (`GoalSetup.shooting_team`).
4. Changes (`possession_changes`): between two phases of different teams.
   A goal or shot by the team that had the ball just before explains it;
   otherwise it is a turnover. A gap longer than `max_transition_s` (quarter
   break, timeout) is left unexplained and makes no event.
5. Counterattacks: a change after which the new team shoots within
   `counter_window_s` of reaching its end.

What the camera can't show: a turnover and a quick turnover back before the
camera moves; a steal right after a missed shot (it reads as the shot); and
exclusions, which don't change possession (see docs/events-design.md).
Every threshold is a first guess, not tuned on labels yet.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .events import Event, Team, save_events
from .goals import GoalSetup, load_goals


@dataclass(frozen=True)
class ViewSample:
    time_s: float
    goal_x: tuple[float | None, ...]  # each goal's centre across the frame (0..1), None = no match


@dataclass(frozen=True)
class PossessionParams:
    edge_margin: float = 0.05  # a goal centre this far outside the frame still counts as in view
    tie_margin: float = 0.15  # both goals in view: nearer the middle by this much, else unknown
    smooth_s: float = 2.0  # majority vote over this window before finding phases
    min_phase_s: float = 4.0  # shorter stays at one end are treated as unknown
    max_bridge_s: float = 4.0  # unknown gaps this short inside one end are bridged
    max_transition_s: float = 15.0  # longer gaps between ends: a break, no event
    shot_lookback_s: float = 12.0  # a shot this long before the camera leaves explains the change
    shot_after_s: float = 2.0  # ... or this long after (late shot time, slow pan)
    reaction_s: float = 1.0  # the camera starts moving this long after the ball is lost
    counter_window_s: float = 6.0  # a shot this soon after reaching the end makes a counterattack
    shot_clock_s: float = 30.0  # a phase about this long with no shot may be a shot-clock violation


@dataclass(frozen=True)
class Phase:
    goal: int  # index into GoalSetup.goals
    start_s: float
    end_s: float
    team: Team  # the attacking team

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass
class Change:
    """One possession change between two phases."""

    time_s: float  # when the losing team last had play at its end, less the camera's reaction
    from_team: Team
    to_team: Team
    gap_s: float  # time with play at neither end
    kind: str  # "goal", "shot", "turnover" or "break"
    counterattack: bool
    confidence: float
    evidence: dict[str, object] = field(default_factory=dict)


def end_of_play(sample: ViewSample, p: PossessionParams) -> int | None:
    """Index of the goal play is at in this frame, or None when it can't be told."""
    lo, hi = -p.edge_margin, 1 + p.edge_margin
    seen = [
        (abs(x - 0.5), i) for i, x in enumerate(sample.goal_x) if x is not None and lo <= x <= hi
    ]
    if not seen:
        return None
    seen.sort()
    if len(seen) > 1 and seen[1][0] - seen[0][0] < p.tie_margin:
        return None
    return seen[0][1]


def _smooth(times: np.ndarray, labels: list[int | None], window: float) -> list[int | None]:
    """Majority label over a centred window; ties and all-unknown give None."""
    out: list[int | None] = []
    for t in times:
        sel = [lab for tt, lab in zip(times, labels, strict=True) if abs(tt - t) <= window / 2]
        counts: dict[int | None, int] = {}
        for lab in sel:
            counts[lab] = counts.get(lab, 0) + 1
        best = sorted(counts.items(), key=lambda kv: -kv[1])
        if len(best) > 1 and best[0][1] == best[1][1]:
            out.append(None)
        else:
            out.append(best[0][0])
    return out


def find_phases(
    samples: Sequence[ViewSample], setup: GoalSetup, p: PossessionParams | None = None
) -> list[Phase]:
    p = p or PossessionParams()
    if not samples:
        return []
    times = np.array([s.time_s for s in samples])
    labels = _smooth(times, [end_of_play(s, p) for s in samples], p.smooth_s)
    step = float(np.median(np.diff(times))) if len(times) > 1 else 0.0

    # Runs of one known end: (goal, first time, last time).
    runs: list[list] = []
    for t, lab in zip(times, labels, strict=True):
        if lab is None:
            continue
        if runs and runs[-1][0] == lab and t - runs[-1][2] <= step * 1.5 + p.max_bridge_s:
            runs[-1][2] = t
        else:
            runs.append([lab, t, t])

    # Drop short runs, then join neighbours at the same end again. Repeat until stable.
    while True:
        kept = [r for r in runs if r[2] - r[1] >= p.min_phase_s]
        joined: list[list] = []
        for r in kept:
            if joined and joined[-1][0] == r[0] and r[1] - joined[-1][2] <= p.max_bridge_s:
                joined[-1][2] = r[2]
            else:
                joined.append(list(r))
        if joined == runs:
            break
        runs = joined

    return [
        Phase(g, float(a), float(b), setup.shooting_team(setup.goals[g], float(a)))
        for g, a, b in runs
    ]


def possession_changes(
    phases: Sequence[Phase], shots: Sequence[Event], p: PossessionParams | None = None
) -> list[Change]:
    """Classify each switch of attacking team. `shots` are shot and goal events, game time."""
    p = p or PossessionParams()
    attempts = sorted((e for e in shots if e.type in ("shot", "goal")), key=lambda e: e.time_s)
    changes = []
    for a, b in zip(phases[:-1], phases[1:], strict=True):
        if a.team == b.team:
            continue
        gap = b.start_s - a.end_s
        ev: dict[str, object] = {
            "from_phase": [round(a.start_s, 1), round(a.end_s, 1)],
            "to_phase": [round(b.start_s, 1), round(b.end_s, 1)],
        }
        lo, hi = a.end_s - p.shot_lookback_s, min(b.start_s, a.end_s + p.shot_after_s)
        by_loser = [e for e in attempts if e.team == a.team and lo <= e.time_s <= hi]
        goals = [e for e in by_loser if e.type == "goal"]
        counter_shots = [
            e
            for e in attempts
            if e.team == b.team and b.start_s - 1.0 <= e.time_s <= b.start_s + p.counter_window_s
        ]
        if gap > p.max_transition_s:
            kind, conf = "break", 0.0
        elif goals:
            kind, conf = "goal", 0.0
            ev["explained_by"] = goals[-1].id
        elif by_loser:
            kind, conf = "shot", 0.0
            ev["explained_by"] = by_loser[-1].id
        else:
            kind = "turnover"
            # Settled possession on both sides and a quick swap are the clearest pattern.
            conf = 0.4
            conf += 0.2 * min(a.duration_s / 10.0, 1.0)
            conf += 0.2 * min(b.duration_s / 10.0, 1.0)
            conf += 0.2 * max(0.0, 1.0 - gap / p.max_transition_s)
            if a.duration_s >= p.shot_clock_s - 3.0:
                ev["maybe_shot_clock"] = True
        counter = kind in ("turnover", "shot") and bool(counter_shots)
        if counter:
            ev["counter_shot"] = counter_shots[0].id
        changes.append(
            Change(
                time_s=round(max(a.start_s, a.end_s - p.reaction_s), 2),
                from_team=a.team,
                to_team=b.team,
                gap_s=round(gap, 2),
                kind=kind,
                counterattack=counter,
                confidence=round(min(conf, 1.0), 2),
                evidence=ev,
            )
        )
    return changes


def changes_to_events(changes: Sequence[Change], game_id: str) -> list[Event]:
    """Turnover and counterattack events (docs/event-schema.md) for the review page.

    A turnover's team is the team that lost the ball; a counterattack's team is
    the team that broke. Cap numbers are left for the reviewer.
    """
    events: list[Event] = []
    for c in changes:
        if c.kind == "turnover":
            note = f"camera left {c.from_team}'s attacking end, no shot before it"
            if c.evidence.get("maybe_shot_clock"):
                note += "; long possession, maybe shot clock"
            events.append(
                Event(
                    id=f"{game_id}-to-{len(events) + 1:03d}",
                    game_id=game_id,
                    type="turnover",
                    time_s=c.time_s,
                    team=c.from_team,
                    confidence=c.confidence,
                    notes=note,
                )
            )
        if c.counterattack:
            events.append(
                Event(
                    id=f"{game_id}-ca-{len(events) + 1:03d}",
                    game_id=game_id,
                    type="counterattack",
                    time_s=c.time_s,
                    team=c.to_team,
                    confidence=round(0.5 if c.kind == "turnover" else 0.4, 2),
                    notes=f"shot by {c.to_team} soon after the switch (after a {c.kind})",
                )
            )
    return events


def possession_share(phases: Sequence[Phase]) -> dict[str, float]:
    """Seconds each team spent attacking, for a quick sanity check."""
    out = {"home": 0.0, "away": 0.0}
    for ph in phases:
        out[ph.team] += ph.duration_s
    return {k: round(v, 1) for k, v in out.items()}


# --- video and files -----------------------------------------------------------------


def scan_views(
    path: str,
    setup: GoalSetup,
    every_s: float = 0.5,
    start_s: float = 0.0,
    end_s: float | None = None,
) -> list[ViewSample]:
    """Where each goal sits across the picture, every `every_s` seconds."""
    import cv2

    from .ball import open_video
    from .camera import Registrar, map_point

    if any(g.ref_time_s is None for g in setup.goals):
        raise ValueError("goals.json needs ref_time_s for every goal (panning camera)")
    reg = Registrar()
    cap, info = open_video(path)
    refs = []
    for g in setup.goals:
        cap.set(cv2.CAP_PROP_POS_FRAMES, round((g.ref_time_s or 0.0) * info.fps))
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"{path}: no frame at reference time {g.ref_time_s}s")
        refs.append(reg.features(frame))
    step = max(1, round(every_s * info.fps))
    first = round(start_s * info.fps)
    last = info.frame_count if end_s is None else min(info.frame_count, round(end_s * info.fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    out = []
    i = first
    try:
        while i < last:
            ok, frame = cap.read()
            if not ok:
                break
            f = reg.features(frame)
            xs: list[float | None] = []
            for g, r in zip(setup.goals, refs, strict=True):
                h = reg.homography(f, r)  # frame -> reference
                if h is None:
                    xs.append(None)
                    continue
                x, _ = map_point(np.linalg.inv(h), *g.center)
                xs.append(round(x / frame.shape[1], 4))
            out.append(ViewSample(round(i / info.fps, 3), tuple(xs)))
            for _ in range(step - 1):
                if not cap.grab():
                    break
            i += step
    finally:
        cap.release()
    return out


def views_from_homographies(
    times: np.ndarray,
    homs: np.ndarray,
    setup: GoalSetup,
    frame_width: int,
    every_s: float = 0.5,
) -> list[ViewSample]:
    """Views from frame -> reference homographies already found (e.g. process_game's
    camera.npz, shape (frames, goals, 3, 3), NaN where a frame didn't match)."""
    out: list[ViewSample] = []
    next_t = -np.inf
    for t, hs in zip(times, homs, strict=True):
        if t < next_t:
            continue
        next_t = t + every_s - 1e-6
        xs: list[float | None] = []
        for g, h in zip(setup.goals, hs, strict=True):
            if np.isnan(h).any():
                xs.append(None)
                continue
            q = np.linalg.inv(h) @ np.array([*g.center, 1.0])
            xs.append(round(float(q[0] / q[2]) / frame_width, 4))
        out.append(ViewSample(round(float(t), 3), tuple(xs)))
    return out


def save_views(samples: Sequence[ViewSample], path: str | Path, names: Sequence[str]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", *names])
        for s in samples:
            w.writerow([s.time_s, *("" if x is None else x for x in s.goal_x)])


def load_views(path: str | Path) -> list[ViewSample]:
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    return [
        ViewSample(float(r[0]), tuple(None if v == "" else float(v) for v in r[1:]))
        for r in rows[1:]
    ]


def _mmss(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cliptread_ml.possession", description=__doc__)
    ap.add_argument("video", nargs="?", help="game video (not needed with --views)")
    ap.add_argument("--goals", required=True, help="goals.json with ref_time_s per goal")
    ap.add_argument("--shots", help="shot/goal events JSON (detect-shots output or labels)")
    ap.add_argument("--shot-offset", type=float, default=0.0, help="add to shot times (clip start)")
    ap.add_argument("--views", help="views CSV: read it if it exists, else scan and write it")
    ap.add_argument("--every", type=float, default=0.5, help="seconds between samples")
    ap.add_argument("--start", type=float, default=0.0, help="first second to scan")
    ap.add_argument("--end", type=float, help="last second to scan")
    ap.add_argument("--game-id", default="game")
    ap.add_argument("--out", help="turnover and counterattack events JSON")
    ap.add_argument("--report", help="phases and changes as JSON, for checking by eye")
    args = ap.parse_args(argv)

    setup = load_goals(args.goals)
    if args.views and Path(args.views).exists():
        samples = load_views(args.views)
    else:
        if not args.video:
            ap.error("give a video, or --views with an existing CSV")
        samples = scan_views(args.video, setup, args.every, args.start, args.end)
        if args.views:
            save_views(samples, args.views, [g.name for g in setup.goals])
    shots: list[Event] = []
    if args.shots:
        data = json.loads(Path(args.shots).read_text(encoding="utf-8"))
        rows = data["events"] if isinstance(data, dict) else data
        shots = [Event(**r) for r in rows]
        for e in shots:
            e.time_s += args.shot_offset
    p = PossessionParams()
    phases = find_phases(samples, setup, p)
    changes = possession_changes(phases, shots, p)
    events = changes_to_events(changes, args.game_id)
    if args.out:
        save_events(events, args.out)
    if args.report:
        Path(args.report).write_text(
            json.dumps(
                {
                    "phases": [asdict(ph) for ph in phases],
                    "changes": [asdict(c) for c in changes],
                    "attack_seconds": possession_share(phases),
                },
                indent=2,
            )
            + "\n"
        )
    known = sum(1 for s in samples if end_of_play(s, p) is not None)
    print(f"{len(samples)} samples, end of play known in {known}", file=sys.stderr)
    print(f"{len(phases)} phases, attack seconds {possession_share(phases)}", file=sys.stderr)
    kinds: dict[str, int] = {}
    for c in changes:
        kinds[c.kind] = kinds.get(c.kind, 0) + 1
    print(f"possession changes: {kinds}", file=sys.stderr)
    for c in changes:
        flag = " counterattack" if c.counterattack else ""
        print(f"  {_mmss(c.time_s)} {c.from_team}->{c.to_team} {c.kind}{flag}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
