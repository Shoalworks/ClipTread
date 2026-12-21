"""Fast breaks: a swimmer who gets open water after a change of possession.

David's definition: a fast break is when, as possession changes, a player on
the team that gained the ball gets *open water*: they are closer to the goal
they attack than every field defender, by about a body length (2 m), so no
one is between them and the goalie. It is about where the swimmers are, not
whether a shot follows. The defending goalie doesn't count. The player does
not need to have the ball.

Fast breaks are `fast_break` events. They replace the old `counterattack`
call ("a shot soon after the ball changed ends"), which David retired.

For each possession change (`possession.py`), from a little before the camera
leaves the old end until a few seconds after it reaches the new one, at every
sampled tracking time:

1. Map each swimmer box centre into the attacked goal's reference frame
   (`camera.py` homographies), and measure its distance to the goal in
   metres. The scale comes from the goal box: a goal mouth is 3 m wide, so
   metres per pixel is 3 / the box diagonal. Rough, since the view is
   oblique, but it puts 2 m at about the right size on game film.
2. Team per swimmer from the track's cap votes near that moment
   (`assign.colour_near`) and the colour-to-team map. Goalies
   (`role == "goalie"`) and anyone inside `goalie_m` of the goal are left
   out: goalie caps read red for both teams, so on game C the defending
   goalie otherwise showed up as an attacker with open water.
3. Open water: the nearest attacker is at least `lead_m` closer than the
   nearest field defender, with at least `min_defenders` defenders in view.
   Held for `min_open_s`, it is a fast break by that track, timed when the
   lead first appears.

Limits: cap colour is right about 70% of the time per swimmer, so one
mislabelled defender near the goal can hide a fast break, and a defender
out of the picture can't be counted (fewer defenders seen lowers the
confidence). A frame that doesn't match the goal's reference is skipped.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from .assign import colour_near
from .events import Event, Team
from .exclusions import Homographies
from .goals import GoalSetup
from .possession import Phase
from .track_players import PlayerTrack

GOAL_MOUTH_M = 3.0


@dataclass(frozen=True)
class FastBreakParams:
    lead_m: float = 2.0  # David: a body length ahead of every field defender
    # Anyone this close to the goal is taken for the goalie, whatever their cap reads:
    # goalie caps are red for both teams, so a defending goalie can look like an attacker.
    goalie_m: float = 2.0
    min_open_s: float = 1.0  # the lead must hold this long
    # Game C check: calls with only 2-3 defenders in shot were mostly set play with the
    # rest of the defence out of frame, so ask for most of the field defence in view.
    min_defenders: int = 4  # field defenders in view to call it at all
    # A real break is caught within seconds; a lead held longer than this is a set
    # attack with defenders off screen (game C: 11-24 s "leads" were all set play).
    max_open_s: float = 8.0
    # David: only a break that ends in a shot counts. The shot (any team-matched shot
    # candidate) must come between the start of the lead and this long after it ends.
    shot_within_s: float = 6.0
    before_s: float = 3.0  # look from this long before the camera leaves the old end
    after_s: float = 6.0  # ... until this long after it reaches the new end
    max_gap_s: float = 0.35  # a missed sample doesn't break a lead
    max_h_dt: float = 0.6  # s between a box and the nearest homography
    colour_window: float = 1.5  # s of cap votes around each moment


@dataclass
class FastBreak:
    time_s: float
    team: Team
    track_id: int
    goal: int
    lead_m: float  # largest lead seen
    open_s: float
    defenders_seen: int  # fewest field defenders in view while open
    confidence: float
    evidence: dict[str, object] = field(default_factory=dict)


def metres_per_px(setup: GoalSetup, goal: int) -> float:
    g = setup.goals[goal]
    return GOAL_MOUTH_M / float(np.hypot(g.x2 - g.x1, g.y2 - g.y1))


def _box_at(track: PlayerTrack, t: float, tol: float) -> list[float] | None:
    if t < track.start_s - tol or t > track.end_s + tol:
        return None
    best = min(track.boxes, key=lambda b: abs(b[0] - t))
    return best if abs(best[0] - t) <= tol else None


def open_water(
    t: float,
    tracks: Sequence[PlayerTrack],
    teams: dict[str, str],
    attacking: Team,
    goal: int,
    setup: GoalSetup,
    homs: Homographies,
    p: FastBreakParams,
    tol: float,
) -> tuple[int, float, int] | None:
    """(attacker track id, lead in m, field defenders seen) when an attacker has open water."""
    h = homs.at(t, goal, p.max_h_dt)
    if h is None:
        return None
    g = setup.goals[goal]
    gx, gy = g.center
    scale = metres_per_px(setup, goal)
    attackers: list[tuple[float, int]] = []
    defenders: list[float] = []
    for tr in tracks:
        if tr.role == "goalie":
            continue
        box = _box_at(tr, t, tol)
        if box is None:
            continue
        q = h @ np.array([(box[1] + box[3]) / 2, (box[2] + box[4]) / 2, 1.0])
        d = float(np.hypot(q[0] / q[2] - gx, q[1] / q[2] - gy)) * scale
        if d <= p.goalie_m:
            continue
        team = teams.get(colour_near(tr, t, p.colour_window))
        if team == attacking:
            attackers.append((d, tr.id))
        elif team is not None:
            defenders.append(d)
    if not attackers or len(defenders) < p.min_defenders:
        return None
    d_att, tid = min(attackers)
    lead = min(defenders) - d_att
    if lead < p.lead_m:
        return None
    return tid, lead, len(defenders)


def find_fast_breaks(
    phases: Sequence[Phase],
    tracks: Sequence[PlayerTrack],
    teams: dict[str, str],
    setup: GoalSetup,
    homs: Homographies,
    p: FastBreakParams | None = None,
    shots: Sequence[Event] | None = None,
) -> list[FastBreak]:
    """One fast break at most per possession change.

    With `shots`, a break counts only if the team that gained the ball shoots
    during the lead or within `shot_within_s` after it (David's rule).
    """
    p = p or FastBreakParams()
    times = sorted({round(b[0], 3) for tr in tracks for b in tr.boxes})
    step = float(np.median(np.diff(times))) if len(times) > 1 else 0.1
    tol = step / 2 + 1e-6
    out = []
    for a, b in zip(phases[:-1], phases[1:], strict=True):
        if a.team == b.team:
            continue
        lo, hi = a.end_s - p.before_s, b.start_s + p.after_s
        run: list[tuple[float, int, float, int]] = []
        best: list[tuple[float, int, float, int]] | None = None
        for t in (t for t in times if lo <= t <= hi):
            hit = open_water(t, tracks, teams, b.team, b.goal, setup, homs, p, tol)
            if hit is not None and run and t - run[-1][0] <= step + p.max_gap_s:
                run.append((t, *hit))
            elif hit is not None:
                run = [(t, *hit)]
            else:
                if run and (best is None or run[-1][0] - run[0][0] > best[-1][0] - best[0][0]):
                    best = run
                run = []
        if run and (best is None or run[-1][0] - run[0][0] > best[-1][0] - best[0][0]):
            best = run
        if not best or not p.min_open_s <= best[-1][0] - best[0][0] <= p.max_open_s:
            continue
        shot = None
        if shots is not None:
            t0, t1 = best[0][0], best[-1][0] + p.shot_within_s
            shot = next(
                (
                    e
                    for e in sorted(shots, key=lambda e: e.time_s)
                    if e.type == "shot" and e.team == b.team and t0 <= e.time_s <= t1
                ),
                None,
            )
            if shot is None:
                continue
        ids = [r[1] for r in best]
        tid = max(set(ids), key=ids.count)
        seen = min(r[3] for r in best)
        lead = max(r[2] for r in best)
        conf = 0.4 + 0.1 * min(seen, 5) / 5 * 3 + 0.1 * min((best[-1][0] - best[0][0]) / 3, 1)
        out.append(
            FastBreak(
                time_s=round(best[0][0], 2),
                team=b.team,
                track_id=tid,
                goal=b.goal,
                lead_m=round(lead, 1),
                open_s=round(best[-1][0] - best[0][0], 2),
                defenders_seen=seen,
                confidence=round(min(conf, 0.95), 2),
                evidence={"change_at_s": round(a.end_s, 2)}
                | ({"shot_id": shot.id, "shot_at_s": round(shot.time_s, 2)} if shot else {}),
            )
        )
    return out


def fast_breaks_to_events(found: Sequence[FastBreak], game_id: str) -> list[Event]:
    return [
        Event(
            id=f"{game_id}-fb-{i:03d}",
            game_id=game_id,
            type="fast_break",
            time_s=f.time_s,
            team=f.team,
            confidence=f.confidence,
            notes=(
                f"fast break: track {f.track_id} had open water, {f.lead_m} m clear of"
                f" {f.defenders_seen}+ field defenders for {f.open_s} s"
            ),
        )
        for i, f in enumerate(found, start=1)
    ]
