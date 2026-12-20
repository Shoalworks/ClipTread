"""Find the goalies: the swimmer who stays in front of one goal is that goal's goalie.

Goalie caps are red with panels in the team colour, so at 10 to 15 px a
goalie's cap reads red whichever team they are on. Cap colour can't give
their team, but where they swim can: a track that spends most of its life
close to one goal mouth, for long enough, is that goal's goalie and plays for
the team that defends it (`defended_by` in goals.json, swapped after
`switch_ends_at_s`).

Positions are compared in each goal's reference frame (the frame the box was
drawn on, see `camera.py`), so a panning camera doesn't move the goal. The
hole set and the defender on them also sit near a goal for long spells, but
about 2 m out and only while their team attacks; a goalie is closer and
stays. So when several tracks qualify for one goal at once, the closest one
wins.

The finding (`find_goalies`) is pure; `GoalFrames` maps sampled video frames
onto each goal's reference frame for `track_players`.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Literal

import cv2
import numpy as np

from .camera import Registrar
from .events import Team
from .goals import GoalSetup, GoalZone

Point = tuple[float, float]


@dataclass(frozen=True)
class GoalieParams:
    # centre of the swimmer box within this many frame widths of the goal box (0 inside it).
    # About 1.5 m when the frame shows the whole 25-30 m pool: a goalie in the mouth or just
    # out, while the 2 m line (hole set) is near the edge.
    radius: float = 0.05
    min_share: float = 0.7  # of the track's sampled boxes near the goal
    min_near_s: float = 4.0  # seconds near the goal; 8 s missed real goalie stints on film
    overlap_s: float = 1.0  # two goalies of one goal may overlap this long (an ID handing over)


@dataclass(frozen=True)
class TrackPath:
    """One track's box centres over time, in every goal's reference frame."""

    id: int
    times: list[float]
    # goal name -> the track's point in that goal's reference frame at each time,
    # None where the frame could not be matched to the reference
    points: dict[str, list[Point | None]]


@dataclass(frozen=True)
class Goalie:
    goal: str
    team: Team
    role: Literal["goalie"] = "goalie"
    near_share: float = 0.0
    near_s: float = 0.0
    median_dist: float = 0.0  # frame widths from the goal box over the near boxes
    start_s: float = 0.0  # first and last time near the goal
    end_s: float = 0.0


def defender_at(setup: GoalSetup, goal: GoalZone, time_s: float) -> Team:
    """The team defending `goal` at `time_s`, after any change of ends."""
    return "away" if setup.shooting_team(goal, time_s) == "home" else "home"


def _step(times: list[float]) -> float:
    gaps = [b - a for a, b in zip(times, times[1:], strict=False) if b > a]
    return median(gaps) if gaps else 0.0


def goalie_candidate(
    path: TrackPath,
    goal: GoalZone,
    setup: GoalSetup,
    frame_width: float,
    params: GoalieParams | None = None,
) -> Goalie | None:
    """`path` as `goal`'s goalie if it stays near that goal long enough, else None."""
    p = params or GoalieParams()
    pts = path.points.get(goal.name)
    if not path.times or pts is None:
        return None
    near_t, dists = [], []
    for t, pt in zip(path.times, pts, strict=True):
        if pt is None:
            continue
        d = goal.distance(*pt) / frame_width
        if d <= p.radius:
            near_t.append(t)
            dists.append(d)
    share = len(near_t) / len(path.times)
    near_s = len(near_t) * _step(path.times)
    if share < p.min_share or near_s < p.min_near_s:
        return None
    mid = near_t[len(near_t) // 2]
    return Goalie(
        goal=goal.name,
        team=defender_at(setup, goal, mid),
        near_share=round(share, 3),
        near_s=round(near_s, 2),
        median_dist=round(median(dists), 4),
        start_s=near_t[0],
        end_s=near_t[-1],
    )


def find_goalies(
    paths: list[TrackPath],
    setup: GoalSetup,
    frame_width: float,
    params: GoalieParams | None = None,
) -> dict[int, Goalie]:
    """Track id -> Goalie for the tracks that are a goal's goalie.

    Each track can be the goalie of one goal (the one it is nearest most). A
    goal has at most one goalie at a time: candidates are taken closest first
    (median distance, then longer near time), and one whose time near the goal
    overlaps an accepted goalie of that goal by more than `overlap_s` is dropped.
    """
    p = params or GoalieParams()
    cands: list[tuple[int, Goalie]] = []
    for path in paths:
        best = None
        for goal in setup.goals:
            g = goalie_candidate(path, goal, setup, frame_width, p)
            if g is not None and (best is None or g.near_share > best.near_share):
                best = g
        if best is not None:
            cands.append((path.id, best))
    cands.sort(key=lambda c: (c[1].median_dist, -c[1].near_s, c[0]))
    found: dict[int, Goalie] = {}
    for tid, g in cands:
        clash = any(
            o.goal == g.goal and min(o.end_s, g.end_s) - max(o.start_s, g.start_s) > p.overlap_s
            for o in found.values()
        )
        if not clash:
            found[tid] = g
    return found


class GoalFrames:
    """Homographies from sampled video frames to each goal's reference frame.

    Goals without `ref_time_s` (fixed camera) use the frame as it is. With
    `ref_time_s`, each frame is matched to the goal's reference frame with
    `camera.Registrar`; a frame that doesn't match (goal out of view) gets None.
    """

    def __init__(self, video: str, setup: GoalSetup, registrar: Registrar | None = None):
        self.setup = setup
        self.reg = registrar or Registrar()
        self.refs = []
        if any(g.ref_time_s is not None for g in setup.goals):
            cap = cv2.VideoCapture(video)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            for g in setup.goals:
                cap.set(cv2.CAP_PROP_POS_FRAMES, round((g.ref_time_s or 0.0) * fps))
                ok, frame = cap.read()
                if not ok:
                    raise ValueError(f"{video}: no frame at reference time {g.ref_time_s}s")
                self.refs.append(self.reg.features(frame))
            cap.release()
        self.by_time: dict[float, list[np.ndarray | None]] = {}

    def update(self, time_s: float, frame: np.ndarray) -> None:
        if not self.refs:
            self.by_time[round(time_s, 3)] = [np.eye(3)] * len(self.setup.goals)
            return
        f = self.reg.features(frame)
        self.by_time[round(time_s, 3)] = [self.reg.homography(f, r) for r in self.refs]

    def path(self, track_id: int, boxes: list[list[float]]) -> TrackPath:
        """A track's box centres in each goal's frame, from rows [time, x1, y1, x2, y2, ...]."""
        times = [row[0] for row in boxes]
        points: dict[str, list[Point | None]] = {g.name: [] for g in self.setup.goals}
        for t, x1, y1, x2, y2, *_ in boxes:
            hs = self.by_time.get(round(t, 3)) or [None] * len(self.setup.goals)
            c = np.array([(x1 + x2) / 2, (y1 + y2) / 2, 1.0])
            for g, h in zip(self.setup.goals, hs, strict=True):
                if h is None:
                    points[g.name].append(None)
                else:
                    q = h @ c
                    points[g.name].append((float(q[0] / q[2]), float(q[1] / q[2])))
        return TrackPath(track_id, times, points)


def scale_goals(setup: GoalSetup, factor: float) -> GoalSetup:
    """Goal boxes drawn on a smaller copy of the film, scaled to this one."""
    if factor == 1.0:
        return setup
    zones = [
        GoalZone(
            g.name,
            g.x1 * factor,
            g.y1 * factor,
            g.x2 * factor,
            g.y2 * factor,
            g.defended_by,
            g.ref_time_s,
        )
        for g in setup.goals
    ]
    return GoalSetup(zones, setup.switch_ends_at_s)
