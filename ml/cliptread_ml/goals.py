"""Goal zones, marked by hand once per game.

Milestone 1 assumes a fixed (or mostly fixed) camera. The user draws a box
around each goal mouth in pixel coordinates of the original video, and says
which team defends it at the start of the game. Later this is replaced by
proper pool registration (four clicked points, then a homography).

goals.json looks like:

    {"switch_ends_at_s": 1260.0,
     "goals": [
        {"name": "left",  "box": [40, 470, 120, 560],   "defended_by": "home"},
        {"name": "right", "box": [1800, 470, 1880, 560], "defended_by": "away"}
    ]}

box is [x1, y1, x2, y2]. Teams change ends at half time; `switch_ends_at_s`
(optional) is the video time when that happens.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .events import Team


@dataclass(frozen=True)
class GoalZone:
    name: str
    x1: float
    y1: float
    x2: float
    y2: float
    defended_by: Team = "home"
    ref_time_s: float | None = None  # panning camera: the time of the frame the box was drawn on

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (
            self.x1 - margin <= x <= self.x2 + margin and self.y1 - margin <= y <= self.y2 + margin
        )

    def distance(self, x: float, y: float) -> float:
        """Distance from a point to the box (0 when inside)."""
        dx = max(self.x1 - x, 0.0, x - self.x2)
        dy = max(self.y1 - y, 0.0, y - self.y2)
        return (dx * dx + dy * dy) ** 0.5


@dataclass(frozen=True)
class GoalSetup:
    goals: list[GoalZone]
    switch_ends_at_s: float | None = None

    def shooting_team(self, goal: GoalZone, time_s: float) -> Team:
        """The attacking team for a shot at `goal` at `time_s`."""
        defender = goal.defended_by
        if self.switch_ends_at_s is not None and time_s >= self.switch_ends_at_s:
            defender = "away" if defender == "home" else "home"
        return "away" if defender == "home" else "home"


def load_goals(path: str | Path) -> GoalSetup:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    zones = []
    for g in data["goals"]:
        x1, y1, x2, y2 = g["box"]
        team = g.get("defended_by", "home")
        if team not in ("home", "away"):
            raise ValueError(f"{path}: defended_by must be 'home' or 'away', got {team!r}")
        ref = g.get("ref_time_s")
        zones.append(
            GoalZone(
                g["name"],
                min(x1, x2),
                min(y1, y2),
                max(x1, x2),
                max(y1, y2),
                team,
                None if ref is None else float(ref),
            )
        )
    if not zones:
        raise ValueError(f"{path}: no goals defined")
    refs = [z.ref_time_s is not None for z in zones]
    if any(refs) and not all(refs):
        raise ValueError(f"{path}: give ref_time_s for every goal or for none")
    return GoalSetup(zones, data.get("switch_ends_at_s"))
