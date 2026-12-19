"""Goal zones, marked by hand once per game.

Milestone 1 assumes a fixed (or mostly fixed) camera. The user draws a box
around each goal mouth in pixel coordinates of the original video. Later this
is replaced by proper pool registration (four clicked points, then a
homography to a top-down pool diagram).

goals.json looks like:

    {"goals": [
        {"name": "left",  "box": [40, 300, 140, 380]},
        {"name": "right", "box": [1780, 300, 1880, 380]}
    ]}

where box is [x1, y1, x2, y2].
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class GoalZone:
    name: str
    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)

    def contains(self, x: float, y: float, margin: float = 0.0) -> bool:
        return (
            self.x1 - margin <= x <= self.x2 + margin
            and self.y1 - margin <= y <= self.y2 + margin
        )

    def distance(self, x: float, y: float) -> float:
        """Distance from a point to the box (0 when inside)."""
        dx = max(self.x1 - x, 0.0, x - self.x2)
        dy = max(self.y1 - y, 0.0, y - self.y2)
        return (dx * dx + dy * dy) ** 0.5


def load_goals(path: str | Path) -> list[GoalZone]:
    data = json.loads(Path(path).read_text())
    zones = []
    for g in data["goals"]:
        x1, y1, x2, y2 = g["box"]
        zones.append(GoalZone(g["name"], min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
    if not zones:
        raise ValueError(f"{path}: no goals defined")
    return zones
