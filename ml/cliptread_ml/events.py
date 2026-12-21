"""Events in the shape of docs/event-schema.md.

This mirrors backend/app/events.py without depending on Pydantic, so the ML
package stays light. If the schema changes, change all three together.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

# "counterattack" is retired (old tags still load); new fast breaks use "fast_break".
EventType = Literal["shot", "goal", "exclusion", "counterattack", "turnover", "fast_break"]
Team = Literal["home", "away"]
Source = Literal["human", "model"]


@dataclass
class Event:
    id: str
    game_id: str
    type: EventType
    time_s: float
    team: Team
    cap_number: int | None = None
    source: Source = "model"
    confidence: float | None = None
    notes: str | None = None


def save_events(events: list[Event], path: str | Path) -> None:
    Path(path).write_text(json.dumps([asdict(e) for e in events], indent=2) + "\n")


def load_events(path: str | Path) -> list[Event]:
    return [Event(**d) for d in json.loads(Path(path).read_text(encoding="utf-8"))]
