"""The per-game event file that everything downstream reads.

One JSON document per game: video metadata plus a list of events. Each event
records where it came from (model or human) and the evidence behind it, so
the review page can show why a call was made.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1


@dataclass
class Event:
    type: str  # "shot" for now; "goal", "exclusion", ... later
    start: float  # seconds from the start of the video
    end: float
    confidence: float  # 0..1
    source: str = "model"  # "model" or "human"
    status: str = "proposed"  # "proposed", "accepted", "rejected"
    players: list[str] = field(default_factory=list)  # assigned by hand in milestone 1
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass
class GameEvents:
    video: str
    fps: float
    frame_width: int
    frame_height: int
    duration: float
    events: list[Event] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["schema_version"] = SCHEMA_VERSION
        return d

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "GameEvents":
        d = json.loads(Path(path).read_text())
        d.pop("schema_version", None)
        d["events"] = [Event(**e) for e in d.get("events", [])]
        return cls(**d)
