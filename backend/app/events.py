"""Event model shared by the tagging UI, the stats code and the ML pipeline.

This mirrors docs/event-schema.md. Change both together, in a PR you both review.
"""

from typing import Literal

from pydantic import BaseModel, Field

# "counterattack" is retired: old tags still load and count as fast breaks, but nothing new
# is tagged or proposed with it. Types are only ever added, never removed (see CLAUDE.md).
EventType = Literal["shot", "goal", "exclusion", "counterattack", "turnover", "fast_break"]
EVENT_TYPES: tuple[str, ...] = (
    "shot",
    "goal",
    "exclusion",
    "counterattack",
    "turnover",
    "fast_break",
)

Team = Literal["home", "away"]
Source = Literal["human", "model"]


class Event(BaseModel):
    """One tagged moment in a game video."""

    id: str
    game_id: str
    type: EventType
    time_s: float = Field(ge=0, description="Seconds from the start of the video")
    team: Team
    cap_number: int | None = Field(default=None, ge=1, le=99)
    source: Source = "human"
    confidence: float | None = Field(default=None, ge=0, le=1)
    notes: str | None = None


class EventCreate(BaseModel):
    """What a client sends to create an event. The server fills in the rest."""

    type: EventType
    time_s: float = Field(ge=0, description="Seconds from the start of the video")
    team: Team
    cap_number: int | None = Field(default=None, ge=1, le=99)
    notes: str | None = None


class GameSummary(BaseModel):
    """A game that has at least one tagged event."""

    game_id: str
    event_count: int
