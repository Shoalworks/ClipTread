"""Answer keys: a person's tags for part of a game, in the label format ML scoring reads.

The shape matches `ml/examples/labels/*.json` and `load_labels` in `ml/cliptread_ml/evaluate.py`:
the human events inside the tagged range, plus that range, so detections outside it aren't
counted as false alarms.
"""

from pydantic import BaseModel, Field

from app.events import Event


class AnswerKey(BaseModel):
    game_id: str
    description: str = ""
    clip_start_s: float = Field(
        ge=0, description="Start of the tagged range, seconds into the video"
    )
    clip_end_s: float = Field(ge=0, description="End of the tagged range, seconds into the video")
    ambiguous_s: list[float] = Field(default_factory=list)
    events: list[Event]


def build_answer_key(
    game_id: str, events: list[Event], start_s: float, end_s: float, description: str = ""
) -> AnswerKey:
    """Keep only human tags inside [start_s, end_s], sorted by time."""
    if end_s <= start_s:
        raise ValueError("clip_end_s must be after clip_start_s")
    kept = sorted(
        (e for e in events if e.source == "human" and start_s <= e.time_s <= end_s),
        key=lambda e: e.time_s,
    )
    return AnswerKey(
        game_id=game_id,
        description=description,
        clip_start_s=start_s,
        clip_end_s=end_s,
        events=kept,
    )
