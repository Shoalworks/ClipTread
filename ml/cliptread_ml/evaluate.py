"""Score proposed shots against hand labels: precision, recall and F1.

Labels live in a JSON file (see examples/labels/): schema events with
`source: "human"`, plus the stretch of the game that was labelled and times
the labeller could not call (`ambiguous_s`). A shot or a goal in the labels
counts as one shot attempt. A proposed shot matches an unmatched label of
the same team within `tolerance` seconds; a proposal at an ambiguous time is
neither right nor wrong.

The detector is usually run on a clip cut from the game, so proposals are in
clip time; `offset` (default: the labels' `clip_start_s`) converts them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .events import Event


@dataclass
class Labels:
    events: list[Event]
    start_s: float
    end_s: float
    ambiguous_s: list[float] = field(default_factory=list)


@dataclass
class Score:
    tp: int
    fp: int
    fn: int
    misses: list[float]  # label times with no proposal
    false: list[float]  # proposal times (game time) with no label

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def load_labels(path: str | Path) -> Labels:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return Labels(
        [Event(**e) for e in d["events"]],
        float(d["clip_start_s"]),
        float(d["clip_end_s"]),
        [float(t) for t in d.get("ambiguous_s", [])],
    )


def score_shots(
    proposed: list[Event],
    labels: Labels,
    tolerance: float = 1.5,
    min_confidence: float = 0.0,
    offset: float | None = None,
) -> Score:
    """A shot or a goal in the labels counts as one shot attempt."""
    return score_type(proposed, labels, "shot", tolerance, min_confidence, offset)


# Label types that count as a match for each proposed type.
MATCHES = {"shot": ("shot", "goal")}


def score_type(
    proposed: list[Event],
    labels: Labels,
    event_type: str,
    tolerance: float = 1.5,
    min_confidence: float = 0.0,
    offset: float | None = None,
) -> Score:
    """Precision and recall for one event type, matched by team within `tolerance` s."""
    off = labels.start_s if offset is None else offset
    preds = [
        (e.time_s + off, e.team)
        for e in proposed
        if e.type == event_type and (e.confidence or 0.0) >= min_confidence
    ]
    preds = [p for p in preds if labels.start_s <= p[0] <= labels.end_s]
    ref_types = MATCHES.get(event_type, (event_type,))
    refs = [(e.time_s, e.team) for e in labels.events if e.type in ref_types]

    used: set[int] = set()
    misses = []
    for t, team in refs:
        options = [
            (abs(pt - t), i)
            for i, (pt, pteam) in enumerate(preds)
            if i not in used and pteam == team and abs(pt - t) <= tolerance
        ]
        if options:
            used.add(min(options)[1])
        else:
            misses.append(t)
    false = []
    for i, (pt, _) in enumerate(preds):
        if i in used:
            continue
        if any(abs(pt - a) <= tolerance for a in labels.ambiguous_s):
            continue
        false.append(pt)
    return Score(len(refs) - len(misses), len(false), len(misses), misses, false)
