"""Accuracy checker: the detector's events against manual tags, per event type.

Works on JSON only (no video, no GPU), so it runs on any laptop.

Both inputs are events in the shape of docs/event-schema.md, in any of these files:

- a JSON list of events: what `detect-shots` writes, and what the tagging tool's API
  returns from `GET /games/{game_id}/events`;
- an object with an `events` list, such as `examples/labels/*.json`. Its optional
  `clip_start_s` / `clip_end_s` limit scoring to the stretch that was tagged, and
  `ambiguous_s` lists times the tagger couldn't call.

A predicted event matches a manual tag of the same type (and, by default, the same team)
within `tolerance` seconds. Each tag matches at most one prediction and the other way
round; the closest pairs are matched first. Unmatched tags are misses, unmatched
predictions are false alarms, except predictions within `tolerance` of an ambiguous time,
which count neither way. Unknown types (say `turnover`) are scored like the others.

Because a goal is also a shot attempt and the detector only proposes `shot` today, the
report adds a `shot+goal` row that treats both types as one.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .events import Event

SCHEMA_TYPES = ("shot", "goal", "exclusion", "counterattack")
ATTEMPT_TYPES = ("shot", "goal")
ATTEMPTS = "shot+goal"
_FIELDS = set(Event.__dataclass_fields__)


@dataclass
class EventSet:
    """Events from one file plus the stretch of video they cover."""

    events: list[Event]
    start_s: float | None = None
    end_s: float | None = None
    ambiguous_s: list[float] = field(default_factory=list)


def load_event_set(path: str | Path) -> EventSet:
    """Read a list of events or an object with an `events` list (see module docstring)."""
    data: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    meta: dict[str, Any] = {}
    if isinstance(data, dict):
        meta, data = data, data.get("events")
    if not isinstance(data, list):
        raise ValueError(f"{path}: expected a list of events or an object with 'events'")
    events = []
    for i, d in enumerate(data):
        try:
            # Ignore extra keys (a newer API may add some); require the schema's own.
            events.append(Event(**{k: v for k, v in d.items() if k in _FIELDS}))
        except (TypeError, AttributeError) as err:
            raise ValueError(f"{path}: event {i} does not match the event schema: {err}") from err
    start, end = meta.get("clip_start_s"), meta.get("clip_end_s")
    return EventSet(
        events,
        None if start is None else float(start),
        None if end is None else float(end),
        [float(t) for t in meta.get("ambiguous_s", [])],
    )


@dataclass
class TypeScore:
    type: str
    tp: int
    fp: int
    fn: int
    predicted_any: bool  # False: the detector emitted no events of this type at all
    misses: list[Event]  # manual tags with no matching prediction
    false_alarms: list[Event]  # predictions (times in video time) with no matching tag
    matches: list[tuple[Event, Event]]  # (tag, prediction)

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


@dataclass
class Report:
    scores: list[TypeScore]
    tolerance: float
    match_team: bool
    min_confidence: float
    offset: float
    start_s: float | None
    end_s: float | None

    def by_type(self, typ: str) -> TypeScore:
        return next(s for s in self.scores if s.type == typ)


def _match(
    truth: list[Event], preds: list[Event], tolerance: float, match_team: bool
) -> list[tuple[int, int]]:
    """Closest-first one-to-one matching; returns (truth index, prediction index) pairs."""
    pairs = sorted(
        (abs(p.time_s - t.time_s), ti, pi)
        for ti, t in enumerate(truth)
        for pi, p in enumerate(preds)
        if abs(p.time_s - t.time_s) <= tolerance and (not match_team or p.team == t.team)
    )
    used_t: set[int] = set()
    used_p: set[int] = set()
    out = []
    for _, ti, pi in pairs:
        if ti not in used_t and pi not in used_p:
            used_t.add(ti)
            used_p.add(pi)
            out.append((ti, pi))
    return out


def _score_type(
    typ: str,
    types: tuple[str, ...],
    truth: list[Event],
    preds: list[Event],
    ambiguous_s: list[float],
    tolerance: float,
    match_team: bool,
) -> TypeScore:
    t_sel = sorted((e for e in truth if e.type in types), key=lambda e: e.time_s)
    p_sel = sorted((e for e in preds if e.type in types), key=lambda e: e.time_s)
    pairs = _match(t_sel, p_sel, tolerance, match_team)
    hit_t = {ti for ti, _ in pairs}
    hit_p = {pi for _, pi in pairs}
    misses = [e for i, e in enumerate(t_sel) if i not in hit_t]
    false_alarms = [
        e
        for i, e in enumerate(p_sel)
        if i not in hit_p and not any(abs(e.time_s - a) <= tolerance for a in ambiguous_s)
    ]
    return TypeScore(
        typ,
        tp=len(pairs),
        fp=len(false_alarms),
        fn=len(misses),
        predicted_any=bool(p_sel),
        misses=misses,
        false_alarms=false_alarms,
        matches=sorted(((t_sel[ti], p_sel[pi]) for ti, pi in pairs), key=lambda m: m[0].time_s),
    )


def check_accuracy(
    predicted: EventSet | list[Event],
    truth: EventSet | list[Event],
    tolerance: float = 3.0,
    match_team: bool = True,
    min_confidence: float = 0.0,
    offset: float | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
) -> Report:
    """Score predictions against manual tags per event type.

    `offset` is added to every predicted time, for when the detector ran on a clip cut
    from the game (default: the truth file's `clip_start_s`, else 0; pass 0 when the
    detector ran on the whole video). `start_s` / `end_s` limit scoring to that stretch of video
    time (default: the truth file's `clip_start_s` / `clip_end_s`, else everything).
    Predictions with a confidence below `min_confidence` are dropped; ones with no
    confidence are kept.
    """
    pred_set = predicted if isinstance(predicted, EventSet) else EventSet(predicted)
    truth_set = truth if isinstance(truth, EventSet) else EventSet(truth)
    if offset is None:
        offset = truth_set.start_s or 0.0
    lo = truth_set.start_s if start_s is None else start_s
    hi = truth_set.end_s if end_s is None else end_s

    def inside(t: float) -> bool:
        return (lo is None or t >= lo) and (hi is None or t <= hi)

    preds = [
        Event(**{**asdict(e), "time_s": e.time_s + offset})
        for e in pred_set.events
        if e.confidence is None or e.confidence >= min_confidence
    ]
    preds = [e for e in preds if inside(e.time_s)]
    tags = [e for e in truth_set.events if inside(e.time_s)]

    seen = [e.type for e in tags + preds]
    extra = sorted({t for t in seen if t not in SCHEMA_TYPES})
    scores = [
        _score_type(t, (t,), tags, preds, truth_set.ambiguous_s, tolerance, match_team)
        for t in (*SCHEMA_TYPES, *extra)
    ]
    scores.append(
        _score_type(
            ATTEMPTS, ATTEMPT_TYPES, tags, preds, truth_set.ambiguous_s, tolerance, match_team
        )
    )
    return Report(scores, tolerance, match_team, min_confidence, offset, lo, hi)


def mmss(t: float) -> str:
    m, s = divmod(t, 60)
    return f"{int(m):02d}:{s:04.1f}"


def _describe(e: Event) -> str:
    cap = f" #{e.cap_number}" if e.cap_number is not None else ""
    conf = f" conf {e.confidence:.2f}" if e.confidence is not None else ""
    notes = f"  {e.notes}" if e.notes else ""
    return f"{mmss(e.time_s)}  {e.time_s:8.1f}s  {e.team}{cap}{conf}{notes}"


def format_report(report: Report, verbose: bool = True) -> str:
    """A plain-text table, then the misses and false alarms per type."""
    window = (
        "all"
        if report.start_s is None and report.end_s is None
        else f"{mmss(report.start_s or 0)}-{mmss(report.end_s) if report.end_s else 'end'}"
    )
    lines = [
        f"tolerance {report.tolerance:g} s, team must match: {'yes' if report.match_team else 'no'}"
        f", min confidence {report.min_confidence:g}, offset {report.offset:g} s"
        f", window {window}",
        "",
        f"{'type':14} {'tags':>5} {'pred':>5} {'hit':>5} {'miss':>5} {'false':>5}"
        f" {'prec':>6} {'recall':>6} {'F1':>6}",
    ]
    for s in report.scores:
        if s.tp + s.fn + s.fp == 0 and not s.predicted_any:
            lines.append(f"{s.type:14} {'no tags and no predictions':>45}")
            continue
        note = "" if s.predicted_any else "  (detector emits none)"
        lines.append(
            f"{s.type:14} {s.tp + s.fn:5} {s.tp + s.fp:5} {s.tp:5} {s.fn:5} {s.fp:5}"
            f" {s.precision:6.2f} {s.recall:6.2f} {s.f1:6.2f}{note}"
        )
    if verbose:
        for s in report.scores:
            if s.type == ATTEMPTS or not (s.misses or s.false_alarms):
                continue
            lines += ["", f"{s.type}:"]
            lines += [f"  miss   {_describe(e)}" for e in s.misses]
            lines += [f"  false  {_describe(e)}" for e in s.false_alarms]
    return "\n".join(lines)


def report_to_dict(report: Report) -> dict[str, Any]:
    """JSON-ready report, for keeping experiment results next to a PR."""
    return {
        "tolerance_s": report.tolerance,
        "match_team": report.match_team,
        "min_confidence": report.min_confidence,
        "offset_s": report.offset,
        "start_s": report.start_s,
        "end_s": report.end_s,
        "types": [
            {
                "type": s.type,
                "tags": s.tp + s.fn,
                "predicted": s.tp + s.fp,
                "true_positives": s.tp,
                "false_positives": s.fp,
                "false_negatives": s.fn,
                "precision": round(s.precision, 4),
                "recall": round(s.recall, 4),
                "f1": round(s.f1, 4),
                "detector_emits_type": s.predicted_any,
                "misses": [asdict(e) for e in s.misses],
                "false_alarms": [asdict(e) for e in s.false_alarms],
            }
            for s in report.scores
        ],
    }
