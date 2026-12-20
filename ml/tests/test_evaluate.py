import json
from pathlib import Path

import pytest

from cliptread_ml.evaluate import Labels, load_labels, score_shots, score_type
from cliptread_ml.events import Event

EXAMPLES = Path(__file__).parent.parent / "examples" / "labels"


def ev(t: float, team: str = "home", typ: str = "shot", conf: float | None = 0.9) -> Event:
    return Event(f"e{t}", "g", typ, t, team, None, "model", conf, None)


def test_matches_within_tolerance_same_team():
    labels = Labels([ev(100, typ="goal"), ev(200, "away")], 0, 300, ambiguous_s=[250])
    proposed = [ev(101), ev(200.5, "home"), ev(250), ev(10)]
    s = score_shots(proposed, labels, offset=0)
    assert (s.tp, s.fp, s.fn) == (1, 2, 1)  # 200.5 is the wrong team; 250 is ambiguous
    assert s.misses == [200]
    assert s.false == [200.5, 10]
    assert s.precision == pytest.approx(1 / 3)
    assert s.recall == pytest.approx(0.5)


def test_offset_and_confidence_filter():
    labels = Labels([ev(1000)], 900, 1200)
    proposed = [ev(100, conf=0.3), ev(100.4, conf=0.8)]
    assert score_shots(proposed, labels).tp == 1  # clip time + clip_start_s
    s = score_shots(proposed, labels, min_confidence=0.5)
    assert (s.tp, s.fp) == (1, 0)


def test_example_labels_load():
    for path in EXAMPLES.glob("*.json"):
        labels = load_labels(path)
        assert labels.events
        assert all(labels.start_s <= e.time_s <= labels.end_s for e in labels.events)
        assert json.loads(path.read_text(encoding="utf-8"))["game_id"] == labels.events[0].game_id


def test_score_type_counts_only_that_type():
    labels = Labels([ev(100, "away", "turnover"), ev(150, typ="shot")], 0, 300)
    proposed = [ev(102, "away", "turnover"), ev(150, typ="turnover"), ev(150)]
    s = score_type(proposed, labels, "turnover", tolerance=3.0, offset=0)
    assert (s.tp, s.fp, s.fn) == (1, 1, 0)
