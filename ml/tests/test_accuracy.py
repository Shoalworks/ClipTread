import json
from pathlib import Path

import pytest

from cliptread_ml.accuracy import (
    ATTEMPTS,
    EventSet,
    check_accuracy,
    format_report,
    load_event_set,
    report_to_dict,
)
from cliptread_ml.cli import main
from cliptread_ml.events import Event

FIXTURES = Path(__file__).parent / "fixtures" / "accuracy"
EXAMPLES = Path(__file__).parent.parent / "examples" / "labels"
PRED = FIXTURES / "predicted.json"
TAGS = FIXTURES / "tags.json"


def ev(t: float, typ: str = "shot", team: str = "home", conf: float | None = None) -> Event:
    return Event(f"e{t}", "g", typ, t, team, None, "model", conf, None)  # type: ignore[arg-type]


def counts(report, typ):
    s = report.by_type(typ)
    return (s.tp, s.fp, s.fn)


def test_fixture_per_type_counts():
    r = check_accuracy(load_event_set(PRED), load_event_set(TAGS))
    assert counts(r, "shot") == (1, 3, 1)  # 199 is really a goal, 300.5 wrong team, 350 extra
    assert counts(r, "goal") == (0, 0, 1)
    assert counts(r, "exclusion") == (0, 1, 1)  # 4 s off, outside the 3 s default
    assert counts(r, "counterattack") == (0, 0, 1)
    assert counts(r, "turnover") == (1, 0, 0)  # types outside the schema are scored too
    assert counts(r, ATTEMPTS) == (2, 2, 1)  # the shot at 199 finds the goal at 200

    shot = r.by_type("shot")
    assert shot.precision == pytest.approx(0.25)
    assert shot.recall == pytest.approx(0.5)
    assert shot.f1 == pytest.approx(1 / 3)
    assert [e.time_s for e in shot.misses] == [300.0]
    assert [e.time_s for e in shot.false_alarms] == [199.0, 300.5, 350.0]
    assert not r.by_type("counterattack").predicted_any
    assert r.by_type("counterattack").f1 == 0.0


def test_options_tolerance_team_confidence():
    pred, tags = load_event_set(PRED), load_event_set(TAGS)
    assert counts(check_accuracy(pred, tags, match_team=False), "shot") == (2, 2, 0)
    assert counts(check_accuracy(pred, tags, min_confidence=0.5), "shot") == (1, 2, 1)
    assert counts(check_accuracy(pred, tags, tolerance=5), "exclusion") == (1, 0, 0)


def test_closest_pairs_match_first():
    # Matching the first tag greedily to its nearest (10.9) would leave 12 without a partner.
    r = check_accuracy([ev(10.9), ev(13.5)], [ev(10.0), ev(12.0)], tolerance=2)
    assert counts(r, "shot") == (2, 0, 0)
    pairs = [(t.time_s, p.time_s) for t, p in r.by_type("shot").matches]
    assert pairs == [(10.0, 10.9), (12.0, 13.5)]
    # One tag never absorbs two predictions.
    assert counts(check_accuracy([ev(10), ev(10.5)], [ev(10.2)]), "shot") == (1, 1, 0)


def test_labels_file_offset_window_and_ambiguous(tmp_path: Path):
    labels = {
        "game_id": "g",
        "clip_start_s": 1000,
        "clip_end_s": 1100,
        "ambiguous_s": [1050],
        "events": [{**vars(ev(1010)), "source": "human"}, {**vars(ev(1200)), "source": "human"}],
    }
    path = tmp_path / "labels.json"
    path.write_text(json.dumps(labels))
    truth = load_event_set(path)
    assert (truth.start_s, truth.end_s, truth.ambiguous_s) == (1000, 1100, [1050])

    # Clip times + clip_start_s; 50 s is ambiguous, 90 s a false alarm, 1200 is outside.
    r = check_accuracy([ev(11), ev(50), ev(90), ev(500)], truth)
    assert r.offset == 1000
    assert counts(r, "shot") == (1, 1, 0)
    assert r.by_type("shot").false_alarms[0].time_s == 1090
    # Detector ran on the whole video: no offset; a wider window brings 1200 back in.
    r = check_accuracy([ev(1010)], truth, offset=0, end_s=1300)
    assert counts(r, "shot") == (1, 0, 1)


def test_load_ignores_extra_keys_and_rejects_bad_files(tmp_path: Path):
    good = tmp_path / "api.json"
    good.write_text(json.dumps([{**vars(ev(1)), "created_at": "2026-12-19T10:00:00Z"}]))
    assert load_event_set(good).events[0].time_s == 1
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"time_s": 1}]))
    with pytest.raises(ValueError, match="event 0"):
        load_event_set(bad)
    bad.write_text(json.dumps({"shots": []}))
    with pytest.raises(ValueError, match="expected a list"):
        load_event_set(bad)


def test_example_labels_load_as_truth():
    for path in EXAMPLES.glob("*.json"):
        truth = load_event_set(path)
        r = check_accuracy(EventSet([]), truth)
        assert r.by_type(ATTEMPTS).fn == sum(e.type in ("shot", "goal") for e in truth.events)


def test_report_text_and_json():
    r = check_accuracy(load_event_set(PRED), load_event_set(TAGS))
    text = format_report(r)
    assert "counterattack" in text and "(detector emits none)" in text
    assert "miss   05:00.0" in text  # the away shot at 300 s
    assert "false  05:50.0" in text
    d = report_to_dict(r)
    shot = next(t for t in d["types"] if t["type"] == "shot")
    assert shot["precision"] == 0.25 and len(shot["false_alarms"]) == 3


def test_cli_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    out = tmp_path / "report.json"
    assert main(["check", str(PRED), str(TAGS), "--tolerance", "5", "--json", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "tolerance 5 s" in printed and "exclusion" in printed
    d = json.loads(out.read_text())
    assert next(t for t in d["types"] if t["type"] == "exclusion")["true_positives"] == 1
