"""ID swaps when swimmers cross: synthetic benchmark, proxy counts, appearance."""

import json

import numpy as np
import pytest

from cliptread_ml.swapcheck import check
from cliptread_ml.swapcheck import main as swapcheck_main
from cliptread_ml.swapsim import Score, benchmark, make_scene, players_json, score_tracks
from cliptread_ml.swimmers import Box
from cliptread_ml.tracking import Track, Tracker, TrackParams, appearance

# Measured before the hungarian matcher existed (greedy tracker, 50 scenes, seeds 0-49,
# with stitching): 158 swaps lasting 5+ boxes, 567 blips, 608 MOT ID switches,
# 232 fragments, 480 tracks for 400 swimmers. `python -m cliptread_ml.swapsim` prints
# the current table.


@pytest.fixture(scope="module")
def scores() -> dict[str, Score]:
    seeds = range(12)
    cache = {s: make_scene(s) for s in seeds}
    return {
        "greedy": benchmark(TrackParams(matcher="greedy"), seeds, scenes=cache.__getitem__),
        "hungarian": benchmark(
            TrackParams(matcher="hungarian"), seeds, appearance=False, scenes=cache.__getitem__
        ),
        "appearance": benchmark(TrackParams(matcher="hungarian"), seeds, scenes=cache.__getitem__),
    }


def test_hungarian_matcher_swaps_far_less_than_greedy(scores):
    old, new = scores["greedy"], scores["hungarian"]
    assert old.swaps >= 20  # the benchmark is hard enough to show swaps at all
    assert new.swaps * 3 <= old.swaps
    assert new.fragments < old.fragments
    assert new.id_switches < old.id_switches


def test_appearance_cue_helps_on_top(scores):
    assert scores["appearance"].swaps <= scores["hungarian"].swaps
    assert scores["appearance"].id_switches < scores["hungarian"].id_switches


def test_score_counts_lasting_swaps_blips_and_fragments():
    boxes = [Box(i, 0, i + 10, 10, 0.9) for i in range(12)]
    truth = {id(b): (0 if i < 6 or i == 8 else 1) for i, b in enumerate(boxes)}
    # one track: swimmer 0 for 6 boxes, then 1 with a one-box visit back to 0
    t = Track(1, boxes[0].as_array(), 0.9, observations=list(enumerate(boxes)))
    s = score_tracks([t], truth, min_run=3)
    assert (s.swaps, s.blips, s.tracks, s.swimmers) == (1, 3, 1, 2)
    # clean tracks, but swimmer 0 broke into two pieces
    truth = {id(b): (0 if i < 6 else 1) for i, b in enumerate(boxes)}
    pieces = [
        Track(k + 1, boxes[i].as_array(), 0.9, observations=list(enumerate(boxes[i:j], i)))
        for k, (i, j) in enumerate([(0, 3), (3, 6), (6, 12)])
    ]
    s = score_tracks(pieces, truth, min_run=3)
    assert (s.swaps, s.fragments, s.id_switches) == (0, 1, 1)


def head_on(tracker: Tracker, hide: range) -> list[Track]:
    """Two swimmers swim towards each other along one line and pass; during `hide`
    only one box is seen, around both."""
    for f in range(16):
        a, b = 100 + 12 * f, 380 - 12 * f
        if f in hide:
            boxes = [Box(min(a, b), 100, max(a, b) + 30, 130, 0.6)]
        else:
            boxes = [Box(a, 100, a + 30, 130, 0.9), Box(b, 100, b + 30, 130, 0.9)]
        tracker.update(f, boxes)
    return tracker.all_tracks()


def test_kalman_carries_each_swimmer_through_a_crossing():
    tracks = head_on(Tracker(TrackParams(matcher="hungarian")), range(10, 14))
    assert len(tracks) == 2
    for t in tracks:
        xs = [b.x1 for f, b in t.observations if f not in range(10, 14)]
        assert xs == sorted(xs) or xs == sorted(xs, reverse=True)  # never turns back


def test_unknown_matcher_is_refused():
    with pytest.raises(ValueError):
        TrackParams(matcher="nearest")


def test_appearance_reads_the_head_region_and_skips_water():
    water = np.full((100, 100, 3), (200, 170, 40), np.uint8)
    assert appearance(water, Box(10, 10, 60, 60, 0.9)) is None
    red, white = water.copy(), water.copy()
    red[10:30, 20:40] = (30, 30, 200)
    white[10:30, 20:40] = (250, 250, 250)
    box = Box(10, 10, 60, 60, 0.9)
    r, r2, w = appearance(red, box), appearance(red.copy(), box), appearance(white, box)
    assert r is not None and r2 is not None and w is not None
    assert float(r @ r2) == pytest.approx(1.0)
    assert float(r @ w) < 0.5
    # the lower half is ignored
    low = water.copy()
    low[45:60, 20:40] = (30, 30, 200)
    assert appearance(low, box) is None


def track_json(tid, xs, ys, votes=None, t0=0.0):
    boxes = [
        [t0 + i / 10, x, y, x + 40, y + 40, 0.9]
        for i, (x, y) in enumerate(zip(xs, ys, strict=True))
    ]
    return {"id": tid, "boxes": boxes, "box_votes": votes or [None] * len(xs)}


def crossing_pair(swap: bool) -> dict:
    """Two swimmers cross at right angles at frame 10; with `swap` the IDs exchange."""
    a = [(100 + 15 * i, 300) for i in range(21)]  # left to right
    b = [(250, 150 + 15 * i) for i in range(21)]  # top to bottom
    va, vb = ["red"] * 21, ["white"] * 21
    if swap:
        a, b = a[:11] + b[11:], b[:11] + a[11:]
        va, vb = va[:11] + vb[11:], vb[:11] + va[11:]
    return {
        "tracks": [
            track_json(1, [p[0] for p in a], [p[1] for p in a], va),
            track_json(2, [p[0] for p in b], [p[1] for p in b], vb),
        ]
    }


def test_swapcheck_flags_an_exchange_but_not_a_clean_crossing():
    clean = check(crossing_pair(swap=False))
    assert clean.crossings == 1 and clean.either_swap == 0 and clean.colour_flips == 0
    swapped = check(crossing_pair(swap=True))
    assert swapped.crossings == 1
    assert swapped.heading_swaps == 1 and swapped.colour_swaps == 1
    assert swapped.colour_flips == 2  # each track goes from one clear colour to the other


def test_swapcheck_ranks_trackers_like_the_truth():
    old = check(players_json(benchmark_tracks(TrackParams(matcher="greedy"))))
    new = check(players_json(benchmark_tracks(TrackParams(matcher="hungarian"))))
    assert new.heading_swaps + new.ended_at_crossing < old.heading_swaps + old.ended_at_crossing


def benchmark_tracks(params: TrackParams) -> list[Track]:
    from cliptread_ml.swapsim import run_scene

    out: list[Track] = []
    for seed in range(4):
        scene = make_scene(seed)
        for t in run_scene(scene, params):
            t.id = seed * 1000 + t.id  # keep scenes apart: their times overlap
            t.observations = [(f + seed * 1000, b) for f, b in t.observations]
            out.append(t)
    return out


def test_swapcheck_cli(tmp_path, capsys):
    a, b = tmp_path / "old.players.json", tmp_path / "new.players.json"
    a.write_text(json.dumps(crossing_pair(swap=True)))
    b.write_text(json.dumps(crossing_pair(swap=False)))
    out = tmp_path / "report.json"
    assert swapcheck_main([str(a), str(b), "--list", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert "old.players.json" in text and "tracks 1 and 2" in text
    rows = json.loads(out.read_text(encoding="utf-8"))
    assert [r["either_swap"] for r in rows] == [1, 0]


def head_body_jumps(params: TrackParams) -> list[Track]:
    """One swimmer heading right whose box switches between just the head (30 px)
    and the whole stretched-out body (130 px behind the head) every few frames."""
    tracker = Tracker(params)
    for f in range(20):
        head = 200 + 4 * f
        x1 = head - 100 if (f // 3) % 2 else head
        tracker.update(f, [Box(x1, 100, head + 30, 130, 0.9)])
    return tracker.all_tracks()


def test_box_switching_between_head_and_body_keeps_one_id():
    assert len(head_body_jumps(TrackParams(matcher="hungarian"))) == 1


def test_without_size_slack_the_box_jump_splits_the_swimmer():
    assert len(head_body_jumps(TrackParams(matcher="hungarian", size_slack=0.0))) > 1
