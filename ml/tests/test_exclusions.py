"""Exclusion candidates from swimmers going into a re-entry corner."""

import json

import numpy as np

from cliptread_ml.exclusions import (
    ExclusionParams,
    Homographies,
    candidates_to_events,
    corner_stays,
    exclusion_candidates,
    load_reentry,
)
from cliptread_ml.goals import GoalSetup, GoalZone
from cliptread_ml.possession import Phase
from cliptread_ml.track_players import PlayerTrack

SETUP = GoalSetup(
    [
        GoalZone("left", 0, 400, 50, 500, "home", 0.0),
        GoalZone("right", 950, 400, 1000, 500, "away", 0.0),
    ]
)
CORNERS = [[(0, 0, 100, 100)], []]  # one corner by the left goal
P = ExclusionParams()


def identity(n: int = 200, step: float = 0.5) -> Homographies:
    """A still camera: every frame already is the reference frame."""
    hs = np.tile(np.eye(3), (n, 2, 1, 1))
    return Homographies(np.arange(n) * step, hs)


def track(tid: int, path: list[tuple[float, float, float]]) -> PlayerTrack:
    """A track from (t, centre x, centre y) points, 20 px boxes."""
    boxes = [[t, x - 10, y - 10, x + 10, y + 10, 0.9] for t, x, y in path]
    return PlayerTrack(tid, "white", "away", {}, path[0][0], path[-1][0], boxes)


def swim_to_corner(tid: int = 1, start: float = 10.0, dwell: float = 6.0) -> PlayerTrack:
    path = [(start + i * 0.5, 500 - i * 40, 500 - i * 40) for i in range(11)]  # 5 s swim
    t0 = path[-1][0]
    path += [(t0 + 0.5 + i * 0.5, 60, 60) for i in range(int(dwell / 0.5))]
    return track(tid, path)


def test_swim_into_corner_and_wait_is_a_stay():
    stays = corner_stays([swim_to_corner()], CORNERS, identity(), P)
    assert len(stays) == 1
    s = stays[0]
    assert s.goal == 0 and 14 <= s.enter_s <= 16
    assert s.came_from == [500, 500]


def test_short_visit_or_someone_already_there_is_not():
    visit = swim_to_corner(dwell=1.5)
    visit.boxes.append([visit.boxes[-1][0] + 0.5, 300, 300, 320, 320, 0.9])  # swims back out
    assert corner_stays([visit], CORNERS, identity(), P) == []
    sitter = track(2, [(10 + i * 0.5, 50, 50) for i in range(40)])
    assert corner_stays([sitter], CORNERS, identity(), P) == []


def test_track_ending_in_the_corner_counts_after_a_second():
    tr = swim_to_corner(dwell=1.5)  # 1 s in the corner, then the track ends (out of the water)
    stays = corner_stays([tr], CORNERS, identity(), P)
    assert len(stays) == 1 and stays[0].ended_inside
    # The same short visit followed by swimming back out is not a stay.
    tr.boxes.append([tr.boxes[-1][0] + 0.5, 290, 290, 310, 310, 0.9])
    assert corner_stays([tr], CORNERS, identity(), P) == []


def test_candidate_team_is_the_defending_team_and_needs_play_at_that_end():
    stays = corner_stays([swim_to_corner()], CORNERS, identity(), P)
    # Left goal is defended by home, so home was a man down.
    cands = exclusion_candidates(stays, SETUP, None, P)
    assert [(c.team, c.goal) for c in cands] == [("home", 0)]
    assert cands[0].time_s < stays[0].enter_s
    # Play at the left end, staying there: man-up raises confidence.
    at_left = [Phase(0, 0.0, 60.0, "away")]
    with_play = exclusion_candidates(stays, SETUP, at_left, P)
    assert with_play[0].confidence > cands[0].confidence
    # Play at the other end: dropped.
    assert exclusion_candidates(stays, SETUP, [Phase(1, 0.0, 60.0, "home")], P) == []
    ev = candidates_to_events(with_play, "g")
    assert ev[0].type == "exclusion" and ev[0].team == "home" and "corner" in (ev[0].notes or "")


def test_two_tracks_in_one_corner_soon_after_are_one_exclusion():
    a, b = swim_to_corner(1, 10.0), swim_to_corner(2, 20.0)
    cands = exclusion_candidates(corner_stays([a, b], CORNERS, identity(), P), SETUP, None, P)
    assert len(cands) == 1 and len(cands[0].stays) == 2


def test_unmatched_frames_are_skipped():
    homs = identity()
    homs.hs[:, 0] = np.nan
    assert corner_stays([swim_to_corner()], CORNERS, homs, P) == []


def test_reentry_zones_load_and_homographies_round_trip(tmp_path):
    goals = {
        "goals": [
            {"name": "left", "box": [0, 0, 1, 1], "reentry": [[100, 90, 10, 0]]},
            {"name": "right", "box": [5, 5, 6, 6]},
        ]
    }
    path = tmp_path / "goals.json"
    path.write_text(json.dumps(goals))
    assert load_reentry(path) == [[(10, 0, 100, 90)], []]
    homs = identity(4)
    homs.save(tmp_path / "h.npz")
    back = Homographies.load(tmp_path / "h.npz")
    assert np.allclose(back.hs, homs.hs) and back.at(1.0, 0, 0.3) is not None
    assert back.at(10.0, 0, 0.3) is None
