"""Possession phases from goal visibility, and the turnovers and counterattacks they imply."""

from cliptread_ml.events import Event
from cliptread_ml.goals import GoalSetup, GoalZone
from cliptread_ml.possession import (
    PossessionParams,
    ViewSample,
    changes_to_events,
    end_of_play,
    find_phases,
    load_views,
    possession_changes,
    save_views,
)

SETUP = GoalSetup(
    [
        GoalZone("left", 0, 0, 10, 10, "home", 0.0),  # home defends left, so home attacks right
        GoalZone("right", 0, 0, 10, 10, "away", 0.0),
    ]
)
P = PossessionParams()
LEFT, RIGHT, MID, NONE = (0.4, None), (None, 0.6), (-0.8, 1.8), (None, None)


def timeline(*parts: tuple[tuple, float]) -> list[ViewSample]:
    """Samples every 0.5 s: each part is (goal_x for both goals, seconds)."""
    out, t = [], 0.0
    for xs, secs in parts:
        for _ in range(int(secs / 0.5)):
            out.append(ViewSample(t, xs))
            t += 0.5
    return out


def shot(t: float, team: str, kind: str = "shot") -> Event:
    return Event(f"s{t}", "g", kind, t, team, source="human")


def test_end_of_play_picks_the_goal_in_view():
    assert end_of_play(ViewSample(0, LEFT), P) == 0
    assert end_of_play(ViewSample(0, RIGHT), P) == 1
    assert end_of_play(ViewSample(0, MID), P) is None  # both off-frame: mid pool
    assert end_of_play(ViewSample(0, NONE), P) is None
    assert end_of_play(ViewSample(0, (0.1, 0.5)), P) == 1  # both in, right one centred
    assert end_of_play(ViewSample(0, (0.4, 0.6)), P) is None  # both in, too close to call


def test_phases_bridge_a_glance_away_and_drop_short_stays():
    s = timeline((LEFT, 20), (NONE, 2), (LEFT, 10), (MID, 3), (RIGHT, 2), (MID, 3), (RIGHT, 20))
    ph = find_phases(s, SETUP, P)
    assert [p.goal for p in ph] == [0, 1]
    assert ph[0].team == "away"  # attacking the left goal, which home defends
    assert ph[0].duration_s > 30


def test_change_without_shot_is_a_turnover_by_the_team_that_lost_it():
    s = timeline((LEFT, 20), (MID, 4), (RIGHT, 20))
    changes = possession_changes(find_phases(s, SETUP, P), [], P)
    assert len(changes) == 1
    c = changes[0]
    assert (c.kind, c.from_team, c.to_team) == ("turnover", "away", "home")
    assert 17 < c.time_s < 20
    ev = changes_to_events(changes, "g")
    assert [(e.type, e.team) for e in ev] == [("turnover", "away")]
    assert ev[0].source == "model" and ev[0].confidence and ev[0].confidence > 0.5


def test_shot_or_goal_before_the_switch_explains_it():
    s = timeline((LEFT, 20), (MID, 4), (RIGHT, 20))
    ph = find_phases(s, SETUP, P)
    assert possession_changes(ph, [shot(17.0, "away")], P)[0].kind == "shot"
    assert possession_changes(ph, [shot(16.0, "away", "goal")], P)[0].kind == "goal"
    # A shot by the other team doesn't explain it.
    assert possession_changes(ph, [shot(17.0, "home")], P)[0].kind == "turnover"


def test_quick_shot_after_the_switch_is_a_counterattack():
    s = timeline((LEFT, 20), (MID, 3), (RIGHT, 20))
    ph = find_phases(s, SETUP, P)
    changes = possession_changes(ph, [shot(26.0, "home")], P)
    assert changes[0].counterattack
    ev = changes_to_events(changes, "g")
    assert [(e.type, e.team) for e in ev] == [("turnover", "away"), ("counterattack", "home")]
    # After a goal there is a restart, not a counterattack.
    changes = possession_changes(ph, [shot(18.0, "away", "goal"), shot(26.0, "home")], P)
    assert not changes[0].counterattack


def test_long_gap_is_a_break_with_no_event():
    s = timeline((LEFT, 20), (NONE, 60), (RIGHT, 20))
    changes = possession_changes(find_phases(s, SETUP, P), [], P)
    assert [c.kind for c in changes] == ["break"]
    assert changes_to_events(changes, "g") == []


def test_teams_swap_after_half_time():
    setup = GoalSetup(SETUP.goals, switch_ends_at_s=100.0)
    s = timeline((LEFT, 20), (NONE, 100), (LEFT, 20))
    ph = find_phases(s, setup, P)
    assert [p.team for p in ph] == ["away", "home"]


def test_views_csv_round_trip(tmp_path):
    s = timeline((LEFT, 1), (MID, 1))
    path = tmp_path / "v.csv"
    save_views(s, path, ["left", "right"])
    assert load_views(path) == s


def test_views_from_homographies_project_each_goal_centre():
    import numpy as np

    from cliptread_ml.possession import views_from_homographies

    setup = GoalSetup(
        [
            GoalZone("left", 90, 0, 110, 10, "home", 0.0),
            GoalZone("right", 890, 0, 910, 10, "away", 0.0),
        ]
    )
    times = np.arange(0, 2, 0.1)
    homs = np.tile(np.eye(3), (len(times), 2, 1, 1))
    homs[:, 0, 0, 2] = -50.0  # frame -> reference shifts x by -50, so the goal sits 50 px right
    homs[5:, 1] = np.nan  # right goal not matched after 0.5 s
    v = views_from_homographies(times, homs, setup, 1000, every_s=0.5)
    assert [s.time_s for s in v] == [0.0, 0.5, 1.0, 1.5]
    assert v[0].goal_x == (0.15, 0.9)
    assert v[1].goal_x == (0.15, None)
