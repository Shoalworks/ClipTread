import pytest

from cliptread_ml.ball import BallObs
from cliptread_ml.goals import GoalSetup, GoalZone
from cliptread_ml.shots import ShotParams, detect_shots, shots_to_events

W = 1920
FPS = 30
GOALS = [
    GoalZone("left", 40, 470, 120, 560, "home"),
    GoalZone("right", 1800, 470, 1880, 560, "away"),
]


def path(*legs, fps=FPS):
    """Build observations from legs of (x0, y0, x1, y1, seconds)."""
    obs, t = [], 0.0
    for x0, y0, x1, y1, secs in legs:
        n = max(1, int(round(secs * fps)))
        for k in range(n):
            f = k / n
            obs.append((t, BallObs(x0 + f * (x1 - x0), y0 + f * (y1 - y0), 10, 0.9)))
            t += 1 / fps
    return obs


def test_shot_into_goal_is_high_confidence():
    # Slow possession at 5 m from the right goal, then a 0.8 fw/s shot into it.
    obs = path(
        (1300, 600, 1400, 580, 3.0), (1400, 580, 1840, 515, 0.29), (1840, 515, 1840, 515, 2.0)
    )
    shots = detect_shots(obs, GOALS, W)
    assert len(shots) == 1
    s = shots[0]
    assert s.goal.name == "right"
    assert s.evidence["reached_goal"] and s.evidence["entered_goal_box"]
    assert s.confidence >= 0.7
    assert s.release_time == pytest.approx(3.0, abs=0.15)


def test_fast_cross_pool_pass_is_not_a_shot():
    obs = path((900, 300, 900, 300, 2.0), (900, 300, 1000, 900, 0.5), (1000, 900, 1000, 900, 2.0))
    assert detect_shots(obs, GOALS, W) == []


def test_slow_drift_toward_goal_is_not_a_shot():
    obs = path((1300, 520, 1800, 520, 5.0))  # 0.05 fw/s
    assert detect_shots(obs, GOALS, W) == []


def test_goalie_outlet_toward_far_goal_is_out_of_range():
    # Fast throw from near the left goal toward the right half: aligned with the
    # right goal but released far outside shooting range.
    obs = path((200, 515, 200, 515, 2.0), (200, 515, 1000, 515, 0.6), (1000, 515, 1000, 515, 2.0))
    assert detect_shots(obs, GOALS, W) == []


def test_blocked_shot_is_low_confidence():
    obs = path(
        (1300, 600, 1300, 600, 2.0), (1300, 600, 1450, 570, 0.1), (1450, 570, 1440, 590, 2.0)
    )
    shots = detect_shots(obs, GOALS, W)
    assert len(shots) == 1
    assert not shots[0].evidence["reached_goal"]
    assert shots[0].confidence < 0.5


def test_ball_lost_in_splash_near_goal_counts():
    obs = path((1300, 600, 1300, 600, 2.0), (1300, 600, 1720, 530, 0.25))
    obs += [(obs[-1][0] + (k + 1) / FPS, None) for k in range(60)]
    shots = detect_shots(obs, GOALS, W)
    assert len(shots) == 1
    assert shots[0].evidence["lost_near_goal"]
    assert 0.5 <= shots[0].confidence < 0.9


def test_save_in_front_of_goal_counts():
    # Shot stopped by the goalie about 1.5 m out: the ball stays in sight and stops there.
    obs = path(
        (1300, 600, 1300, 600, 2.0), (1300, 600, 1720, 530, 0.25), (1720, 530, 1715, 535, 2.0)
    )
    shots = detect_shots(obs, GOALS, W)
    assert len(shots) == 1
    ev = shots[0].evidence
    assert not ev["reached_goal"] and ev["stopped_near_goal"]
    assert 0.5 <= shots[0].confidence < 0.9


def test_pass_to_player_at_two_metres_stays_low():
    # Same throw, but caught by a teammate well in front of the goal.
    obs = path(
        (1300, 600, 1300, 600, 2.0), (1300, 600, 1610, 540, 0.3), (1610, 540, 1605, 545, 2.0)
    )
    shots = detect_shots(obs, GOALS, W)
    assert len(shots) == 1
    assert not shots[0].evidence["stopped_near_goal"]
    assert shots[0].confidence < 0.5


def test_ball_lost_mid_flight_near_goal_counts_even_if_seen_again():
    # Splash at the goalie hides the ball for half a second, then it is seen again, stopped.
    obs = path((1300, 600, 1300, 600, 2.0), (1300, 600, 1720, 530, 0.25))
    t = obs[-1][0]
    obs += [(t + (k + 1) / FPS, None) for k in range(15)]
    t = obs[-1][0]
    obs += [(t + (k + 1) / FPS, BallObs(1730, 540, 10, 0.9)) for k in range(45)]
    shots = detect_shots(obs, GOALS, W)
    assert len(shots) == 1
    assert shots[0].evidence["lost_near_goal"]
    assert shots[0].confidence >= 0.5


def test_detector_glitch_is_ignored():
    obs = path((1300, 600, 1300, 600, 4.0))
    # One-frame false detection on a yellow cap next to the goal.
    t, _ = obs[60]
    obs[60] = (t, BallObs(1790, 520, 10, 0.8))
    assert detect_shots(obs, GOALS, W) == []


def test_two_shots_in_one_game():
    obs = path(
        (1300, 600, 1300, 600, 3.0),
        (1300, 600, 1840, 515, 0.35),
        (1840, 515, 1840, 515, 1.0),
        (900, 515, 900, 515, 5.0),  # restart (ball jumps: filtered as glitch, then settles)
        (900, 515, 600, 515, 5.0),
        (600, 515, 80, 515, 0.35),
        (80, 515, 80, 515, 2.0),
    )
    shots = detect_shots(obs, GOALS, W)
    assert [s.goal.name for s in shots] == ["right", "left"]


def test_rebound_within_cooldown_is_merged():
    obs = path(
        (1300, 600, 1300, 600, 2.0),
        (1300, 600, 1840, 515, 0.35),
        (1840, 515, 1700, 560, 0.3),  # bounces off the post toward the field
        (1700, 560, 1840, 515, 0.2),
        (1840, 515, 1840, 515, 2.0),
    )
    assert len(detect_shots(obs, GOALS, W)) == 1


def test_thresholds_are_configurable():
    obs = path(
        (1300, 600, 1300, 600, 2.0), (1300, 600, 1840, 515, 0.35), (1840, 515, 1840, 515, 2.0)
    )
    assert detect_shots(obs, GOALS, W, ShotParams(shot_speed=5.0)) == []


def test_events_match_schema_and_team_switches_at_half():
    shot = path(
        (1300, 600, 1300, 600, 2.0), (1300, 600, 1840, 515, 0.35), (1840, 515, 1840, 515, 1)
    )
    shots = detect_shots(shot, GOALS, W)
    setup = GoalSetup(GOALS, switch_ends_at_s=100.0)
    (e,) = shots_to_events(shots, "g1", setup)
    assert (e.type, e.game_id, e.source, e.cap_number) == ("shot", "g1", "model", None)
    assert e.team == "home"  # right goal is defended by away, so home is shooting
    assert e.time_s == shots[0].release_time and 0 <= e.confidence <= 1
    assert "reached goal" in e.notes

    later = [(t + 200.0, o) for t, o in shot]
    (e2,) = shots_to_events(detect_shots(later, GOALS, W), "g1", setup)
    assert e2.team == "away"
