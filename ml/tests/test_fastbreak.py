"""Fast breaks: an attacker with open water over every field defender after a change."""

import numpy as np

from cliptread_ml.exclusions import Homographies
from cliptread_ml.fastbreak import (
    FastBreakParams,
    fast_breaks_to_events,
    find_fast_breaks,
    metres_per_px,
)
from cliptread_ml.goals import GoalSetup, GoalZone
from cliptread_ml.possession import Phase
from cliptread_ml.track_players import PlayerTrack

# Goal boxes 30 x 40 px: diagonal 50 px is the 3 m mouth, so 1 m = 50 / 3 px.
SETUP = GoalSetup(
    [
        GoalZone("left", 0, 300, 30, 340, "home", 0.0),
        GoalZone("right", 970, 300, 1000, 340, "away", 0.0),
    ]
)
M = 50 / 3  # pixels per metre
TEAMS = {"red": "home", "white": "away"}
# Away attacks the left goal (home defends it) until 10 s, then home attacks the right goal.
PHASES = [Phase(0, 0.0, 10.0, "away"), Phase(1, 12.0, 30.0, "home")]
P = FastBreakParams()


def still_camera(n: int = 400) -> Homographies:
    return Homographies(np.arange(n) * 0.1, np.tile(np.eye(3), (n, 2, 1, 1)))


def track(tid: int, colour: str, x_of_t, t0: float = 8.0, t1: float = 20.0, role=None):
    """A swimmer on the goals' line (y = 320) at x_of_t(t), sampled at 10 fps."""
    boxes = []
    for t in np.arange(t0, t1, 0.1):
        x = x_of_t(t)
        boxes.append([round(float(t), 3), x - 10, 310, x + 10, 330, 0.9])
    tr = PlayerTrack(tid, colour, TEAMS[colour], {}, boxes[0][0], boxes[-1][0], boxes)
    tr.box_votes = [colour] * len(boxes)
    tr.role = role
    return tr


def goal_x_minus(m: float) -> float:
    """x of a swimmer `m` metres in front of the right goal's centre."""
    return 985 - m * M


def test_scale_from_goal_mouth():
    assert abs(metres_per_px(SETUP, 0) * 50 - 3.0) < 1e-9


def test_attacker_clear_of_every_field_defender_is_a_fast_break():
    # Seen for 6 s (a shot or the camera ends it), so the lead lasts under max_open_s.
    breaker = track(1, "red", lambda t: goal_x_minus(max(4.0, 20 - 2 * (t - 8))), t1=14.0)
    chasers = [
        track(2 + i, "white", lambda t, i=i: goal_x_minus(max(8.0, 24 + i - 2 * (t - 8))))
        for i in range(4)
    ]
    goalie = track(9, "white", lambda t: goal_x_minus(0.5), role="goalie")
    found = find_fast_breaks(PHASES, [breaker, *chasers, goalie], TEAMS, SETUP, still_camera(), P)
    assert len(found) == 1
    fb = found[0]
    assert (fb.team, fb.track_id, fb.goal) == ("home", 1, 1)
    assert fb.lead_m >= 4.0 and fb.defenders_seen == 4
    ev = fast_breaks_to_events(found, "g")
    assert ev[0].type == "fast_break" and ev[0].team == "home"


def test_a_defender_level_or_ahead_means_no_open_water():
    breaker = track(1, "red", lambda t: goal_x_minus(10.0))
    level = track(2, "white", lambda t: goal_x_minus(11.0))  # only 1 m behind: a race
    far = track(3, "white", lambda t: goal_x_minus(20.0))
    assert find_fast_breaks(PHASES, [breaker, level, far], TEAMS, SETUP, still_camera(), P) == []


def test_red_capped_goalie_in_the_mouth_is_not_an_attacker():
    # The defending goalie's cap reads red (the attacking colour) and has no goalie role.
    goalie = track(1, "red", lambda t: goal_x_minus(0.5))
    defenders = [track(2 + i, "white", lambda t, i=i: goal_x_minus(10.0 + i)) for i in range(3)]
    assert find_fast_breaks(PHASES, [goalie, *defenders], TEAMS, SETUP, still_camera(), P) == []


def test_goalie_and_defender_in_the_mouth_are_not_counted():
    breaker = track(1, "red", lambda t: goal_x_minus(6.0), t1=14.0)
    in_mouth = track(2, "white", lambda t: goal_x_minus(1.0))  # no role, but at the goal
    behind = [track(3 + i, "white", lambda t, i=i: goal_x_minus(10.0 + i)) for i in range(4)]
    found = find_fast_breaks(PHASES, [breaker, in_mouth, *behind], TEAMS, SETUP, still_camera(), P)
    assert len(found) == 1 and found[0].track_id == 1


def test_too_few_defenders_in_view_or_too_short_is_not_called():
    breaker = track(1, "red", lambda t: goal_x_minus(5.0))
    one = track(2, "white", lambda t: goal_x_minus(15.0))
    assert find_fast_breaks(PHASES, [breaker, one], TEAMS, SETUP, still_camera(), P) == []
    brief = track(1, "red", lambda t: goal_x_minus(5.0), t0=9.0, t1=9.5)
    two = [track(2 + i, "white", lambda t, i=i: goal_x_minus(15.0 + i)) for i in range(2)]
    assert find_fast_breaks(PHASES, [brief, *two], TEAMS, SETUP, still_camera(), P) == []


def test_unmatched_frames_are_skipped():
    homs = still_camera()
    homs.hs[:, 1] = np.nan
    breaker = track(1, "red", lambda t: goal_x_minus(5.0))
    two = [track(2 + i, "white", lambda t, i=i: goal_x_minus(15.0 + i)) for i in range(2)]
    assert find_fast_breaks(PHASES, [breaker, *two], TEAMS, SETUP, homs, P) == []


def test_too_few_defenders_or_too_long_a_lead_is_not_a_fast_break():
    # Only 2 defenders in shot: the rest of the defence is likely out of frame.
    breaker = track(1, "red", lambda t: goal_x_minus(6.0))
    two = [track(2 + i, "white", lambda t, i=i: goal_x_minus(12.0 + i)) for i in range(2)]
    assert find_fast_breaks(PHASES, [breaker, *two], TEAMS, SETUP, still_camera(), P) == []
    # 4 defenders, but the "lead" holds for the whole 11 s window: set play, not a break.
    four = [track(2 + i, "white", lambda t, i=i: goal_x_minus(12.0 + i)) for i in range(4)]
    assert find_fast_breaks(PHASES, [breaker, *four], TEAMS, SETUP, still_camera(), P) == []
    assert find_fast_breaks(
        PHASES, [breaker, *four], TEAMS, SETUP, still_camera(), FastBreakParams(max_open_s=30)
    )


def test_only_a_break_that_ends_in_a_shot_counts():
    from cliptread_ml.events import Event

    breaker = track(1, "red", lambda t: goal_x_minus(max(4.0, 20 - 2 * (t - 8))), t1=14.0)
    chasers = [
        track(2 + i, "white", lambda t, i=i: goal_x_minus(max(8.0, 24 + i - 2 * (t - 8))))
        for i in range(4)
    ]
    tracks = [breaker, *chasers]
    found = find_fast_breaks(PHASES, tracks, TEAMS, SETUP, still_camera(), P)
    assert len(found) == 1
    end = found[0].time_s + found[0].open_s

    def shot(t: float, team: str) -> Event:
        return Event(id=f"s{t}", game_id="g", type="shot", time_s=t, team=team)

    def run(shots: list[Event]) -> list:
        return find_fast_breaks(PHASES, tracks, TEAMS, SETUP, still_camera(), P, shots=shots)

    assert run([]) == []
    assert run([shot(end + 2, "away")]) == []  # the other team's shot
    assert run([shot(end + P.shot_within_s + 1, "home")]) == []  # too late
    hit = run([shot(end + 2, "home")])
    assert len(hit) == 1 and hit[0].evidence["shot_id"] == f"s{end + 2}"
