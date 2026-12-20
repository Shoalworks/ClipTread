"""Rule-based shot candidates from a ball track.

A shot, as the rules see it:

1. the ball suddenly moves fast (a speed spike),
2. in the direction of one of the goals,
3. released from within shooting range of that goal, and
4. it reaches the goal area soon after, disappears close to it (into the
   net, or lost in splash at the goalie), or its flight ends just in front of
   it (saved or blocked at the goal).

Spikes that pass 1 to 3 but end farther out are kept as low confidence
candidates, since passes and shots blocked by field players look like that.

Distances and speeds are measured in frame widths (fw) so thresholds do not
depend on resolution. With a side-on camera that covers the full 25 to 30 m
pool, 1 fw is roughly the pool length, so a 15 to 25 m/s shot is about 0.5 to
1 fw/s and a hard pass is about 0.3 to 0.4 fw/s. Every default below is a
guess to be tuned on real game film.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .ball import BallObs
from .events import Event
from .goals import GoalSetup, GoalZone


@dataclass
class ShotParams:
    shot_speed: float = 0.45  # fw/s needed at the peak
    release_speed_ratio: float = 0.5  # release = where speed first rose above this x shot_speed
    min_alignment: float = 0.8  # cos(angle) between release->peak and release->goal centre
    max_shot_distance: float = 0.45  # fw from goal at release
    arrival_horizon: float = 1.5  # s after release to look for the ball at the goal
    near_goal: float = 0.03  # fw from the goal box counts as "at the goal"
    lost_near_goal: float = 0.12  # fw: track vanishing this close to goal counts as arrival
    stop_near_goal: float = 0.07  # fw: flight ending (ball slows) this close = saved or blocked
    leave_dist: float = 0.05  # fw: farther than this soon after arriving = passed by, not arrived
    leave_window: float = 0.5  # s after arrival to check for leaving
    flight_slack: float = 0.1  # s: arrival must come before the ball slows down, plus this
    max_gap: float = 0.2  # s of missing detections to interpolate across
    max_speed: float = 3.0  # fw/s; faster implied motion is a detector glitch
    cooldown: float = 2.0  # s; candidates closer than this are merged
    pre_roll: float = 1.0  # s of context before release in the event window
    post_roll: float = 1.0  # s after arrival
    # After a goal the person filming swings to mid-pool for the restart. So `restart_delay`
    # s after release, a picture centre this far (fw, in the goal's reference frame) from the
    # attacked goal says "goal". Set on game A and St. Rita, then 12/12 on an unseen game.
    restart_delay: float = 10.0
    restart_band: tuple[float, float] = (0.60, 0.70)


@dataclass
class ShotCandidate:
    """A proposed shot, before it is turned into a schema event."""

    release_time: float  # s; this becomes the event's time_s
    goal: GoalZone
    confidence: float
    window: tuple[float, float]  # s; clip range for the review page
    evidence: dict[str, Any]


@dataclass
class _Track:
    t: np.ndarray
    x: np.ndarray  # pixels, NaN where missing after cleaning
    y: np.ndarray
    observed: np.ndarray  # bool: a real detection (not interpolated)
    vx: np.ndarray  # fw/s
    vy: np.ndarray
    speed: np.ndarray


def _build_track(obs: Sequence[tuple[float, BallObs | None]], width: int, p: ShotParams) -> _Track:
    t = np.array([o[0] for o in obs], dtype=float)
    x = np.array([o[1].x if o[1] else np.nan for o in obs], dtype=float)
    y = np.array([o[1].y if o[1] else np.nan for o in obs], dtype=float)

    # Drop detections that imply impossible motion from the previous good one.
    last = None
    for i in range(len(t)):
        if np.isnan(x[i]):
            continue
        if last is not None:
            dt = t[i] - t[last]
            d = np.hypot(x[i] - x[last], y[i] - y[last]) / width
            if dt > 0 and d / dt > p.max_speed:
                x[i] = y[i] = np.nan
                continue
        last = i
    observed = ~np.isnan(x)

    # Interpolate short gaps only; long gaps stay missing.
    good = np.flatnonzero(observed)
    for a, b in zip(good[:-1], good[1:], strict=True):
        if b - a > 1 and t[b] - t[a] <= p.max_gap:
            f = (t[a + 1 : b] - t[a]) / (t[b] - t[a])
            x[a + 1 : b] = x[a] + f * (x[b] - x[a])
            y[a + 1 : b] = y[a] + f * (y[b] - y[a])

    # Light smoothing (3-point centred mean, only where all three are present).
    xs, ys = x.copy(), y.copy()
    for i in range(1, len(t) - 1):
        win = slice(i - 1, i + 2)
        if not np.isnan(x[win]).any():
            xs[i], ys[i] = x[win].mean(), y[win].mean()

    vx = np.full_like(t, np.nan)
    vy = np.full_like(t, np.nan)
    for i in range(1, len(t) - 1):
        if np.isnan(xs[i - 1]) or np.isnan(xs[i + 1]):
            continue
        dt = t[i + 1] - t[i - 1]
        vx[i] = (xs[i + 1] - xs[i - 1]) / width / dt
        vy[i] = (ys[i + 1] - ys[i - 1]) / width / dt
    speed = np.hypot(vx, vy)
    return _Track(t, xs, ys, observed, vx, vy, speed)


def _runs(mask: np.ndarray) -> Iterable[tuple[int, int]]:
    """Yield [start, end) index ranges where mask is True."""
    i, n = 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            yield i, j
            i = j
        else:
            i += 1


def detect_shots(
    obs: Sequence[tuple[float, BallObs | None]],
    goals: Sequence[GoalZone],
    frame_width: int,
    params: ShotParams | None = None,
) -> list[ShotCandidate]:
    """Turn per-frame ball observations into proposed shots."""
    p = params or ShotParams()
    if len(obs) < 3:
        return []
    tr = _build_track(obs, frame_width, p)
    fast = np.nan_to_num(tr.speed) >= p.shot_speed

    candidates: list[ShotCandidate] = []
    for a, b in _runs(fast):
        peak = a + int(np.nanargmax(tr.speed[a:b]))

        # Walk back to the release point.
        rel = a
        while rel > 0 and np.nan_to_num(tr.speed[rel - 1]) >= p.release_speed_ratio * p.shot_speed:
            rel -= 1

        # Shot direction: where the ball went between release and peak. The velocity at
        # the peak alone misleads, since the peak often comes as the ball reaches the goal,
        # where the direction to the box centre swings sideways.
        ox, oy = tr.x[rel], tr.y[rel]
        mx, my = tr.x[peak] - ox, tr.y[peak] - oy
        m = np.hypot(mx, my)
        if not m > 0:
            continue
        ux, uy = mx / m, my / m

        # Which goal is it heading for?
        best_goal, best_align = None, -1.0
        for g in goals:
            gx, gy = g.center
            dx, dy = gx - ox, gy - oy
            n = np.hypot(dx, dy)
            if n == 0:
                continue
            align = (ux * dx + uy * dy) / n
            if align > best_align:
                best_goal, best_align = g, align
        if best_goal is None or best_align < p.min_alignment:
            continue

        rel_dist = best_goal.distance(tr.x[rel], tr.y[rel]) / frame_width
        if np.isnan(rel_dist) or rel_dist > p.max_shot_distance:
            continue

        # Look ahead: does the ball reach (or vanish at) the goal?
        t_rel = tr.t[rel]
        # Only this flight counts: stop looking once the ball slows down, so a pass to a
        # player at the goal followed by their shot is not one "shot that arrived".
        t_end = t_rel + p.arrival_horizon
        slow = np.flatnonzero(
            (np.arange(len(tr.t)) > peak)
            & np.isfinite(tr.speed)
            & (tr.speed < p.release_speed_ratio * p.shot_speed)
        )
        if len(slow):
            t_end = min(t_end, tr.t[slow[0]] + p.flight_slack)
        horizon = np.flatnonzero((tr.t >= t_rel) & (tr.t <= t_end))
        min_dist, arrive_i, in_box = np.inf, None, False
        last_seen_dist, vanished = None, False
        for i in horizon:
            if np.isnan(tr.x[i]):
                # The ball dropped out of sight during the flight (splash, a goalie's hands,
                # into the net). Where it was last seen before that decides whether it counts.
                vanished = vanished or i > rel
                continue
            d = best_goal.distance(tr.x[i], tr.y[i]) / frame_width
            if tr.observed[i] and not vanished:
                last_seen_dist = d
            if d < min_dist:
                min_dist = d
                arrive_i = i
            if best_goal.contains(tr.x[i], tr.y[i]):
                in_box = True
        reached = min_dist <= p.near_goal
        # A ball that skims past the box and carries on (a pass across the goal mouth)
        # did not arrive: a shot ends at the goal, caught, in the net or blocked there.
        passed_by = False
        if reached and arrive_i is not None:
            t_a = tr.t[arrive_i]
            after = np.flatnonzero((tr.t > t_a) & (tr.t <= t_a + p.leave_window) & tr.observed)
            if any(
                best_goal.distance(tr.x[i], tr.y[i]) / frame_width > p.leave_dist for i in after
            ):
                reached, passed_by = False, True
        lost_near = (
            not reached
            and vanished
            and last_seen_dist is not None
            and last_seen_dist <= p.lost_near_goal
        )
        # A save or a block at the goal: the flight ends, still in sight, just in front of
        # the goal. A pass to a player at the goal ends farther out (the 2 m line or wider).
        stop_dist = None
        if len(slow) and tr.t[slow[0]] <= t_rel + p.arrival_horizon:
            j = slow[0]
            stop_dist = best_goal.distance(tr.x[j], tr.y[j]) / frame_width
        stopped_near = (
            not reached
            and not lost_near
            and not passed_by
            and not vanished
            and stop_dist is not None
            and stop_dist <= p.stop_near_goal
        )

        peak_speed = float(tr.speed[peak])
        speed_term = min((peak_speed / p.shot_speed - 1.0) / 1.0, 1.0)  # 0 at threshold, 1 at 2x
        align_term = (best_align - p.min_alignment) / (1.0 - p.min_alignment)
        arrival_term = 1.0 if reached else 0.6 if (lost_near or stopped_near) else 0.0
        conf = 0.2 + 0.2 * speed_term + 0.15 * align_term + 0.45 * arrival_term
        conf = float(np.clip(conf, 0.0, 1.0))

        t_arrive = (
            tr.t[arrive_i]
            if (reached or lost_near or stopped_near) and arrive_i is not None
            else tr.t[horizon[-1]]
        )
        candidates.append(
            ShotCandidate(
                release_time=round(float(t_rel), 3),
                goal=best_goal,
                confidence=round(conf, 3),
                window=(
                    round(max(0.0, t_rel - p.pre_roll), 3),
                    round(float(t_arrive) + p.post_roll, 3),
                ),
                evidence={
                    "release_xy": [round(float(tr.x[rel]), 1), round(float(tr.y[rel]), 1)],
                    "release_distance_fw": round(float(rel_dist), 3),
                    "peak_speed_fw_s": round(peak_speed, 3),
                    "alignment": round(float(best_align), 3),
                    "reached_goal": bool(reached),
                    "lost_near_goal": bool(lost_near),
                    "stopped_near_goal": bool(stopped_near),
                    "stop_distance_fw": None if stop_dist is None else round(float(stop_dist), 3),
                    "passed_by": bool(passed_by),
                    "entered_goal_box": bool(in_box),
                    "closest_to_goal_fw": None if np.isinf(min_dist) else round(float(min_dist), 3),
                },
            )
        )

    return _merge(candidates, p.cooldown)


def camera_offset(
    rows: Sequence[tuple[float, BallObs | None, Sequence[np.ndarray | None]]],
    goal_index: int,
    goal: GoalZone,
    t: float,
    frame_size: tuple[int, int],
    max_dt: float = 0.5,
) -> float | None:
    """How far along the pool the picture centre is from the goal at time t, in frame widths.

    Measured in that goal's reference frame (where its box was drawn), so it is
    "where is the camera pointing", not where the goal sits on screen: the
    horizontal distance from the box's pool-side edge (right edge of a goal on
    the left of its reference frame, left edge of one on the right) to the
    picture centre, positive towards mid-pool. Uses the first frame at or after
    t (within `max_dt`). None if that frame didn't match the goal's reference
    (goal out of view, close-up).
    """
    row = next((r for r in rows if t <= r[0] <= t + max_dt), None)
    if row is None or row[2][goal_index] is None:
        return None
    w, ht = frame_size
    q = row[2][goal_index] @ np.array([w / 2, ht / 2, 1.0])
    px = q[0] / q[2]
    d = px - goal.x2 if goal.center[0] < w / 2 else goal.x1 - px
    return float(d / w)


def detect_shots_panning(
    rows: Sequence[tuple[float, BallObs | None, Sequence[np.ndarray | None]]],
    goals: Sequence[GoalZone],
    frame_width: int,
    params: ShotParams | None = None,
    frame_height: int | None = None,
) -> list[ShotCandidate]:
    """Shots from a panning camera, one goal at a time in that goal's reference frame.

    Each row is (time, ball, [frame -> reference homography for each goal]), as
    `camera.scan_registered` yields them. The ball is mapped into the frame
    where the goal box was drawn, so the box is fixed and the measured speed
    excludes camera pan and zoom. Frames that don't match the reference
    count as "ball not seen".
    """
    p = params or ShotParams()
    found: list[ShotCandidate] = []
    for gi, goal in enumerate(goals):
        obs: list[tuple[float, BallObs | None]] = []
        for t, ball, hs in rows:
            h = hs[gi]
            if ball is None or h is None:
                obs.append((t, None))
                continue
            q = h @ np.array([ball.x, ball.y, 1.0])
            obs.append(
                (t, BallObs(float(q[0] / q[2]), float(q[1] / q[2]), ball.radius, ball.score))
            )
        found += detect_shots(obs, [goal], frame_width, p)
    shots = _merge(found, p.cooldown)
    size = (frame_width, frame_height or round(frame_width * 9 / 16))
    lo, hi = p.restart_band
    for s in shots:
        gi = next(i for i, g in enumerate(goals) if g is s.goal)
        off = camera_offset(rows, gi, s.goal, s.release_time + p.restart_delay, size)
        s.evidence["camera_offset_fw"] = None if off is None else round(off, 3)
        s.evidence["camera_says_goal"] = None if off is None else lo <= off <= hi
    return shots


def _merge(cands: list[ShotCandidate], cooldown: float) -> list[ShotCandidate]:
    """Keep the most confident candidate within each cooldown window."""
    out: list[ShotCandidate] = []
    for e in sorted(cands, key=lambda e: e.release_time):
        if out and e.release_time - out[-1].release_time < cooldown:
            if e.confidence > out[-1].confidence:
                out[-1] = e
            continue
        out.append(e)
    return out


def shots_to_events(shots: Sequence[ShotCandidate], game_id: str, setup: GoalSetup) -> list[Event]:
    """Schema events (docs/event-schema.md) for the proposed shots.

    The team comes from which goal was attacked; the cap number is left for
    the reviewer. The evidence is summarised in `notes`, since the schema has
    no field for it yet.
    """
    events = []
    for i, s in enumerate(shots, start=1):
        ev = s.evidence
        if ev.get("camera_says_goal"):
            outcome = "camera went to mid-pool (goal?)"
        elif ev["reached_goal"]:
            outcome = "reached goal"
        elif ev["lost_near_goal"]:
            outcome = "lost near goal"
        elif ev.get("stopped_near_goal"):
            outcome = "stopped at goal (saved or blocked?)"
        else:
            outcome = "did not reach goal (blocked?)"
        notes = (
            f"auto: {s.goal.name} goal, {outcome}, peak {ev['peak_speed_fw_s']:.2f} fw/s, "
            f"from {ev['release_distance_fw']:.2f} fw, clip {s.window[0]:.1f}-{s.window[1]:.1f}s"
        )
        events.append(
            Event(
                id=f"{game_id}-shot-{i:04d}",
                game_id=game_id,
                type="shot",
                time_s=s.release_time,
                team=setup.shooting_team(s.goal, s.release_time),
                cap_number=None,
                source="model",
                confidence=s.confidence,
                notes=notes,
            )
        )
    return events
