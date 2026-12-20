"""Undo ID swaps after tracking, by comparing looks before and after two swimmers meet.

When two swimmers wrestle, their boxes cover both of them for seconds and the
tracker can leave with the IDs traded. Position can't tell then, but the looks
on either side can: for each encounter of two tracks, compare cap colour votes
and the head colour histogram (`tracking.appearance`) in the seconds before with
the seconds after. If trading the two tails fits clearly better for both
tracks, trade them.

Only boxes that don't overlap another track's box count, because a box around
two swimmers shows both caps. Two swimmers of one team have the same cap
colour, so by default their tails are never traded: the histogram alone is too
weak (`hist_only_gain` turns that on).

Every threshold is a guess, set and checked on the same three 30 to 90 s clips.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .tracking import Track


@dataclass(frozen=True)
class UntangleParams:
    close: float = 1.5  # an encounter: centres within this many box heights
    merge: int = 10  # sampled frames apart and still the same encounter
    window: int = 30  # sampled frames looked at before and after
    boxes: int = 15  # use at most this many clean boxes, the nearest to the encounter
    min_votes: int = 4  # clean colour votes needed on each side of each track
    max_cover: float = 0.15  # share of a box another track's box may cover
    colour_gain: float = 0.8  # how much better the traded colours must fit (0 to 2)
    hist_against: float = 0.05  # no trade if the histograms disagree by more than this
    hist_only_gain: float | None = None  # trade on the histogram alone above this; None = never


@dataclass(frozen=True)
class Encounter:
    a: int
    b: int
    start: int
    end: int
    colour: float | None  # positive: trading the tails fits better
    hist: float | None
    both: bool  # the traded colours fit better for each track, not only in total
    cut: int | None = None  # first frame of the traded tails; None = left alone


def _cover(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return ix * iy / max((a[2] - a[0]) * (a[3] - a[1]), 1.0)


def _encounters(a: Track, b: Track, step: int, p: UntangleParams) -> list[tuple[int, int]]:
    at = {f: box.as_array() for f, box in b.observations}
    runs: list[list[int]] = []
    for f, box in a.observations:
        if f not in at:
            continue
        x, y = box.as_array(), at[f]
        d = np.hypot(*((x[:2] + x[2:] - y[:2] - y[2:]) / 2))
        if d > p.close * (x[3] - x[1] + y[3] - y[1]) / 2:
            continue
        if runs and f - runs[-1][1] <= p.merge * step:
            runs[-1][1] = f
        else:
            runs.append([f, f])
    return [(s, e) for s, e in runs]


def _looks(
    t: Track, frames: list[int], clean: set[tuple[int, int]], p: UntangleParams
) -> tuple[dict[str, int], np.ndarray | None]:
    """Colour votes and mean histogram of the clean boxes at `frames`, nearest first."""
    index = {f: i for i, (f, _) in enumerate(t.observations)}
    use = [index[f] for f in frames if f in index and (id(t.observations[index[f]][1]), f) in clean]
    use = use[: p.boxes]
    votes: dict[str, int] = {}
    for i in use:
        label = t.labels[i]
        if label:
            votes[label] = votes.get(label, 0) + 1
    feats = [t.features[i] for i in use if i < len(t.features) and t.features[i] is not None]
    if not feats:
        return votes, None
    mean = np.mean(feats, axis=0)
    return votes, mean / max(float(np.linalg.norm(mean)), 1e-9)


def _apart(u: dict[str, int], v: dict[str, int]) -> float:
    """Distance 0 (same colour mix) to 1 between two vote counts."""
    nu, nv = sum(u.values()), sum(v.values())
    return sum(abs(u.get(c, 0) / nu - v.get(c, 0) / nv) for c in u.keys() | v.keys()) / 2


def _cut(a: Track, b: Track, start: int, end: int, colour_a: str, colour_b: str) -> int:
    """The frame in the encounter where the tracks' colours trade.

    Only frames where both tracks have a vote count: when one swimmer has no box, the
    other's box often covers both of them and its vote can be for either cap.
    """
    la, lb = (
        {f: v for (f, _), v in zip(t.observations, t.labels, strict=True) if v} for t in (a, b)
    )
    votes = []
    for f in sorted(la.keys() & lb.keys()):
        if start <= f <= end:
            own = (la[f] == colour_a) + (lb[f] == colour_b)
            votes.append((f, own - (la[f] == colour_b) - (lb[f] == colour_a)))
    if not votes:
        return end + 1
    # before the cut a vote for the own colour is right, after it a vote for the other's
    frames = [f for f, _ in votes] + [end + 1]
    score = {c: sum(v if f < c else -v for f, v in votes) for c in frames}
    best = [c for c in frames if score[c] == max(score.values())]
    return best[len(best) // 2]  # the votes can't tell these apart: take the middle one


def _trade(a: Track, b: Track, cut: int) -> None:
    """Exchange everything of two tracks from frame `cut` on."""
    ia = sum(f < cut for f, _ in a.observations)
    ib = sum(f < cut for f, _ in b.observations)
    for name in ("observations", "labels", "features"):
        x, y = getattr(a, name), getattr(b, name)
        setattr(a, name, x[:ia] + y[ib:])
        setattr(b, name, y[:ib] + x[ia:])
    ja, jb = a.joins, b.joins
    a.joins = [f for f in ja if f < cut] + [f for f in jb if f >= cut]
    b.joins = [f for f in jb if f < cut] + [f for f in ja if f >= cut]
    for t in (a, b):
        t.votes = {}
        for label in t.labels:
            if label:
                t.votes[label] = t.votes.get(label, 0) + 1


def untangle(tracks: list[Track], params: UntangleParams | None = None) -> list[Encounter]:
    """Trade tails of `tracks` in place where that clearly fits better, earliest first.

    Returns every encounter looked at, traded or not, for checking by eye.
    """
    p = params or UntangleParams()
    frames = sorted({f for t in tracks for f, _ in t.observations})
    if len(frames) < 2:
        return []
    step = min(y - x for x, y in zip(frames, frames[1:], strict=False))

    by_frame: dict[int, list[tuple[int, np.ndarray]]] = {}
    for t in tracks:
        for f, box in t.observations:
            by_frame.setdefault(f, []).append((id(box), box.as_array()))
    clean = {
        (i, f)
        for f, boxes in by_frame.items()
        for i, x in boxes
        if all(i == j or _cover(x, y) <= p.max_cover for j, y in boxes)
    }

    todo = []
    for i, a in enumerate(tracks):
        for j in range(i + 1, len(tracks)):
            todo += [(e, s, i, j) for s, e in _encounters(a, tracks[j], step, p)]
    seen: list[Encounter] = []
    done: set[tuple[int, int, int]] = set()
    while todo:
        todo.sort()
        end, start, i, j = todo.pop(0)
        if (i, j, end) in done:
            continue
        done.add((i, j, end))
        a, b = tracks[i], tracks[j]
        before = [start - k * step for k in range(1, p.window + 1)]
        after = [end + k * step for k in range(1, p.window + 1)]
        (va0, ha0), (vb0, hb0) = (_looks(t, before, clean, p) for t in (a, b))
        (va1, ha1), (vb1, hb1) = (_looks(t, after, clean, p) for t in (a, b))
        colour = hist = None
        both = False
        if min(sum(v.values()) for v in (va0, vb0, va1, vb1)) >= p.min_votes:
            gain_a = _apart(va0, va1) - _apart(va0, vb1)
            gain_b = _apart(vb0, vb1) - _apart(vb0, va1)
            colour, both = gain_a + gain_b, gain_a > 0 and gain_b > 0
        if ha0 is not None and hb0 is not None and ha1 is not None and hb1 is not None:
            hist = float(ha0 @ hb1 + hb0 @ ha1 - ha0 @ ha1 - hb0 @ hb1)
        trade = both and colour is not None and colour >= p.colour_gain
        trade = trade and (hist is None or hist >= -p.hist_against)
        cut = None
        if trade:
            ca, cb = max(va0, key=lambda c: va0[c]), max(vb0, key=lambda c: vb0[c])
            cut = _cut(a, b, start, end, ca, cb) if ca != cb else end + 1
        elif p.hist_only_gain is not None and hist is not None and hist >= p.hist_only_gain:
            if colour is None or colour >= 0:
                cut = end + 1
        seen.append(Encounter(a.id, b.id, start, end, colour, hist, both, cut))
        if cut is not None:
            _trade(a, b, cut)
            # the tails moved: look again at what the two tracks meet later
            todo = [x for x in todo if not {x[2], x[3]} & {i, j}]
            for m in range(len(tracks)):
                for n in (i, j):
                    if m == n or (m in (i, j) and n == j):
                        continue
                    lo, hi = min(m, n), max(m, n)
                    for s, e in _encounters(tracks[lo], tracks[hi], step, p):
                        if e > end:
                            todo.append((e, s, lo, hi))
    return seen
