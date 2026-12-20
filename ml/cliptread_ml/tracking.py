"""Link swimmer boxes across frames so each swimmer keeps one ID.

A small ByteTrack-style tracker, written out so it is easy to read and tune:

1. Predict: move each track by the camera motion, then by the swimmer's own
   velocity. The hungarian matcher keeps a constant-velocity Kalman filter per
   track (centre and velocity; box size is smoothed apart, because it jumps
   when the detector switches between head and body), so a swimmer hidden
   while crossing another keeps moving on their own path.
2. Match confident detections to tracks. `matcher="hungarian"` solves the
   whole frame at once, with a cost from the distance to the
   predicted centre in the filter's own uncertainty, box overlap, cap colour
   and an optional appearance vector; pairs too far from the prediction are
   gated out, and leaving a track or box unmatched has a price, so a hidden
   swimmer's track waits instead of taking a neighbour's box. When two tracks'
   predictions overlap, the filter trusts the (possibly merged) box less, so
   each keeps more of its own path, and the appearance average is not updated.
   `matcher="greedy"` (default) is the first version: best overlap first, or
   close centres for the box size when boxes don't overlap. On game A film the
   hungarian matcher gave one swimmer several IDs (24 vs 16 tracks in 30 s), so
   greedy stays the default until that is fixed.
3. Match the leftover low-confidence detections (a half-hidden swimmer) to
   the leftover tracks.
4. New confident detections start tracks; tracks unseen for `max_misses`
   sampled frames end.
5. After the whole video, `stitch_tracks` joins a track that ended to one
   that started soon after in the same place (after undoing the camera
   motion), with a compatible cap colour.

Guesses to check: every threshold in `TrackParams` and `StitchParams`,
tuned on two clips of one game; the hungarian matcher's own settings on the
synthetic crossings in `swapsim.py` only, not yet on film. A swimmer who is
out of the picture for more than 3 s comes back with a new ID.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from .motion import warp_box
from .swimmers import WATER_HIGH, WATER_LOW, Box

MATCHERS = ("hungarian", "greedy")


@dataclass(frozen=True)
class TrackParams:
    high_score: float = 0.5  # detections above this can start a track
    min_iou: float = 0.1
    max_centre_dist: float = 0.7  # in mean box diagonals, used when boxes don't overlap
    max_misses: int = 20  # sampled frames a track may go unseen (2 s at 10 fps)
    velocity_smoothing: float = 0.8
    # A track whose cap colour is settled (enough votes, mostly one colour) pays this
    # extra cost to take a detection of another colour, so crossing swimmers of
    # different teams are less likely to swap IDs.
    label_penalty: float = 0.5
    settled_votes: int = 5
    settled_share: float = 0.75
    # "hungarian": Kalman prediction plus one joint assignment per frame (default);
    # "greedy": the first version, for A/B comparisons. The settings below are
    # for the hungarian matcher only. Distances are in the track's box heights.
    matcher: str = "greedy"  # hungarian split swimmers into more IDs on real film
    pos_noise: float = 0.2  # detector's centre error, sd in box heights
    accel_noise: float = 0.05  # how fast a swimmer changes velocity, box heights per frame^2
    gate: float = 3.5  # furthest match from the prediction, in sd of the filter
    max_dist: float = 1.5  # and never further than this many box heights
    dist_weight: float = 1.0  # cost of a match at the gate, relative to no overlap
    crowd_iou: float = 0.2  # tracks whose predictions overlap this much are crowded
    crowd_noise: float = 2.0  # a crowded track trusts its box this many times less
    coast_damping: float = 0.95  # velocity kept per frame while unseen
    # each track or box left unmatched costs this, so a pair costing more than
    # twice this is never forced just to match everything
    unmatched_cost: float = 1.0
    appearance_weight: float = 0.5  # cost of opposite appearance vectors
    appearance_keep: float = 0.9  # running average of a track's appearance
    # when the detector's box switches between a swimmer's head and whole body,
    # the centre moves by up to half the size change; allow this share of that
    size_slack: float = 1.0

    def __post_init__(self) -> None:
        if self.matcher not in MATCHERS:
            raise ValueError(f"matcher must be one of {MATCHERS}, not {self.matcher!r}")


@dataclass
class Track:
    id: int
    box: np.ndarray
    score: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4))
    misses: int = 0
    observations: list[tuple[int, Box]] = field(default_factory=list)
    votes: dict[str, int] = field(default_factory=dict)
    labels: list[str | None] = field(default_factory=list)  # one per observation
    features: list[np.ndarray | None] = field(default_factory=list)  # one per observation
    joins: list[int] = field(default_factory=list)  # frames where stitch_tracks joined pieces
    # hungarian matcher only: Kalman state [cx, cy, vx, vy], its covariance, the
    # smoothed box size [w, h] and the running appearance vector
    state: np.ndarray | None = None
    cov: np.ndarray | None = None
    size: np.ndarray | None = None
    feature: np.ndarray | None = None
    crowded: bool = False  # this frame's prediction overlaps another track's

    def settled_label(self, params: TrackParams) -> str | None:
        total = sum(self.votes.values())
        if total < params.settled_votes:
            return None
        label, n = max(self.votes.items(), key=lambda kv: kv[1])
        return label if n / total >= params.settled_share else None


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / area if area > 0 else 0.0


def match_cost(a: np.ndarray, b: np.ndarray, params: TrackParams) -> float | None:
    """Lower is better; None when the pair can't match."""
    o = iou(a, b)
    if o >= params.min_iou:
        return 1.0 - o
    diag = (np.hypot(a[2] - a[0], a[3] - a[1]) + np.hypot(b[2] - b[0], b[3] - b[1])) / 2
    centre = np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2)
    d = centre / diag if diag > 0 else np.inf
    return 1.0 + d if d <= params.max_centre_dist else None


def greedy_match(
    tracks: list[Track],
    boxes: list[Box],
    params: TrackParams,
    labels: list[str | None] | None = None,
    features: list[np.ndarray | None] | None = None,  # unused, same signature as hungarian
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Pairs (track index, box index), then unmatched track and box indices."""
    pairs = []
    for ti, t in enumerate(tracks):
        settled = t.settled_label(params)
        for bi, b in enumerate(boxes):
            c = match_cost(t.box, b.as_array(), params)
            if c is None:
                continue
            if settled and labels and labels[bi] and labels[bi] != settled:
                c += params.label_penalty
            pairs.append((c, ti, bi))
    pairs.sort()
    used_t: set[int] = set()
    used_b: set[int] = set()
    matched = []
    for _, ti, bi in pairs:
        if ti not in used_t and bi not in used_b:
            matched.append((ti, bi))
            used_t.add(ti)
            used_b.add(bi)
    return (
        matched,
        [i for i in range(len(tracks)) if i not in used_t],
        [i for i in range(len(boxes)) if i not in used_b],
    )


# --- hungarian matcher: Kalman prediction, gating, joint assignment ---------------


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def _init_filter(t: Track, box: np.ndarray, p: TrackParams) -> None:
    w, h = box[2] - box[0], box[3] - box[1]
    t.size = np.array([w, h], dtype=float)
    t.state = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2, 0.0, 0.0])
    sp, sv = p.pos_noise * h, 0.3 * h  # velocity unknown: up to about a third of a box a frame
    t.cov = np.diag([sp**2, sp**2, sv**2, sv**2])


def _box_of(t: Track) -> np.ndarray:
    assert t.state is not None and t.size is not None
    c, half = t.state[:2], t.size / 2
    return np.concatenate([c - half, c + half])


def _predict(t: Track, camera: np.ndarray | None, p: TrackParams) -> None:
    """Move the filter by the camera, then one frame of constant velocity."""
    if t.state is None:
        _init_filter(t, t.box, p)
    assert t.state is not None and t.cov is not None and t.size is not None
    if camera is not None:
        a = camera[:, :2]
        m = np.zeros((4, 4))
        m[:2, :2] = m[2:, 2:] = a
        t.state = m @ t.state
        t.state[:2] += camera[:, 2]
        t.cov = m @ t.cov @ m.T
        t.size = t.size * np.sqrt(abs(np.linalg.det(a)))
    if t.misses:
        t.state[2:] *= p.coast_damping
    f = np.eye(4)
    f[0, 2] = f[1, 3] = 1.0
    q = (p.accel_noise * t.size[1]) ** 2
    t.state = f @ t.state
    t.cov = f @ t.cov @ f.T + np.diag([q / 4, q / 4, q, q])
    t.box = _box_of(t)
    t.velocity = np.concatenate([t.state[2:], t.state[2:]])


def _size_slack(t: Track, box: np.ndarray, p: TrackParams) -> np.ndarray:
    """How far (x, y) the centre can move from a box size change alone."""
    assert t.size is not None
    return p.size_slack * np.abs(box[2:] - box[:2] - t.size) / 2


def _innovation(t: Track, box: np.ndarray, p: TrackParams) -> tuple[np.ndarray, np.ndarray]:
    assert t.state is not None and t.cov is not None and t.size is not None
    r = (p.pos_noise * t.size[1]) ** 2 * (p.crowd_noise if t.crowded else 1)
    noise = r * np.eye(2) + np.diag(_size_slack(t, box, p) ** 2)
    return (box[:2] + box[2:]) / 2 - t.state[:2], t.cov[:2, :2] + noise


def _correct(t: Track, box: np.ndarray, p: TrackParams) -> None:
    if t.state is None:
        _init_filter(t, box, p)
        return
    assert t.cov is not None and t.size is not None
    y, s = _innovation(t, box, p)
    gain = t.cov[:, :2] @ np.linalg.inv(s)
    t.state = t.state + gain @ y
    t.cov = (np.eye(4) - gain @ np.eye(2, 4)) @ t.cov
    t.size = 0.7 * t.size + 0.3 * np.array([box[2] - box[0], box[3] - box[1]])
    t.velocity = np.concatenate([t.state[2:], t.state[2:]])


def _mark_crowded(tracks: list[Track], p: TrackParams) -> None:
    for t in tracks:
        t.crowded = False
    for i, a in enumerate(tracks):
        for b in tracks[i + 1 :]:
            if iou(a.box, b.box) >= p.crowd_iou:
                a.crowded = b.crowded = True


def pair_cost(
    t: Track,
    b: np.ndarray,
    p: TrackParams,
    label: str | None = None,
    feature: np.ndarray | None = None,
) -> float | None:
    """Cost of giving box `b` to track `t` (after `_predict`); None when gated out."""
    assert t.size is not None
    y, s = _innovation(t, b, p)
    m2 = float(y @ np.linalg.solve(s, y))
    moved = np.maximum(np.abs(y) - _size_slack(t, b, p), 0.0)
    if m2 > p.gate**2 or float(np.linalg.norm(moved)) > p.max_dist * t.size[1]:
        return None
    c = p.dist_weight * m2 / p.gate**2 + 1.0 - iou(t.box, b)
    settled = t.settled_label(p)
    if settled and label and label != settled:
        c += p.label_penalty
    if p.appearance_weight and feature is not None and t.feature is not None:
        c += p.appearance_weight * (1.0 - float(t.feature @ _unit(feature))) / 2
    return c


def hungarian_match(
    tracks: list[Track],
    boxes: list[Box],
    params: TrackParams,
    labels: list[str | None] | None = None,
    features: list[np.ndarray | None] | None = None,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Like `greedy_match`, but the lowest total cost over the whole frame.

    Leaving a track or a box unmatched costs `unmatched_cost`, so the solver
    does not pair everything it can at any price (that would hand a hidden
    swimmer's track to a neighbour's box).
    """
    labels = labels or [None] * len(boxes)
    features = features or [None] * len(boxes)
    nt, nb = len(tracks), len(boxes)
    big = 1e6
    # [pairs, track unmatched; box unmatched, nothing]
    cost = np.full((nt + nb, nb + nt), big)
    cost[nt:, nb:] = 0.0
    cost[np.arange(nt), nb + np.arange(nt)] = params.unmatched_cost
    cost[nt + np.arange(nb), np.arange(nb)] = params.unmatched_cost
    for ti, t in enumerate(tracks):
        for bi, b in enumerate(boxes):
            c = pair_cost(t, b.as_array(), params, labels[bi], features[bi])
            if c is not None:
                cost[ti, bi] = c
    rows, cols = linear_sum_assignment(cost)
    matched = [(int(r), int(c)) for r, c in zip(rows, cols, strict=True) if r < nt and c < nb]
    used_t = {r for r, _ in matched}
    used_b = {c for _, c in matched}
    return (
        matched,
        [i for i in range(nt) if i not in used_t],
        [i for i in range(nb) if i not in used_b],
    )


def appearance(frame: np.ndarray, box: Box, top: float = 0.5, bins: int = 8) -> np.ndarray | None:
    """A cheap appearance vector: hue-saturation histogram of the box's upper part.

    The upper part holds the head and cap. Water pixels are left out. Returned as
    the unit vector of square roots, so a dot product of two is their Bhattacharyya
    coefficient. None when the crop has almost no non-water pixels.
    """
    h, w = frame.shape[:2]
    x1, y1 = int(max(0, box.x1)), int(max(0, box.y1))
    x2 = int(min(w, box.x2))
    y2 = int(min(h, box.y1 + top * (box.y2 - box.y1)))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    keep = (cv2.inRange(hsv, np.array(WATER_LOW), np.array(WATER_HIGH)) == 0).astype(np.uint8)
    if int(keep.sum()) < 10:
        return None
    hist = cv2.calcHist([hsv], [0, 1], keep, [bins, 4], [0, 180, 0, 256]).ravel()
    return _unit(np.sqrt(hist / hist.sum()))


class Tracker:
    def __init__(self, params: TrackParams | None = None) -> None:
        self.params = params or TrackParams()
        self.active: list[Track] = []
        self.finished: list[Track] = []
        self._next_id = 1

    def update(
        self,
        frame_idx: int,
        boxes: list[Box],
        camera: np.ndarray | None = None,
        labels: list[str | None] | None = None,
        features: list[np.ndarray | None] | None = None,
    ) -> None:
        """Add one sampled frame's detections.

        `camera` is the 2x3 motion from the previous frame (see motion.py);
        `labels` is an optional per-box vote such as the cap colour; `features`
        an optional per-box appearance vector (see `appearance`), used by the
        hungarian matcher only.
        """
        p = self.params
        labels = labels or [None] * len(boxes)
        feats = features or [None] * len(boxes)
        if p.matcher == "greedy":
            for t in self.active:
                moved = warp_box(t.box, camera) if camera is not None else t.box
                t.box = moved + t.velocity
            match = greedy_match
        else:
            for t in self.active:
                _predict(t, camera, p)
            _mark_crowded(self.active, p)
            match = hungarian_match

        hi = [i for i, b in enumerate(boxes) if b.score >= p.high_score]
        lo = [i for i, b in enumerate(boxes) if b.score < p.high_score]
        high, high_l, high_f = (
            [boxes[i] for i in hi],
            [labels[i] for i in hi],
            [feats[i] for i in hi],
        )
        low, low_l, low_f = [boxes[i] for i in lo], [labels[i] for i in lo], [feats[i] for i in lo]

        matched, free_t, free_b = match(self.active, high, p, high_l, high_f)
        for ti, bi in matched:
            self._observe(self.active[ti], frame_idx, high[bi], high_l[bi], high_f[bi])

        left = [self.active[i] for i in free_t]
        matched2, free_t2, _ = match(left, low, p, low_l, low_f)
        for ti, bi in matched2:
            self._observe(left[ti], frame_idx, low[bi], low_l[bi], low_f[bi])

        for t in (left[i] for i in free_t2):
            t.misses += 1
            if p.matcher == "greedy":
                t.velocity *= 0.5
        for bi in free_b:
            b = high[bi]
            t = Track(self._next_id, b.as_array(), b.score)
            self._next_id += 1
            self._observe(t, frame_idx, b, high_l[bi], high_f[bi])
            self.active.append(t)

        still = []
        for t in self.active:
            (self.finished if t.misses > p.max_misses else still).append(t)
        self.active = still

    def _observe(
        self, t: Track, frame_idx: int, b: Box, label: str | None, feature: np.ndarray | None
    ) -> None:
        new = b.as_array()
        k = self.params.velocity_smoothing
        if label:
            t.votes[label] = t.votes.get(label, 0) + 1
        if self.params.matcher == "hungarian":
            _correct(t, new, self.params)
            if feature is not None and not t.crowded:
                f = _unit(feature)
                if t.feature is None:
                    t.feature = f
                else:
                    keep = self.params.appearance_keep
                    t.feature = _unit(keep * t.feature + (1 - keep) * f)
        # t.box holds the prediction, so the centre difference is the error in the
        # velocity. Only the centre moves: box size jumps when the detector switches
        # between a swimmer's head and whole body, and is not motion.
        elif t.misses == 0 and t.observations:
            err = (new[:2] + new[2:]) / 2 - (t.box[:2] + t.box[2:]) / 2
            v = t.velocity[:2] + (1 - k) * err
            t.velocity = np.concatenate([v, v])
        t.box, t.score, t.misses = new, b.score, 0
        t.observations.append((frame_idx, b))
        t.labels.append(label)
        t.features.append(feature)

    def all_tracks(self) -> list[Track]:
        return sorted(self.finished + self.active, key=lambda t: t.id)


@dataclass(frozen=True)
class StitchParams:
    max_gap: int = 30  # sampled frames between the end of one track and the start of the next
    # Allowed distance, in the earlier track's median box heights: base + per_frame * gap.
    base_dist: float = 0.5
    per_frame_dist: float = 0.05


def _centre(b: Box) -> np.ndarray:
    return np.array([(b.x1 + b.x2) / 2, (b.y1 + b.y2) / 2])


def stitch_tracks(
    tracks: list[Track],
    to_ref: dict[int, np.ndarray],
    params: TrackParams | None = None,
    stitch: StitchParams | None = None,
) -> list[Track]:
    """Join tracks that are one swimmer whose ID broke, after tracking has finished.

    `to_ref[frame]` is a 3x3 transform from that frame's pixels to the first
    frame's, so positions before and after a pan can be compared. A track that
    ends is joined to one that starts within `max_gap` frames, close enough for
    a swimmer to have moved there, and not settled on the other cap colour.
    The closest pairs join first; each track joins at most one before and one after.
    """
    params = params or TrackParams()
    s = stitch or StitchParams()

    def ref(frame: int, b: Box) -> np.ndarray:
        x, y = _centre(b)
        p = to_ref[frame] @ np.array([x, y, 1.0])
        return p[:2] / p[2]

    by_start = sorted(tracks, key=lambda t: t.observations[0][0])
    frames = sorted(to_ref)
    step = frames[1] - frames[0] if len(frames) > 1 else 1
    pairs = []
    for a in tracks:
        end, last = a.observations[-1]
        height = float(np.median([b.y2 - b.y1 for _, b in a.observations]))
        la = a.settled_label(params)
        for b in by_start:
            start, first = b.observations[0]
            gap = (start - end) // step
            if b is a or gap < 1:
                continue
            if gap > s.max_gap:
                break
            lb = b.settled_label(params)
            if la and lb and la != lb:
                continue
            d = float(np.linalg.norm(ref(end, last) - ref(start, first))) / max(height, 1.0)
            if d <= s.base_dist + s.per_frame_dist * gap:
                pairs.append((d + 0.02 * gap, a.id, b.id))
    pairs.sort()

    nxt: dict[int, int] = {}
    prev: dict[int, int] = {}
    for _, a_id, b_id in pairs:
        if a_id in nxt or b_id in prev:
            continue
        # don't close a loop
        head = a_id
        while head in prev:
            head = prev[head]
        if head == b_id:
            continue
        nxt[a_id], prev[b_id] = b_id, a_id

    by_id = {t.id: t for t in tracks}
    out = []
    for t in sorted(tracks, key=lambda t: t.id):
        if t.id in prev:
            continue
        merged = Track(
            t.id,
            t.box,
            t.score,
            observations=list(t.observations),
            votes=dict(t.votes),
            labels=list(t.labels),
            features=list(t.features),
        )
        cur = t.id
        while cur in nxt:
            cur = nxt[cur]
            nxt_t = by_id[cur]
            merged.joins.append(nxt_t.observations[0][0])
            merged.observations += nxt_t.observations
            merged.labels += nxt_t.labels
            merged.features += nxt_t.features
            for k, v in nxt_t.votes.items():
                merged.votes[k] = merged.votes.get(k, 0) + v
            merged.box, merged.score = nxt_t.box, nxt_t.score
        out.append(merged)
    return out
