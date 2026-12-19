"""Link swimmer boxes across frames so each swimmer keeps one ID.

A small ByteTrack-style tracker, written out so it is easy to read and tune:

1. Predict: move each track's last box by the camera motion, then by the
   swimmer's own recent velocity.
2. Match confident detections to tracks, best overlap first. Swimmers' heads
   are small, so when boxes don't overlap at all a match is still allowed if
   the centres are close for the box size.
3. Match the leftover low-confidence detections (a half-hidden swimmer) to
   the leftover tracks.
4. New confident detections start tracks; tracks unseen for `max_misses`
   sampled frames end.
5. After the whole video, `stitch_tracks` joins a track that ended to one
   that started soon after in the same place (after undoing the camera
   motion), with a compatible cap colour.

Guesses to check: every threshold in `TrackParams` and `StitchParams`,
tuned on two clips of one game. A swimmer who is out of the picture for more
than 3 s comes back with a new ID.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .motion import warp_box
from .swimmers import Box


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
    joins: list[int] = field(default_factory=list)  # frames where stitch_tracks joined pieces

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
    ) -> None:
        """Add one sampled frame's detections.

        `camera` is the 2x3 motion from the previous frame (see motion.py);
        `labels` is an optional per-box vote such as the cap colour.
        """
        p = self.params
        labels = labels or [None] * len(boxes)
        for t in self.active:
            moved = warp_box(t.box, camera) if camera is not None else t.box
            t.box = moved + t.velocity

        hi = [i for i, b in enumerate(boxes) if b.score >= p.high_score]
        lo = [i for i, b in enumerate(boxes) if b.score < p.high_score]
        high, high_l = [boxes[i] for i in hi], [labels[i] for i in hi]
        low, low_l = [boxes[i] for i in lo], [labels[i] for i in lo]

        matched, free_t, free_b = greedy_match(self.active, high, p, high_l)
        for ti, bi in matched:
            self._observe(self.active[ti], frame_idx, high[bi], high_l[bi])

        left = [self.active[i] for i in free_t]
        matched2, free_t2, _ = greedy_match(left, low, p, low_l)
        for ti, bi in matched2:
            self._observe(left[ti], frame_idx, low[bi], low_l[bi])

        for t in (left[i] for i in free_t2):
            t.misses += 1
            t.velocity *= 0.5
        for bi in free_b:
            b = high[bi]
            t = Track(self._next_id, b.as_array(), b.score)
            self._next_id += 1
            self._observe(t, frame_idx, b, high_l[bi])
            self.active.append(t)

        still = []
        for t in self.active:
            (self.finished if t.misses > p.max_misses else still).append(t)
        self.active = still

    def _observe(self, t: Track, frame_idx: int, b: Box, label: str | None) -> None:
        new = b.as_array()
        k = self.params.velocity_smoothing
        if label:
            t.votes[label] = t.votes.get(label, 0) + 1
        # t.box holds the prediction, so the centre difference is the error in the
        # velocity. Only the centre moves: box size jumps when the detector switches
        # between a swimmer's head and whole body, and is not motion.
        if t.misses == 0 and t.observations:
            err = (new[:2] + new[2:]) / 2 - (t.box[:2] + t.box[2:]) / 2
            v = t.velocity[:2] + (1 - k) * err
            t.velocity = np.concatenate([v, v])
        t.box, t.score, t.misses = new, b.score, 0
        t.observations.append((frame_idx, b))
        t.labels.append(label)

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
        )
        cur = t.id
        while cur in nxt:
            cur = nxt[cur]
            nxt_t = by_id[cur]
            merged.joins.append(nxt_t.observations[0][0])
            merged.observations += nxt_t.observations
            merged.labels += nxt_t.labels
            for k, v in nxt_t.votes.items():
                merged.votes[k] = merged.votes.get(k, 0) + v
            merged.box, merged.score = nxt_t.box, nxt_t.score
        out.append(merged)
    return out
