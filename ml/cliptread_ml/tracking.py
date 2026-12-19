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

Guesses to check: every threshold in `TrackParams`. Re-identifying a swimmer
who leaves the picture during a pan is not handled; they come back with a
new ID.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .motion import warp_box
from .swimmers import Box


@dataclass(frozen=True)
class TrackParams:
    high_score: float = 0.4  # detections above this can start a track
    min_iou: float = 0.1
    max_centre_dist: float = 0.7  # in mean box diagonals, used when boxes don't overlap
    max_misses: int = 20  # sampled frames a track may go unseen (2 s at 10 fps)
    velocity_smoothing: float = 0.6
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
        # t.box holds the prediction, so new - t.box is the error in the velocity.
        if t.misses == 0 and t.observations:
            t.velocity = t.velocity + (1 - k) * (new - t.box)
        t.box, t.score, t.misses = new, b.score, 0
        t.observations.append((frame_idx, b))

    def all_tracks(self) -> list[Track]:
        return sorted(self.finished + self.active, key=lambda t: t.id)
