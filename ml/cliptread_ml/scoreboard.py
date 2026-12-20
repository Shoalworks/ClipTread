"""Confirm goals from the camera turning to the scoreboard.

Whoever films a game often swings the camera up to the scoreboard a few
seconds after a goal, so viewers see the new score. On our film that happened
5 to 7 s after every goal, and rarely otherwise. A shot followed by a
scoreboard view is therefore very likely a goal.

The board is found the same way `camera.py` finds the goals: SIFT features
of the board in one reference frame, matched against every sampled frame and
checked with a RANSAC homography. Only the board's own features are used, so
a view counts only when the board itself is in the picture.

Reading the score would also say which team scored, but at our film's
resolution the digits are too small to read reliably yet.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .ball import open_video
from .camera import WORK_WIDTH
from .events import Event
from .shots import ShotCandidate


@dataclass(frozen=True)
class BoardSpec:
    """Where the scoreboard is in one frame of the video."""

    ref_time_s: float  # a frame where the whole board is in view
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in full-resolution pixels of that frame


def load_board(path: str | Path) -> BoardSpec:
    """Read a board file: {"ref_time_s": 194.0, "box": [x1, y1, x2, y2]}."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    box = tuple(int(v) for v in data["box"])
    if len(box) != 4 or box[0] >= box[2] or box[1] >= box[3]:
        raise ValueError(f"box must be [x1, y1, x2, y2] with x1 < x2 and y1 < y2, got {box}")
    return BoardSpec(float(data["ref_time_s"]), box)  # type: ignore[arg-type]


class BoardFinder:
    """Says whether a frame shows the scoreboard from the reference frame."""

    def __init__(
        self,
        reference: np.ndarray,
        box: tuple[int, int, int, int],
        min_inliers: int = 15,
        ratio: float = 0.75,
    ):
        self.min_inliers = min_inliers
        self.ratio = ratio
        self._sift = cv2.SIFT_create()
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)
        small, s = _shrink(reference)
        mask = np.zeros(small.shape[:2], np.uint8)
        x1, y1, x2, y2 = (int(round(v * s)) for v in box)
        mask[y1:y2, x1:x2] = 255
        self._ref_kps, self._ref_desc = self._sift.detectAndCompute(_gray(small), mask)
        if self._ref_desc is None or len(self._ref_kps) < min_inliers:
            raise ValueError("too few features on the board: check the box and ref_time_s")

    def inliers(self, frame: np.ndarray) -> int:
        """Number of board features that fit one homography in this frame (0 = not seen)."""
        small, _ = _shrink(frame)
        kps, desc = self._sift.detectAndCompute(_gray(small), None)
        if desc is None or len(kps) < 4:
            return 0
        good = [
            p[0]
            for p in self._matcher.knnMatch(self._ref_desc, desc, k=2)
            if len(p) == 2 and p[0].distance < self.ratio * p[1].distance
        ]
        if len(good) < max(4, self.min_inliers // 2):
            return 0
        src = np.float32([self._ref_kps[m.queryIdx].pt for m in good])
        dst = np.float32([kps[m.trainIdx].pt for m in good])
        h, inl = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        return 0 if h is None else int(inl.sum())

    def sees_board(self, frame: np.ndarray) -> bool:
        return self.inliers(frame) >= self.min_inliers


def _shrink(frame: np.ndarray) -> tuple[np.ndarray, float]:
    s = min(1.0, WORK_WIDTH / frame.shape[1])
    if s < 1.0:
        frame = cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return frame, s


def _gray(frame: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame


def merge_views(times: Sequence[float], max_gap: float = 2.0) -> list[tuple[float, float]]:
    """Group the times the board was seen into (start, end) views."""
    views: list[tuple[float, float]] = []
    for t in sorted(times):
        if views and t - views[-1][1] <= max_gap:
            views[-1] = (views[-1][0], t)
        else:
            views.append((t, t))
    return views


def board_views(
    path: str,
    spec: BoardSpec,
    every_s: float = 0.5,
    min_inliers: int = 15,
    max_gap: float = 2.0,
) -> list[tuple[float, float]]:
    """(start, end) times in seconds when the camera showed the scoreboard."""
    cap, info = open_video(path)
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, spec.ref_time_s * 1000)
        ok, ref = cap.read()
        if not ok:
            raise ValueError(f"cannot read the frame at ref_time_s={spec.ref_time_s}")
        finder = BoardFinder(ref, spec.box, min_inliers=min_inliers)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        step = max(1, int(round(info.fps * every_s)))
        seen: list[float] = []
        i = 0
        while cap.grab():
            if i % step == 0:
                ok, frame = cap.retrieve()
                if ok and finder.sees_board(frame):
                    seen.append(i / info.fps)
            i += 1
    finally:
        cap.release()
    return merge_views(seen, max_gap)


def mark_goals(
    shots: Sequence[ShotCandidate],
    views: Sequence[tuple[float, float]],
    min_lag: float = 3.0,
    max_lag: float = 10.0,
) -> int:
    """Mark the shot that each scoreboard view follows; returns how many were marked.

    For every view, the last shot released between `max_lag` and `min_lag`
    seconds before the view starts gets `evidence["scoreboard_after_s"]`, the
    lag in seconds. Views with no shot before them (a glance at the clock,
    the end of a period) mark nothing.
    """
    marked = 0
    for start, _ in views:
        before = [s for s in shots if start - max_lag <= s.release_time <= start - min_lag]
        if not before:
            continue
        shot = max(before, key=lambda s: s.release_time)
        if "scoreboard_after_s" not in shot.evidence:
            marked += 1
        shot.evidence["scoreboard_after_s"] = round(start - shot.release_time, 2)
    return marked


def annotate(events: Sequence[Event], shots: Sequence[ShotCandidate]) -> None:
    """Add the scoreboard clue to the notes of the matching shot events (same order)."""
    for e, s in zip(events, shots, strict=True):
        lag = s.evidence.get("scoreboard_after_s")
        if lag is not None:
            e.notes = f"{e.notes}, scoreboard shown {lag:.1f}s later (goal?)"
