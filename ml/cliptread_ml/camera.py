"""Follow a panning, zooming camera so goal boxes stay put.

Game film is often shot from the stands by someone turning the camera to
follow play, so a goal box drawn on one frame is wrong a second later. The
camera stays in one place and only rotates and zooms, so one homography maps
any frame onto the frame where a goal was marked (its reference frame). We
find it from SIFT features on everything except the water (deck, wall,
stands, lettering), match to the reference, and fit with RANSAC.

Ball positions mapped into a goal's reference frame can then go through the
fixed-box shot logic unchanged, and speeds there no longer include the pan or
the zoom. Frames where the reference doesn't match (the goal is out of view,
or the camera is on the scoreboard) give None, which the shot logic treats as
"ball not seen".
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import cv2
import numpy as np

from .ball import BallDetector, BallObs, open_video

WORK_WIDTH = 960  # features are found at this width, whatever the video size


@dataclass
class Features:
    points: np.ndarray  # (n, 2) in full-resolution pixels
    descriptors: np.ndarray | None


class Registrar:
    """Homographies from video frames to fixed reference frames."""

    def __init__(self, min_inliers: int = 30, ratio: float = 0.75, n_features: int = 1500):
        self.min_inliers = min_inliers
        self.ratio = ratio
        self._sift = cv2.SIFT_create(nfeatures=n_features)
        self._matcher = cv2.BFMatcher(cv2.NORM_L2)

    def features(self, frame: np.ndarray) -> Features:
        s = WORK_WIDTH / frame.shape[1]
        small = (
            cv2.resize(frame, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else frame
        )
        s = min(s, 1.0)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        water = cv2.inRange(hsv, np.array((80, 60, 60)), np.array((110, 255, 255)))
        water = cv2.morphologyEx(water, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        water = cv2.dilate(water, np.ones((9, 9), np.uint8))
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        kps, desc = self._sift.detectAndCompute(gray, cv2.bitwise_not(water))
        pts = np.float32([k.pt for k in kps]).reshape(-1, 2) / s
        return Features(pts, desc)

    def homography(self, a: Features, b: Features) -> np.ndarray | None:
        """H mapping pixels of frame a to frame b, or None if they don't match well."""
        if a.descriptors is None or b.descriptors is None:
            return None
        if len(a.descriptors) < 10 or len(b.descriptors) < 10:
            return None
        pairs = self._matcher.knnMatch(a.descriptors, b.descriptors, k=2)
        good = [m[0] for m in pairs if len(m) == 2 and m[0].distance < self.ratio * m[1].distance]
        if len(good) < self.min_inliers:
            return None
        src = a.points[[m.queryIdx for m in good]]
        dst = b.points[[m.trainIdx for m in good]]
        h, inliers = cv2.findHomography(src, dst, cv2.RANSAC, 4.0)
        if h is None or int(inliers.sum()) < self.min_inliers or not _plausible(h):
            return None
        return h / h[2, 2]


def _plausible(h: np.ndarray) -> bool:
    """Rule out wild fits: zoom within 2x either way, little perspective."""
    h = h / h[2, 2]
    det = np.linalg.det(h[:2, :2])
    return 0.25 < det < 4 and abs(h[2, 0]) < 2e-3 and abs(h[2, 1]) < 2e-3


def map_point(h: np.ndarray, x: float, y: float) -> tuple[float, float]:
    p = h @ np.array([x, y, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def scan_registered(
    path: str,
    detector: BallDetector,
    ref_times: Sequence[float],
    every: int = 3,
    registrar: Registrar | None = None,
    start_frame: int = 0,
    stop_frame: int | None = None,
) -> Iterator[tuple[float, BallObs | None, list[np.ndarray | None]]]:
    """Yield (time, ball, [frame -> reference homography per reference]) for every frame.

    The ball is found in every frame. Homographies are fitted every `every`th
    frame and linearly blended in between (the camera moves little in 0.1 s).
    `start_frame` and `stop_frame` (exclusive) scan one piece of the video, so a
    long game can be done in chunks and resumed.
    """
    reg = registrar or Registrar()
    cap, info = open_video(path)
    refs = []
    for t in ref_times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, round(t * info.fps))
        ok, frame = cap.read()
        if not ok:
            raise ValueError(f"{path}: no frame at reference time {t}s")
        refs.append(reg.features(frame))
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    pending: list[tuple[float, BallObs | None]] = []
    prev: list[np.ndarray | None] | None = None
    i = start_frame
    try:
        while stop_frame is None or i < stop_frame:
            ok, frame = cap.read()
            if not ok:
                break
            pending.append((i / info.fps, detector.detect(frame)))
            if (i - start_frame) % every == 0:
                f = reg.features(frame)
                cur = [reg.homography(f, r) for r in refs]
                yield from _blend(pending, prev, cur)
                pending, prev = [], cur
            i += 1
        yield from _blend(pending, prev, prev or [None] * len(refs))
    finally:
        cap.release()


def _blend(pending, prev, cur):
    """Assign homographies to frames since the last fit, ending at the current fit."""
    n = len(pending)
    for k, (t, obs) in enumerate(pending):
        f = (k + 1) / n
        hs = []
        for a, b in zip(prev or [None] * len(cur), cur, strict=True):
            if a is None or b is None:
                hs.append(b if k == n - 1 else None)
            else:
                hs.append((1 - f) * a + f * b)
        yield t, obs, hs
