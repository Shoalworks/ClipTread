"""Find the ball in each frame.

This is a deliberately simple baseline so the shot logic can be built and
tested before a detector is fine-tuned: water polo balls are bright yellow,
so we threshold yellow in HSV, keep round blobs of a plausible size, and pick
the one closest to where the ball was last seen.

Known weaknesses (to be replaced by a trained detector, see the plan):
yellow caps, yellow lane ropes or signage, splash hiding the ball, and the
ball being held under water.

Anything that yields `BallObs` per frame can replace this module, so a
trained model only needs to implement `detect(frame) -> BallObs | None`.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np


@dataclass(frozen=True)
class BallObs:
    x: float  # pixel centre
    y: float
    radius: float
    score: float  # 0..1, how ball-like the blob is


class BallDetector(Protocol):
    def detect(self, frame: np.ndarray) -> BallObs | None: ...


@dataclass
class YellowBallDetector:
    # HSV ranges in OpenCV units (H 0..180). Mikasa/KAP7 yellow sits around H 20..35.
    hsv_low: tuple[int, int, int] = (18, 110, 120)
    hsv_high: tuple[int, int, int] = (38, 255, 255)
    # Ball radius as a fraction of frame width. 0.002..0.02 covers far to near at 1080p.
    min_radius_frac: float = 0.002
    max_radius_frac: float = 0.02
    min_circularity: float = 0.55
    _last: BallObs | None = None

    def detect(self, frame: np.ndarray) -> BallObs | None:
        h, w = frame.shape[:2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(self.hsv_low), np.array(self.hsv_high))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best: tuple[float, BallObs] | None = None
        for c in contours:
            area = cv2.contourArea(c)
            if area <= 0:
                continue
            (cx, cy), r = cv2.minEnclosingCircle(c)
            if not (self.min_radius_frac * w <= r <= self.max_radius_frac * w):
                continue
            perim = cv2.arcLength(c, True)
            circularity = 4 * np.pi * area / (perim * perim) if perim > 0 else 0.0
            if circularity < self.min_circularity:
                continue
            obs = BallObs(float(cx), float(cy), float(r), float(min(circularity, 1.0)))
            # Prefer round blobs near the previous ball position.
            rank = obs.score
            if self._last is not None:
                d = np.hypot(cx - self._last.x, cy - self._last.y) / w
                rank -= 2.0 * d
            if best is None or rank > best[0]:
                best = (rank, obs)

        self._last = best[1] if best else self._last
        return best[1] if best else None


@dataclass
class VideoInfo:
    fps: float
    width: int
    height: int
    frame_count: int

    @property
    def duration(self) -> float:
        return self.frame_count / self.fps if self.fps else 0.0


def open_video(path: str) -> tuple[cv2.VideoCapture, VideoInfo]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise OSError(f"cannot open video: {path}")
    info = VideoInfo(
        fps=cap.get(cv2.CAP_PROP_FPS) or 30.0,
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    return cap, info


def scan_video(
    path: str, detector: BallDetector, every: int = 1
) -> Iterator[tuple[float, BallObs | None]]:
    """Yield (time_seconds, observation) for every `every`-th frame.

    Assumes constant frame rate. Phone video is often variable frame rate, so
    normalise it first (see README: ffmpeg -vf fps=30).
    """
    cap, info = open_video(path)
    i = 0
    try:
        while True:
            ok = cap.grab()
            if not ok:
                break
            if i % every == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield i / info.fps, detector.detect(frame)
            i += 1
    finally:
        cap.release()
