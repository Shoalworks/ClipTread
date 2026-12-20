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

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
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
class WaterBallDetector:
    """Yellow ball, but only inside the pool water and not sitting still.

    Tested on side-on high school film where `YellowBallDetector` mostly locked
    onto yellow cones, bags and wall paint on the deck. This one keeps blobs
    inside the largest blue region (the water, widened so a ball in the air or
    on a hand still counts), drops long thin blobs (rope floats, painted lines)
    and blobs that stay at the same pool position for over a second (things
    floating or lying around), and only follows blobs a plausible distance
    from the last sighting. Sizes are in pixels at 960 px width and scale with
    the frame.
    """

    hsv_low: tuple[int, int, int] = (18, 90, 100)
    hsv_high: tuple[int, int, int] = (38, 255, 255)
    water_low: tuple[int, int, int] = (85, 50, 60)
    water_high: tuple[int, int, int] = (115, 255, 255)
    water_margin: float = 12.0  # px the water region is widened by (below its far edge)
    far_edge_margin: float = 4.0  # px above the far edge of the water (deck and wall)
    min_radius: float = 2.5
    max_radius: float = 11.0
    min_area: float = 12.0
    min_circularity: float = 0.4
    min_fill: float = 0.3  # blob area / enclosing circle area
    max_aspect: float = 2.2
    edge: float = 4.0  # px; blobs touching the frame edge are cut-off deck objects
    static_frames: int = 45  # history used to spot static blobs
    static_share: float = 0.6  # seen at the same pool position this often -> static
    static_tol: float = 5.0  # px
    gate: float = 0.08  # fw per frame a tracked ball may move
    forget_after: int = 20  # missed frames before the last position is forgotten
    _prev: np.ndarray | None = None
    _pan: np.ndarray = field(default_factory=lambda: np.zeros(2))
    _hist: deque[list[tuple[float, float]]] = field(default_factory=deque)
    _last: tuple[float, float] | None = None
    _missed: int = 0

    def water_mask(self, hsv: np.ndarray) -> np.ndarray:
        h, w = hsv.shape[:2]
        s = w / 960
        small = cv2.resize(hsv, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
        m = cv2.inRange(small, np.array(self.water_low), np.array(self.water_high))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
        if n <= 1:
            return np.zeros((h, w), np.uint8)
        biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = np.where(labels == biggest, 255, 0).astype(np.uint8)
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        m = np.zeros_like(m)
        cv2.drawContours(m, contours, -1, 255, -1)  # fill holes: players, ball, splash
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)

        def grow(px: float) -> np.ndarray:
            k = 2 * max(1, round(px * s)) + 1
            return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))

        has_water = m.max(axis=0) > 0
        far_edge = np.where(has_water, m.argmax(axis=0), h)
        below = np.arange(h)[:, None] >= far_edge[None, :]
        return np.where(below, grow(self.water_margin), grow(self.far_edge_margin))

    def _camera_shift(self, frame: np.ndarray) -> np.ndarray:
        """How far the picture moved since the last frame (pixels), by phase correlation."""
        small = cv2.resize(frame, (240, 135), interpolation=cv2.INTER_AREA)
        g = np.float32(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
        prev, self._prev = self._prev, g
        if prev is None:
            return np.zeros(2)
        (dx, dy), _ = cv2.phaseCorrelate(prev, g)
        return np.array([dx, dy]) * frame.shape[1] / 240

    def _blobs(self, frame: np.ndarray) -> list[BallObs]:
        h, w = frame.shape[:2]
        s = w / 960
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(self.hsv_low), np.array(self.hsv_high))
        mask = cv2.bitwise_and(mask, self.water_mask(hsv))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.min_area * s * s:
                continue
            (cx, cy), r = cv2.minEnclosingCircle(c)
            if not (self.min_radius * s <= r <= self.max_radius * s):
                continue
            perim = cv2.arcLength(c, True)
            circ = 4 * np.pi * area / (perim * perim) if perim > 0 else 0.0
            if circ < self.min_circularity or area / (np.pi * r * r) < self.min_fill:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            e = self.edge * s
            if bx < e or by < e or bx + bw > w - e or by + bh > h - e:
                continue
            _, (rw, rh), _ = cv2.minAreaRect(c)
            if max(rw, rh) > self.max_aspect * max(min(rw, rh), 1.0):
                continue
            out.append(BallObs(float(cx), float(cy), float(r), float(min(circ, 1.0))))
        return out

    def detect(self, frame: np.ndarray) -> BallObs | None:
        w = frame.shape[1]
        self._pan = self._pan + self._camera_shift(frame)
        blobs = self._blobs(frame)
        # Positions relative to the pool, so a pan doesn't make a static object look moving.
        pool = [(b.x - self._pan[0], b.y - self._pan[1]) for b in blobs]
        tol = self.static_tol * w / 960

        def is_static(px: float, py: float) -> bool:
            if len(self._hist) < 10:
                return False
            hits = sum(
                any(abs(px - x) < tol and abs(py - y) < tol for x, y in f) for f in self._hist
            )
            return hits >= self.static_share * len(self._hist)

        best: tuple[float, BallObs, tuple[float, float]] | None = None
        for b, p in zip(blobs, pool, strict=True):
            if is_static(*p):
                continue
            rank = b.score
            if self._last is not None:
                d = np.hypot(p[0] - self._last[0], p[1] - self._last[1]) / w
                if d > self.gate * (self._missed + 1):
                    continue
                rank -= 2.0 * d
            if best is None or rank > best[0]:
                best = (rank, b, p)
        self._hist.append(pool)
        if len(self._hist) > self.static_frames:
            self._hist.popleft()

        if best is None:
            self._missed += 1
            if self._missed > self.forget_after:
                self._last = None
            return None
        self._missed = 0
        self._last = best[2]
        return best[1]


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
    path: str,
    detector: BallDetector,
    every: int = 1,
    start_frame: int = 0,
    stop_frame: int | None = None,
) -> Iterator[tuple[float, BallObs | None]]:
    """Yield (time_seconds, observation) for every `every`-th frame.

    Assumes constant frame rate. Phone video is often variable frame rate, so
    normalise it first (see README: ffmpeg -vf fps=30). `start_frame` and
    `stop_frame` (exclusive) scan one piece of the video.
    """
    cap, info = open_video(path)
    if start_frame:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    i = start_frame
    try:
        while stop_frame is None or i < stop_frame:
            ok = cap.grab()
            if not ok:
                break
            if (i - start_frame) % every == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                yield i / info.fps, detector.detect(frame)
            i += 1
    finally:
        cap.release()
