"""Measure how the camera moved between two frames.

The game camera pans and zooms to follow play. Before matching swimmers from
one frame to the next, the tracker moves last frame's boxes by the camera's
motion, so a pan doesn't look like every swimmer jumping sideways.

We match ORB corners between the two frames and fit a similarity transform
(shift, zoom, small rotation) with RANSAC. Swimmers and ripples move on their
own, RANSAC treats them as outliers as long as most corners sit on the deck,
the lane lines and the walls.
"""

from __future__ import annotations

import cv2
import numpy as np

IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


class CameraMotion:
    def __init__(self, scale: float = 0.5, features: int = 1500, min_inliers: int = 25) -> None:
        self.scale = scale
        self.min_inliers = min_inliers
        self.orb = cv2.ORB_create(nfeatures=features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._prev: tuple[list, np.ndarray] | None = None

    def update(self, frame: np.ndarray) -> np.ndarray:
        """2x3 transform taking points in the previous frame to this frame.

        Returns the identity for the first frame or when matching fails.
        """
        small = cv2.resize(frame, None, fx=self.scale, fy=self.scale)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        kp, desc = self.orb.detectAndCompute(gray, None)
        prev, self._prev = self._prev, (kp, desc)
        if prev is None or desc is None or prev[1] is None:
            return IDENTITY.copy()
        matches = self.matcher.match(prev[1], desc)
        if len(matches) < self.min_inliers:
            return IDENTITY.copy()
        src = np.float32([prev[0][m.queryIdx].pt for m in matches])
        dst = np.float32([kp[m.trainIdx].pt for m in matches])
        a, inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC)
        if a is None or inliers is None or int(inliers.sum()) < self.min_inliers:
            return IDENTITY.copy()
        a[:, 2] /= self.scale  # back to full-resolution pixels
        return a


def warp_box(box: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Apply a 2x3 similarity transform to an [x1, y1, x2, y2] box."""
    pts = np.array([[box[0], box[1]], [box[2], box[3]]], dtype=float)
    moved = pts @ a[:, :2].T + a[:, 2]
    return np.array([*moved.min(axis=0), *moved.max(axis=0)])
