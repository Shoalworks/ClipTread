"""Ball finder backed by a trained YOLO model (Ultralytics).

Drop-in replacement for `WaterBallDetector`: `detect(frame) -> BallObs | None`.
Train the weights with `scripts/train_ball.py` (see ml/README.md).

`ultralytics` is an optional dependency (`uv sync --extra yolo`, or
`pip install ultralytics`), imported only when a detector is built from weights,
so the rest of the package and the tests run without it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .ball import BallObs


def _as_array(x: Any) -> np.ndarray:
    """Torch tensor (possibly on the GPU) or array-like -> numpy."""
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):
        x = x.numpy()
    return np.asarray(x, dtype=float)


class YoloBallDetector:
    """Most confident ball box, preferring boxes near the last sighting.

    Tracking works like `WaterBallDetector`: once the ball has been seen, boxes
    further than `gate` frame widths per frame from it are ignored (the gate
    widens with each missed frame), and nearer boxes rank higher. After
    `forget_after` missed frames the last position is dropped and any box counts.
    Distances are in frame pixels, so a fast camera pan can trip the gate; the
    gate is wide enough for normal panning.
    """

    def __init__(
        self,
        weights: str | None = None,
        conf: float = 0.25,
        imgsz: int = 1280,
        *,
        model: Any = None,
        device: str | int | None = None,
        ball_class: int = 0,
        gate: float = 0.08,
        forget_after: int = 20,
    ) -> None:
        if model is None:
            if weights is None:
                raise ValueError("give weights (path to best.pt) or a model")
            from ultralytics import YOLO  # lazy: optional dependency

            model = YOLO(weights)
        self.model = model
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self.ball_class = ball_class
        self.gate = gate
        self.forget_after = forget_after
        self._last: tuple[float, float] | None = None
        self._missed = 0

    def _boxes(self, frame: np.ndarray) -> list[BallObs]:
        kwargs: dict[str, Any] = {
            "conf": self.conf,
            "imgsz": self.imgsz,
            "classes": [self.ball_class],
            "verbose": False,
        }
        if self.device is not None:
            kwargs["device"] = self.device
        results = self.model.predict(frame, **kwargs)
        if not results:
            return []
        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = _as_array(boxes.xyxy).reshape(-1, 4)
        confs = _as_array(boxes.conf).reshape(-1)
        out = []
        for (x1, y1, x2, y2), c in zip(xyxy, confs, strict=True):
            r = ((x2 - x1) + (y2 - y1)) / 4  # half the mean side
            out.append(BallObs(float(x1 + x2) / 2, float(y1 + y2) / 2, float(r), float(c)))
        return out

    def detect(self, frame: np.ndarray) -> BallObs | None:
        w = frame.shape[1]
        best: tuple[float, BallObs] | None = None
        for b in self._boxes(frame):
            rank = b.score
            if self._last is not None:
                d = np.hypot(b.x - self._last[0], b.y - self._last[1]) / w
                if d > self.gate * (self._missed + 1):
                    continue
                rank -= 2.0 * d
            if best is None or rank > best[0]:
                best = (rank, b)

        if best is None:
            self._missed += 1
            if self._missed > self.forget_after:
                self._last = None
            return None
        self._missed = 0
        self._last = (best[1].x, best[1].y)
        return best[1]
