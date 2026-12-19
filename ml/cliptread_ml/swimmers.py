"""Find swimmers in a frame.

A pretrained COCO person detector (RF-DETR) finds people, then two water-polo
specific clean-ups run on its output:

1. Keep only people in the water. Benches, referees and the crowd are people
   too; a swimmer is surrounded by pool, so we keep a box only when most of the
   ring around it is water-coloured.
2. Merge fragments. In the water the model often returns a head box and a
   body box for the same swimmer; boxes that mostly overlap become one.

The detector is optional (`uv sync --extra players`) and imported lazily, so
the rest of the pipeline and its tests run without PyTorch. Anything with
`detect(frame) -> list[Box]` can replace it, for example a model fine-tuned on
our own footage later.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

# Pool water in OpenCV HSV (H 0..180): cyan to blue, fairly saturated.
WATER_LOW = (80, 50, 60)
WATER_HIGH = (115, 255, 255)


@dataclass(frozen=True)
class Box:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float

    @property
    def area(self) -> float:
        return max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)

    def as_array(self) -> np.ndarray:
        return np.array([self.x1, self.y1, self.x2, self.y2], dtype=float)


class PersonDetector(Protocol):
    def detect(self, frame: np.ndarray) -> list[Box]: ...


def water_mask(frame: np.ndarray) -> np.ndarray:
    """Boolean mask of pool-water pixels in a BGR frame."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, np.array(WATER_LOW), np.array(WATER_HIGH)) > 0


def water_around(mask: np.ndarray, box: Box, pad: float = 0.35) -> float:
    """Share of water pixels in a ring around the box (box grown by `pad` per side)."""
    h, w = mask.shape
    bw, bh = box.x2 - box.x1, box.y2 - box.y1
    ox1, oy1 = int(max(0, box.x1 - pad * bw)), int(max(0, box.y1 - pad * bh))
    ox2, oy2 = int(min(w, box.x2 + pad * bw)), int(min(h, box.y2 + pad * bh))
    outer = mask[oy1:oy2, ox1:ox2]
    if outer.size == 0:
        return 0.0
    ix1, iy1 = int(max(0, box.x1)), int(max(0, box.y1))
    ix2, iy2 = int(min(w, box.x2)), int(min(h, box.y2))
    inner = mask[iy1:iy2, ix1:ix2]
    ring_px = outer.size - inner.size
    if ring_px <= 0:
        return float(outer.mean())
    return float((outer.sum() - inner.sum()) / ring_px)


def overlap_of_smaller(a: Box, b: Box) -> float:
    """Intersection area divided by the smaller box's area."""
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    smaller = min(a.area, b.area)
    return ix * iy / smaller if smaller > 0 else 0.0


def merge_fragments(boxes: list[Box], min_overlap: float = 0.6) -> list[Box]:
    """Merge boxes that mostly overlap into their union, keeping the best score."""
    out = sorted(boxes, key=lambda b: -b.score)
    changed = True
    while changed:
        changed = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, b = out[i], out[j]
                if overlap_of_smaller(a, b) >= min_overlap:
                    out[i] = Box(
                        min(a.x1, b.x1),
                        min(a.y1, b.y1),
                        max(a.x2, b.x2),
                        max(a.y2, b.y2),
                        max(a.score, b.score),
                    )
                    del out[j]
                    changed = True
                    break
            if changed:
                break
    return out


def find_swimmers(
    frame: np.ndarray,
    detector: PersonDetector,
    min_water: float = 0.5,
    min_overlap: float = 0.6,
) -> list[Box]:
    """People in the water, with head and body fragments merged."""
    mask = water_mask(frame)
    people = [b for b in detector.detect(frame) if water_around(mask, b) >= min_water]
    return merge_fragments(people, min_overlap)


class RFDETRPersonDetector:
    """COCO-pretrained RF-DETR, people only. Needs the `players` extra."""

    SIZES = ("nano", "small", "medium", "base", "large")

    def __init__(self, size: str = "medium", threshold: float = 0.2) -> None:
        if size not in self.SIZES:
            raise ValueError(f"size must be one of {self.SIZES}")
        try:
            import rfdetr
            from rfdetr.assets.coco_classes import COCO_CLASSES
        except ImportError as e:  # pragma: no cover - depends on the optional extra
            raise ImportError("install the detector with: uv sync --extra players") from e
        self.model = getattr(rfdetr, f"RFDETR{size.capitalize()}")()
        self.person_id = next(k for k, v in COCO_CLASSES.items() if v == "person")
        self.threshold = threshold

    def detect(self, frame: np.ndarray) -> list[Box]:  # pragma: no cover - needs weights
        det = self.model.predict(frame[:, :, ::-1].copy(), threshold=self.threshold)
        keep = det.class_id == self.person_id
        return [
            Box(float(x1), float(y1), float(x2), float(y2), float(s))
            for (x1, y1, x2, y2), s in zip(det.xyxy[keep], det.confidence[keep], strict=True)
        ]
