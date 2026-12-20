"""Find swimmers in a frame.

A pretrained COCO person detector (RF-DETR) finds people, then two water-polo
specific clean-ups run on its output:

1. Keep only people in the water. Benches, referees and the crowd are people
   too; a swimmer is surrounded by pool, so we keep a box only when most of the
   ring around it is water-coloured.
2. One box per swimmer. In the water the model often returns a head box, a
   body box, and a box around two swimmers side by side; `dedupe_boxes`
   keeps one box for each swimmer.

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


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a.x2, b.x2) - max(a.x1, b.x1))
    iy = max(0.0, min(a.y2, b.y2) - max(a.y1, b.y1))
    inter = ix * iy
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def dedupe_boxes(
    boxes: list[Box],
    min_overlap: float = 0.6,
    child_inside: float = 0.8,
    child_max_share: float = 0.7,
    child_max_iou: float = 0.2,
    child_min_height: float = 0.6,
) -> list[Box]:
    """One box per swimmer from the detector's overlapping guesses.

    In the water the detector often returns, for the same people, a head box,
    a body box and one box around two swimmers side by side. Two rules:

    1. Best score first, a box mostly inside (`min_overlap` of the smaller) a
       box already kept is dropped: a head inside its body, or a pair box
       around two swimmers that were already found.
    2. A kept box that holds two or more separate smaller boxes (each at least
       `child_inside` inside it, at most `child_max_share` of its area, at
       least `child_min_height` of its height, and not overlapping each
       other) is a pair box, and is replaced by them. The height rule keeps a
       head and an arm from splitting one swimmer.

    Boxes are never unioned, because a union of overlapping guesses grows
    into one box around a whole group of swimmers.
    """
    ranked = sorted(boxes, key=lambda b: -b.score)
    kept: list[Box] = []
    for b in ranked:
        if not any(overlap_of_smaller(b, k) >= min_overlap for k in kept):
            kept.append(b)

    out: list[Box] = []
    for k in kept:
        children: list[Box] = []
        for c in ranked:
            too_big = c.area > child_max_share * k.area
            if c is k or too_big or (c.y2 - c.y1) < child_min_height * (k.y2 - k.y1):
                continue
            if overlap_of_smaller(c, k) < child_inside:
                continue
            if all(iou(c, o) <= child_max_iou and overlap_of_smaller(c, o) < 0.5 for o in children):
                children.append(c)
        out.extend(children if len(children) >= 2 else [k])
    # splitting can bring back a box that another kept box already covers
    final: list[Box] = []
    for b in sorted(out, key=lambda b: -b.score):
        if not any(overlap_of_smaller(b, f) >= min_overlap for f in final):
            final.append(b)
    return final


def find_swimmers(
    frame: np.ndarray,
    detector: PersonDetector,
    min_water: float = 0.5,
    min_overlap: float = 0.6,
) -> list[Box]:
    """People in the water, one box per swimmer."""
    mask = water_mask(frame)
    people = [b for b in detector.detect(frame) if water_around(mask, b) >= min_water]
    return dedupe_boxes(people, min_overlap)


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
