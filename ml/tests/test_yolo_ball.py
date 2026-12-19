from types import SimpleNamespace

import numpy as np
import pytest

from cliptread_ml.cli import build_parser, main, make_detector
from cliptread_ml.yolo_ball import YoloBallDetector

FRAME = np.zeros((1080, 1920, 3), np.uint8)


class Boxes(SimpleNamespace):
    def __len__(self):
        return len(self.conf)


class Model:
    """Stands in for ultralytics.YOLO: returns queued boxes, one list per call."""

    def __init__(self, *calls):
        self.calls = list(calls)
        self.kwargs = None

    def predict(self, frame, **kwargs):
        self.kwargs = kwargs
        boxes = self.calls.pop(0)
        xyxy = np.array([b[:4] for b in boxes], float).reshape(-1, 4)
        conf = np.array([b[4] for b in boxes], float)
        return [SimpleNamespace(boxes=Boxes(xyxy=xyxy, conf=conf))]


def test_box_becomes_ball_obs():
    det = YoloBallDetector(model=Model([(100, 200, 130, 220, 0.9)]), conf=0.3, imgsz=960)
    o = det.detect(FRAME)
    assert (o.x, o.y) == (115, 210)
    assert o.radius == pytest.approx(12.5)  # half of mean side (30 + 20) / 2
    assert o.score == pytest.approx(0.9)
    assert det.model.kwargs["conf"] == 0.3 and det.model.kwargs["imgsz"] == 960


def test_no_boxes_is_none():
    assert YoloBallDetector(model=Model([])).detect(FRAME) is None


def test_most_confident_box_without_history():
    det = YoloBallDetector(model=Model([(0, 0, 20, 20, 0.4), (500, 500, 520, 520, 0.8)]))
    assert det.detect(FRAME).x == 510


def test_prefers_box_near_last_sighting():
    near = (1000, 500, 1020, 520, 0.6)
    far = (200, 500, 220, 520, 0.9)  # 0.4 fw away: outside the gate
    det = YoloBallDetector(model=Model([(990, 500, 1010, 520, 0.9)], [near, far]))
    det.detect(FRAME)
    assert det.detect(FRAME).x == 1010


def test_gate_widens_then_forgets():
    far = (200, 500, 220, 520, 0.9)
    det = YoloBallDetector(
        model=Model([(1000, 500, 1020, 520, 0.9)], [far], [], [far]), forget_after=1
    )
    det.detect(FRAME)
    assert det.detect(FRAME) is None  # too far, one miss
    assert det.detect(FRAME) is None  # second miss -> last position forgotten
    assert det.detect(FRAME).x == 210


def test_needs_weights_or_model():
    with pytest.raises(ValueError):
        YoloBallDetector()


def test_cli_parses_yolo_options():
    args = build_parser().parse_args(
        ["detect-shots", "v.mp4", "--goals", "g.json", "--detector", "yolo", "--weights", "b.pt",
         "--conf", "0.4", "--imgsz", "960"]
    )  # fmt: skip
    assert (args.detector, args.weights, args.conf, args.imgsz) == ("yolo", "b.pt", 0.4, 960)


def test_cli_yolo_without_weights_errors():
    with pytest.raises(SystemExit):
        main(["detect-shots", "v.mp4", "--goals", "g.json", "--detector", "yolo"])


def test_make_detector_default_is_water():
    args = build_parser().parse_args(["detect-shots", "v.mp4", "--goals", "g.json"])
    assert type(make_detector(args)).__name__ == "WaterBallDetector"
