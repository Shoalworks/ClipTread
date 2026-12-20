"""A small learned cap-colour classifier, trained on hand-labelled swimmer crops.

    # labels come from the page built by `capset page` (crop id -> red/white/unsure)
    uv run python -m cliptread_ml.capclf evaluate data/capset cap-labels.json
    uv run python -m cliptread_ml.capclf train data/capset cap-labels.json --out data/cap-model.json
    uv run python -m cliptread_ml.track_players clip.mp4 --cap-model data/cap-model.json ...

Caps are 10 to 15 pixels wide and compression turns red into maroon and white
into beige, so fixed HSV thresholds (`caps.cap_vote`) miss often. Here each crop
becomes a short vector of colour statistics of its non-water pixels (how much is
red, maroon, white, beige or skin under loose and strict thresholds, the biggest
blob of each, and a coarse hue/saturation/value histogram), and a logistic
regression in plain numpy learns red against white from the labels. "Unsure"
labels are left out of training and scoring.

`evaluate` splits by game: train on every game but one, test on the one left out,
for each game in turn, and prints per-class precision, recall and F1 next to the
colour rule on the same crops. A prediction may abstain (probability near 0.5);
that counts against recall, as the rule's "no blob found" does.

The model is a small JSON file of weights. It is trained on game film: keep it
out of git like the crops.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .caps import cap_vote, largest_blob
from .swimmers import WATER_HIGH, WATER_LOW, Box

CLASSES = ("white", "red")  # index 1 is the positive class of the regression
FEATURES_VERSION = 1


def _masks(hsv: np.ndarray) -> list[np.ndarray]:
    hue, sat, val = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    reddish = (hue <= 8) | (hue >= 160)
    return [
        reddish & (sat >= 130) & (val >= 60),  # red, as in caps.py
        reddish & (sat >= 70) & (val >= 35),  # maroon: red after compression
        (sat <= 45) & (val >= 190),  # white, as in caps.py
        (sat <= 80) & (val >= 150),  # beige: white after compression
        (hue >= 5) & (hue <= 25) & (sat >= 40) & (sat <= 170) & (val >= 80),  # skin
        val <= 60,  # dark: hair, ear guards, shadow
    ]


def features(img: np.ndarray, box: Box) -> np.ndarray:
    """Colour statistics of the non-water pixels inside `box` of a BGR image."""
    h, w = img.shape[:2]
    x1, y1 = int(max(0, box.x1)), int(max(0, box.y1))
    x2, y2 = int(min(w, box.x2)), int(min(h, box.y2))
    crop = img[y1:y2, x1:x2]
    n_masks = 6
    size = 2 * n_masks + 12 + 1
    if crop.size == 0:
        return np.zeros(size)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    water = cv2.inRange(hsv, np.array(WATER_LOW), np.array(WATER_HIGH)) > 0
    area = float(crop.shape[0] * crop.shape[1])
    keep = ~water
    n_keep = max(1, int(keep.sum()))
    out: list[float] = []
    for m in _masks(hsv):
        m = m & keep
        out.append(m.sum() / n_keep)  # share of non-water pixels
        out.append(np.sqrt(largest_blob(m, 0.25 * area) / area))  # biggest blob, as a length
    px = hsv[keep]
    if len(px):
        hue_w = px[:, 1].astype(float) / 255  # weigh hue by saturation: grey has no hue
        hue_hist, _ = np.histogram(px[:, 0], bins=6, range=(0, 180), weights=hue_w)
        hue_hist = hue_hist / max(1e-6, hue_w.sum())
        sat_hist = np.histogram(px[:, 1], bins=3, range=(0, 256))[0] / len(px)
        val_hist = np.histogram(px[:, 2], bins=3, range=(0, 256))[0] / len(px)
        out += [*hue_hist, *sat_hist, *val_hist]
    else:
        out += [0.0] * 12
    out.append(n_keep / area)
    return np.asarray(out, dtype=float)


@dataclass
class CapModel:
    """Logistic regression on standardised features: P(red) = sigmoid(w . z + b)."""

    mean: list[float]
    std: list[float]
    w: list[float]
    b: float
    abstain: float = 0.15  # no vote when |P(red) - 0.5| is below this
    classes: tuple[str, str] = CLASSES
    features_version: int = FEATURES_VERSION

    def prob_red(self, x: np.ndarray) -> np.ndarray:
        z = (np.atleast_2d(x) - np.asarray(self.mean)) / np.asarray(self.std)
        return 1.0 / (1.0 + np.exp(-(z @ np.asarray(self.w) + self.b)))

    def label(self, p: float) -> str | None:
        if abs(p - 0.5) < self.abstain:
            return None
        return self.classes[1] if p >= 0.5 else self.classes[0]

    def vote(self, img: np.ndarray, box: Box) -> str | None:
        """The cap colour of the swimmer in `box`, or None when unsure (like `cap_vote`)."""
        return self.label(float(self.prob_red(features(img, box))[0]))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self)) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> CapModel:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("features_version") != FEATURES_VERSION:
            raise ValueError(
                f"{path}: features version {d.get('features_version')} is not "
                f"{FEATURES_VERSION}; retrain the model"
            )
        d["classes"] = tuple(d["classes"])
        return cls(**d)


def fit(
    x: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 2000, lr: float = 0.5
) -> CapModel:
    """Fit a class-balanced, L2-regularised logistic regression by gradient descent.

    `y` is 1 for red, 0 for white. Classes are weighted equally whatever their counts.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-6] = 1.0
    z = (x - mean) / std
    n_pos, n_neg = max(1.0, y.sum()), max(1.0, (1 - y).sum())
    sw = np.where(y == 1, 0.5 / n_pos, 0.5 / n_neg)
    w = np.zeros(z.shape[1])
    b = 0.0
    for _ in range(steps):
        p = 1.0 / (1.0 + np.exp(-(z @ w + b)))
        g = sw * (p - y)
        w -= lr * (z.T @ g + l2 * w / len(y))
        b -= lr * g.sum()
    return CapModel(mean.tolist(), std.tolist(), w.tolist(), float(b))


# --- data and scoring -------------------------------------------------------------


def labelled_set(folder: str | Path, labels: dict[str, str]) -> list[tuple]:
    """(crop info, image, box in the image, label) for every red or white label."""
    from .capset import load_crop, load_manifest

    out = []
    for c in load_manifest(folder):
        lab = labels.get(c.id)
        if lab not in CLASSES:
            continue
        out.append((c, load_crop(folder, c), Box(*c.box_in_crop(), 1.0), lab))
    return out


def scores(truth: list[str], pred: list[str | None]) -> dict[str, dict[str, float]]:
    """Per-class precision, recall and F1. A None prediction is a miss for recall."""
    out = {}
    for cls in CLASSES:
        tp = sum(t == cls and p == cls for t, p in zip(truth, pred, strict=True))
        fp = sum(t != cls and p == cls for t, p in zip(truth, pred, strict=True))
        fn = sum(t == cls and p != cls for t, p in zip(truth, pred, strict=True))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        out[cls] = {"precision": prec, "recall": rec, "f1": f1, "n": tp + fn}
    out["accuracy"] = {
        "all": sum(t == p for t, p in zip(truth, pred, strict=True)) / max(1, len(truth)),
        "abstain": sum(p is None for p in pred) / max(1, len(pred)),
    }
    return out


def evaluate(folder: str | Path, labels: dict[str, str], l2: float = 1.0) -> dict:
    """Leave-one-game-out scores for the model and the colour rule, per test game."""
    data = labelled_set(folder, labels)
    games = sorted({c.game for c, *_ in data})
    x = np.array([features(img, box) for _, img, box, _ in data])
    y = np.array([lab == "red" for *_, lab in data], float)
    result = {}
    for g in games:
        test = np.array([c.game == g for c, *_ in data])
        if test.all() or len(set(y[~test])) < 2:
            continue
        model = fit(x[~test], y[~test], l2=l2)
        truth = [lab for (*_, lab), t in zip(data, test, strict=True) if t]
        probs = model.prob_red(x[test])
        model_pred = [model.label(float(p)) for p in probs]
        forced = [CLASSES[int(p >= 0.5)] for p in probs]
        rule_pred = [
            cap_vote(img, box, ("red", "white"))
            for (_, img, box, _), t in zip(data, test, strict=True)
            if t
        ]
        result[g] = {
            "train": f"games except {g} ({int((~test).sum())} crops)",
            "test_crops": int(test.sum()),
            "rule": scores(truth, rule_pred),
            "model": scores(truth, model_pred),
            "model_no_abstain": scores(truth, forced),
        }
    return result


def format_report(result: dict) -> str:
    lines = ["| Test game | Method | Class | Precision | Recall | F1 | n |", "|" + "---|" * 7]
    for g, r in result.items():
        for method in ("rule", "model", "model_no_abstain"):
            s = r[method]
            for cls in CLASSES:
                c = s[cls]
                lines.append(
                    f"| {g} | {method} | {cls} | {c['precision']:.2f} | {c['recall']:.2f} "
                    f"| {c['f1']:.2f} | {c['n']} |"
                )
            a = s["accuracy"]
            lines.append(
                f"| {g} | {method} | accuracy | | | {a['all']:.2f} | abstain {a['abstain']:.2f} |"
            )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cliptread_ml.capclf", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("train", "evaluate"):
        p = sub.add_parser(name)
        p.add_argument("dir", help="crop folder from `capset export`")
        p.add_argument("labels", help="labels JSON from the labelling page")
        p.add_argument("--l2", type=float, default=1.0)
        if name == "train":
            p.add_argument("--out", required=True, help="model JSON (keep out of git)")
        else:
            p.add_argument("--json", help="also write the scores here")
    args = ap.parse_args(argv)
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))

    if args.cmd == "evaluate":
        result = evaluate(args.dir, labels, args.l2)
        print(format_report(result))
        if args.json:
            Path(args.json).write_text(json.dumps(result, indent=1) + "\n")
        return 0
    data = labelled_set(args.dir, labels)
    x = np.array([features(img, box) for _, img, box, _ in data])
    y = np.array([lab == "red" for *_, lab in data], float)
    if len(set(y)) < 2:
        print("need both red and white labels", file=sys.stderr)
        return 1
    model = fit(x, y, l2=args.l2)
    model.save(args.out)
    print(f"trained on {len(y)} crops ({int(y.sum())} red) -> {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
