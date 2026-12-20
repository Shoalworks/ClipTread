"""Synthetic swimmers that cross, to count ID swaps against known truth.

We have no hand-labelled IDs on real film yet, so this makes up detections
the way the real detector gives them, for swimmers whose paths are made to
cross, and scores a tracker against the swimmers it came from:

- Pairs of swimmers are put on paths that cross at a random time and angle
  (from overtaking to head-on), half of them of the same team. Paths bend a
  little and speed changes, as real swimmers do.
- Boxes are noisy: the centre jitters, the size jitters, and sometimes only
  the head is boxed. Some detections are missed at random.
- When two swimmers overlap, the one further from the camera (higher in the
  picture) is often hidden or found with a low score, and sometimes one box
  is drawn around both (labelled as the nearer swimmer).
- The camera pans slowly; the tracker gets the pan with a little error.
- Each box gets a cap-colour vote half of the time, right 80% of the time,
  and an appearance vector: its team's colour plus a small per-swimmer part
  plus noise.

    uv run python -m cliptread_ml.swapsim            # old vs new matcher table

Guesses, not measurements: every number in `SimParams`. The benchmark shows
whether a tracker change helps on crossings; real film decides if it is enough.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .swimmers import Box
from .tracking import StitchParams, Track, Tracker, TrackParams, stitch_tracks

TEAMS = ("red", "white")


@dataclass(frozen=True)
class SimParams:
    pairs: int = 4  # crossing pairs per scene
    frames: int = 120  # sampled frames (12 s at 10 fps)
    width: int = 1920
    height: int = 1080
    size: tuple[float, float] = (36.0, 64.0)  # box height range in px
    speed: tuple[float, float] = (0.12, 0.35)  # box heights per sampled frame
    turn: float = 0.03  # heading drift, radians per frame
    centre_noise: float = 0.06  # in box heights
    size_noise: float = 0.08  # relative
    head_box: float = 0.1  # chance a box covers only the head
    miss: float = 0.07  # chance a visible swimmer is not found
    overlap: float = 0.8  # centres closer than this many box heights overlap
    hidden: float = 0.5  # chance the far swimmer of an overlapping pair is not found
    merged: float = 0.25  # chance an overlapping pair comes out as one box
    vote: float = 0.5  # chance a box gets a cap-colour vote
    vote_right: float = 0.8
    pan: float = 6.0  # peak camera pan, px per frame
    feature_dim: int = 8
    feature_team: float = 1.0  # size of the team part of the appearance vector
    feature_own: float = 0.3  # per-swimmer part
    feature_noise: float = 0.5  # per-frame noise


@dataclass
class Scene:
    """Detections per frame, with the true swimmer of every box."""

    boxes: list[list[Box]] = field(default_factory=list)
    labels: list[list[str | None]] = field(default_factory=list)
    features: list[list[np.ndarray]] = field(default_factory=list)
    cameras: list[np.ndarray] = field(default_factory=list)  # 2x3, previous frame -> this
    to_ref: dict[int, np.ndarray] = field(default_factory=dict)
    truth: dict[int, int] = field(default_factory=dict)  # id(box) -> swimmer


def make_scene(seed: int, p: SimParams | None = None) -> Scene:
    p = p or SimParams()
    rng = np.random.default_rng(seed)
    n = 2 * p.pairs
    t = np.arange(p.frames)
    heights = rng.uniform(*p.size, n)
    teams = []
    pos = np.zeros((n, p.frames, 2))
    for k in range(p.pairs):
        tc = rng.uniform(0.3, 0.7) * p.frames
        meet = rng.uniform([0.25 * p.width, 0.3 * p.height], [0.75 * p.width, 0.8 * p.height])
        rel = np.deg2rad(rng.uniform(20, 180)) * rng.choice([-1, 1])
        base = rng.uniform(0, 2 * np.pi)
        same = rng.random() < 0.5
        first = TEAMS[rng.integers(2)]
        teams += [first, first if same else TEAMS[1 - TEAMS.index(first)]]
        for j, heading in enumerate((base, base + rel)):
            i = 2 * k + j
            # heading drifts and speed changes, both pinned so the paths meet at tc
            dh = np.cumsum(rng.normal(0, p.turn, p.frames))
            dh -= dh[int(tc)]
            speed = rng.uniform(*p.speed) * heights[i]
            speed = speed * (1 + 0.3 * np.sin(2 * np.pi * t / rng.uniform(40, 120) + rng.random()))
            step = np.stack([np.cos(heading + dh), np.sin(heading + dh)], 1) * speed[:, None]
            path = np.cumsum(step, 0)
            pos[i] = path - path[int(tc)] + meet
    team_vec = {c: rng.normal(0, 1, p.feature_dim) * p.feature_team for c in TEAMS}
    own = rng.normal(0, 1, (n, p.feature_dim)) * p.feature_own

    scene = Scene()
    shift = 0.0
    ref = np.eye(3)
    phase = rng.uniform(0, 2 * np.pi)
    for f in range(p.frames):
        dx = p.pan * np.sin(2 * np.pi * f / 90 + phase)
        shift += dx
        cam = np.array([[1.0, 0, -dx], [0, 1.0, 0]])
        noisy = cam.copy()
        noisy[:, 2] += rng.normal(0, 1.0, 2)
        scene.cameras.append(noisy if f else np.array([[1.0, 0, 0], [0, 1.0, 0]]))
        ref = ref @ np.linalg.inv(np.vstack([scene.cameras[-1], [0, 0, 1]]))
        scene.to_ref[f] = ref
        centres = pos[:, f] - [shift, 0]
        frame_boxes: list[Box] = []
        frame_truth: list[int] = []
        drop: set[int] = set()
        merged: dict[int, int] = {}  # near swimmer -> far swimmer drawn in one box
        for a in range(n):
            for b in range(a + 1, n):
                d = np.linalg.norm(centres[a] - centres[b])
                if d > p.overlap * (heights[a] + heights[b]) / 2:
                    continue
                far, near = (a, b) if centres[a, 1] < centres[b, 1] else (b, a)
                r = rng.random()
                if r < p.merged:
                    merged[near] = far
                    drop.add(far)
                elif r < p.merged + p.hidden:
                    drop.add(far)
        for i in range(n):
            if i in drop or rng.random() < p.miss:
                continue
            h = heights[i] * (1 + rng.normal(0, p.size_noise))
            w = 0.9 * heights[i] * (1 + rng.normal(0, p.size_noise))
            cx, cy = centres[i] + rng.normal(0, p.centre_noise * heights[i], 2)
            x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            if rng.random() < p.head_box:
                y2 = y1 + 0.5 * h
            score = rng.uniform(0.5, 0.95)
            if i in merged:
                o = merged[i]
                oc, oh = centres[o], heights[o]
                x1, y1 = min(x1, oc[0] - 0.45 * oh), min(y1, oc[1] - oh / 2)
                x2, y2 = max(x2, oc[0] + 0.45 * oh), max(y2, oc[1] + oh / 2)
                score = rng.uniform(0.4, 0.8)
            elif any(
                np.linalg.norm(centres[i] - centres[j]) < p.overlap * heights[i]
                for j in range(n)
                if j != i
            ):
                score = rng.uniform(0.25, 0.7)
            if x2 < 0 or x1 > p.width or y2 < 0 or y1 > p.height:
                continue
            frame_boxes.append(Box(float(x1), float(y1), float(x2), float(y2), float(score)))
            frame_truth.append(i)
        labels: list[str | None] = []
        feats = []
        for i in frame_truth:
            if rng.random() < p.vote:
                right = rng.random() < p.vote_right
                labels.append(teams[i] if right else TEAMS[1 - TEAMS.index(teams[i])])
            else:
                labels.append(None)
            feats.append(
                team_vec[teams[i]] + own[i] + rng.normal(0, p.feature_noise, p.feature_dim)
            )
        for b, i in zip(frame_boxes, frame_truth, strict=True):
            scene.truth[id(b)] = i
        scene.boxes.append(frame_boxes)
        scene.labels.append(labels)
        scene.features.append(feats)
    return scene


def _lasting(who: list[int], min_run: int) -> list[int]:
    """The swimmers a track follows, dropping visits shorter than `min_run` boxes."""
    runs: list[list[int]] = []
    for w in who:
        if runs and runs[-1][0] == w:
            runs[-1][1] += 1
        else:
            runs.append([w, 1])
    kept: list[int] = []
    for w, n in runs:
        if (n >= min_run or len(runs) == 1) and (not kept or kept[-1] != w):
            kept.append(w)
    return kept


@dataclass
class Score:
    swaps: int = 0  # the ID moved to another swimmer and stayed at least `min_run` boxes
    blips: int = 0  # every change of swimmer, also a box or two taken from a neighbour
    id_switches: int = 0  # a swimmer's track changed (MOT IDSW: swaps and breaks)
    fragments: int = 0  # extra tracks per swimmer beyond the first, counting stays of `min_run`+
    tracks: int = 0
    swimmers: int = 0

    def __add__(self, o: Score) -> Score:
        return Score(*(a + b for a, b in zip(vars(self).values(), vars(o).values(), strict=True)))


def score_tracks(tracks: list[Track], truth: dict[int, int], min_run: int = 5) -> Score:
    s = Score(tracks=len(tracks))
    seen: dict[int, list[tuple[int, int]]] = {}  # swimmer -> (frame, track id)
    for tr in tracks:
        who = [truth[id(b)] for _, b in tr.observations]
        s.blips += sum(a != b for a, b in zip(who, who[1:], strict=False))
        s.swaps += len(_lasting(who, min_run)) - 1
        for (f, _), w in zip(tr.observations, who, strict=True):
            seen.setdefault(w, []).append((f, tr.id))
    for runs in seen.values():
        ids = [i for _, i in sorted(runs)]
        s.id_switches += sum(a != b for a, b in zip(ids, ids[1:], strict=False))
        long = {i for i in set(ids) if ids.count(i) >= min_run}
        s.fragments += max(len(long), 1) - 1
    s.swimmers = len(seen)
    return s


def run_scene(
    scene: Scene,
    params: TrackParams,
    stitch: bool = True,
    appearance: bool = True,
) -> list[Track]:
    tr = Tracker(params)
    for f, boxes in enumerate(scene.boxes):
        kw = {"features": scene.features[f]} if appearance else {}
        tr.update(f, boxes, scene.cameras[f], scene.labels[f], **kw)
    tracks = [t for t in tr.all_tracks() if len(t.observations) >= 2]
    if stitch:
        tracks = stitch_tracks(tracks, scene.to_ref, tr.params, StitchParams())
    return tracks


def players_json(tracks: list[Track], fps: float = 10.0) -> dict:
    """Tracks in the `track_players` JSON layout, for `swapcheck`."""
    return {
        "tracks": [
            {
                "id": t.id,
                "boxes": [[f / fps, b.x1, b.y1, b.x2, b.y2, b.score] for f, b in t.observations],
                "box_votes": list(t.labels),
            }
            for t in tracks
        ]
    }


def benchmark(
    params: TrackParams,
    seeds: range = range(20),
    sim: SimParams | None = None,
    stitch: bool = True,
    appearance: bool = True,
    scenes: Callable[[int], Scene] | None = None,
) -> Score:
    total = Score()
    for seed in seeds:
        scene = scenes(seed) if scenes else make_scene(seed, sim)
        total = total + score_tracks(run_scene(scene, params, stitch, appearance), scene.truth)
    return total


ROWS = [
    ("greedy (first version)", TrackParams(matcher="greedy"), False),
    ("hungarian + Kalman, no appearance", TrackParams(matcher="hungarian"), False),
    ("hungarian + Kalman + appearance", TrackParams(matcher="hungarian"), True),
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cliptread_ml.swapsim", description=__doc__)
    ap.add_argument("--seeds", type=int, default=50, help="number of scenes (default 50)")
    ap.add_argument("--no-stitch", action="store_true", help="score tracks before stitching")
    args = ap.parse_args(argv)
    cache: dict[int, Scene] = {}

    def scene(seed: int) -> Scene:
        if seed not in cache:
            cache[seed] = make_scene(seed)
        return cache[seed]

    sim = SimParams()
    print(f"{args.seeds} scenes, {2 * sim.pairs} swimmers in crossing pairs, {sim.frames} frames")
    print(f"{'tracker':36} {'swaps':>6} {'blips':>6} {'idsw':>6} {'frags':>6} {'tracks':>7}")
    for name, params, app in ROWS:
        s = benchmark(params, range(args.seeds), None, not args.no_stitch, app, scene)
        print(
            f"{name:36} {s.swaps:6d} {s.blips:6d} {s.id_switches:6d} {s.fragments:6d} {s.tracks:7d}"
        )
    print(f"({s.swimmers} swimmers; swaps last 5+ boxes, blips count every change)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
