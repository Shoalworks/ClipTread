"""Track every swimmer in a game video and name their team by cap colour.

    uv sync --extra players
    uv run python -m cliptread_ml.track_players data/clip.mp4 \\
        --team red=home --team white=away --overlay data/clip.players.mp4

Writes VIDEO.players.json: one entry per track with its boxes over time, cap
colour, team and an empty `cap_number` for a person to fill in. The optional
overlay video draws the boxes and IDs so a person can check the tracking by
eye. Keep both files out of git: they come from game film.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .capclf import CapModel
from .caps import COLOURS, cap_colour, cap_vote
from .goalies import GoalFrames, GoalieParams, find_goalies, scale_goals
from .goals import GoalSetup, load_goals
from .motion import CameraMotion
from .swimmers import PersonDetector, find_swimmers
from .tracking import MATCHERS, StitchParams, Tracker, TrackParams, appearance, stitch_tracks
from .untangle import UntangleParams, untangle

# High school rule: the home team wears dark caps, the away team white-based caps.
# Both games so far are red (home) against white (away). Override with --team.
DEFAULT_TEAMS = {"red": "home", "white": "away"}

DRAW = {"red": (40, 40, 230), "white": (245, 245, 245), "dark": (60, 60, 60)}
GOALIE = (0, 230, 255)  # yellow


@dataclass
class PlayerTrack:
    id: int
    cap_colour: str
    team: str | None
    colour_votes: dict[str, int]
    start_s: float
    end_s: float
    # [time_s, x1, y1, x2, y2, score] per sampled frame where the swimmer was seen
    boxes: list[list[float]]
    cap_number: int | None = None  # filled in by hand until number reading lands
    # cap colour vote of each box in `boxes` (None = no vote), for colour at one moment
    box_votes: list[str | None] = field(default_factory=list)
    # times where two pieces of track were joined after tracking; check these first
    joined_at_s: list[float] = field(default_factory=list)
    # times where `untangle` traded this track's tail with another's; check these too
    traded_at_s: list[float] = field(default_factory=list)
    # "goalie" when the track stays in front of one goal (needs --goals); team is then that
    # goal's defender, not the cap colour's team (goalie caps read red for both teams)
    role: str | None = None
    goal: str | None = None


@dataclass
class PlayersFile:
    video: str
    sample_fps: float
    frame_width: int
    frame_height: int
    tracks: list[PlayerTrack] = field(default_factory=list)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1) + "\n")


def sampled_frames(path: str, every: int) -> Iterator[tuple[int, float, np.ndarray]]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    i = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            if i % every == 0:
                yield i, i / fps, frame
            i += 1
    finally:
        cap.release()


def track_video(
    video: str,
    detector: PersonDetector,
    every: int = 6,
    teams: dict[str, str] | None = None,
    params: TrackParams | None = None,
    stitch: StitchParams | None = None,
    min_seen: int = 5,
    overlay: str | None = None,
    log: bool = False,
    cap_model: CapModel | None = None,
    goals: GoalSetup | None = None,
    goalie_params: GoalieParams | None = None,
    untangle_params: UntangleParams | None = None,
) -> PlayersFile:
    """Detect, track and name the cap colour of every swimmer in `video`.

    With `cap_model`, each frame's cap colour comes from the learned classifier
    (`capclf`) instead of the HSV rule in `caps.cap_vote`, and votes count once each.
    With `goals`, a track that stays in front of one goal is its goalie (`goalies.py`).
    With `untangle_params`, IDs that look swapped after two swimmers met are traded back
    (`untangle.py`).
    """
    teams = teams or DEFAULT_TEAMS
    colours = tuple(teams) or COLOURS
    weights = None
    if cap_model is not None:
        colours = tuple(teams) or cap_model.classes
        unknown = set(colours) - set(cap_model.classes)
        if unknown:
            raise ValueError(f"cap model knows {cap_model.classes}, not {sorted(unknown)}")
        weights = {}
    tracker = Tracker(params)
    use_appearance = untangle_params is not None or (
        tracker.params.matcher == "hungarian" and tracker.params.appearance_weight > 0
    )
    motion = CameraMotion()
    times: dict[int, float] = {}
    to_ref: dict[int, np.ndarray] = {}  # frame pixels -> first sampled frame's pixels
    ref = np.eye(3)
    width = height = 0
    fps = cv2.VideoCapture(video).get(cv2.CAP_PROP_FPS) or 30.0
    goal_frames = GoalFrames(video, goals) if goals else None

    for n, (idx, t, frame) in enumerate(sampled_frames(video, every)):
        height, width = frame.shape[:2]
        times[idx] = t
        cam = motion.update(frame)
        ref = ref @ np.linalg.inv(np.vstack([cam, [0.0, 0.0, 1.0]]))
        to_ref[idx] = ref
        if goal_frames:
            goal_frames.update(t, frame)
        boxes = find_swimmers(frame, detector)
        if cap_model is not None:
            votes = [cap_model.vote(frame, b) for b in boxes]
        else:
            votes = [cap_vote(frame, b, colours) for b in boxes]
        feats = [appearance(frame, b) for b in boxes] if use_appearance else None
        tracker.update(idx, boxes, cam, votes, feats)
        if log and n % 50 == 0:
            print(
                f"  {t:7.1f}s  {len(boxes)} swimmers, {len(tracker.active)} tracks", file=sys.stderr
            )

    tracks = [t for t in tracker.all_tracks() if len(t.observations) >= 2]
    tracks = stitch_tracks(tracks, to_ref, tracker.params, stitch)
    traded: dict[int, list[float]] = {}
    if untangle_params is not None:
        # the first sampled frame at or after the cut
        for e in untangle([t for t in tracks if len(t.observations) >= min_seen], untangle_params):
            if e.cut is not None:
                at = min((t for i, t in times.items() if i >= e.cut), default=times[e.end])
                for tid in (e.a, e.b):
                    traded.setdefault(tid, []).append(round(at, 3))
    out = []
    tracks = sorted(tracks, key=lambda t: t.observations[0][0])
    for tr in tracks:
        if len(tr.observations) < min_seen:
            continue
        v = {c: tr.votes.get(c, 0) for c in colours}
        colour = cap_colour(v, colours, weights=weights)
        out.append(
            PlayerTrack(
                id=len(out) + 1,
                cap_colour=colour,
                team=teams.get(colour),
                colour_votes=v,
                start_s=round(times[tr.observations[0][0]], 3),
                end_s=round(times[tr.observations[-1][0]], 3),
                boxes=[
                    [round(times[i], 3), *(round(c, 1) for c in b.as_array()), round(b.score, 3)]
                    for i, b in tr.observations
                ],
                box_votes=list(tr.labels),
                joined_at_s=[round(times[i], 3) for i in tr.joins],
                traded_at_s=traded.get(tr.id, []),
            )
        )
    if goal_frames and goals:
        paths = [goal_frames.path(p.id, p.boxes) for p in out]
        found = find_goalies(paths, goals, width, goalie_params)
        for p in out:
            if p.id in found:
                p.role, p.goal, p.team = "goalie", found[p.id].goal, found[p.id].team
    result = PlayersFile(
        video=Path(video).name,
        sample_fps=round(fps / every, 3),
        frame_width=width,
        frame_height=height,
        tracks=out,
    )
    if overlay:
        write_overlay(video, result, every, overlay)
    return result


def write_overlay(video: str, result: PlayersFile, every: int, path: str) -> None:
    """Draw each final track's box, ID and cap colour on the sampled frames."""
    seen: dict[float, list[tuple[PlayerTrack, list[float]]]] = {}
    for tr in result.tracks:
        for row in tr.boxes:
            seen.setdefault(row[0], []).append((tr, row))
    fps = result.sample_fps
    writer = cv2.VideoWriter(
        path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (result.frame_width, result.frame_height)
    )
    for _, t, frame in sampled_frames(video, every):
        for tr, (_, x1, y1, x2, y2, _) in seen.get(round(t, 3), []):
            bgr = DRAW.get(tr.cap_colour, (0, 200, 255))
            p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
            cv2.rectangle(frame, p1, p2, bgr, 2)
            label = str(tr.id)
            if tr.role == "goalie":  # yellow outer box and "GK home" style label
                cv2.rectangle(frame, (p1[0] - 4, p1[1] - 4), (p2[0] + 4, p2[1] + 4), GOALIE, 2)
                label, bgr = f"{tr.id} GK {tr.team}", GOALIE
            cv2.putText(
                frame, label, (p1[0], p1[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4
            )
            cv2.putText(frame, label, (p1[0], p1[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, bgr, 2)
        cv2.putText(
            frame, f"{t:6.1f}s", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2
        )
        writer.write(frame)
    writer.release()


def _parse_team(s: str) -> tuple[str, str]:
    colour, _, team = s.partition("=")
    if colour not in COLOURS or not team:
        raise argparse.ArgumentTypeError(f"expected COLOUR=TEAM with COLOUR in {COLOURS}")
    return colour, team


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cliptread_ml.track_players", description=__doc__)
    ap.add_argument("video")
    ap.add_argument("--out", help="tracks JSON (default: VIDEO.players.json)")
    ap.add_argument("--overlay", help="also write a video with boxes and IDs drawn")
    ap.add_argument("--every", type=int, default=6, help="analyse every Nth frame (default 6)")
    ap.add_argument(
        "--team",
        action="append",
        type=_parse_team,
        default=[],
        help="cap colour to team (default: red=home, white=away; home wears dark caps)",
    )
    ap.add_argument("--model", default="medium", help="RF-DETR size (default medium)")
    ap.add_argument("--threshold", type=float, default=0.2, help="detector score threshold")
    ap.add_argument(
        "--cap-model",
        help="cap colour model JSON from `capclf train` (default: the HSV colour rule)",
    )
    ap.add_argument(
        "--goals",
        help="goals.json (as for detect-shots): a track that stays in front of a goal is its "
        "goalie and gets the defending team",
    )
    ap.add_argument(
        "--goals-width",
        type=int,
        help="width of the video the goal boxes were drawn on, if not this one (e.g. 960)",
    )
    ap.add_argument(
        "--matcher",
        choices=MATCHERS,
        default="greedy",
        help="track matching: greedy (first version, default) or hungarian (Kalman + joint "
        "assignment; splits swimmers into more IDs on real film, see players.md)",
    )
    ap.add_argument(
        "--appearance-weight",
        type=float,
        default=TrackParams.appearance_weight,
        help="weight of the head-region colour histogram in matching (hungarian only; 0 = off)",
    )
    ap.add_argument(
        "--untangle",
        action="store_true",
        help="after tracking, trade IDs back where two swimmers met and their cap colours "
        "fit better the other way round (see untangle.py; off by default)",
    )
    args = ap.parse_args(argv)
    params = TrackParams(matcher=args.matcher, appearance_weight=args.appearance_weight)
    cap_model = CapModel.load(args.cap_model) if args.cap_model else None
    goals = load_goals(args.goals) if args.goals else None
    if goals and args.goals_width:
        width = cv2.VideoCapture(args.video).get(cv2.CAP_PROP_FRAME_WIDTH)
        goals = scale_goals(goals, width / args.goals_width)

    from .swimmers import RFDETRPersonDetector

    detector = RFDETRPersonDetector(args.model, args.threshold)
    result = track_video(
        args.video,
        detector,
        every=args.every,
        teams=dict(args.team),
        params=params,
        overlay=args.overlay,
        log=True,
        cap_model=cap_model,
        goals=goals,
        untangle_params=UntangleParams() if args.untangle else None,
    )
    out = args.out or str(Path(args.video).with_suffix(".players.json"))
    result.save(out)
    long = [t for t in result.tracks if t.end_s - t.start_s >= 5]
    print(f"{len(result.tracks)} tracks ({len(long)} last 5 s or more) -> {out}", file=sys.stderr)
    by_colour: dict[str, int] = {}
    for t in result.tracks:
        by_colour[t.cap_colour] = by_colour.get(t.cap_colour, 0) + 1
    print(f"  by cap colour: {by_colour}", file=sys.stderr)
    for t in result.tracks:
        if t.role == "goalie":
            print(f"  goalie: track {t.id}, {t.goal} goal, {t.team}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
