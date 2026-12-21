"""Process one game video end to end into a results folder, resuming where it stopped.

    uv sync --extra players --extra yolo      # once; CUDA torch on the GPU PC, see players.md
    uv run python -m cliptread_ml.process_game data/game.mp4 --goals goals.json \\
        --game-id game-a --ball-weights best.pt --cap-model data/cap-model.json

Stages, in order (docs/results-folder.md describes every output file):

1. ball     find the ball in every frame, and the camera pan per goal (chunked)
2. shots    shot candidates from the ball track (detect-shots rules)
3. players  track every swimmer and name their team by cap colour (track_players)
4. assign   link each shot to the swimmer closest to the ball at release (assign)
5. play     possession timeline from the camera, then turnover, fast break and
            exclusion proposals (possession.py, fastbreak.py, exclusions.py;
            see possession.md)
6. overlay  a review video with boxes, IDs, the ball and shot labels

Each stage records a fingerprint of its settings, its inputs and the stages it
reads in `manifest.json`. Run the same command again and finished stages are
skipped; change a setting and that stage and the ones after it run again. The
ball stage, the slowest, saves its work in chunks (`--chunk-s`), so an
interrupted run loses at most one chunk. Outputs are written to a temporary
name and renamed, so a file in the folder is always complete.

The folder holds results from game film: keep it out of git and off the web.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .assign import (
    AssignParams,
    apply_assignments,
    assign_shooter,
    load_players,
    read_ball_csv,
    releases_from_track,
)
from .ball import (
    BallDetector,
    BallObs,
    VideoInfo,
    WaterBallDetector,
    YellowBallDetector,
    open_video,
    scan_video,
)
from .camera import scan_registered
from .capclf import CapModel
from .events import Event, load_events, save_events
from .exclusions import (
    Homographies,
    candidates_to_events,
    corner_stays,
    exclusion_candidates,
    load_reentry,
)
from .fastbreak import fast_breaks_to_events, find_fast_breaks
from .frames import game_id_from_path
from .goals import GoalSetup, load_goals
from .possession import (
    changes_to_events,
    find_phases,
    possession_changes,
    possession_share,
    views_from_homographies,
)
from .shots import ShotParams, detect_shots, detect_shots_panning, shots_to_events
from .swimmers import PersonDetector
from .track_players import DEFAULT_TEAMS, DRAW, PlayerTrack, _parse_team, track_video

SCHEMA = "cliptread.results"
SCHEMA_VERSION = 1
STAGES = ("ball", "shots", "players", "assign", "play", "overlay")
# Bump a stage's number when its code changes what it writes, so old results are redone.
STAGE_VERSIONS = {"ball": 1, "shots": 1, "players": 1, "assign": 1, "play": 4, "overlay": 1}

FILES = {
    "manifest": "manifest.json",
    "goals": "goals.json",
    "ball": "ball.csv",
    "camera": "camera.npz",
    "shot_events": "shots.events.json",
    "shots": "shots.json",
    "players": "players.json",
    "events": "events.json",
    "play_events": "play.events.json",
    "possession": "possession.json",
    "overlay": "overlay.mp4",
}


@dataclass
class Settings:
    game_id: str
    ball_detector: str = "water"  # water | yellow | yolo
    ball_weights: str | None = None
    ball_conf: float = 0.25
    ball_imgsz: int = 1280
    ball_every: int = 1  # fixed camera only; a panning camera scans every frame
    chunk_s: float = 300.0
    shot_speed: float = ShotParams.shot_speed
    min_alignment: float = ShotParams.min_alignment
    track_fps: float = 10.0
    person_model: str = "medium"
    person_threshold: float = 0.2
    teams: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_TEAMS))
    cap_model: str | None = None
    max_rel_distance: float = AssignParams.max_rel_distance
    overlay: bool = True
    overlay_width: int = 1280
    device: str | None = None  # e.g. "cuda:0" or "cpu"; default lets each library choose


BallFactory = Callable[[Settings], BallDetector]
PersonFactory = Callable[[Settings], PersonDetector]


def default_ball_detector(s: Settings) -> BallDetector:
    if s.ball_detector == "yolo":
        from .yolo_ball import YoloBallDetector

        return YoloBallDetector(
            s.ball_weights, conf=s.ball_conf, imgsz=s.ball_imgsz, device=s.device
        )
    return WaterBallDetector() if s.ball_detector == "water" else YellowBallDetector()


def default_person_detector(s: Settings) -> PersonDetector:
    from .swimmers import RFDETRPersonDetector

    return RFDETRPersonDetector(s.person_model, s.person_threshold)


# ---------------------------------------------------------------- files and manifest


def _write_atomic(path: Path, write: Callable[[Path], None]) -> None:
    """Write through a temporary file in the same folder, then rename over `path`."""
    tmp = path.with_name(f".{path.stem}.tmp{path.suffix}")
    write(tmp)
    os.replace(tmp, path)


def write_json(path: Path, data: Any) -> None:
    _write_atomic(
        path,
        lambda p: p.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8"),
    )


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha(path: str | Path, block: int = 1 << 20) -> str:
    """Hash of a file's size and first and last MB: cheap for a 2 GB video, and it
    still changes when the file is re-encoded or trimmed."""
    p = Path(path)
    size = p.stat().st_size
    h = hashlib.sha256(str(size).encode())
    with p.open("rb") as f:
        h.update(f.read(block))
        if size > 2 * block:
            f.seek(-block, os.SEEK_END)
            h.update(f.read(block))
    return h.hexdigest()[:16]


def fingerprint(data: Any) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16]


@dataclass
class Results:
    """The results folder and its manifest."""

    root: Path
    manifest: dict[str, Any]

    @classmethod
    def open(cls, root: Path) -> Results:
        root.mkdir(parents=True, exist_ok=True)
        path = root / FILES["manifest"]
        manifest = read_json(path) if path.exists() else {}
        found = manifest.get("schema_version", SCHEMA_VERSION)
        if found != SCHEMA_VERSION:
            raise SystemExit(
                f"{root} holds results schema version {found}, this code writes"
                f" {SCHEMA_VERSION}; use a new --out folder"
            )
        return cls(root, manifest)

    def file(self, key: str) -> Path:
        return self.root / FILES[key]

    def is_done(self, stage: str, fp: str) -> bool:
        st = self.manifest.get("stages", {}).get(stage, {})
        if st.get("status") != "done" or st.get("fingerprint") != fp:
            return False
        return all((self.root / f).exists() for f in st.get("files", []))

    def mark(self, stage: str, **info: Any) -> None:
        self.manifest.setdefault("stages", {})[stage] = info
        self.save()

    def save(self) -> None:
        self.manifest["updated_at"] = _now()
        write_json(self.file("manifest"), self.manifest)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- stage: ball


def _chunk_path(res: Results, k: int) -> Path:
    return res.root / "work" / f"ball-{k:04d}.npz"


def run_ball(
    video: str, setup: GoalSetup, s: Settings, res: Results, fp: str, make: BallFactory
) -> None:
    """Ball per frame (and camera homographies per goal for a panning camera), in chunks."""
    info = _video_info(video)
    panning = setup.goals[0].ref_time_s is not None
    refs = [g.ref_time_s or 0.0 for g in setup.goals]
    per_chunk = max(1, round(s.chunk_s * info.fps))
    n_chunks = max(1, -(-info.frame_count // per_chunk))
    (res.root / "work").mkdir(exist_ok=True)
    detector: BallDetector | None = None
    started = time.monotonic()
    done_here = 0

    for k in range(n_chunks):
        path = _chunk_path(res, k)
        if path.exists():
            with np.load(path) as z:
                if str(z["fingerprint"]) == fp:
                    continue
        detector = detector or make(s)
        a, b = k * per_chunk, min((k + 1) * per_chunk, info.frame_count)
        if k == n_chunks - 1:
            b = None  # the frame count is a guess for some files: read to the end
        times, balls, homs = [], [], []
        if panning:
            for t, o, hs in scan_registered(video, detector, refs, start_frame=a, stop_frame=b):
                times.append(t)
                balls.append(_ball_row(o))
                homs.append([np.full((3, 3), np.nan) if h is None else h for h in hs])
        else:
            for t, o in scan_video(video, detector, s.ball_every, start_frame=a, stop_frame=b):
                times.append(t)
                balls.append(_ball_row(o))
        h_arr = np.array(homs, float) if homs else np.zeros((len(times), 0, 3, 3))

        def save(p: Path, t=times, bl=balls, h=h_arr) -> None:
            with p.open("wb") as f:
                np.savez_compressed(
                    f,
                    times=np.array(t, float),
                    ball=np.array(bl, float).reshape(-1, 4),
                    homographies=h,
                    fingerprint=np.array(fp),
                )

        _write_atomic(path, save)
        done_here += 1
        seen = sum(1 for r in balls if not np.isnan(r[0]))
        elapsed = time.monotonic() - started
        left = (n_chunks - k - 1) * elapsed / done_here
        _log(
            f"  ball: chunk {k + 1}/{n_chunks} ({len(times)} frames, ball in {seen}),"
            f" about {left / 60:.0f} min left"
        )

    times_all, ball_all, hom_all = [], [], []
    for k in range(n_chunks):
        with np.load(_chunk_path(res, k)) as z:
            times_all.append(z["times"])
            ball_all.append(z["ball"])
            hom_all.append(z["homographies"])
    t = np.concatenate(times_all)
    bl = np.concatenate(ball_all)
    hm = np.concatenate(hom_all)

    def write_csv(p: Path) -> None:
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["time", "x", "y", "radius", "score"])
            for ti, row in zip(t, bl, strict=True):
                cells = ["", "", "", ""] if np.isnan(row[0]) else [f"{v:.4g}" for v in row]
                w.writerow([f"{ti:.3f}", *cells])

    _write_atomic(res.file("ball"), write_csv)

    def write_cam(p: Path) -> None:
        with p.open("wb") as f:
            np.savez_compressed(
                f, times=t, homographies=hm, goals=np.array([g.name for g in setup.goals])
            )

    _write_atomic(res.file("camera"), write_cam)
    seen = int((~np.isnan(bl[:, 0])).sum()) if len(bl) else 0
    _log(f"  ball: found in {seen} of {len(t)} frames")


def _ball_row(o: BallObs | None) -> list[float]:
    return [np.nan] * 4 if o is None else [o.x, o.y, o.radius, o.score]


def load_ball_rows(
    res: Results,
) -> tuple[list[tuple[float, BallObs | None]], np.ndarray, np.ndarray]:
    with np.load(res.file("camera")) as z:
        times, homs = z["times"], z["homographies"]
    obs: list[tuple[float, BallObs | None]] = []
    with res.file("ball").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            o = None
            if row["x"]:
                o = BallObs(
                    float(row["x"]), float(row["y"]), float(row["radius"]), float(row["score"])
                )
            obs.append((float(row["time"]), o))
    return obs, times, homs


# ---------------------------------------------------------------- stage: shots


def run_shots(video: str, setup: GoalSetup, s: Settings, res: Results) -> None:
    info = _video_info(video)
    params = ShotParams(shot_speed=s.shot_speed, min_alignment=s.min_alignment)
    obs, _, homs = load_ball_rows(res)
    if homs.shape[1]:
        rows = [
            (t, o, [None if np.isnan(h[0, 0]) else h for h in hs])
            for (t, o), hs in zip(obs, homs, strict=True)
        ]
        shots = detect_shots_panning(rows, setup.goals, info.width, params)
    else:
        shots = detect_shots(obs, setup.goals, info.width, params)
    events = shots_to_events(shots, s.game_id, setup)
    detail = [
        {
            "event_id": e.id,
            "time_s": e.time_s,
            "team": e.team,
            "confidence": e.confidence,
            "goal": sh.goal.name,
            "window_s": [round(v, 3) for v in sh.window],
            "evidence": sh.evidence,
            "shooter": None,
        }
        for e, sh in zip(events, shots, strict=True)
    ]
    _write_atomic(res.file("shot_events"), lambda p: save_events(events, p))
    write_json(res.file("shots"), _jsonable(detail))
    _log(f"  shots: {len(events)} candidates")


def _jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return x


# ---------------------------------------------------------------- stage: players


def track_every(fps: float, track_fps: float) -> int:
    """Analyse every Nth frame so tracking runs at about `track_fps` whatever the video rate."""
    return max(1, round(fps / track_fps))


def run_players(video: str, s: Settings, res: Results, make: PersonFactory) -> None:
    info = _video_info(video)
    cap_model = CapModel.load(s.cap_model) if s.cap_model else None
    result = track_video(
        video,
        make(s),
        every=track_every(info.fps, s.track_fps),
        teams=s.teams,
        log=True,
        cap_model=cap_model,
    )
    _write_atomic(res.file("players"), result.save)
    _log(f"  players: {len(result.tracks)} tracks")


# ---------------------------------------------------------------- stage: assign


def run_assign(s: Settings, res: Results) -> None:
    events = load_events(res.file("shot_events"))
    players = load_players(res.file("players"))
    params = AssignParams(max_rel_distance=s.max_rel_distance)
    ball = read_ball_csv(res.file("ball"))
    found = [assign_shooter(r, players, params) for r in releases_from_track(events, ball, params)]
    detail = read_json(res.file("shots"))
    by_id = {a.event_id: a for a in found}
    for d in detail:
        a = by_id.get(d["event_id"])
        d["shooter"] = None if a is None else asdict(a)
    _write_atomic(res.file("events"), lambda p: save_events(apply_assignments(events, found), p))
    write_json(res.file("shots"), _jsonable(detail))
    named = sum(1 for a in found if a.track_id is not None)
    _log(f"  assign: shooter found for {named} of {len(found)} shots")


# ---------------------------------------------------------------- stage: play


def run_play(video: str, goals_path: str, setup: GoalSetup, s: Settings, res: Results) -> None:
    """Turnovers from the possession timeline, fast breaks and exclusions from the tracks.

    Reuses the camera homographies from the ball stage, so nothing is scanned
    again. Possession needs a panning-camera goals file (`ref_time_s`); with a
    fixed camera both goals are always in view and only exclusions run. Fast breaks
    need possession and the swimmer tracks.
    Exclusions need `reentry` corner zones in goals.json.
    """
    info = _video_info(video)
    with np.load(res.file("camera")) as z:
        times, homs = z["times"], z["homographies"]
    panning = homs.shape[1] > 0
    shots = load_events(res.file("shot_events"))
    report: dict[str, Any] = {"panning": panning}
    events: list[Event] = []
    phases = None
    if panning:
        views = views_from_homographies(times, homs, setup, info.width)
        phases = find_phases(views, setup)
        changes = possession_changes(phases, shots)
        events += changes_to_events(changes, s.game_id)
        report["phases"] = [asdict(p) for p in phases]
        report["changes"] = [asdict(c) for c in changes]
        report["attack_seconds"] = possession_share(phases)
    if panning:
        # A homography every 0.25 s is plenty to place a swimmer box.
        idx = np.flatnonzero(np.diff(np.floor(times / 0.25), prepend=-1) > 0)
        h = Homographies(times[idx], homs[idx])
    else:
        n = len(setup.goals)
        h = Homographies(times, np.tile(np.eye(3), (len(times), n, 1, 1)))
    tracks = load_players(res.file("players")).tracks
    if phases is not None:
        breaks = find_fast_breaks(phases, tracks, s.teams, setup, h, shots=shots)
        events += fast_breaks_to_events(breaks, s.game_id)
        report["fast_breaks"] = [asdict(f) for f in breaks]
    reentry = load_reentry(goals_path)
    if any(reentry):
        stays = corner_stays(tracks, reentry, h)
        cands = exclusion_candidates(stays, setup, phases)
        events += candidates_to_events(cands, s.game_id)
        report["corner_stays"] = [asdict(st) for st in stays]
        report["exclusions"] = [asdict(c) for c in cands]
    events.sort(key=lambda e: e.time_s)
    _write_atomic(res.file("play_events"), lambda p: save_events(events, p))
    write_json(res.file("possession"), _jsonable(report))
    kinds: dict[str, int] = {}
    for e in events:
        kinds[e.type] = kinds.get(e.type, 0) + 1
    _log(f"  play: {kinds or 'no events'}")


# ---------------------------------------------------------------- stage: overlay


def run_overlay(video: str, s: Settings, res: Results) -> None:
    """Every sampled frame of the tracking, with boxes, IDs, the ball and shot labels.

    The overlay runs at the tracking rate (about `track_fps`), so time t in the
    overlay is time t in the game video. With ffmpeg on PATH it is H.264, which
    browsers play; without it, OpenCV's mp4v, which most browsers don't.
    """
    info = _video_info(video)
    players = load_players(res.file("players"))
    events = load_events(res.file("events"))
    shots = {d["event_id"]: d for d in read_json(res.file("shots"))}
    ball = read_ball_csv(res.file("ball"))
    ball_t = np.array([b.time_s for b in ball]) if ball else np.zeros(0)
    every = track_every(info.fps, s.track_fps)
    fps = info.fps / every

    boxes: dict[float, list[tuple[PlayerTrack, list[float]]]] = {}
    for tr in players.tracks:
        for row in tr.boxes:
            boxes.setdefault(row[0], []).append((tr, row))

    scale = min(1.0, s.overlay_width / max(info.width, 1))
    size = (round(info.width * scale) // 2 * 2, round(info.height * scale) // 2 * 2)
    tmp = res.root / ".overlay.tmp.mp4"
    writer = _VideoOut(tmp, fps, size)
    try:
        cap = cv2.VideoCapture(video)
        i = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if i % every == 0:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                t = round(i / info.fps, 3)
                _draw(frame, t, boxes.get(t, []), ball, ball_t, events, shots, info.fps)
                if scale < 1:
                    frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
                writer.write(frame)
            i += 1
        cap.release()
    finally:
        writer.close()
    os.replace(tmp, res.file("overlay"))
    res.manifest["overlay"] = {"codec": writer.codec, "fps": round(fps, 3), "size": list(size)}
    _log(f"  overlay: {writer.frames} frames, {writer.codec}")


def _draw(frame, t, seen, ball, ball_t, events: list[Event], shots: dict, fps: float) -> None:
    for tr, (_, x1, y1, x2, y2, _) in seen:
        bgr = DRAW.get(tr.cap_colour, (0, 200, 255))
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(frame, p1, p2, bgr, 2)
        _text(frame, str(tr.id), (p1[0], p1[1] - 6), 0.8, bgr)
    if len(ball_t):
        k = int(np.argmin(np.abs(ball_t - t)))
        if abs(ball_t[k] - t) <= 1.0 / fps + 1e-6:
            b = ball[k]
            cv2.circle(frame, (int(b.x), int(b.y)), 14, (0, 230, 255), 3)
    lines = []
    for e in events:
        if e.time_s - 0.5 <= t <= e.time_s + 2.0:
            sh = (shots.get(e.id) or {}).get("shooter") or {}
            who = f"track {sh['track_id']}" if sh.get("track_id") else "shooter unknown"
            lines.append(f"SHOT {e.team} {who} conf {e.confidence or 0:.2f}")
            if sh.get("box") and sh.get("track_id"):
                _, x1, y1, x2, y2, _ = sh["box"]
                cv2.rectangle(
                    frame, (int(x1) - 4, int(y1) - 4), (int(x2) + 4, int(y2) + 4), (0, 230, 255), 3
                )
    m, sec = divmod(t, 60)
    _text(frame, f"{int(m):02d}:{sec:05.2f}", (20, 40), 1.0, (255, 255, 255))
    for n, line in enumerate(lines):
        _text(frame, line, (20, 80 + 36 * n), 1.0, (0, 230, 255))


def _text(frame, s: str, org: tuple[int, int], scale: float, bgr) -> None:
    cv2.putText(frame, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4)
    cv2.putText(frame, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, bgr, 2)


class _VideoOut:
    """H.264 through ffmpeg when it is installed, else OpenCV's mp4v."""

    def __init__(self, path: Path, fps: float, size: tuple[int, int]) -> None:
        self.frames = 0
        self.size = size
        ffmpeg = shutil.which("ffmpeg")
        self.proc: subprocess.Popen | None = None
        self.cv: cv2.VideoWriter | None = None
        if ffmpeg:
            self.codec = "h264"
            cmd = [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{size[0]}x{size[1]}",
                "-r",
                f"{fps:.6f}",
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(path),
            ]
            self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        else:
            self.codec = "mp4v"
            self.cv = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)

    def write(self, frame: np.ndarray) -> None:
        if frame.shape[1::-1] != self.size:
            frame = cv2.resize(frame, self.size)
        if self.proc is not None:
            assert self.proc.stdin is not None
            self.proc.stdin.write(frame.tobytes())
        elif self.cv is not None:
            self.cv.write(frame)
        self.frames += 1

    def close(self) -> None:
        if self.proc is not None:
            assert self.proc.stdin is not None
            self.proc.stdin.close()
            if self.proc.wait() != 0:
                raise RuntimeError("ffmpeg failed to write the overlay")
        if self.cv is not None:
            self.cv.release()


# ---------------------------------------------------------------- the pipeline


def _video_info(video: str) -> VideoInfo:
    cap, info = open_video(video)
    cap.release()
    return info


def stage_fingerprints(video_sha: str, goals: dict, s: Settings, cap_sha: str | None) -> dict:
    """What each stage depends on. A stage's fingerprint includes the ones it reads."""
    refs = [g.get("ref_time_s") for g in goals["goals"]]
    weights = None
    if s.ball_detector == "yolo" and s.ball_weights:
        weights = file_sha(s.ball_weights)
    ball = fingerprint(
        {
            "v": STAGE_VERSIONS["ball"],
            "video": video_sha,
            "refs": refs,
            "detector": s.ball_detector,
            "weights": weights,
            "conf": s.ball_conf,
            "imgsz": s.ball_imgsz,
            "every": s.ball_every,
            "chunk_s": s.chunk_s,
        }
    )
    shots = fingerprint(
        {
            "v": STAGE_VERSIONS["shots"],
            "ball": ball,
            "goals": goals,
            "game_id": s.game_id,
            "speed": s.shot_speed,
            "align": s.min_alignment,
        }
    )
    players = fingerprint(
        {
            "v": STAGE_VERSIONS["players"],
            "video": video_sha,
            "fps": s.track_fps,
            "model": s.person_model,
            "threshold": s.person_threshold,
            "teams": s.teams,
            "cap_model": cap_sha,
        }
    )
    assign = fingerprint(
        {
            "v": STAGE_VERSIONS["assign"],
            "shots": shots,
            "players": players,
            "gate": s.max_rel_distance,
        }
    )
    play = fingerprint({"v": STAGE_VERSIONS["play"], "shots": shots, "players": players})
    overlay = fingerprint(
        {"v": STAGE_VERSIONS["overlay"], "assign": assign, "width": s.overlay_width}
    )
    return {
        "ball": ball,
        "shots": shots,
        "players": players,
        "assign": assign,
        "play": play,
        "overlay": overlay,
    }


# Stages each stage reads: when one of them runs again, so does this one.
DEPENDS: dict[str, set[str]] = {
    "ball": set(),
    "shots": {"ball"},
    "players": set(),
    "assign": {"shots", "players"},
    "play": {"shots", "players"},
    "overlay": {"assign", "players"},
}

STAGE_FILES = {
    "ball": ["ball", "camera"],
    "shots": ["shot_events", "shots"],
    "players": ["players"],
    "assign": ["events", "shots"],
    "play": ["play_events", "possession"],
    "overlay": ["overlay"],
}


def process_game(
    video: str,
    goals_path: str,
    out: str | Path,
    settings: Settings,
    *,
    redo: Iterable[str] = (),
    make_ball: BallFactory = default_ball_detector,
    make_person: PersonFactory = default_person_detector,
) -> Results:
    """Run every stage that is not already done with the same inputs and settings."""
    res = Results.open(Path(out))
    goals = read_json(Path(goals_path))
    setup = load_goals(goals_path)
    info = _video_info(video)
    video_sha = file_sha(video)
    cap_sha = file_sha(settings.cap_model) if settings.cap_model else None
    fps = stage_fingerprints(video_sha, goals, settings, cap_sha)
    redo = set(redo)

    res.manifest.update(
        {
            "schema": SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "game_id": settings.game_id,
            "created_at": res.manifest.get("created_at", _now()),
            "video": {
                "file": Path(video).name,
                "sha": video_sha,
                "fps": round(info.fps, 3),
                "width": info.width,
                "height": info.height,
                "frame_count": info.frame_count,
                "duration_s": round(info.duration, 3),
            },
            "settings": asdict(settings),
            "files": {k: v for k, v in FILES.items() if k != "manifest"},
        }
    )
    write_json(res.file("goals"), goals)
    res.save()

    stages = [s for s in STAGES if s != "overlay" or settings.overlay]
    ran: set[str] = set()
    for name in stages:
        fp = fps[name]
        upstream_ran = bool(DEPENDS[name] & ran)
        if name not in redo and not upstream_ran and res.is_done(name, fp):
            _log(f"{name}: done already, skipping")
            continue
        _log(f"{name}: running")
        res.mark(name, status="running", fingerprint=fp, started_at=_now())
        t0 = time.monotonic()
        try:
            if name == "ball":
                if name in redo:
                    shutil.rmtree(res.root / "work", ignore_errors=True)
                run_ball(video, setup, settings, res, fp, make_ball)
            elif name == "shots":
                run_shots(video, setup, settings, res)
            elif name == "players":
                run_players(video, settings, res, make_person)
            elif name == "assign":
                run_assign(settings, res)
            elif name == "play":
                run_play(video, goals_path, setup, settings, res)
            elif name == "overlay":
                run_overlay(video, settings, res)
        except KeyboardInterrupt:
            res.mark(name, status="interrupted", fingerprint=fp)
            raise
        except Exception as e:
            res.mark(name, status="failed", fingerprint=fp, error=f"{type(e).__name__}: {e}")
            raise
        res.mark(
            name,
            status="done",
            fingerprint=fp,
            finished_at=_now(),
            seconds=round(time.monotonic() - t0, 1),
            files=[FILES[k] for k in STAGE_FILES[name]],
        )
        ran.add(name)
    res.manifest["summary"] = summarise(res)
    res.save()
    return res


def summarise(res: Results) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if res.file("events").exists():
        events = load_events(res.file("events"))
        out["shots"] = sum(1 for e in events if e.type == "shot")
        out["shots_conf_0_5"] = sum(1 for e in events if (e.confidence or 0) >= 0.5)
    if res.file("shots").exists():
        detail = read_json(res.file("shots"))
        out["shots_with_shooter"] = sum(
            1 for d in detail if d.get("shooter") and d["shooter"].get("track_id") is not None
        )
    if res.file("play_events").exists():
        for e in load_events(res.file("play_events")):
            out[e.type + "s"] = out.get(e.type + "s", 0) + 1
    if res.file("players").exists():
        tracks = load_players(res.file("players")).tracks
        out["tracks"] = len(tracks)
        by: dict[str, int] = {}
        for t in tracks:
            by[t.cap_colour] = by.get(t.cap_colour, 0) + 1
        out["tracks_by_cap_colour"] = by
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="python -m cliptread_ml.process_game",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("video", help="constant frame rate game video (see ml/README.md for ffmpeg)")
    ap.add_argument("--goals", required=True, help="goals.json, see ml/README.md")
    ap.add_argument(
        "--game-id",
        help="neutral id such as game-a (default: from the file name; avoid school names)",
    )
    ap.add_argument("--out", help="results folder (default: data/results/GAME_ID)")
    ap.add_argument(
        "--redo",
        action="append",
        choices=STAGES,
        default=[],
        help="run this stage again even if it is done (repeatable); later stages follow",
    )
    g = ap.add_argument_group("ball and shots")
    g.add_argument(
        "--ball-detector",
        choices=["water", "yellow", "yolo"],
        help="default: yolo with --ball-weights, else water",
    )
    g.add_argument("--ball-weights", help="YOLO ball weights (best.pt from scripts/train_ball.py)")
    g.add_argument("--ball-conf", type=float, default=0.25)
    g.add_argument("--ball-imgsz", type=int, default=1280)
    g.add_argument("--chunk-s", type=float, default=300.0, help="seconds per resumable ball chunk")
    g.add_argument("--shot-speed", type=float, default=ShotParams.shot_speed)
    g.add_argument("--min-alignment", type=float, default=ShotParams.min_alignment)
    p = ap.add_argument_group("swimmers")
    p.add_argument("--track-fps", type=float, default=10.0, help="tracking rate (default 10)")
    p.add_argument("--person-model", default="medium", help="RF-DETR size (default medium)")
    p.add_argument("--person-threshold", type=float, default=0.2)
    p.add_argument(
        "--team",
        action="append",
        type=_parse_team,
        default=[],
        help="cap colour to team (default red=home, white=away)",
    )
    p.add_argument("--cap-model", help="cap colour model JSON from `capclf train`")
    p.add_argument("--max-rel-distance", type=float, default=AssignParams.max_rel_distance)
    o = ap.add_argument_group("output")
    o.add_argument("--no-overlay", action="store_true", help="skip the review video")
    o.add_argument("--overlay-width", type=int, default=1280)
    o.add_argument("--device", help="cuda:0 or cpu for the YOLO ball model (default: auto)")
    return ap


def settings_from_args(args: argparse.Namespace) -> Settings:
    game_id = args.game_id or game_id_from_path(Path(args.video))
    detector = args.ball_detector or ("yolo" if args.ball_weights else "water")
    return Settings(
        game_id=game_id,
        ball_detector=detector,
        ball_weights=args.ball_weights,
        ball_conf=args.ball_conf,
        ball_imgsz=args.ball_imgsz,
        chunk_s=args.chunk_s,
        shot_speed=args.shot_speed,
        min_alignment=args.min_alignment,
        track_fps=args.track_fps,
        person_model=args.person_model,
        person_threshold=args.person_threshold,
        teams=dict(args.team) or dict(DEFAULT_TEAMS),
        cap_model=args.cap_model,
        max_rel_distance=args.max_rel_distance,
        overlay=not args.no_overlay,
        overlay_width=args.overlay_width,
        device=args.device,
    )


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    s = settings_from_args(args)
    if s.ball_detector == "yolo" and not s.ball_weights:
        ap.error("--ball-detector yolo needs --ball-weights PATH")
    out = Path(args.out or Path("data") / "results" / s.game_id)
    t0 = time.monotonic()
    try:
        res = process_game(args.video, args.goals, out, s, redo=args.redo)
    except KeyboardInterrupt:
        _log(f"\nstopped; run the same command again to carry on from {out}")
        return 130
    _log(f"done in {(time.monotonic() - t0) / 60:.1f} min -> {out}")
    for k, v in res.manifest.get("summary", {}).items():
        _log(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
