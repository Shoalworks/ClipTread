"""Shot review page: watch each detected shot, fix it, export the corrections as JSON.

    # 1. shots, then shooters (see README "Shot detection" and players.md "Who took the shot")
    # 2. build the page: one short clip and one still per shot, next to the page
    uv run python -m cliptread_ml.review build data/clip.mp4 data/clip.assigned.events.json \\
        --assignments data/clip.assign.json --players data/clip.players.json --out data/review
    # 3. open data/review/index.html in Chrome or Edge, review, press Export
    # 4. read the export: counts of what was kept, rejected and changed
    uv run python -m cliptread_ml.review summary data/game-a.reviewed.json

The page works offline from the folder: no server, nothing is uploaded.
Progress is kept in the browser until exported. The folder holds clips and
stills of game film, so keep it in `data/` or another private folder, never in
git or on the web.

The export (`<game_id>.reviewed.json`) has two parts:

- `events`: the kept shots as schema events (docs/event-schema.md) with the
  reviewer's team, cap number and type (`goal` when the outcome is a goal),
  plus two extra keys, `outcome` and `shot_type`. Rejected detections are left
  out; shots the reviewer added have `source: "human"`. Stats and reels read
  this part; `load_reviewed` strips the extra keys for `Event(**row)`.
- `shots`: one record per detection and per added shot, with the model's guess
  next to the review, for training and for measuring how often the model was
  right (`summary`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import fields
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .assign import box_at, load_players
from .ball import open_video
from .events import Event, load_events
from .track_players import DEFAULT_TEAMS, PlayersFile

FORMAT = "cliptread-shot-review/1"
OUTCOMES = ["goal", "saved", "blocked", "missed"]
SHOT_TYPES = [
    "outside",
    "centre (2 m)",
    "drive",
    "6 on 5",
    "counterattack",
    "penalty (5 m)",
    "other",
]
PAGE_TEMPLATE = Path(__file__).with_name("review_page.html")
EVENT_KEYS = {f.name for f in fields(Event)}
# BGR colours for boxes on the stills
DRAW = {"red": (40, 40, 230), "white": (245, 245, 245), "dark": (90, 90, 90)}


def outcome_guess(notes: str | None) -> str | None:
    """A first guess at the outcome from the detector's notes (see shots_to_events).

    The camera swinging to mid-pool 10 s later (the restart) guesses a goal.
    "Reached goal" gives no guess: the ball reaching the goal box is not a goal (on game A
    19:00-24:00 only 1 of 5 such shots scored), so the reviewer picks the outcome.
    """
    n = notes or ""
    if "camera went to mid-pool" in n:
        return "goal"
    if "reached goal" in n:
        return None
    if "lost near goal" in n or "stopped at goal" in n:
        return "saved"
    if "did not reach goal" in n:
        return "blocked"
    return None


def shooter_from_notes(notes: str | None) -> int | None:
    """The track id assign.py wrote into notes (`shooter: track 13 (...)`), if any."""
    m = re.search(r"shooter: track (\d+)", notes or "")
    return int(m.group(1)) if m else None


def model_notes(notes: str | None) -> str | None:
    """The detector's own notes, without the shooter part assign.py appended."""
    if not notes:
        return None
    parts = notes.split("; ")
    kept = [p for p in parts if not p.startswith("shooter:") and "differs from" not in p]
    return "; ".join(kept) or None


def team_names(players: PlayersFile | None) -> dict[str, str]:
    """`home` / `away` to a cap colour label for the page, from the tracks if they say."""
    colours = {team: colour for colour, team in DEFAULT_TEAMS.items()}
    if players:
        for t in players.tracks:
            if t.team in ("home", "away"):
                colours.setdefault(t.team, t.cap_colour)
                if t.cap_colour in DRAW and t.cap_colour != "dark":
                    colours[t.team] = t.cap_colour
    return {team: f"{team} ({colour} caps)" for team, colour in colours.items()}


def visible_tracks(
    players: PlayersFile | None, t: float, max_dt: float = 0.2
) -> list[tuple[dict[str, Any], list[float]]]:
    """Tracks with a box near time t: ({track, cap_colour, team}, box) pairs."""
    if players is None:
        return []
    out = []
    for tr in players.tracks:
        b = box_at(tr, t, max_dt)
        if b is not None:
            out.append(({"track": tr.id, "cap_colour": tr.cap_colour, "team": tr.team}, b))
    return out


def read_frame(cap: cv2.VideoCapture, t: float) -> np.ndarray | None:
    cap.set(cv2.CAP_PROP_POS_MSEC, max(t, 0.0) * 1000.0)
    ok, frame = cap.read()
    return frame if ok else None


def draw_still(
    frame: np.ndarray,
    tracks: list[tuple[dict[str, Any], list[float]]],
    chosen: int | None,
    ball_xy: list[float] | None,
    scale: float,
    max_width: int = 1280,
) -> np.ndarray:
    """The release frame with every visible swimmer's box and track id, the shooter's in yellow."""
    img = frame.copy()
    for info, b in tracks:
        x1, y1, x2, y2 = (int(v * scale) for v in b[1:5])
        is_shooter = info["track"] == chosen
        colour = (0, 220, 255) if is_shooter else DRAW.get(info["cap_colour"], (200, 200, 200))
        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 3 if is_shooter else 1)
        label = str(info["track"])
        cv2.putText(img, label, (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 3)
        cv2.putText(img, label, (x1, max(y1 - 4, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 1)
    if ball_xy:
        cx, cy = int(ball_xy[0] * scale), int(ball_xy[1] * scale)
        cv2.circle(img, (cx, cy), 14, (0, 255, 0), 2)
    if img.shape[1] > max_width:
        f = max_width / img.shape[1]
        img = cv2.resize(img, (max_width, round(img.shape[0] * f)), interpolation=cv2.INTER_AREA)
    return img


def cut_clip(video: str, start: float, end: float, out: Path, height: int = 720) -> bool:
    """A short H.264 clip browsers can play. False if ffmpeg is missing or fails."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return False
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-ss", f"{start:.3f}", "-i", video, "-t", f"{end - start:.3f}",
        "-vf", f"scale=-2:'min({height},ih)'",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", str(out),
    ]  # fmt: skip
    return subprocess.run(cmd, capture_output=True).returncode == 0 and out.exists()


def video_link(video: str, out_dir: Path) -> str:
    """How the page refers to the whole video when there are no clips."""
    try:
        return Path(os.path.relpath(Path(video).resolve(), out_dir.resolve())).as_posix()
    except ValueError:  # another drive on Windows
        return Path(video).resolve().as_uri()


def build_review(
    video: str,
    events_path: str,
    out_dir: str | Path,
    assignments_path: str | None = None,
    players_path: str | None = None,
    before_s: float = 4.0,
    after_s: float = 3.0,
    clips: bool = True,
    shot_types: list[str] | None = None,
) -> dict[str, Any]:
    """Write index.html, clips/ and stills/ into out_dir; returns the data embedded in the page."""
    out = Path(out_dir)
    (out / "stills").mkdir(parents=True, exist_ok=True)
    events = [e for e in load_events(events_path) if e.type in ("shot", "goal")]
    found: dict[str, dict[str, Any]] = {}
    if assignments_path:
        found = {
            a["event_id"]: a for a in json.loads(Path(assignments_path).read_text(encoding="utf-8"))
        }
    players = load_players(players_path) if players_path else None

    cap, info = open_video(video)
    duration = info.frame_count / info.fps if info.frame_count > 0 else None
    scale = info.width / players.frame_width if players else 1.0
    if clips and shutil.which("ffmpeg") is None:
        print("ffmpeg not found: the page will play the whole video instead", file=sys.stderr)
        clips = False
    if clips:
        (out / "clips").mkdir(exist_ok=True)
    whole = video_link(video, out)

    shots = []
    for e in sorted(events, key=lambda e: e.time_s):
        a = found.get(e.id, {})
        track = a.get("track_id", shooter_from_notes(e.notes))
        start = max(e.time_s - before_s, 0.0)
        end = e.time_s + after_s if duration is None else min(e.time_s + after_s, duration)
        tracks = visible_tracks(players, e.time_s)
        if track is not None and all(i["track"] != track for i, _ in tracks) and players:
            tr = next((t for t in players.tracks if t.id == track), None)
            if tr:
                tracks.append(({"track": tr.id, "cap_colour": tr.cap_colour, "team": tr.team}, []))
        src, offset = whole, 0.0
        if clips and cut_clip(video, start, end, out / "clips" / f"{e.id}.mp4"):
            src, offset = f"clips/{e.id}.mp4", start
        still = None
        frame = read_frame(cap, e.time_s)
        if frame is not None:
            drawn = [(i, b) for i, b in tracks if b]
            img = draw_still(frame, drawn, track, a.get("ball_xy"), scale)
            cv2.imwrite(str(out / "stills" / f"{e.id}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            still = f"stills/{e.id}.jpg"
        shots.append(
            {
                "id": e.id,
                "type": e.type,
                "time_s": e.time_s,
                "team": e.team,
                "cap_number": e.cap_number,
                "confidence": e.confidence,
                "notes": model_notes(e.notes),
                "outcome_guess": outcome_guess(e.notes),
                # The shooter's cap colour says another team than the goal attacked: check both.
                "team_check": a.get("team") is not None and a.get("team") != e.team,
                "shooter": {
                    "track": track,
                    "cap_colour": a.get("cap_colour"),
                    "team": a.get("team"),
                    "confidence": a.get("confidence"),
                    "runner_up": a.get("runner_up"),
                    "reason": a.get("reason"),
                },
                "candidates": [i for i, _ in sorted(tracks, key=lambda p: p[0]["track"])],
                "src": src,
                "clip_start": round(start - offset, 3),
                "clip_end": round(end - offset, 3),
                "release": round(e.time_s - offset, 3),
                "still": still,
            }
        )
    cap.release()

    game_id = events[0].game_id if events else Path(video).stem
    data = {
        "format": FORMAT,
        "game_id": game_id,
        "video": Path(video).name,
        "video_src": whole,
        "fps": info.fps,
        "teams": team_names(players),
        "outcomes": OUTCOMES,
        "shot_types": shot_types or SHOT_TYPES,
        "shots": shots,
    }
    page = json.dumps(data).replace("</", "<\\/")
    template = PAGE_TEMPLATE.read_text(encoding="utf-8")
    (out / "index.html").write_text(template.replace("__DATA__", page), encoding="utf-8")
    return data


def load_reviewed(path: str | Path) -> tuple[str, list[Event], list[dict[str, Any]]]:
    """The kept shots of an export as Events, plus the extra keys (outcome, shot_type) of each."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = d["events"] if isinstance(d, dict) else d
    events, extras = [], []
    for row in rows:
        events.append(Event(**{k: v for k, v in row.items() if k in EVENT_KEYS}))
        extras.append({k: v for k, v in row.items() if k not in EVENT_KEYS})
    game_id = d.get("game_id") if isinstance(d, dict) else None
    return game_id or (events[0].game_id if events else ""), events, extras


def summarize(review: dict[str, Any], min_conf: float = 0.5) -> dict[str, Any]:
    """How often the model's call survived review, per field, over the detections reviewed."""
    shots = review.get("shots", [])
    detected = [s for s in shots if s.get("model") is not None]
    done = [s for s in detected if s["review"]["status"] != "todo"]
    kept = [s for s in done if s["review"]["status"] == "kept"]

    def same(field: str, model_field: str | None = None) -> int:
        mf = model_field or field
        return sum(s["model"].get(mf) == s["review"].get(field) for s in kept)

    outcomes: dict[str, int] = {}
    for e in review.get("events", []):
        key = e.get("outcome") or "not set"
        outcomes[key] = outcomes.get(key, 0) + 1
    return {
        "detections": len(detected),
        "reviewed": len(done),
        "kept": len(kept),
        "rejected": len(done) - len(kept),
        "added": sum(1 for s in shots if s.get("model") is None),
        # The model never guesses a shot type, so setting one doesn't count as a correction.
        "kept_unchanged": sum(
            1 for s in kept if s.get("changed") is not None and set(s["changed"]) <= {"shot_type"}
        ),
        # Did the confidence separate real shots from false alarms? (kept, rejected) per side.
        "confident": (
            sum(1 for s in kept if (s["model"].get("confidence") or 0) >= min_conf),
            sum(
                1 for s in done if s not in kept and (s["model"].get("confidence") or 0) >= min_conf
            ),
        ),
        "unsure": (
            sum(1 for s in kept if (s["model"].get("confidence") or 0) < min_conf),
            sum(
                1 for s in done if s not in kept and (s["model"].get("confidence") or 0) < min_conf
            ),
        ),
        "min_conf": min_conf,
        "team_right": same("team"),
        "shooter_right": same("track", "shooter_track"),
        "outcome_guess_right": same("outcome", "outcome_guess"),
        "outcomes": outcomes,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m cliptread_ml.review", description=__doc__)
    ap.formatter_class = argparse.RawDescriptionHelpFormatter
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the review page, clips and stills")
    b.add_argument("video", help="the video the event times refer to (full quality is best)")
    b.add_argument("events", help="events JSON from detect-shots or assign")
    b.add_argument("--out", required=True, help="folder for index.html, clips/ and stills/")
    b.add_argument("--assignments", help="--assignments JSON from assign (shooter per shot)")
    b.add_argument("--players", help="tracks JSON from track_players (boxes on the stills)")
    b.add_argument("--before", type=float, default=4.0, help="seconds before release (default 4)")
    b.add_argument("--after", type=float, default=3.0, help="seconds after release (default 3)")
    b.add_argument(
        "--no-clips", action="store_true", help="play the whole video instead of cutting clips"
    )
    b.add_argument("--shot-types", help="comma-separated shot types for the page")
    s = sub.add_parser("summary", help="what the review kept, rejected and changed")
    s.add_argument("reviewed", help="<game_id>.reviewed.json exported from the page")
    args = ap.parse_args(argv)

    if args.cmd == "build":
        types = [t.strip() for t in args.shot_types.split(",")] if args.shot_types else None
        data = build_review(
            args.video,
            args.events,
            args.out,
            args.assignments,
            args.players,
            args.before,
            args.after,
            not args.no_clips,
            types,
        )
        page = Path(args.out) / "index.html"
        print(f"{len(data['shots'])} shots -> {page.resolve()}", file=sys.stderr)
        print("open it in Chrome or Edge; Export saves the corrections", file=sys.stderr)
        return 0

    review = json.loads(Path(args.reviewed).read_text(encoding="utf-8"))
    s = summarize(review)
    print(f"game {review.get('game_id')}: {s['reviewed']} of {s['detections']} detections reviewed")
    print(f"  kept {s['kept']}, rejected {s['rejected']}, added by hand {s['added']}")
    if s["kept"]:
        k = s["kept"]
        print(f"  kept unchanged {s['kept_unchanged']} of {k}")
        print(f"  team kept {s['team_right']} of {k}, shooter track kept {s['shooter_right']}")
        print(f"  outcome guess right {s['outcome_guess_right']} of {k}")
    c = s["min_conf"]
    print(f"  confidence >= {c}: kept {s['confident'][0]}, rejected {s['confident'][1]}")
    print(f"  confidence <  {c}: kept {s['unsure'][0]}, rejected {s['unsure'][1]}")
    print("  outcomes: " + ", ".join(f"{k} {v}" for k, v in sorted(s["outcomes"].items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
