"""Ask Gemini to list water polo events in a game video, as schema events for review.

Optional and experimental: a quick second opinion to compare with the rule-based
detector, not a replacement for it. Every event comes back as `source: "model"`
with `cap_number` filled only when Gemini says it can read it, so a person still
accepts or rejects each one.

Input is either a public YouTube link (Gemini fetches it; private and unlisted
videos are refused by the API) or a local file, which is uploaded to Google
through the Files API. Only send footage the owner has chosen to send: game film
shows minors.

The API key is read from the GEMINI_API_KEY environment variable (or a git-ignored
ml/.env you load yourself). Never put it in code or commit it.

Needs the optional extra: `uv sync --extra gemini` (google-genai).
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .events import Event

DEFAULT_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
EVENT_TYPES = ["shot", "goal", "exclusion", "fast_break", "turnover"]
YOUTUBE_RE = re.compile(r"^https://(www\.|m\.)?(youtube\.com/(watch\?|live/|shorts/)|youtu\.be/)")

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string", "description": "Two or three sentences on the video"},
        "events": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "time": {"type": "string", "description": "H:MM:SS or MM:SS"},
                    "type": {"type": "string", "enum": EVENT_TYPES},
                    "team": {"type": "string", "enum": ["home", "away"]},
                    "cap_number": {"type": ["integer", "null"], "minimum": 1, "maximum": 99},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                    "description": {"type": "string"},
                },
                "required": ["time", "type", "team", "confidence", "description"],
            },
        },
    },
    "required": ["summary", "events"],
}


def build_prompt(
    home_caps: str = "dark (red)",
    away_caps: str = "white",
    types: list[str] | None = None,
    start_s: float | None = None,
    end_s: float | None = None,
) -> str:
    wanted = ", ".join(types or EVENT_TYPES)
    window = ""
    if start_s is not None or end_s is not None:
        a = format_time(start_s or 0.0)
        b = format_time(end_s) if end_s is not None else "the end"
        window = f"Only look at the stretch from {a} to {b}. "
    return (
        "This is film of a water polo game, usually from a camera in the stands that pans "
        f"to follow play. The home team wears {home_caps} caps; the away team wears "
        f"{away_caps} caps. Goalkeepers wear red caps (home goalie with dark panels, away "
        "goalie with white panels).\n\n"
        f"{window}List every event of these types: {wanted}.\n"
        "- shot: the ball is thrown at goal (saved, blocked, missed or scored).\n"
        "- goal: the ball crosses the goal line. Tag a goal as a goal, not also as a shot.\n"
        "- exclusion: the referee sends a player to the re-entry area for 20 seconds.\n"
        "- fast_break: as possession changes, a player of the team that gains the ball "
        "gets open water: closer to the goal they attack than every field defender (not "
        "the goalie) by about a body length.\n"
        "- turnover: a team loses the ball without a shot (bad pass, offensive foul, "
        "shot clock).\n"
        "For each event give the time from the start of the whole video as H:MM:SS or "
        "MM:SS, the team that did it (for an exclusion and a turnover, the team of the "
        "excluded player or the team that lost the ball; for a fast break, the team "
        "that broke), the cap number only if you can actually read it (otherwise null), "
        "your confidence from 0 to 1, and one short "
        "description of what happened. Do not guess events you cannot see. Do not name "
        "people or schools."
    )


def format_time(t: float) -> str:
    h, rem = divmod(int(round(t)), 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def parse_time(text: str) -> float:
    """'1:02:03', '12:34', '12:34.5' or '754' -> seconds."""
    parts = text.strip().split(":")
    if not 1 <= len(parts) <= 3:
        raise ValueError(f"bad time {text!r}")
    total = 0.0
    for p in parts:
        total = total * 60 + float(p)
    if total < 0:
        raise ValueError(f"bad time {text!r}")
    return total


@dataclass
class GeminiResult:
    summary: str
    events: list[Event]
    skipped: list[dict[str, Any]]


def to_events(data: dict[str, Any], game_id: str, model: str) -> GeminiResult:
    """Turn Gemini's JSON into schema events. Rows that break the schema are skipped."""
    events: list[Event] = []
    skipped: list[dict[str, Any]] = []
    for row in data.get("events") or []:
        try:
            if row["type"] not in EVENT_TYPES or row["team"] not in ("home", "away"):
                raise ValueError("type or team outside the schema")
            cap = row.get("cap_number")
            if cap is not None and not (isinstance(cap, int) and 1 <= cap <= 99):
                cap = None
            conf = row.get("confidence")
            conf = None if conf is None else min(max(float(conf), 0.0), 1.0)
            events.append(
                Event(
                    id="",
                    game_id=game_id,
                    type=row["type"],
                    time_s=round(parse_time(str(row["time"])), 2),
                    team=row["team"],
                    cap_number=cap,
                    source="model",
                    confidence=conf,
                    notes=f"gemini ({model}): {row.get('description') or ''}".strip(),
                )
            )
        except (KeyError, TypeError, ValueError):
            skipped.append(row)
    events.sort(key=lambda e: e.time_s)
    for i, e in enumerate(events, 1):
        e.id = f"gem_{game_id}_{i:03d}"
    return GeminiResult(summary=str(data.get("summary") or ""), events=events, skipped=skipped)


def is_youtube_url(s: str) -> bool:
    return bool(YOUTUBE_RE.match(s))


def _offset(t: float | None) -> str | None:
    return None if t is None else f"{int(t)}s"


def ask_gemini(
    source: str,
    prompt: str,
    model: str = DEFAULT_MODEL,
    start_s: float | None = None,
    end_s: float | None = None,
    fps: float | None = None,
    client: Any = None,
) -> dict[str, Any]:
    """Send one video (YouTube URL or local path) plus the prompt; return parsed JSON."""
    try:
        from google import genai
        from google.genai import types
    except ImportError as e:  # pragma: no cover - depends on the optional extra
        raise RuntimeError("google-genai is not installed: cd ml && uv sync --extra gemini") from e

    if client is None:
        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError("set GEMINI_API_KEY in your environment (never commit it)")
        client = genai.Client()

    uploaded = None
    try:
        if is_youtube_url(source):
            file_data = types.FileData(file_uri=source)
        else:
            path = Path(source)
            if not path.is_file():
                raise FileNotFoundError(source)
            uploaded = client.files.upload(file=str(path))
            while uploaded.state.name == "PROCESSING":
                time.sleep(5)
                uploaded = client.files.get(name=uploaded.name)
            if uploaded.state.name != "ACTIVE":
                raise RuntimeError(f"Gemini could not process the upload: {uploaded.state.name}")
            file_data = types.FileData(file_uri=uploaded.uri, mime_type=uploaded.mime_type)

        meta = None
        if start_s is not None or end_s is not None or fps is not None:
            meta = types.VideoMetadata(
                start_offset=_offset(start_s), end_offset=_offset(end_s), fps=fps
            )
        video = types.Part(file_data=file_data, video_metadata=meta)
        resp = client.models.generate_content(
            model=model,
            contents=types.Content(parts=[video, types.Part(text=prompt)]),
            config={
                "response_mime_type": "application/json",
                "response_json_schema": RESPONSE_SCHEMA,
            },
        )
    finally:
        # Uploads expire after two days anyway; delete now so footage doesn't linger.
        if uploaded is not None:
            client.files.delete(name=uploaded.name)
    return json.loads(resp.text)
