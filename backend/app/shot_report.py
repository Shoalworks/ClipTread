"""Per-player shot stats and one-player reels from detected (or reviewed) shots.

Reads the shot events the ML pipeline writes (`detect-shots`, then `cliptread_ml.assign`,
which puts the shooter's track id in `notes`). When a reviewed file exists, that wins: it is
the same events after a person accepted or rejected each shot and set its team, cap number
and outcome. Pure Python over JSON: no video, no GPU.

Reviewed file, exported by the review page as `<game_id>.reviewed.json` next to the
detections (or `<detections name>.reviewed.json`, or passed by path):

    {"game_id": "game-a", "events": [{...Event..., "outcome": "blocked"}, ...], ...}

A bare list of events also works, and other keys (`shot_type`, `shots`, ...) are ignored.
Rejected shots are left out of `events`. `outcome` is goal, saved, blocked, missed or null;
a `goal` event is always a goal.

A player is `team` + `cap_number` once a cap is set by hand. Before that, a shot is kept
under the shooter's track id (`track 12`), so stats and reels work on raw detections too.
Without a review, the outcome is the detector's guess from its notes (see `raw_outcome`).
"""

import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from app.events import Event, Team

Outcome = Literal["goal", "saved", "blocked", "missed"]
OUTCOMES: tuple[Outcome, ...] = ("goal", "saved", "blocked", "missed")
DataSource = Literal["reviewed", "raw"]

_TRACK = re.compile(r"shooter: track (\d+)")


class Shot(BaseModel):
    """A shot attempt with whoever took it and how it ended."""

    event: Event
    outcome: Outcome | None
    track_id: int | None

    @property
    def team(self) -> Team:
        return self.event.team

    @property
    def cap_number(self) -> int | None:
        return self.event.cap_number


class _ReviewedEvent(Event):
    model_config = ConfigDict(extra="ignore")
    outcome: Outcome | None = None


class _ReviewedFile(BaseModel):
    model_config = ConfigDict(extra="ignore")
    game_id: str | None = None
    events: list[_ReviewedEvent]


def track_id_from_notes(notes: str | None) -> int | None:
    """The track id that `cliptread_ml.assign` wrote into notes, if any."""
    match = _TRACK.search(notes or "")
    return int(match.group(1)) if match else None


def raw_outcome(event: Event) -> Outcome | None:
    """The detector's guess, read from the outcome text `shots_to_events` writes.

    "did not reach goal" reads as blocked. "stopped at goal" reads as saved (it may be a
    block at the goal). "reached goal" and "lost near goal" may be a goal or a save, so
    they stay unknown until someone reviews them.
    """
    if event.type == "goal":
        return "goal"
    notes = event.notes or ""
    if "did not reach goal" in notes:
        return "blocked"
    if "stopped at goal" in notes:
        return "saved"
    return None


def shots_from_raw(events: Iterable[Event]) -> list[Shot]:
    return [
        Shot(event=e, outcome=raw_outcome(e), track_id=track_id_from_notes(e.notes))
        for e in events
        if e.type in ("shot", "goal")
    ]


def parse_reviewed(data: bytes) -> list[Shot]:
    """Shots from a reviewed file (object with `events`, or a bare list)."""
    if data.lstrip().startswith(b"["):
        events = TypeAdapter(list[_ReviewedEvent]).validate_json(data)
    else:
        events = _ReviewedFile.model_validate_json(data).events
    shots = []
    for e in events:
        if e.type not in ("shot", "goal"):
            continue
        outcome: Outcome | None = "goal" if e.type == "goal" else e.outcome
        event = Event(**e.model_dump(exclude={"outcome"}))
        if outcome == "goal" and event.type != "goal":
            event = event.model_copy(update={"type": "goal"})
        shots.append(Shot(event=event, outcome=outcome, track_id=track_id_from_notes(e.notes)))
    return shots


def reviewed_paths_for(detections: Path, game_ids: Iterable[str] = ()) -> list[Path]:
    """Where a reviewed file for these detections may sit, best first.

    `game.assigned.events.json` -> `game.assigned.events.reviewed.json`, then
    `<game_id>.reviewed.json` in the same folder (what the review page exports).
    """
    name = detections.name.removesuffix(".json")
    paths = [detections.with_name(f"{name}.reviewed.json")]
    paths += [detections.with_name(f"{g}.reviewed.json") for g in sorted(set(game_ids))]
    return paths


def load_shots(
    detections: Path | None, reviewed: Path | None = None
) -> tuple[list[Shot], DataSource, Path]:
    """Reviewed shots when a reviewed file exists, else the raw detections.

    Returns the shots, which kind they are, and the file they came from.
    """
    raw: list[Event] = []
    if detections is not None:
        raw = TypeAdapter(list[Event]).validate_json(detections.read_bytes())
        if reviewed is None:
            found = [
                p for p in reviewed_paths_for(detections, (e.game_id for e in raw)) if p.exists()
            ]
            reviewed = found[0] if found else None
    if reviewed is not None:
        return parse_reviewed(reviewed.read_bytes()), "reviewed", reviewed
    if detections is None:
        raise ValueError("Give a detections file or a reviewed file")
    return shots_from_raw(raw), "raw", detections


class PlayerKey(BaseModel):
    """Who took a shot: a cap number when known, else a track id, else nobody."""

    model_config = ConfigDict(frozen=True)
    team: Team
    cap_number: int | None = None
    track_id: int | None = None

    @property
    def label(self) -> str:
        if self.cap_number is not None:
            return f"{self.team} cap {self.cap_number}"
        if self.track_id is not None:
            return f"track {self.track_id}"
        return f"{self.team} unknown"

    @property
    def file_name(self) -> str:
        if self.cap_number is not None:
            return f"{self.team}_cap{self.cap_number:02d}"
        if self.track_id is not None:
            return f"track{self.track_id}"
        return f"{self.team}_unknown"


def player_of(shot: Shot) -> PlayerKey:
    if shot.cap_number is not None:
        return PlayerKey(team=shot.team, cap_number=shot.cap_number)
    return PlayerKey(team=shot.team, track_id=shot.track_id)


class PlayerShotStats(BaseModel):
    game_id: str
    team: Team
    cap_number: int | None
    track_id: int | None = Field(description="Set only while no cap number is assigned")
    shots: int = 0
    goals: int = 0
    saved: int = 0
    blocked: int = 0
    missed: int = 0
    unknown: int = Field(default=0, description="Outcome not known yet")
    data: DataSource

    @property
    def shooting_pct(self) -> float | None:
        return None if self.shots == 0 else round(100 * self.goals / self.shots, 1)


def _sort_key(s: PlayerShotStats) -> tuple[str, int, int, int]:
    """Home before away; caps in number order, then tracks, then the unknown line."""
    team = 0 if s.team == "home" else 1
    if s.cap_number is not None:
        return (s.game_id, team, 0, s.cap_number)
    if s.track_id is not None:
        return (s.game_id, team, 1, s.track_id)
    return (s.game_id, team, 2, 0)


def player_stats(shots: Sequence[Shot], data: DataSource) -> list[PlayerShotStats]:
    """One line per game, team and player, ordered home before away."""
    lines: dict[tuple[str, PlayerKey], PlayerShotStats] = {}
    for shot in shots:
        key = player_of(shot)
        line = lines.setdefault(
            (shot.event.game_id, key),
            PlayerShotStats(
                game_id=shot.event.game_id,
                team=key.team,
                cap_number=key.cap_number,
                track_id=key.track_id,
                data=data,
            ),
        )
        line.shots += 1
        if shot.outcome == "goal":
            line.goals += 1
        elif shot.outcome is None:
            line.unknown += 1
        else:
            setattr(line, shot.outcome, getattr(line, shot.outcome) + 1)
    return sorted(lines.values(), key=_sort_key)


CSV_COLUMNS = (
    "game_id",
    "team",
    "cap_number",
    "track_id",
    "shots",
    "goals",
    "saved",
    "blocked",
    "missed",
    "unknown",
    "shooting_pct",
    "data",
)


def csv_rows(stats: Iterable[PlayerShotStats]) -> list[list[str]]:
    rows = [list(CSV_COLUMNS)]
    for s in stats:
        values = {**s.model_dump(), "shooting_pct": s.shooting_pct}
        rows.append(["" if values[c] is None else str(values[c]) for c in CSV_COLUMNS])
    return rows


def parse_player(text: str) -> PlayerKey:
    """`home:7` or `away:12` for a cap number; `t15` or `home:t15` for a track id."""
    team, sep, who = text.strip().lower().rpartition(":")
    if sep and team not in ("home", "away"):
        raise ValueError(f"Team must be home or away, got {team!r}")
    if who.startswith("t") and who[1:].isdigit():
        return PlayerKey(team=team or "home", track_id=int(who[1:]))
    if who.isdigit() and team:
        return PlayerKey(team=team, cap_number=int(who))  # type: ignore[arg-type]
    raise ValueError(f"Player must look like home:7, home:t15 or t15, got {text!r}")


def shots_for(shots: Iterable[Shot], player: PlayerKey) -> list[Shot]:
    """A player's shots. A track id matches on either team: ids are unique per game, and a
    track's shots can sit on both teams when the attacked goal and the cap colour disagree.
    """
    out = []
    for s in shots:
        key = player_of(s)
        if player.cap_number is not None:
            hit = key.team == player.team and key.cap_number == player.cap_number
        else:
            hit = key.cap_number is None and key.track_id == player.track_id
        if hit:
            out.append(s)
    return out


def ffmpeg_argv(
    clips: Sequence[tuple[float, float]], video: str, output: str, audio: bool = True
) -> list[str]:
    """ffmpeg arguments (no shell) that cut each (start, duration) clip and join them."""
    argv = ["ffmpeg", "-hide_banner", "-y"]
    for start, duration in clips:
        argv += ["-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", video]
    n = len(clips)
    if audio:
        streams = "".join(f"[{i}:v][{i}:a]" for i in range(n))
        argv += ["-filter_complex", f"{streams}concat=n={n}:v=1:a=1[v][a]"]
        argv += ["-map", "[v]", "-map", "[a]", "-c:a", "aac"]
    else:
        streams = "".join(f"[{i}:v]" for i in range(n))
        argv += ["-filter_complex", f"{streams}concat=n={n}:v=1:a=0[v]", "-map", "[v]"]
    argv += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "20", output]
    return argv


def default_output(game_id: str, player: PlayerKey, out_dir: Path) -> Path:
    return out_dir / f"{game_id}_{player.file_name}.mp4"


def reel_summary(shots: Sequence[Shot]) -> list[str]:
    return [
        f"  {s.event.time_s:8.2f}s  {s.event.id}  {s.outcome or 'outcome unknown'}"
        for s in sorted(shots, key=lambda s: s.event.time_s)
    ]
