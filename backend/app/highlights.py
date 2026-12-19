"""Highlight clip lists built from a game's tags. Text only: this never reads video.

Each event becomes a window from `lead_in_s` before it to `tail_s` after it. Windows in the
same reel that overlap (or sit within `merge_gap_s` of each other) merge into one clip, so a
shot followed two seconds later by a goal plays once. Every team gets a reel of all its
events; every known cap number gets a player reel. Events with no cap number appear only in
their team's reel.

`ffmpeg_commands` turns a plan into one ffmpeg command per reel that the user runs on their
own machine against their own video file.
"""

from collections.abc import Iterable

from pydantic import BaseModel, Field

from app.events import Event, Source, Team

TEAMS: tuple[Team, ...] = ("home", "away")


class ClipOptions(BaseModel):
    """How event times turn into clips."""

    lead_in_s: float = Field(default=5.0, ge=0, description="Seconds kept before each event")
    tail_s: float = Field(default=3.0, ge=0, description="Seconds kept after each event")
    merge_gap_s: float = Field(
        default=0.0, ge=0, description="Merge clips whose gap is at most this many seconds"
    )
    types: list[str] | None = Field(default=None, description="Only these event types")
    source: Source | None = Field(default=None, description="Only events from this source")
    video_duration_s: float | None = Field(
        default=None, gt=0, description="Clamp clip ends to the video length when known"
    )


class Clip(BaseModel):
    start_s: float
    end_s: float
    duration_s: float
    event_ids: list[str]
    event_types: list[str]


class Reel(BaseModel):
    """An ordered list of clips for one team or one player."""

    name: str = Field(description="File-safe name, e.g. home_team or away_cap07")
    team: Team
    cap_number: int | None = Field(description="null for a team reel")
    clips: list[Clip]
    total_s: float


class HighlightPlan(BaseModel):
    game_id: str
    options: ClipOptions
    teams: list[Reel]
    players: list[Reel]


def build_clips(events: Iterable[Event], options: ClipOptions) -> list[Clip]:
    """Turn events into sorted, merged clips."""
    windows: list[tuple[float, float, Event]] = []
    for event in events:
        start = max(0.0, event.time_s - options.lead_in_s)
        end = event.time_s + options.tail_s
        if options.video_duration_s is not None:
            end = min(end, options.video_duration_s)
            if start >= end:  # event tagged past the end of the video
                continue
        windows.append((start, end, event))
    windows.sort(key=lambda w: (w[0], w[2].time_s, w[2].id))

    clips: list[Clip] = []
    for start, end, event in windows:
        last = clips[-1] if clips else None
        if last is not None and start <= last.end_s + options.merge_gap_s:
            last.end_s = max(last.end_s, end)
            last.event_ids.append(event.id)
            last.event_types.append(event.type)
        else:
            clips.append(
                Clip(
                    start_s=start,
                    end_s=end,
                    duration_s=0,
                    event_ids=[event.id],
                    event_types=[event.type],
                )
            )
    for clip in clips:
        clip.start_s = round(clip.start_s, 3)
        clip.end_s = round(clip.end_s, 3)
        clip.duration_s = round(clip.end_s - clip.start_s, 3)
    return clips


def _reel(name: str, team: Team, cap: int | None, events: list[Event], o: ClipOptions) -> Reel:
    clips = build_clips(events, o)
    return Reel(
        name=name,
        team=team,
        cap_number=cap,
        clips=clips,
        total_s=round(sum(c.duration_s for c in clips), 3),
    )


def build_plan(game_id: str, events: Iterable[Event], options: ClipOptions) -> HighlightPlan:
    """Team and player reels for one game. Reels with no clips are left out."""
    chosen = [
        e
        for e in events
        if e.game_id == game_id
        and (options.types is None or e.type in options.types)
        and (options.source is None or e.source == options.source)
    ]
    teams: list[Reel] = []
    players: list[Reel] = []
    for team in TEAMS:
        team_events = [e for e in chosen if e.team == team]
        reel = _reel(f"{team}_team", team, None, team_events, options)
        if reel.clips:
            teams.append(reel)
        caps = sorted({e.cap_number for e in team_events if e.cap_number is not None})
        for cap in caps:
            cap_events = [e for e in team_events if e.cap_number == cap]
            reel = _reel(f"{team}_cap{cap:02d}", team, cap, cap_events, options)
            if reel.clips:
                players.append(reel)
    return HighlightPlan(game_id=game_id, options=options, teams=teams, players=players)


# Characters that are special inside double quotes in bash or PowerShell.
_UNSAFE_PATH_CHARS = set('"$`')


def _quote(path: str) -> str:
    bad = _UNSAFE_PATH_CHARS & set(path)
    if bad:
        raise ValueError(f"Path {path!r} contains {''.join(sorted(bad))}; rename it first")
    return f'"{path}"'


def ffmpeg_command(reel: Reel, video: str, output: str, audio: bool = True) -> str:
    """One ffmpeg command that cuts every clip of a reel and joins them into one file.

    Each clip is its own input (`-ss` and `-t` before `-i` seek fast and cut accurately
    when re-encoding), and the concat filter joins them. Pass audio=False for silent video,
    since the concat filter fails when it expects an audio stream that is not there.
    """
    src = _quote(video)
    inputs = " ".join(f"-ss {c.start_s:.3f} -t {c.duration_s:.3f} -i {src}" for c in reel.clips)
    streams = "".join(f"[{i}:v][{i}:a]" if audio else f"[{i}:v]" for i in range(len(reel.clips)))
    n = len(reel.clips)
    if audio:
        graph = f"{streams}concat=n={n}:v=1:a=1[v][a]"
        maps = '-map "[v]" -map "[a]" -c:a aac'
    else:
        graph = f"{streams}concat=n={n}:v=1:a=0[v]"
        maps = '-map "[v]"'
    return (
        f'ffmpeg -hide_banner {inputs} -filter_complex "{graph}" {maps} '
        f"-c:v libx264 -preset veryfast -crf 20 {_quote(output)}"
    )


def ffmpeg_commands(
    plan: HighlightPlan, video: str, out_dir: str = "highlights", audio: bool = True
) -> str:
    """A command file with one ffmpeg line per reel.

    The lines work in bash, Git Bash and PowerShell: `#` starts a comment in all three and
    every path is double-quoted. Run it from the folder that holds the video.
    """
    reels = plan.teams + plan.players
    lines = [
        f"# ClipTread highlight reels for {plan.game_id}",
        f"# Lead-in {plan.options.lead_in_s:g} s, tail {plan.options.tail_s:g} s, "
        f"{len(reels)} reels. Needs ffmpeg on PATH. Video: {video}",
        f"# Make the output folder first: mkdir {_quote(out_dir)}",
        "",
    ]
    for reel in reels:
        output = f"{out_dir}/{plan.game_id}_{reel.name}.mp4"
        lines.append(f"# {reel.name}: {len(reel.clips)} clips, {reel.total_s:g} s")
        lines.append(ffmpeg_command(reel, video, output, audio))
    return "\n".join(lines) + "\n"
