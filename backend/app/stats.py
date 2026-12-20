"""Per-game, per-team and per-player stats built from tagged events.

Pure Python over a list of `Event`s: no video, no GPU. Used by the
`GET /games/{game_id}/stats` route and the `python -m app.stats_cli` report.

How events are counted (see docs/event-schema.md, "Open questions"):

- A goal is tagged as its own event, not as a shot, so shot attempts = shots + goals and
  shooting % = goals / shot attempts.
- An exclusion's `team` and `cap_number` are read as the player who was **excluded**
  (committed the foul). A team's "exclusions drawn" is the other team's exclusions
  committed. Which player drew an exclusion is not in the schema, so it is not counted
  per player.
- A turnover's `team` and `cap_number` are the player who lost possession.
- A fast break's `team` and `cap_number` are the player who got open water. Old events
  tagged `counterattack` (retired) count as fast breaks.
- Events with `cap_number = null` count toward the team totals and toward the team's
  `unknown_cap` line, never toward a player.
"""

from collections.abc import Iterable

from pydantic import BaseModel, Field, computed_field

from app.events import Event, Source, Team

TEAMS: tuple[Team, Team] = ("home", "away")


class StatLine(BaseModel):
    """Counts for one player, the unknown-cap bucket, or a whole team."""

    shot_attempts: int = 0
    goals: int = 0
    exclusions_committed: int = 0
    fast_breaks: int = 0
    turnovers: int = 0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def shooting_pct(self) -> float | None:
        """Goals as a percentage of shot attempts, one decimal. None with no attempts."""
        if self.shot_attempts == 0:
            return None
        return round(100 * self.goals / self.shot_attempts, 1)

    def add(self, event: Event) -> None:
        if event.type in ("shot", "goal"):
            self.shot_attempts += 1
        if event.type == "goal":
            self.goals += 1
        elif event.type == "exclusion":
            self.exclusions_committed += 1
        elif event.type in ("fast_break", "counterattack"):
            self.fast_breaks += 1
        elif event.type == "turnover":
            self.turnovers += 1


class PlayerStats(StatLine):
    cap_number: int


class TeamStats(StatLine):
    team: Team
    exclusions_drawn: int = 0
    unknown_cap: StatLine = Field(default_factory=StatLine)
    unknown_cap_events: int = 0
    players: list[PlayerStats] = Field(default_factory=list)


class GameStats(BaseModel):
    game_id: str
    event_count: int
    source: Source | None = None
    teams: list[TeamStats]


def compute_game_stats(
    game_id: str, events: Iterable[Event], source: Source | None = None
) -> GameStats:
    """Build stats for one game. With `source`, count only events from that source."""
    teams = {team: TeamStats(team=team) for team in TEAMS}
    players: dict[tuple[Team, int], PlayerStats] = {}
    count = 0
    for event in events:
        if event.game_id != game_id or (source is not None and event.source != source):
            continue
        count += 1
        team = teams[event.team]
        team.add(event)
        if event.cap_number is None:
            team.unknown_cap.add(event)
            team.unknown_cap_events += 1
        else:
            key = (event.team, event.cap_number)
            if key not in players:
                players[key] = PlayerStats(cap_number=event.cap_number)
            players[key].add(event)

    for team_name, team in teams.items():
        other = teams["away" if team_name == "home" else "home"]
        team.exclusions_drawn = other.exclusions_committed
        team.players = sorted(
            (p for (t, _), p in players.items() if t == team_name), key=lambda p: p.cap_number
        )
    return GameStats(game_id=game_id, event_count=count, source=source, teams=list(teams.values()))


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.1f}"


def format_table(stats: GameStats) -> str:
    """A plain-text report for a terminal."""
    header = f"Game {stats.game_id}: {stats.event_count} events"
    if stats.source:
        header += f" (source: {stats.source})"
    lines = [header]
    cols = f"  {'Cap':>4} {'Shots':>6} {'Goals':>6} {'Sh%':>6} {'Excl':>5} {'FB':>4} {'TO':>4}"
    for team in stats.teams:
        lines += [
            "",
            f"{team.team.upper()}: {team.goals} goals on {team.shot_attempts} shots"
            f" ({_pct(team.shooting_pct)}%), exclusions committed {team.exclusions_committed},"
            f" drawn {team.exclusions_drawn}, fast breaks {team.fast_breaks},"
            f" turnovers {team.turnovers}",
            cols,
        ]
        rows: list[tuple[str, StatLine]] = [(str(p.cap_number), p) for p in team.players]
        if team.unknown_cap_events:
            rows.append(("?", team.unknown_cap))
        if not rows:
            lines.append("  (no events)")
        for cap, s in rows:
            lines.append(
                f"  {cap:>4} {s.shot_attempts:>6} {s.goals:>6} {_pct(s.shooting_pct):>6}"
                f" {s.exclusions_committed:>5} {s.fast_breaks:>4} {s.turnovers:>4}"
            )
        if team.unknown_cap_events:
            lines.append(f"  ? = cap unknown ({team.unknown_cap_events} events)")
    return "\n".join(lines)
