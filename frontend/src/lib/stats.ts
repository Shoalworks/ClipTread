// Client for GET /games/{game_id}/stats. Shapes mirror backend/app/stats.py.
import { API_URL } from "./api";
import type { Team } from "./events";

export type StatsSource = "human" | "model";

export interface StatLine {
  shot_attempts: number;
  goals: number;
  exclusions_committed: number;
  /** Fast breaks, including old tags saved as "counterattack". */
  fast_breaks: number;
  turnovers: number;
  /** Goals as a percentage of shot attempts, one decimal. Null with no attempts. */
  shooting_pct: number | null;
}

export interface PlayerStats extends StatLine {
  cap_number: number;
}

export interface TeamStats extends StatLine {
  team: Team;
  exclusions_drawn: number;
  unknown_cap: StatLine;
  unknown_cap_events: number;
  players: PlayerStats[];
}

export interface GameStats {
  game_id: string;
  event_count: number;
  source: StatsSource | null;
  teams: TeamStats[];
}

export async function getGameStats(gameId: string, source?: StatsSource): Promise<GameStats> {
  const query = source ? `?source=${source}` : "";
  const path = `/games/${encodeURIComponent(gameId)}/stats${query}`;
  const res = await fetch(`${API_URL}${path}`);
  if (!res.ok) throw new Error(`HTTP ${res.status} on ${path}`);
  return (await res.json()) as GameStats;
}
