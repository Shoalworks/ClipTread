// Client for the events API. Shapes mirror docs/event-schema.md and backend/app/events.py.
import { API_URL } from "./api";

export const EVENT_TYPES = ["shot", "goal", "exclusion", "counterattack", "turnover"] as const;
export type EventType = (typeof EVENT_TYPES)[number];
export type Team = "home" | "away";

export interface GameEvent {
  id: string;
  game_id: string;
  type: EventType;
  time_s: number;
  team: Team;
  cap_number: number | null;
  source: "human" | "model";
  confidence: number | null;
  notes: string | null;
}

export interface EventCreate {
  type: EventType;
  time_s: number;
  team: Team;
  cap_number: number | null;
  notes?: string | null;
}

export interface GameSummary {
  game_id: string;
  event_count: number;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_URL}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...init?.headers },
  });
  if (!res.ok) throw new Error(`HTTP ${res.status} on ${path}`);
  return (res.status === 204 ? undefined : await res.json()) as T;
}

const gamePath = (gameId: string) => `/games/${encodeURIComponent(gameId)}/events`;

export function listGames(): Promise<GameSummary[]> {
  return request("/games");
}

export function listEvents(gameId: string): Promise<GameEvent[]> {
  return request(gamePath(gameId));
}

export function createEvent(gameId: string, body: EventCreate): Promise<GameEvent> {
  return request(gamePath(gameId), { method: "POST", body: JSON.stringify(body) });
}

export function deleteEvent(gameId: string, eventId: string): Promise<void> {
  return request(`${gamePath(gameId)}/${encodeURIComponent(eventId)}`, { method: "DELETE" });
}

/** A person's tags for part of a game, in the label format `cliptread_ml score` reads. */
export interface AnswerKey {
  game_id: string;
  description: string;
  clip_start_s: number;
  clip_end_s: number;
  ambiguous_s: number[];
  events: GameEvent[];
}

export function getAnswerKey(
  gameId: string,
  clipStartS: number,
  clipEndS: number,
  description: string,
): Promise<AnswerKey> {
  const params = new URLSearchParams({
    clip_start_s: String(clipStartS),
    clip_end_s: String(clipEndS),
    description,
  });
  return request(`/games/${encodeURIComponent(gameId)}/answer-key?${params}`);
}
