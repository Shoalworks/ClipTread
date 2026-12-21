import type { EventType, Team } from "@/lib/events";

/** Format seconds as m:ss.s, e.g. 754.5 -> "12:34.5". */
export function formatTime(seconds: number): string {
  const tenths = Math.round(Math.max(0, seconds) * 10);
  const minutes = Math.floor(tenths / 600);
  const rest = ((tenths % 600) / 10).toFixed(1).padStart(4, "0");
  return `${minutes}:${rest}`;
}

export const EVENT_LABELS: Record<EventType, string> = {
  shot: "Shot",
  goal: "Goal",
  exclusion: "Exclusion",
  counterattack: "Fast break",
  turnover: "Turnover",
  fast_break: "Fast break",
};

export const EVENT_KEYS: Record<EventType, string> = {
  shot: "S",
  goal: "G",
  exclusion: "E",
  counterattack: "",
  turnover: "T",
  fast_break: "F",
};

export function formatCap(cap: number | null): string {
  return cap === null ? "?" : String(cap);
}

/** Status line text, e.g. "Goal, home #7 at 12:34.5". */
export function describeEvent(type: EventType, team: Team, cap: number | null, time: number) {
  return `${EVENT_LABELS[type]}, ${team} #${formatCap(cap)} at ${formatTime(time)}`;
}

/** Parse "12:34.5", "1:02:03" or plain seconds ("754.5") into seconds. Null if invalid. */
export function parseTime(text: string): number | null {
  const parts = text.trim().split(":");
  if (parts.length > 3 || parts.some((p) => !/^\d+(\.\d+)?$/.test(p))) return null;
  return parts.reduce((total, part) => total * 60 + Number(part), 0);
}
