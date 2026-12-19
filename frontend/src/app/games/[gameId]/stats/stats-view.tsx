"use client";

import Link from "next/link";
import { useEffect, useState } from "react";
import { type GameStats, type StatLine, type StatsSource, type TeamStats, getGameStats } from "@/lib/stats";
import styles from "./stats.module.css";

type StatsState =
  | { state: "loading" }
  | { state: "ok"; stats: GameStats }
  | { state: "error"; message: string };

type SourceChoice = "all" | StatsSource;

function pct(value: number | null): string {
  return value === null ? "-" : `${value.toFixed(1)}%`;
}

function TeamSection({ team }: { team: TeamStats }) {
  const rows: { cap: string; line: StatLine }[] = team.players.map((p) => ({
    cap: String(p.cap_number),
    line: p,
  }));
  if (team.unknown_cap_events > 0) rows.push({ cap: "?", line: team.unknown_cap });

  return (
    <section className={styles.team}>
      <h2>{team.team === "home" ? "Home" : "Away"}</h2>
      <p>
        {team.goals} goals on {team.shot_attempts} shot attempts ({pct(team.shooting_pct)}) ·
        exclusions committed {team.exclusions_committed} / drawn {team.exclusions_drawn} ·
        counterattacks {team.counterattacks} · turnovers {team.turnovers}
      </p>
      {rows.length === 0 ? (
        <p className={styles.muted}>No events.</p>
      ) : (
        <table className={styles.table}>
          <thead>
            <tr>
              <th scope="col">Cap</th>
              <th scope="col">Shots</th>
              <th scope="col">Goals</th>
              <th scope="col">Sh%</th>
              <th scope="col">Excl</th>
              <th scope="col">Counter</th>
              <th scope="col">TO</th>
            </tr>
          </thead>
          <tbody>
            {rows.map(({ cap, line }) => (
              <tr key={cap}>
                <th scope="row">{cap}</th>
                <td>{line.shot_attempts}</td>
                <td>{line.goals}</td>
                <td>{pct(line.shooting_pct)}</td>
                <td>{line.exclusions_committed}</td>
                <td>{line.counterattacks}</td>
                <td>{line.turnovers}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {team.unknown_cap_events > 0 && (
        <p className={styles.muted}>? = cap unknown ({team.unknown_cap_events} events)</p>
      )}
    </section>
  );
}

export function StatsView({ gameId }: { gameId: string }) {
  const [source, setSource] = useState<SourceChoice>("all");
  const [result, setResult] = useState<StatsState>({ state: "loading" });

  useEffect(() => {
    let cancelled = false;
    getGameStats(gameId, source === "all" ? undefined : source)
      .then((stats) => {
        if (!cancelled) setResult({ state: "ok", stats });
      })
      .catch((err: unknown) => {
        const message = err instanceof Error ? err.message : String(err);
        if (!cancelled) setResult({ state: "error", message });
      });
    return () => {
      cancelled = true;
    };
  }, [gameId, source]);

  return (
    <main className={styles.page}>
      <header>
        <Link href={`/games/${encodeURIComponent(gameId)}`}>← Back to tagging</Link>
        <h1>
          Stats for <code>{gameId}</code>
        </h1>
        <label>
          Tags from:{" "}
          <select
            value={source}
            onChange={(e) => {
              setResult({ state: "loading" });
              setSource(e.target.value as SourceChoice);
            }}
          >
            <option value="all">All</option>
            <option value="human">Human</option>
            <option value="model">Model</option>
          </select>
        </label>
      </header>

      {result.state === "loading" && <p className={styles.muted}>Loading stats…</p>}
      {result.state === "error" && (
        <p className={styles.error} role="alert">
          Could not load stats ({result.message}). Is the backend running?
        </p>
      )}
      {result.state === "ok" && (
        <>
          <p className={styles.muted}>
            {result.stats.event_count} {result.stats.event_count === 1 ? "event" : "events"}
          </p>
          {result.stats.teams.map((team) => (
            <TeamSection key={team.team} team={team} />
          ))}
        </>
      )}
    </main>
  );
}
