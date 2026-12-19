"use client";

import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState, type FormEvent } from "react";
import { listGames, type GameSummary } from "@/lib/events";

// Same rule the backend enforces on the game_id path parameter.
const GAME_ID_PATTERN = /^[A-Za-z0-9_-]{1,100}$/;

type GamesState =
  | { state: "loading" }
  | { state: "ok"; games: GameSummary[] }
  | { state: "error"; message: string };

function gameHref(gameId: string): string {
  return `/games/${encodeURIComponent(gameId)}`;
}

export function GamePicker() {
  const router = useRouter();
  const [games, setGames] = useState<GamesState>({ state: "loading" });
  const [newId, setNewId] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    listGames()
      .then((list) => setGames({ state: "ok", games: list }))
      .catch((err: Error) => setGames({ state: "error", message: err.message }));
  }, []);

  function handleSubmit(e: FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const id = newId.trim();
    if (!GAME_ID_PATTERN.test(id)) {
      setError("Use 1-100 letters, digits, dashes or underscores (no spaces).");
      return;
    }
    setError(null);
    router.push(gameHref(id));
  }

  return (
    <section>
      <h2>Games</h2>
      {games.state === "loading" && <p>Loading games…</p>}
      {games.state === "error" && (
        <p>
          Could not load games ({games.message}). You can still open a game by id
          below once the backend is running.
        </p>
      )}
      {games.state === "ok" && games.games.length === 0 && (
        <p>No games tagged yet. Open one below to start.</p>
      )}
      {games.state === "ok" && games.games.length > 0 && (
        <ul>
          {games.games.map((g) => (
            <li key={g.game_id}>
              <Link href={gameHref(g.game_id)}>{g.game_id}</Link> ({g.event_count}{" "}
              {g.event_count === 1 ? "event" : "events"})
            </li>
          ))}
        </ul>
      )}

      <h2>Open a game</h2>
      <form onSubmit={handleSubmit} noValidate>
        <label htmlFor="game-id">Game id</label>
        <div className="row">
          <input
            id="game-id"
            name="game-id"
            value={newId}
            onChange={(e) => setNewId(e.target.value)}
            placeholder="2027-01-10-vs-boulder"
            maxLength={100}
            autoComplete="off"
            aria-invalid={error !== null}
            aria-describedby="game-id-hint"
          />
          <button type="submit" className="primary">Open</button>
        </div>
        <p id="game-id-hint" className={error ? "error" : "hint"}>
          {error ?? "Format: date-vs-opponent, e.g. 2027-01-10-vs-boulder."}
        </p>
      </form>
    </section>
  );
}
