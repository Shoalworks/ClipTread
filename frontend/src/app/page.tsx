import { ApiStatus } from "./api-status";

export default function Home() {
  return (
    <main>
      <h1>ClipTread</h1>
      <p>
        Upload a water polo game, tag shots, goals, exclusions and
        counterattacks, and get per-player stats and highlight reels.
      </p>
      <ApiStatus />
    </main>
  );
}
