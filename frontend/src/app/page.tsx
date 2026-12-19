import { ApiStatus } from "./api-status";
import { GamePicker } from "./game-picker";

export default function Home() {
  return (
    <main>
      <h1>ClipTread</h1>
      <p>
        Upload a water polo game, tag shots, goals, exclusions,
        counterattacks and turnovers, and get per-player stats and highlight reels.
      </p>
      <ApiStatus />
      <GamePicker />
    </main>
  );
}
