import { notFound } from "next/navigation";
import { Suspense } from "react";
import { Tagger } from "./tagger";

// Same rule as the backend: 1-100 chars of letters, digits, "_" or "-".
const GAME_ID_PATTERN = /^[A-Za-z0-9_-]{1,100}$/;

// Not async: with cacheComponents, params are runtime data, so they are awaited
// below a <Suspense> boundary and the rest of the page stays in the static shell.
export default function GamePage(props: PageProps<"/games/[gameId]">) {
  return (
    <Suspense fallback={<main>Loading game…</main>}>
      <GameTagger params={props.params} />
    </Suspense>
  );
}

async function GameTagger({ params }: Pick<PageProps<"/games/[gameId]">, "params">) {
  const { gameId } = await params;
  if (!GAME_ID_PATTERN.test(gameId)) notFound();
  return <Tagger gameId={gameId} />;
}
