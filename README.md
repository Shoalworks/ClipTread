# ClipTread

Upload a water polo game video, tag shots, goals, exclusions, counterattacks and turnovers,
and get per-player stats and highlight reels. The first version is a fast manual
tagging tool; each phase after that has the AI do more of the tagging.

This is a learning project: computer vision, model training and ML deployment,
built by two people who each work with Claude Code.

## Repo layout

| Folder      | What lives there                                                      |
| ----------- | --------------------------------------------------------------------- |
| `frontend/` | Next.js (React, TypeScript) web app: upload, video player, tag buttons |
| `backend/`  | FastAPI (Python) API: games, events, stats, highlight jobs             |
| `ml/`       | Vision pipeline: detection, tracking, event spotting, cap numbers      |
| `docs/`     | Shared contracts and decisions, starting with the event schema         |

## Run it locally

You need [Node.js 22+](https://nodejs.org/) and [uv](https://docs.astral.sh/uv/)
(it installs the right Python for you).

```bash
# Terminal 1: API on http://localhost:8000 (docs at /docs)
cd backend
uv sync
uv run fastapi dev

# Terminal 2: web app on http://localhost:3000
cd frontend
npm install
npm run dev
```

The home page shows "Backend is up" when both are running.

## Tagging a game

1. Start the backend and the frontend as in [Run it locally](#run-it-locally).
2. Open http://localhost:3000. The home page lists games that already have
   events. Click one, or type a new game id (letters, digits, `-` and `_`, e.g.
   `2027-01-10-vs-boulder`) and press **Open**.
3. On the game page, pick the game video from your computer, or paste a YouTube
   or Google Drive link. Drive files must be shared as "Anyone with the link" and
   be .mp4 or .webm. The backend streams Drive videos to the player, so it must be
   running; see `backend/.env.example` for an optional `GOOGLE_API_KEY` that makes
   large or popular files more reliable. Google can block a file for up to 24 hours
   after many views; the page says so, and a downloaded copy always works. A local file plays straight from your disk: **it is never uploaded**
   (game footage includes minors). On YouTube, keep game footage **unlisted**,
   not public; private videos can't be embedded. The page remembers each game's
   video link in your browser.
4. Play the video and tag events with the keyboard. Each tag is saved to the
   backend at the current video time.

| Key                         | Action                                                 |
| --------------------------- | ------------------------------------------------------ |
| `S` / `G` / `E` / `C` / `T` | Tag shot / goal / exclusion / counterattack / turnover |
| `H` / `A`                   | Set team to home / away                                |
| `0`-`9`                     | Type cap number (two digits max)                       |
| `Backspace`                 | Clear cap number                                       |
| `N`                         | Cap number unknown                                     |
| `Space`                     | Play / pause                                           |
| `←` / `→`                   | Seek back / forward 5 s                                |
| `Shift` + `←` / `→`         | Seek back / forward 1 s                                |
| `Z`                         | Undo (delete) the last event tagged this session       |

Shortcuts are ignored while you type in a text field. The event list next to the
video is sorted by time: click a row to jump to 2 s before that event, or use its
delete button.

**Where data is stored:** events go to a SQLite file, `backend/data/cliptread.db`
by default (set `CLIPTREAD_DB_PATH` to change it). `data/` is git-ignored, so
your tags stay on your machine. The video file stays wherever it is on your
disk. API details are in [`docs/api.md`](docs/api.md).

## Answer keys for scoring the AI

A game you tag completely, that the AI never trained on, is the answer key for measuring it.
At the bottom of the tagging page, **Export answer key** saves your tags as
`<game-id>.labels.json`, in the same format as `ml/examples/labels/`. Set **Tagged from / to**
to the part you tagged completely; tags and detections outside it are ignored.

```bash
cd ml && uv run python -m cliptread_ml score data/game.events.json path/to/game.labels.json -v --offset 0
```

`--offset 0` when the detector ran on the same full video you tagged (the default assumes the
detections start at `clip_start_s`). Each person's tags live only in their own
`backend/data/cliptread.db`, so share the exported file. Tag each game with the same rules (for
example, press S when the ball leaves the hand) and keep answer-key games out of training.

## Game stats

Once a game is tagged, ClipTread turns the tags into a box score: team totals
plus one line per cap number with shot attempts, goals, shooting %, exclusions
committed, counterattacks and turnovers. Each team also gets exclusions drawn and a `?` row
for events tagged with an unknown cap. It reads only the tags, so it needs no
GPU and no video.

**On the web:** open a game and click **Stats** on the tagging page, or go to
`http://localhost:3000/games/<game-id>/stats`.

**From the command line** (run from `backend/`):

```bash
uv run python -m app.stats_cli                        # every game in the database
uv run python -m app.stats_cli 2027-01-10-vs-boulder  # one game
uv run python -m app.stats_cli --json                 # JSON instead of a table
uv run python -m app.stats_cli --source human         # only human (or model) tags
uv run python -m app.stats_cli --events events.json   # a file saved from GET /games/{id}/events
```

It reads `CLIPTREAD_DB_PATH` (or `--db PATH`). Sample output:

```text
Game 2027-01-10-vs-boulder: 11 events

HOME: 2 goals on 5 shots (40.0%), exclusions committed 1, drawn 1, counterattacks 1, turnovers 0
   Cap  Shots  Goals    Sh%  Excl  Counter   TO
     3      2      1   50.0     0        1    0
     7      2      1   50.0     1        0    0
     ?      1      0    0.0     0        0    0
  ? = cap unknown (1 events)

AWAY: 1 goals on 2 shots (50.0%), exclusions committed 1, drawn 1, counterattacks 1, turnovers 0
   Cap  Shots  Goals    Sh%  Excl  Counter   TO
     4      0      0      -     1        0    0
     9      2      1   50.0     0        0    0
     ?      0      0      -     0        1    0
  ? = cap unknown (1 events)
```

**How events are counted:**

- A goal is its own tag, and it also counts as a shot attempt. Shooting % is
  goals divided by shot attempts (`-` when there are none).
- An exclusion's team and cap are the player who was **excluded**. A team's
  "drawn" number is simply the other team's exclusions committed; who drew the
  foul isn't tagged, so there is no per-player "drawn" count yet.
- A turnover's team and cap are the player who lost the ball.
- An event with no cap number counts toward the team total and the `?` row,
  never toward a player.

The same numbers come from `GET /games/{game_id}/stats`; see
[`docs/api.md`](docs/api.md).

## Highlight clip lists

Once a game is tagged, build its highlight reels as text: a JSON list of clips
for each team and each cap number, plus an optional file of ffmpeg commands you
run yourself. Nothing here reads or uploads video.

```bash
cd backend
uv run python -m app.highlights_cli 2027-01-10-vs-boulder -o clips.json \
  --ffmpeg reels.sh --video "game.mp4"
```

- Each event becomes a clip from `--lead-in` seconds before it (default 5) to
  `--tail` seconds after it (default 3). Clips in the same reel that overlap or
  touch merge into one, so a shot and the goal right after it play once.
  `--merge-gap 4` also merges clips up to 4 s apart.
- You get a `home_team` and `away_team` reel with every event, and a reel per
  player (`home_cap07`, ...). Events with no cap number go only in the team reel.
- Filters: `--types goal,shot`, `--source human`. Pass `--duration` (video
  length in seconds) to stop clips running past the end.
- Read tags from a saved `GET /games/{id}/events` file instead of the database
  with `--events events.json`.

To cut the reels, install [ffmpeg](https://ffmpeg.org/download.html), copy
`reels.sh` next to the video, make the output folder (`mkdir highlights`) and
run the file. Each line works in bash, Git Bash and PowerShell (rename it to
`reels.ps1` for PowerShell). Add `--no-audio` if the video has no sound track,
and `--out-dir` to change where reels go.

## Shot stats and one-player reels from detected shots

Once the ML pipeline has found shots and linked each to a shooter
(`detect-shots`, then `cliptread_ml.assign`; see `ml/README.md`), ClipTread
turns them into a per-player CSV and cuts a highlight reel for one player. If
you have reviewed the shots, the review page's export (`<game_id>.reviewed.json`)
is used instead of the raw detections: put it in the same folder as the
detections, or pass `--reviewed PATH`.

```bash
cd backend
uv run python -m app.shot_report_cli stats ../data/game-a.assigned.events.json -o stats.csv
uv run python -m app.shot_report_cli reel ../data/game-a.assigned.events.json home:7 \
  --video "D:/film/game-a.mp4"                 # writes highlights/game-a_home_cap07.mp4
uv run python -m app.shot_report_cli reel ../data/game-a.assigned.events.json t15 \
  --video "D:/film/game-a.mp4" --dry-run       # print the ffmpeg command only
```

- The CSV has one line per player: `game_id, team, cap_number, track_id, shots,
  goals, saved, blocked, missed, unknown, shooting_pct, data`. `data` says
  whether the numbers come from `reviewed` shots or `raw` detections.
- A player is a cap number once one is assigned by hand (`home:7`). Until
  then, a shot stays under the shooter's track id (`t15`), so both commands work
  on raw detections.
- Raw outcomes are the detector's guess: "did not reach goal" counts as
  blocked, "stopped at goal" as saved, and "reached goal" stays `unknown`
  (goal or save) until reviewed.
- `reel` needs ffmpeg on PATH and runs it on your machine; the video never
  leaves it. Options: `--lead-in`/`--tail` seconds around each release
  (default 4 and 3), `--outcomes goal,saved` to keep only some shots,
  `--no-audio` for silent film, `-o` for the output file.

## Claude Code setup (one time per clone)

The repo ships its own Claude Code plugin, `cliptread-setup`
([`plugins/cliptread-setup`](plugins/cliptread-setup)). Installing it also
installs Addy Osmani's [agent-skills](https://github.com/addyosmani/agent-skills)
(MIT): engineering workflow skills plus `/spec`, `/plan`, `/build`, `/test`,
`/agent-skills:review` and `/ship`.

Open Claude Code in the repo folder, accept the "trust this folder" prompt, and
type:

```
/plugin install cliptread-setup --marketplace https://github.com/Shoalworks/ClipTread.git
```

Choose **project** scope if it asks, then run `/reload-plugins`. `/plugin` should
list `cliptread-setup` and `agent-skills` under **Installed**.

Prefer a terminal? These do the same thing:

```powershell
# Windows PowerShell, from the repo folder
powershell -ExecutionPolicy Bypass -File scripts\setup-claude.ps1
```

```bash
# macOS, Linux or Git Bash
bash scripts/setup-claude.sh
```

Why one step is still needed: Claude Code never downloads a plugin from another
repo just because a committed settings file asks for it, so each person installs
once. Running the command again later updates it.

## Checks (the same ones CI runs on every PR)

```bash
(cd backend && uv run ruff check . && uv run ruff format --check . && uv run pytest)
(cd ml && uv run ruff check . && uv run ruff format --check . && uv run pytest)
(cd frontend && npm run lint && npm run typecheck && npm run build)
```

## How we work

See [`CLAUDE.md`](CLAUDE.md). Short version: branch off `main`, open a pull
request, the other person reviews, then merge. Nobody pushes to `main` directly.

## Status

Phase 0 (setup). Stack choices are a starting point and easy to change.
