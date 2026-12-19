# ClipTread

Upload a water polo game video, tag shots, goals, exclusions and counterattacks,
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
   link. A local file plays straight from your disk: **it is never uploaded**
   (game footage includes minors). On YouTube, keep game footage **unlisted**,
   not public; private videos can't be embedded. The page remembers each game's
   YouTube link in your browser.
4. Play the video and tag events with the keyboard. Each tag is saved to the
   backend at the current video time.

| Key                         | Action                                           |
| --------------------------- | ------------------------------------------------ |
| `S` / `G` / `E` / `C`       | Tag shot / goal / exclusion / counterattack      |
| `H` / `A`                   | Set team to home / away                          |
| `0`-`9`                     | Type cap number (two digits max)                 |
| `Backspace`                 | Clear cap number                                 |
| `N`                         | Cap number unknown                               |
| `Space`                     | Play / pause                                     |
| `←` / `→`                   | Seek back / forward 5 s                          |
| `Shift` + `←` / `→`         | Seek back / forward 1 s                          |
| `Z`                         | Undo (delete) the last event tagged this session |

Shortcuts are ignored while you type in a text field. The event list next to the
video is sorted by time: click a row to jump to 2 s before that event, or use its
delete button.

**Where data is stored:** events go to a SQLite file, `backend/data/cliptread.db`
by default (set `CLIPTREAD_DB_PATH` to change it). `data/` is git-ignored, so
your tags stay on your machine. The video file stays wherever it is on your
disk. API details are in [`docs/api.md`](docs/api.md).

## Claude Code setup (one time per clone)

We both use the [agent-skills](https://github.com/addyosmani/agent-skills) plugin
by Addy Osmani (MIT): engineering workflow skills plus `/spec`, `/plan`, `/build`,
`/test`, `/review` and `/ship` commands. The repo's `.claude/settings.json`
already declares its marketplace and turns it on, so you only install it once.

**Easiest:** open Claude Code in the repo folder and accept the "trust this
folder" prompt. Claude Code registers the marketplace from the settings file.
Then run the setup script, which installs the plugin for this repo:

```powershell
# Windows PowerShell, from the repo folder
powershell -ExecutionPolicy Bypass -File scripts\setup-claude.ps1
```

```bash
# macOS, Linux or Git Bash
bash scripts/setup-claude.sh
```

The script works even if you skipped the trust step, and you can run it again
any time to update. It clones over HTTPS, so you don't need GitHub SSH keys.
Afterwards start a new Claude Code session (or run `/reload-plugins`). `/plugin`
shows it under **Installed**. `/review` clashes with a built-in command, so use
`/agent-skills:review` for the plugin's version.

**Optional: Graphify.** [Graphify](https://claude.com/connectors/graphify) is a
remote MCP server that lets Claude look up symbols, callers and the impact of a
change in an indexed repo. It needs a Graphify account with this repo indexed and
an OAuth sign-in, so it is not in the shared settings. To try it yourself:

```bash
claude mcp add --transport http --scope user graphify https://api.graphify.com/mcp
```

Then run `/mcp` in Claude Code and sign in. Or add it from the Claude connectors
directory, which also makes it available in claude.ai.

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
