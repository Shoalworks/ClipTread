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
