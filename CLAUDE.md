# ClipTread: shared instructions for people and Claude

Two people work on this repo, each with their own Claude Code session, often at
the same time. These rules keep the work from colliding. Every Claude session on
either machine reads this file, so put lasting knowledge here, through a PR.

## The project

Water polo video analysis. A coach or player uploads a game video; events
(shot, goal, exclusion, counterattack, turnover) are tagged with team and cap number; the
app builds per-player stats and cuts highlight reels with FFmpeg.

- Phase 1 (MVP): manual tagging tool plus a pretrained detector drawing boxes.
- Phase 2: AI suggests events, humans accept or reject.
- Phase 3: cap number recognition and automatic player assignment.
- The goal is learning AI and a solid portfolio piece, not beating Hudl.
  Prefer simple, working, measurable over clever.

## Where things live

- `frontend/` Next.js App Router, TypeScript, `src/app/`. API base URL comes from
  `NEXT_PUBLIC_API_URL` (`src/lib/api.ts`). Also read `frontend/AGENTS.md`:
  this Next.js version differs from older training data.
- `backend/` FastAPI, Python 3.12, managed with `uv`. App code in `backend/app/`,
  tests in `backend/tests/`. Entry point `app/main.py`.
- `ml/` vision pipeline package `cliptread_ml/`, managed with `uv`. Heavy deps
  (PyTorch etc.) get added only when first needed.
- `docs/event-schema.md` is the contract between app and ML. `backend/app/events.py`
  mirrors it.

Owners (a default, not a lock; anyone can change anything through a PR):
Jonathan leads `frontend/` and `backend/`; his partner leads `ml/`.

## Commands

```bash
cd backend && uv sync && uv run fastapi dev   # API on :8000, docs at /docs
cd frontend && npm install && npm run dev     # web on :3000
cd backend && uv run pytest && uv run ruff check . && uv run ruff format --check .
cd ml && uv run pytest && uv run ruff check . && uv run ruff format --check .
cd frontend && npm run lint && npm run typecheck && npm run build
```

Run the checks for every folder you touched before pushing. CI runs the same.

## Git workflow

- **Never push to `main`.** All changes go through a pull request, and the other
  person reviews before merge. Claude never merges its own PR.
- Branch from fresh `main`: `git switch main && git pull && git switch -c <name>/<topic>`.
  Names: `jonathan/<topic>`, `<partner-first-name>/<topic>`, and cloud Claude
  sessions use `claude/<topic>`. Topic in kebab-case, e.g. `jonathan/tag-buttons`.
- One issue per branch, one branch per PR. Keep PRs small (under ~400 changed
  lines when possible) so review is fast.
- Commit small steps with clear messages in the imperative: `Add shot tag button`.
- Link the issue in the PR (`Closes #12`) and fill in the PR template.
- Merge or rebase `main` into your branch at least daily. Do not force-push a
  branch someone else is also using.
- Prefer squash merge so `main` reads as one commit per PR.

## Working in parallel without collisions

- Before starting, check open PRs and assigned issues so two sessions don't build
  the same thing. Assign yourself the issue first.
- Stay inside your folder when you can. If a change crosses into the other
  person's area, say so in the PR description.
- Interfaces change only through a PR both people review: `docs/event-schema.md`,
  API routes and response shapes, and anything in `ml/` the backend imports.
- Lockfiles (`uv.lock`, `package-lock.json`): regenerate with the tool
  (`uv lock`, `npm install`) after a merge conflict; never hand-edit.

## Code conventions

- Python: type hints everywhere, Pydantic models for anything crossing an API
  boundary, ruff for lint and format (line length 100). Tests with pytest next to
  the package (`tests/`). Every new module gets at least one test.
- TypeScript: strict mode, function components, no `any` without a comment
  saying why. Keep API calls in `src/lib/`.
- No secrets in code. Read config from environment variables; document new ones
  in a `.env.example`.

## Data, video and models

- **Never commit video, extracted frames, datasets or model weights.** `.gitignore`
  blocks the common extensions and `data/`. Store raw footage in cloud storage
  and commit a script or link instead. A tiny sample clip for tests is fine only
  if it is under 5 MB and everyone in it has consented.
- Game footage includes minors: keep it private, never upload it to public
  services or public issues.
- ML evaluation: split train and test **by game**, never by frame. Report
  precision, recall and F1 per event type. Record experiment results in the PR.

## Claude Code plugins

- The repo is its own plugin marketplace (`cliptread`, in
  `.claude-plugin/marketplace.json`). Its `cliptread-setup` plugin depends on
  `agent-skills`, so one install gets both; see README "Claude Code setup".
- Use agent-skills' skills and commands (`/spec`, `/plan`, `/build`, `/test`,
  `/agent-skills:review`, `/ship`) where they fit, but this file's rules win
  when they disagree (branch names, PR size, never pushing to `main`).
- Shared plugins go in that marketplace through a PR. Personal ones go in user
  scope or `.claude/settings.local.json`.

## Personal settings

Put personal preferences in `CLAUDE.local.md` (git-ignored). When this file grows
past ~200 lines, move topic detail into `.claude/rules/` (e.g. `ml.md`,
`frontend.md`).

## Learned gotchas

- Event types can be added freely, but never removed or renamed: saved rows are
  rebuilt with `Event(**row)`, so an unknown old type makes listing that game fail.
  Keep `backend/app/events.py`, `ml/cliptread_ml/events.py` and
  `frontend/src/lib/events.ts` in sync with `docs/event-schema.md`.

<!-- Add lasting lessons here in your PR: a command that trips people up, a
library quirk, a decision and why. Keep each to one or two lines. -->
