# Events API

The FastAPI backend (`backend/app/`) stores tagged events per game. Event fields
and allowed values are defined in [`event-schema.md`](event-schema.md); this page
only documents the HTTP routes. Interactive docs run at
`http://localhost:8000/docs` while the backend is up.

Storage is a SQLite file at `CLIPTREAD_DB_PATH` (default `data/cliptread.db`,
relative to `backend/`; `data/` is git-ignored). Videos are never sent to the API.

## Game ids

`game_id` is 1-100 characters of `A-Z a-z 0-9 _ -`. Anything else returns
`422`. Suggested format: `<date>-vs-<opponent>`, e.g. `2027-01-10-vs-boulder`.
A game exists as soon as it has one event; there is no separate "create game" call.

## `GET /games`

List every game that has events, sorted by `game_id`.

```http
GET /games
```

`200 OK`

```json
[
  { "game_id": "2027-01-10-vs-boulder", "event_count": 42 },
  { "game_id": "2027-01-17-vs-denver", "event_count": 3 }
]
```

## `GET /games/{game_id}/events`

List a game's events, sorted by `time_s` ascending. An unknown game returns `[]`.

```http
GET /games/2027-01-10-vs-boulder/events
```

`200 OK`

```json
[
  {
    "id": "evt_3f9a1c2b4d5e",
    "game_id": "2027-01-10-vs-boulder",
    "type": "goal",
    "time_s": 754.2,
    "team": "home",
    "cap_number": 7,
    "source": "human",
    "confidence": null,
    "notes": "Backhand off the 2m"
  }
]
```

## `GET /games/{game_id}/stats`

Team totals and per-player stat lines built from a game's events. Counting rules
are in the README ("Game stats") and the `backend/app/stats.py` docstring: a goal
also counts as a shot attempt, an exclusion's `team`/`cap_number` is the excluded
player, and events with `cap_number = null` go to the team's `unknown_cap` line.

```http
GET /games/2027-01-10-vs-boulder/stats
GET /games/2027-01-10-vs-boulder/stats?source=human
```

| Query param | Values                  | Notes                                       |
| ----------- | ----------------------- | ------------------------------------------- |
| `source`    | `"human"` \| `"model"` | Optional. Count only events from that source |

`200 OK`. `teams` is always `[home, away]`; `players` is sorted by cap number;
`shooting_pct` is goals / shot attempts × 100 (one decimal), or `null` with no
attempts. `source` echoes the filter (`null` when not given).

```json
{
  "game_id": "2027-01-10-vs-boulder",
  "event_count": 11,
  "source": null,
  "teams": [
    {
      "shot_attempts": 5,
      "goals": 2,
      "exclusions_committed": 1,
      "counterattacks": 1,
      "turnovers": 0,
      "team": "home",
      "exclusions_drawn": 1,
      "unknown_cap": {
        "shot_attempts": 1,
        "goals": 0,
        "exclusions_committed": 0,
        "counterattacks": 0,
        "turnovers": 0,
        "shooting_pct": 0.0
      },
      "unknown_cap_events": 1,
      "players": [
        {
          "shot_attempts": 2,
          "goals": 1,
          "exclusions_committed": 0,
          "counterattacks": 1,
          "turnovers": 0,
          "cap_number": 3,
          "shooting_pct": 50.0
        },
        {
          "shot_attempts": 2,
          "goals": 1,
          "exclusions_committed": 1,
          "counterattacks": 0,
          "turnovers": 0,
          "cap_number": 7,
          "shooting_pct": 50.0
        }
      ],
      "shooting_pct": 40.0
    },
    {
      "shot_attempts": 2,
      "goals": 1,
      "exclusions_committed": 1,
      "counterattacks": 1,
      "turnovers": 0,
      "team": "away",
      "exclusions_drawn": 1,
      "unknown_cap": {
        "shot_attempts": 0,
        "goals": 0,
        "exclusions_committed": 0,
        "counterattacks": 1,
        "turnovers": 0,
        "shooting_pct": null
      },
      "unknown_cap_events": 1,
      "players": [
        {
          "shot_attempts": 0,
          "goals": 0,
          "exclusions_committed": 1,
          "counterattacks": 0,
          "turnovers": 0,
          "cap_number": 4,
          "shooting_pct": null
        },
        {
          "shot_attempts": 2,
          "goals": 1,
          "exclusions_committed": 0,
          "counterattacks": 0,
          "turnovers": 0,
          "cap_number": 9,
          "shooting_pct": 50.0
        }
      ],
      "shooting_pct": 50.0
    }
  ]
}
```

An unknown game is not a `404`: it returns `200` with `event_count: 0` and all
counts zero for both teams. An invalid `source` or game id returns `422`.

## `GET /games/{game_id}/answer-key`

The human tags inside a tagged range, in the label format `python -m cliptread_ml score`
reads (same shape as `ml/examples/labels/*.json`). Model events and tags outside the range are
left out, so untagged parts of the video don't count as false detections.

Query parameters: `clip_start_s` (required, ≥ 0), `clip_end_s` (required, after the start),
`description` (optional note). A backwards range returns 422.

```json
{
  "game_id": "2027-01-10-vs-boulder",
  "description": "Q1 and Q2, tagged by Jonathan",
  "clip_start_s": 0.0,
  "clip_end_s": 960.0,
  "ambiguous_s": [],
  "events": [ { "id": "evt_...", "type": "goal", "time_s": 754.2, "team": "home", "...": "..." } ]
}
```

## `GET /drive/{file_id}/video`

Streams a Google Drive video shared as "Anyone with the link" to the browser's player, passing
`Range` through for seeking. Returns 502 with a readable `detail` when Drive refuses (quota
exceeded, not shared). Optional `GOOGLE_API_KEY` (backend env) uses the Drive API instead.

## `POST /games/{game_id}/events`

Create an event. The body is an `EventCreate`:

| Field        | Type                                                                       | Required | Notes                    |
| ------------ | -------------------------------------------------------------------------- | -------- | ------------------------ |
| `type`       | `"shot"` \| `"goal"` \| `"exclusion"` \| `"counterattack"` \| `"turnover"` | yes      |                          |
| `time_s`     | number ≥ 0                                                                 | yes      | Seconds from video start |
| `team`       | `"home"` \| `"away"`                                                       | yes      |                          |
| `cap_number` | integer 1-99 or `null`                                                     | no       | Default `null` (unknown) |
| `notes`      | string or `null`                                                           | no       | Default `null`           |

The server sets `id` (`"evt_"` + 12 hex chars), `game_id` (from the path),
`source = "human"` and `confidence = null`.

```http
POST /games/2027-01-10-vs-boulder/events
Content-Type: application/json

{ "type": "goal", "time_s": 754.2, "team": "home", "cap_number": 7, "notes": "Backhand off the 2m" }
```

`201 Created`, body is the full `Event` (same shape as in the list above).
Invalid fields or game id return `422` with FastAPI's validation error body.

## `DELETE /games/{game_id}/events/{event_id}`

Delete one event.

```http
DELETE /games/2027-01-10-vs-boulder/events/evt_3f9a1c2b4d5e
```

`204 No Content` on success, `404 Not Found` if that event does not exist in that game.

## Example with curl

```bash
curl -X POST localhost:8000/games/2027-01-10-vs-boulder/events \
  -H 'Content-Type: application/json' \
  -d '{"type": "shot", "time_s": 12.5, "team": "away", "cap_number": null}'
curl localhost:8000/games/2027-01-10-vs-boulder/events
curl localhost:8000/games/2027-01-10-vs-boulder/stats
curl localhost:8000/games
```
