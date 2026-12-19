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
curl localhost:8000/games
```
