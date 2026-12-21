# Event schema

This is the contract between the tagging UI, the backend, the stats and
highlight code, and the ML pipeline. Change it only in a PR that **both** of
you review, and update `backend/app/events.py` in the same PR.

## Event

| Field        | Type                                                                       | Notes                                         |
| ------------ | -------------------------------------------------------------------------- | --------------------------------------------- |
| `id`         | string                                                                     | Unique per event                              |
| `game_id`    | string                                                                     | Which game video it belongs to                |
| `type`       | `"shot"` \| `"goal"` \| `"exclusion"` \| `"turnover"` \| `"fast_break"` \| `"counterattack"` (retired) | A goal is tagged as its own event, not a shot |
| `time_s`     | number ≥ 0                                                                 | Seconds from the start of the video           |
| `team`       | `"home"` \| `"away"`                                                       |                                               |
| `cap_number` | integer 1–99 or `null`                                                     | `null` when the player is unknown             |
| `source`     | `"human"` \| `"model"`                                                     | Who created it                                |
| `confidence` | number 0–1 or `null`                                                       | Set by models; `null` for human tags          |
| `notes`      | string or `null`                                                           | Free text                                     |

For a `turnover`, `team` and `cap_number` are the team and player who **lost**
possession (a bad pass, offensive foul or shot-clock violation). Steals are not
tracked separately yet. Tags saved before `turnover` was added stay valid.

A `fast_break` is when, as possession changes, a player of the team that gains
the ball gets open water: closer to the goal they attack than every field
defender (the goalie doesn't count) by about a body length (2 m). They don't
need to have the ball. `team` and `cap_number` are that player's.

`counterattack` is retired (December 2026): nothing new is tagged or proposed
with it, but old rows keep it so they still load, and stats count them as fast
breaks.

## Example

```json
{
  "id": "evt_01",
  "game_id": "2027-01-10-vs-boulder",
  "type": "goal",
  "time_s": 754.2,
  "team": "home",
  "cap_number": 7,
  "source": "human",
  "confidence": null,
  "notes": "Backhand off the 2m"
}
```

## Open questions

- Should a goal also create a shot event, or should stats count goals as shots?
- Do we need `period` (quarter) and game clock, or is `time_s` enough?
- How do we record the excluded player versus the player who drew the exclusion?
  For now, stats (`backend/app/stats.py`) read an exclusion's `team` and
  `cap_number` as the excluded player, pending a decision.
