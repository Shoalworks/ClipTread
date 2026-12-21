# Results folder (schema version 1)

`python -m cliptread_ml.process_game` turns one game video into one folder.
This page is the contract for anything that reads it: the review page, stats,
highlight reels. The folder comes from game film, so it stays on the machine
that made it (default `ml/data/results/<game_id>/`, git-ignored) and never goes
into git or onto a public service.

```
data/results/game-a/
  manifest.json       what was run, on what, with which settings; read this first
  events.json         schema events (docs/event-schema.md), shooter in notes
  shots.json          per shot: goal, clip window, evidence, chosen shooter
  players.json        swimmer tracks: boxes over time, cap colour, team
  ball.csv            ball position per frame
  camera.npz          camera pan per goal (panning film only), for the shot rules
  play.events.json    turnover, fast break and exclusion proposals (schema events)
  possession.json     possession phases and changes, corner stays: the evidence behind them
  overlay.mp4         review video: boxes, IDs, ball and shot labels
  goals.json          copy of the goals file the run used
  shots.events.json   shot events before shooters were linked (internal)
  work/               resumable chunks of the ball scan (internal, safe to delete when done)
```

## Rules for readers

- Check `manifest.json`: `schema` is `"cliptread.results"` and
  `schema_version` is `1`. A breaking change (a file renamed, a field removed
  or its meaning changed) bumps the version; adding a field or a file does not.
  So ignore keys and files you don't know.
- Find files through `manifest.files` (key to file name), not hard-coded
  names, so a later version can move them.
- A stage's files are complete once `manifest.stages.<stage>.status` is
  `"done"`. Files are written under a temporary name and renamed, so a file
  that exists is never half written, but it may be from an older run while a
  stage is `"running"`.
- All times are seconds from the start of the video (`time_s`), the same
  clock as `docs/event-schema.md`. Pixel positions are in the video's own
  pixels (`manifest.video.width` × `height`), top-left origin.

## manifest.json

| Key | Meaning |
| --- | --- |
| `schema`, `schema_version` | `"cliptread.results"`, `1` |
| `game_id` | Neutral id (`game-a`); also the `game_id` of every event |
| `video` | `file` (name only, no path), `sha` (size plus first and last MB), `fps`, `width`, `height`, `frame_count`, `duration_s` |
| `settings` | Every option the run used |
| `files` | File name per key, as listed above |
| `stages` | Per stage (`ball`, `shots`, `players`, `assign`, `play`, `overlay`): `status` (`running`, `done`, `failed`, `interrupted`), `fingerprint`, `finished_at`, `seconds`, `files`, `error` when failed |
| `overlay` | `codec` (`h264`, browser-playable, when ffmpeg was installed; else `mp4v`), `fps`, `size` |
| `summary` | Counts: `shots`, `shots_conf_0_5`, `shots_with_shooter`, `tracks`, `tracks_by_cap_colour`, and `turnovers`, `fast_breaks`, `exclusions` when any were proposed |
| `created_at`, `updated_at` | UTC, ISO 8601 |

## events.json

A JSON list of events exactly as in [`event-schema.md`](event-schema.md), so
`Event(**row)` in the backend reads it. Version 1 has only `type: "shot"`,
`source: "model"`, `cap_number: null`; `team` is from the goal attacked. The
shooter is in `notes` (`shooter: track 13 (red cap, home), ...`) because the
schema has no field for a track ID yet. Event ids are
`<game_id>-shot-0001` and so on. They are stable while the shot settings stay
the same, but a run with different settings can renumber them, so a review
page should key saved decisions by time as well as id.

## shots.json

One object per shot, same order and ids as `events.json`:

```json
{
  "event_id": "game-a-shot-0003",
  "time_s": 1220.4,
  "team": "home",
  "confidence": 0.86,
  "goal": "right",
  "window_s": [1219.4, 1222.1],
  "evidence": {"peak_speed_fw_s": 0.71, "reached_goal": true, "...": "..."},
  "shooter": {
    "track_id": 13, "cap_colour": "red", "team": "home", "confidence": 0.74,
    "box": [1220.4, 811.0, 402.5, 866.0, 470.0, 0.88], "runner_up": 14,
    "distance_rel": 0.12, "reason": "closest swimmer to the ball", "...": "..."
  }
}
```

`window_s` is a suggested clip range for review and highlights. `evidence`
keys come from `shots.py` and may grow. `shooter` is `null` until the assign
stage ran; `shooter.track_id` is `null` when nobody was close enough
(`reason` says why). `box` is `[time_s, x1, y1, x2, y2, score]`.

## players.json

What `track_players` writes: `video`, `sample_fps`, `frame_width`,
`frame_height`, and `tracks`, each with `id`, `cap_colour` (`red`, `white`,
`dark` or `unknown`), `team` (`home`, `away` or `null`), `colour_votes`,
`start_s`, `end_s`, `boxes` (`[time_s, x1, y1, x2, y2, score]` per sampled
frame, about 10 a second), `box_votes`, `joined_at_s` and `cap_number`
(`null` until cap numbers are read). Track IDs are only good within one run.

## play.events.json and possession.json

`play.events.json` is a JSON list of schema events like `events.json`, with
`type` `turnover`, `fast_break` or `exclusion`, `source: "model"` and a
`confidence`. It is a separate file so readers that expect only shots in
`events.json` keep working; merge the two lists to show everything. Ids are
`<game_id>-to-001`, `-fb-`, `-ex-`. Teams: a turnover's team lost the ball, a
fast break's team got open water, an exclusion's team had the player excluded.

`possession.json` holds the evidence: `panning`, `phases` (stretches with
play at one goal: `goal` index, `start_s`, `end_s`, attacking `team`),
`changes` (each switch of attacking team and how it was explained),
`fast_breaks` (track, lead in metres, defenders in view, seconds open),
`attack_seconds` per team, and, when goals.json has `reentry` corner zones,
`corner_stays` and `exclusions`. Possession needs a panning-camera goals file;
with a fixed camera only `panning: false` (and exclusions, if zones are
drawn) are written. How it works: [`ml/possession.md`](../ml/possession.md).

## ball.csv

`time,x,y,radius,score`, one row per scanned frame; `x` to `score` are empty
when no ball was found.

## overlay.mp4

The tracking frames (about 10 a second) with each swimmer's box and ID in
their cap colour, the ball circled, and `SHOT <team> track <id>` for 2.5 s
around each shot. Time `t` in the overlay is time `t` in the game video, so a
page can seek both together. Downscaled to at most 1280 px wide.
