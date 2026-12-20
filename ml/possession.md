# Possession, turnovers, counterattacks and (later) exclusions

First pass at the events beyond shots. Turnovers and counterattacks come from
a possession timeline; exclusions are designed here but not built yet.

```bash
cd ml
# 1. shots (needed to tell a turnover from a missed or saved shot)
uv run python -m cliptread_ml detect-shots data/game.mp4 --goals data/goals.json \
    --detector water --out data/game.events.json
# 2. possession: scans the video at 2 fps (about 7 min for a 37 min game on 4 CPU cores)
uv run python -m cliptread_ml.possession data/game.mp4 --goals data/goals.json \
    --shots data/game.events.json --views data/game.views.csv \
    --game-id game-c --out data/game.possession.events.json --report data/game.possession.json
# 3. score against labels (see "Labels to validate" below)
uv run python -m cliptread_ml score data/game.possession.events.json labels.json \
    --type turnover --tolerance 3 --offset 0 -v
```

`--views` caches what the camera saw, so re-running with other settings or
other shots takes a second. `goals.json` needs `ref_time_s` for each goal (the
panning-camera format from shot detection) and `switch_ends_at_s` for half time.

## What is on main to build from

| Signal | Where | How good |
| --- | --- | --- |
| Ball position | `ball.py`, `yolo_ball.py` | Often lost in splash and crowds; good enough for shots (15/16 on game A) |
| Camera registration to each goal | `camera.py` | Solid when the goal's end is in view |
| Shots with attacking team | `shots.py` | Team from the goal attacked: right 7/7 on game A |
| Swimmer tracks | `track_players.py` | ~1 ID per swimmer over 30 s; breaks in scrums |
| Team by cap colour | `caps.py`, `capclf.py` | 67 to 75% per crop; the weak spot |
| Cap numbers | none | Not started |

The reliable signals are the camera and the shots. Anything that needs
"which team is this swimmer" is limited by cap colour for now.

## Possession from where the camera points (built)

The person filming follows the ball, so the end of the pool in view says who
is attacking. `possession.py`:

1. Every 0.5 s, registers the frame to each goal's reference frame and finds
   where that goal sits across the picture (0 left edge, 1 right edge).
2. Play is at the goal that is in the picture; if both are, the one nearer
   the middle; if neither (camera mid-pool or on the scoreboard), unknown.
3. A **phase** is at least 4 s at one end, bridging unknown gaps up to 4 s.
   Its attacking team comes from `goals.json`.
4. A **possession change** is two phases in a row with different attacking
   teams. A goal or shot by the team that had the ball in the 12 s before the
   camera left explains it (the goalie often holds a saved ball 5 to 10 s). Otherwise it is a **turnover** by that team, timed
   1 s before the camera left (the operator reacts late). A gap over 15 s
   (quarter break, timeout) makes no event.
5. A **counterattack** is a change (after a turnover or a missed shot, not a
   goal) where the new team shoots within 6 s of reaching its end.

Known blind spots: a turnover won straight back before the camera moves; a
steal right after a missed shot (reads as the shot); a camera that lingers on
a goal at the edge of the frame while the swim has started; a goalie's long
outlet pass. Every number above is a guess until there are labels.

### First run (game C, first 4.5 minutes, unlabelled)

Game C is a training game. Only the first 4.5 minutes could be downloaded
(Drive quota), so this is a smoke test, not a score.

| | |
| --- | --- |
| Samples where the end of play was known | 415 of 520 (80%) |
| Phases | 9, alternating ends, 10 to 48 s long |
| Possession changes | 8, all reading as turnovers before shots are added |

With the 8 shots `detect-shots` found in that stretch, 4 of the 8 changes are
explained by a shot and 4 are proposed as turnovers, plus one counterattack:

| Video time | Change | Call |
| --- | --- | --- |
| 0:38 | away to home | turnover |
| 1:01 | home to away | turnover |
| 1:17 | away to home | after shot at 1:12 |
| 1:49 | home to away | after shot at 1:44, then **counterattack** (away shoots at 1:54) |
| 2:00 | away to home | after shot at 1:54 |
| 2:40 | home to away | after shot at 2:29 |
| 3:03 | away to home | turnover |
| 3:53 | home to away | turnover |

Checked by eye from 1 fps frames: 1:49 really is a fast break, a home shot,
the goalie's outlet and an away shot 10 s later. At 1:01 the goalie holds the
ball, so it may be a save after a shot the detector missed. The rest can't be
called from stills: they need David's eye. Team names in this run are
placeholders (which end each team defends in game C isn't set yet).

The first version allowed only 6 s between the shot and the camera leaving;
on this clip that turned all four post-shot changes into turnovers, so it is
now 12 s.

## Exclusions (designed, not built)

An exclusion does not change possession, so the camera timeline can't see it
directly. What an excluded player and a man-down team look like on film:

1. **The excluded swimmer leaves play.** They swim to the re-entry area at
   their own goal line, which is the end where play already is, so it is in
   view. On tracks: one swimmer moving steadily toward the corner by the goal
   line while the others hold position, then their track ends at the wall or
   stays put for up to 20 s.
2. **Play pauses.** The ball stops (free throw) for 1 to 3 s just before.
3. **Man-up shape for up to 20 s.** Six attackers against five field players
   plus the goalie, usually set in a 4-2 or 3-3. Possession lasts up to 20 s
   (or until a goal), then the excluded player re-enters from the corner.

Plan, simplest first:

- **A. Corner entry.** Mark the two re-entry corners in `goals.json` next to
  each goal box, then flag a track that ends, or sits, inside a corner zone
  for 3 s or more while play is at that end. Needs only tracks and the
  camera; no cap colour. Likely many false calls (players at the post).
- **B. Count by colour.** In each phase, the share of red versus white tracks
  in the attacking end over a 10 s window; a sustained 6:5 tilt is a man-up.
  Waits on better cap colour.
- **C. Learn it.** Once there are a few dozen labelled exclusions, train a
  small classifier on per-phase features (A, B, pause, phase length).

Offensive fouls and exclusions on the attacking team do change possession,
so they show up as turnovers today; labels will tell which is which.

## Labels to validate

Same file format as `examples/labels/` (schema events with `source: "human"`,
plus `clip_start_s`, `clip_end_s` and `ambiguous_s`). For a labelled stretch,
tag **every** instance of each type, or precision can't be measured.

| Type | `time_s` | `team` | Notes |
| --- | --- | --- | --- |
| `turnover` | moment the ball is lost (steal, bad pass, offensive foul, shot clock) | team that lost it | note the cause if quick |
| `counterattack` | moment the team that gained the ball starts the break | team that broke | only real numbers-up breaks |
| `exclusion` | the whistle | team of the excluded player | note the corner (left/right goal, near/far side) |
| `shot`, `goal` | release | shooting team | so changes after shots are explained |

Also mark stoppages that aren't possession changes (timeouts, quarter
ends, injuries) as `ambiguous_s` times. Score turnovers with
`--tolerance 3` since the camera reacts late.

Train and test by game: tune on games A and C, report on game B once.
