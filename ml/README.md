# ml/

The computer vision pipeline. Nothing heavy is installed yet; add PyTorch,
`supervision`, RF-DETR and friends in the PR that first needs them.

Planned stages, each a separate, testable module in `cliptread_ml/`:

1. `detect` – players, goalkeepers, ball and goals per sampled frame (RF-DETR or YOLO).
2. `track` – link detections into tracks (ByteTrack via `supervision`), team by cap colour.
3. `events` – rules first, learned action spotting later. Output must match
   [`docs/event-schema.md`](../docs/event-schema.md).
4. `assign` – attach events to players (nearest track, then cap number).

Rules:

- Split train/test **by game**, never by frame.
- Never commit video, frames, datasets or model weights. Put them in `data/`
  (git-ignored) or cloud storage, and commit a script or link that fetches them.
- Notebooks go in `notebooks/` for exploration only; anything reused moves into
  `cliptread_ml/` with a test.

Run the tests:

```bash
cd ml
uv run pytest
```

## Shot detection (first version)

Rule-based shot candidates from a ball track, written as events that follow
[`docs/event-schema.md`](../docs/event-schema.md) (`type: "shot"`,
`source: "model"`, `cap_number: null` for the reviewer to fill in).

```bash
# Phone video is usually variable frame rate, which breaks timestamps.
ffmpeg -i raw.MOV -vf fps=30 -c:v libx264 -crf 20 -an data/game.mp4

# Mark each goal mouth once and say who defends it; see examples/goals.json
uv run python -m cliptread_ml detect-shots data/game.mp4 --goals goals.json \
    --evidence data/game.evidence.json --track-csv data/ball.csv

# Score against hand labels (see examples/labels/)
uv run python -m cliptread_ml score data/game.events.json examples/labels/game-a.json -v
```

### Panning camera

Most game film is shot from the stands by someone turning the camera to
follow play, so a box drawn on one frame is wrong a second later. Add
`ref_time_s` to every goal in `goals.json`: the time of the frame the box was
drawn on (pick a frame where that goal is clearly in view):

```json
{"name": "right", "box": [760, 110, 870, 215], "defended_by": "away", "ref_time_s": 15.0}
```

`camera.py` then fits a homography from each frame to each reference frame
(SIFT features on the deck, wall and stands, never the water), and the ball is
mapped into that frame before the shot rules run. Boxes stay put, and speeds
no longer include the pan or zoom. Frames that don't match a reference (goal
out of view, scoreboard close-up) count as "ball not seen" for that goal.
It runs at about real time on 960 px video, so cut film down to 960 px first
(`-vf fps=30,scale=960:-2`).

How it works:

1. `ball.py` finds the ball. Default (`--detector water`): yellow round blobs
   inside the pool water only, minus blobs that stay put and long thin ones
   (rope floats), nearest to the last position. On real film the first
   baseline (`--detector yellow`) mostly tracked cones and bags on the deck. A stand-in for the trained
   detector (stage 1 above); anything with `detect(frame) -> BallObs | None`
   can replace it. It will confuse yellow caps and signage and loses the ball
   in splash.
2. `shots.py` cleans the track (drops impossible jumps, fills gaps up to
   0.2 s, smooths) and measures speed in frame widths per second (fw/s), so
   thresholds don't depend on resolution.
3. A shot is a speed spike (0.45 fw/s) whose path from release points at a
   goal (cosine 0.8 or more), released within 0.45 fw of it, that reaches the
   goal box during that flight (before the ball slows down, at most 1.5 s) and
   stays there, or vanishes close to it. A ball that touches the box and
   carries on is a pass across the goal mouth. Spikes that never reach the goal stay as low
   confidence (blocked shots look like that). Candidates within 2 s merge.
4. The team comes from which goal was attacked, using `defended_by` and
   `switch_ends_at_s` (teams change ends at half time) from `goals.json`.

The evidence behind each call (speed, alignment, reached goal, clip window)
goes in `notes` and, in full, in the optional `--evidence` file, since the
schema has no field for it yet.

Results on real film (two high school games, same pool, panning camera;
labels in `examples/labels/`, scored with `score`, tolerance 1.5 s):

| Game | Use | Confidence >= 0.5 | All candidates |
|---|---|---|---|
| game-a, 10 min | tuning | 13/16 shots, 0 false (P 1.00, R 0.81) | 16/16, 6 false |
| game-b, 10 min | held out | 3/10 shots, 1 false (P 0.75, R 0.30) | 5/10, 13 false |

Low-confidence candidates are mostly passes and blocked shots. On game-b the
goals registered fine around every missed shot, but the ball was found in only
2 to 20 of the 46 frames around most of them (splash, hands, fast throws), so
the ball finder is the bottleneck: next is a trained ball detector. Speeds
are still in reference-frame widths, not metres, and perspective across the
pool is ignored.
