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
```

How it works:

1. `ball.py` finds the ball. Baseline: yellow in HSV, round blobs of a
   plausible size, nearest to the last position. A stand-in for the trained
   detector (stage 1 above); anything with `detect(frame) -> BallObs | None`
   can replace it. It will confuse yellow caps and signage and loses the ball
   in splash.
2. `shots.py` cleans the track (drops impossible jumps, fills gaps up to
   0.2 s, smooths) and measures speed in frame widths per second (fw/s), so
   thresholds don't depend on resolution.
3. A shot is a speed spike (0.45 fw/s) pointing at a goal (cosine 0.8 or
   more), released within 0.45 fw of it, that reaches the goal box within
   1.5 s or vanishes close to it. Spikes that never reach the goal stay as low
   confidence (blocked shots look like that). Candidates within 2 s merge.
4. The team comes from which goal was attacked, using `defended_by` and
   `switch_ends_at_s` (teams change ends at half time) from `goals.json`.

The evidence behind each call (speed, alignment, reached goal, clip window)
goes in `notes` and, in full, in the optional `--evidence` file, since the
schema has no field for it yet.

Guesses to check on real film: one mostly fixed side-on camera covering both
goals (so 1 fw is about the pool length, a shot about 0.5 to 1 fw/s, a hard
pass 0.3 to 0.4 fw/s); every threshold; perspective is ignored until pool
registration lands. `--shot-speed` and `--min-alignment` are exposed for
tuning.
