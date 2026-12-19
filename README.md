# ClipTread

Water polo game film tagger. The AI proposes events on game film; a coach
confirms or fixes each one; stats and highlight reels come only from accepted
events.

This first version does one thing: **propose shot candidates** from a game
video and write them to a per-game event file.

## Quick start

```bash
pip install -e ".[dev]"

# Phone video is usually variable frame rate, which breaks timestamps.
# Normalise to constant 30 fps first:
ffmpeg -i raw.MOV -vf fps=30 -c:v libx264 -crf 20 -an game.mp4

# Mark each goal mouth once (pixel box [x1, y1, x2, y2]); see examples/goals.json
python -m cliptread detect-shots game.mp4 --goals goals.json --track-csv ball.csv
```

Output is `game.events.json`:

```json
{
  "video": "game.mp4", "fps": 30.0, "frame_width": 1920, "frame_height": 1080,
  "duration": 3600.0, "schema_version": 1,
  "events": [
    {
      "type": "shot", "start": 2.0, "end": 4.3, "confidence": 0.94,
      "source": "model", "status": "proposed", "players": [],
      "evidence": {
        "release_time": 3.0, "goal": "right", "peak_speed_fw_s": 0.77,
        "alignment": 1.0, "reached_goal": true, "entered_goal_box": true, "...": "..."
      }
    }
  ]
}
```

`players` stays empty: in milestone 1 players are assigned by hand on the
review page. `evidence` records why the call was made so the review page can
show it.

## How shot detection works

1. **Find the ball** (`cliptread/ball.py`). Baseline: threshold yellow in HSV
   and keep round blobs of plausible size, nearest to the last position. This
   is a stand-in until a detector is fine-tuned on labelled frames; anything
   with a `detect(frame) -> BallObs | None` method can replace it.
2. **Clean the track** (`cliptread/shots.py`). Drop detections that imply
   impossible speed, interpolate gaps up to 0.2 s, smooth, and compute
   velocity in frame widths per second (fw/s) so thresholds do not depend on
   resolution.
3. **Apply shot rules.** A shot is a speed spike (default 0.45 fw/s) pointing
   at a goal (cosine at least 0.8), released within 0.45 fw of that goal, that
   reaches the goal box within 1.5 s or vanishes close to it. Spikes that never
   reach the goal are kept as low confidence, because blocked shots look like
   that. Candidates within 2 s are merged (rebounds).

Confidence follows the plan's tiers: high (shown accepted), medium (queue for a
yes or no), low (only under "possible misses").

### Assumptions and guesses

- One mostly fixed, side-on camera that covers both goals. With that framing,
  1 fw is about the pool length, so a shot (15 to 25 m/s) is about 0.5 to 1
  fw/s and a hard pass about 0.3 to 0.4 fw/s. All thresholds are guesses until
  tuned on real film; `--shot-speed` and `--min-alignment` are exposed.
- Perspective is ignored: shots toward or away from the camera look slower.
  Pool registration (four clicked points, then a homography) fixes this later.
- The yellow detector will confuse yellow caps, signage and lane ropes, and
  loses the ball in splash.

## Tests

```bash
pytest -q
```

Unit tests cover synthetic ball tracks (shot into goal, blocked shot, ball lost
in splash, cross-pool pass, goalie outlet, detector glitch, rebound merge). An
end-to-end test renders a small synthetic clip and runs the CLI on it.
