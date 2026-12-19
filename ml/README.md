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
| game-b, 10 min | held out | 4/9 shots, 1 false (P 0.80, R 0.44) | 6/9, 15 false |

Low-confidence candidates are mostly passes and blocked shots. On game-b the
goals registered fine around the missed shots, but the ball was found in only
2 to 20 of the 46 frames around most of them (splash, hands, fast throws), so
the ball finder is the bottleneck: next is a trained ball detector. Speeds
are still in reference-frame widths, not metres, and perspective across the
pool is ignored.

## Checking accuracy per event type

`check` compares the detector's events with manual tags and prints precision,
recall and F1 per event type (shot, goal, exclusion, counterattack, plus any
other type either file contains, such as `turnover`), then every miss and false
alarm with its timestamp. It reads JSON only, so it runs on a laptop without a
GPU or the video.

A prediction matches a tag of the same type and team within `--tolerance`
seconds (default 3). Each tag matches at most one prediction, closest pairs
first. Because the detector only proposes `shot` today, an extra `shot+goal`
row counts both as one shot attempt. A type marked "detector emits none" has
recall 0 by construction.

Ground truth is what the tagging tool saved. With the backend running, save a
game's tags to a file (on Windows use `curl.exe`, not PowerShell's `curl`):

```bash
curl.exe -o data/game-a.tags.json http://localhost:8000/games/game-a/events
uv run python -m cliptread_ml check data/game-a.events.json data/game-a.tags.json
```

A labels file from `examples/labels/` works as the truth too; its
`clip_start_s` / `clip_end_s` limit scoring to the tagged stretch, and its
`ambiguous_s` times count neither way.

Options: `--tolerance 2`, `--ignore-team`, `--min-confidence 0.5`,
`--offset S` (added to predicted times when the detector ran on a clip that
starts S seconds into the game; defaults to the truth file's `clip_start_s`,
else 0), `--start` / `--end` (video seconds), `--json report.json` (full
report to paste into a PR), `-q` (table only).

## Training a ball detector

The colour-based ball finder misses the ball in splash and hands, so the next
step is a YOLO11 model fine-tuned on hand-labelled frames. The ball is only
about 20-40 px wide in 1080p film, so training and inference run at
`imgsz 1280`. Code: `cliptread_ml/yolo_ball.py` (detector),
`cliptread_ml/yolo_data.py` and `scripts/make_yolo_dataset.py` (split),
`scripts/train_ball.py` (training).

Labelled frames go in `data/` (git-ignored), one folder per game:

```
data/frames/game-a/images/game-a_01140_267.jpg   # game id, then video time 1140.267 s
data/frames/game-a/labels/game-a_01140_267.txt   # YOLO format: 0 cx cy w h (0..1); empty = no ball
```

On the Windows PC with the NVIDIA card (PowerShell, from `ml\`):

```powershell
py -3.12 -m venv .venv-yolo
.venv-yolo\Scripts\Activate.ps1
# CUDA build of PyTorch first; pick the CUDA version for your driver on pytorch.org
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics
pip install -e .
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# Split BY GAME: train on game-a, validate on game-b.
python scripts\make_yolo_dataset.py data\frames\game-a data\frames\game-b --val-game game-b --out data\yolo-ball

# Train (yolo11n, 1280 px). Lower --batch if the GPU runs out of memory; --model s for a bigger net.
python scripts\train_ball.py --data data\yolo-ball\data.yaml --epochs 100 --batch 8
# -> prints the path of runs\ball\yolo11\weights\best.pt

# Use it in the shot pipeline, then score as above.
python -m cliptread_ml detect-shots data\game-b.mp4 --goals goals.json --detector yolo `
    --weights runs\ball\yolo11\weights\best.pt --track-csv data\ball-yolo.csv
python -m cliptread_ml score data\game-b.events.json examples\labels\game-b.json -v
```

With a single labelled game `make_yolo_dataset.py` falls back to a time split
(last 20% of the timeline as val, 5 s gap) and warns: same game, same players
and light, so validation scores will flatter the model. Report results on a
game it never trained on. `--conf` and `--imgsz` tune the detector at
inference; weights (`*.pt`) and `runs/` are git-ignored, never commit them.
With uv instead of pip: `uv sync --extra yolo` (installs the CPU or default
torch build; install the CUDA one over it).
