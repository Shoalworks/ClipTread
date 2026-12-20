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

Other guides: [players.md](players.md) (swimmer tracking and teams),
[possession.md](possession.md) (possession, turnovers, counterattacks, exclusion plan).

## Process a whole game in one command

`process_game` runs every stage below on one video and writes one results
folder (events, shots with shooters, swimmer tracks, ball track, overlay
video). What is in it, for the review page and stats: [`docs/results-folder.md`](../docs/results-folder.md).

```bash
uv sync --extra players --extra yolo
uv run python -m cliptread_ml.process_game data/game.mp4 --goals goals.json --game-id game-a \
    --ball-weights best.pt --cap-model data/cap-model.json
# -> data/results/game-a/
```

On the Windows PC with the NVIDIA card, from `ml\` in the venv that has the
CUDA build of PyTorch (see "Training a ball detector" below), plus
`pip install rfdetr` for the swimmer detector (then check
`python -c "import torch; print(torch.cuda.is_available())"` still prints True):

```powershell
python -m cliptread_ml.process_game data\game-a.mp4 --goals data\game-a.goals.json `
    --game-id game-a --ball-weights runs\ball\yolo11\weights\best.pt `
    --cap-model data\cap-model.json
```

- **Resumes.** Run the same command again after a crash or Ctrl+C and finished
  stages are skipped. The ball scan, the slowest stage, saves every 5 minutes
  of video (`--chunk-s`), so at most one chunk is redone.
- **Reruns only what changed.** Each stage stores a fingerprint of its inputs
  and settings. Change `--shot-speed` and only shots, shooter linking and the
  overlay run again; swap the cap model and only tracking onwards. Force one
  with `--redo players` (later stages follow).
- Use a neutral `--game-id`; it goes into every event. The default comes from
  the file name, which often has school names in it.
- Without `--ball-weights` the colour ball finder (`water`) is used.
- The overlay is H.264 (plays in a browser) when `ffmpeg` is on PATH, else
  OpenCV's mp4v. `--no-overlay` skips it.
- Convert phone video to constant frame rate first (see below).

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
| game-a, 10 min | tuning | 15/16 shots, 0 false (P 1.00, R 0.94) | 16/16, 6 false |
| game-b, 10 min | held out | 6/9 shots, 3 false (P 0.67, R 0.67) | 6/9, 15 false |

Saved and blocked shots used to score low because the ball never reached the
goal box. Two rules now count them: the ball vanishing mid-flight (splash,
goalie's hands) within 0.12 fw of the goal, and the flight ending, still in
sight, within `stop_near_goal` (0.07 fw, about 2 m) of it. Passes to a player
at the 2 m line end farther out. Before this change: game-a 13/16, 0 false;
game-b 4/9, 1 false. Shots blocked by a field player far from the goal still
score low, and the game-b misses are frames where the ball finder never saw
the ball, so the ball finder is still the bottleneck. Speeds are in
reference-frame widths, not metres, and perspective across the pool is
ignored.

### Goals from the scoreboard (`--scoreboard`)

Whoever films often turns the camera to the scoreboard a few seconds after a
goal. `--scoreboard board.json` finds those views (SIFT features of the board
from one reference frame, checked with a homography) and notes the last shot
released 3 to 10 s before each view: "scoreboard shown 6.2s later (goal?)".
Views with no shot before them (a glance at the clock, the end of a period)
mark nothing. The event type stays `shot`, and a reviewer confirms the goal.

```json
{"ref_time_s": 194.0, "box": [392, 50, 572, 220]}
```

`box` is the board in full-resolution pixels of the frame at `ref_time_s`.

| Game | Use | Board views | Goals noted | Wrong |
|---|---|---|---|---|
| game-a, 22:00-29:00 | tuning | 6 (5 goals, end of quarter) | 5/5 | 0 |
| game-b, 10:00-20:00 | held out | 6 (5 goals, live play) | 3/5 | 0 |

The two game-b goals left out have board views, but the colour ball finder
found no shot before them. Reading the score would also give the scoring
team; at 960 px wide the digits are too small for a stock OCR model.

## Extracting frames for labelling

`extract-frames` saves one JPEG every N seconds (default 2) from each game
video, names it by game and video time, puts whole games into train, val or
test, and writes `manifest.json`. Output stays in `data/` (git-ignored); never
commit the frames.

```bash
# One video per game; the game id is the file name (lower-case, dashes) unless --game-id
uv run python -m cliptread_ml extract-frames data/game-a.mp4 data/game-b.mp4 data/game-c.mp4 \
    --out data/frames --every 2 --max-width 1920
```

```
data/frames/game-a/images/game-a_00004_000.jpg   # game-a at 4.000 s
data/frames/manifest.json
```

- **Split by game.** With three or more games, at least one game goes to test
  and one to val (about 15% of games each), the rest to train. Two games: one
  train, one test. One game: all train, with a warning. Choose with
  `--test-game` / `--val-game` (repeatable); otherwise the choice follows the
  sorted game ids, so it is the same on every machine.
- **Splits are sticky.** Run it again with a new video and the games already in
  the manifest keep their split; only the new game is placed. Re-running a game
  replaces its frames (e.g. a new `--every`).
- The manifest lists every game's split, video file name (not its path), fps,
  size, duration and each frame's file and time, plus frame counts per split.
- CPU only: frames are decoded in order and only the kept ones are saved. Phone
  video is often variable frame rate; times come from the decoder, but
  converting first (`ffmpeg -vf fps=30`, see above) keeps them exact.

The folder layout matches what `scripts/make_yolo_dataset.py` reads: put YOLO
label files in `data/frames/<game>/labels/` beside `images/` and pass the
manifest's splits as `--val-game` / `--test-game`.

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

## Reviewing shots (`review.py`)

A page that lists every detected shot with a short clip of it, the still at
release with each swimmer's box and track id, and the shooter `assign.py`
picked. The reviewer keeps or rejects each shot, sets outcome (goal, saved,
blocked, missed), shot type, team, shooter track and cap number, adds shots
the detector missed, and exports the result as JSON. It is one HTML file that
opens straight from the folder: no server, nothing leaves the computer.

```bash
# after detect-shots, track_players and assign (see above and players.md)
uv run python -m cliptread_ml.review build data/clip.mp4 data/clip.assigned.events.json \
    --assignments data/clip.assign.json --players data/clip.players.json --out data/review
# open data/review/index.html in Chrome or Edge, review, press Export
uv run python -m cliptread_ml.review summary ~/Downloads/game-a.reviewed.json
```

- Give `build` the video the event times refer to, at full quality if you have
  it: clips are cut from it with ffmpeg (4 s before release, 3 s after, 720p).
  Without ffmpeg, or with `--no-clips`, the page plays the whole video from the
  right spot instead. `--assignments` and `--players` are optional; without
  them the shooter comes from the event notes and the still has no boxes.
- Keys: Space play, arrows step a frame (Shift: 1 s), Down/Up next/previous
  shot, Enter keep and next, X not a shot, G/S/B/M outcome, 1-9 shot type,
  H/V team, C cap number, A add a shot at the current time. The outcome starts
  as a guess from the detector's notes (dashed) until the reviewer confirms it.
- Progress stays in the browser between visits. Export downloads
  `<game_id>.reviewed.json`; Import loads one back, e.g. on another computer.
- The export's `events` are the kept shots as schema events, with the
  reviewer's team, cap number and type (`goal` when the outcome is a goal),
  plus `outcome` and `shot_type`. Rejected detections are left out; added shots
  have `source: "human"`. `load_reviewed` reads them as `Event`s. Its `shots`
  list keeps the model's guess next to each review, for training and for
  `summary`, which counts how often the team, shooter and outcome guess were
  right.
- The output folder holds clips and stills of game film, and the export can
  name players by cap number: keep both in `data/` or another private folder.

## Getting game film from YouTube

Two optional routes. Neither is installed by default.

### Download it and run the local pipeline (yt-dlp)

Run this on your own computer. Cloud machines are usually stopped by YouTube's
"confirm you're not a bot" sign-in, and the helper never reads browser cookies.
It needs ffmpeg on PATH.

```bash
cd ml
uv sync --extra fetch
# Neutral game id only: it becomes the file name and the events' game_id.
uv run python -m cliptread_ml fetch-video "https://www.youtube.com/watch?v=..." \
    --game-id game-d --cfr 30
# -> data/videos/game-d.mp4, game-d.cfr30.mp4 and game-d.source.json (all git-ignored)
uv run python -m cliptread_ml detect-shots data/videos/game-d.cfr30.mp4 --goals goals.json
```

`--max-height` caps the resolution (default 1080). `--cfr` re-encodes to a
constant frame rate, which the shot detector needs for correct timestamps.

### Ask Gemini for events (experimental)

`gemini-events` sends a video to Google's Gemini API and writes what it sees as
schema events (`source: "model"`), so you can compare it with `detect-shots`
using `score`, or load them for review. It is a second opinion, not ground truth.

```bash
cd ml
uv sync --extra gemini
# Set the key in your shell (see .env.example). PowerShell: $env:GEMINI_API_KEY = "..."
export GEMINI_API_KEY=...

# Public YouTube link (private and unlisted videos are refused by the API).
uv run python -m cliptread_ml gemini-events "https://www.youtube.com/watch?v=..." \
    --game-id game-d --start 600 --end 900 --out data/game-d.gemini.json --raw data/raw.json

# A local file is uploaded to Google first, so it needs --upload. It is deleted
# from Google once the answer is back.
uv run python -m cliptread_ml gemini-events data/videos/game-d.mp4 --upload \
    --game-id game-d --out data/game-d.gemini.json

# Gemini times are full-video times, so score with --offset 0 against that game's labels.
uv run python -m cliptread_ml score data/game-d.gemini.json labels/game-d.json --offset 0 -v
```

Options: `--type shot` (repeatable) to ask only for some event types,
`--home-caps`/`--away-caps` for the cap colours in the prompt (default dark red
home, white away), `--fps` to sample more than the API's default 1 frame per
second (fast shots last well under a second), and `--model` or `GEMINI_MODEL`.

Things to know:

- Never commit the key. It is read from `GEMINI_API_KEY` only.
- Game film shows minors. Only send a video its owner chose to send. On the
  free tier Google may use what you send to improve its products; a paid key
  does not.
- Times are asked for "from the start of the whole video". Check them on the
  first run with `--start`, since clipped requests might come back in clip time.
- The free tier allows about 8 hours of YouTube video a day.
