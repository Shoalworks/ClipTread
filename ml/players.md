# Swimmer tracking and team by cap colour (first version)

Finds every swimmer, gives each one an ID that holds across frames, and names
their team from their cap colour. Cap numbers are entered by hand for now; the
output has an empty `cap_number` for that.

```bash
cd ml
uv sync --extra players        # adds RF-DETR and PyTorch (CPU is fine, ~0.35 s a frame)
uv run python -m cliptread_ml.track_players data/clip.mp4 \
    --team red=home --team white=away --overlay data/clip.players.mp4
```

The first run downloads the RF-DETR weights (~390 MB) from `repo.roboflow.com`.
Outputs go next to the video (`clip.players.json`) and never into git.

## How it works

| Step | Module | What it does |
| --- | --- | --- |
| Detect | `swimmers.py` | COCO-pretrained RF-DETR, people only, score 0.2 and up. Keeps a box only if most of the ring around it is pool water, which drops the bench, referees and crowd. Keeps one box per swimmer: drops a head box inside a body box, and splits a box drawn around two swimmers side by side. |
| Cap colour | `caps.py` | In each box, ignores water, finds the biggest cap-sized red, white or dark blob (splash is bigger, so it is skipped), and votes once per frame. A track's colour is the weighted majority; red counts double because red caps carry white numbers. |
| Camera | `motion.py` | ORB corners plus a RANSAC similarity fit give the pan and zoom between sampled frames. |
| Track | `tracking.py` | ByteTrack-style: move each track by the camera motion and a constant-velocity Kalman filter on its centre (box size is smoothed apart, it is not motion), then match confident boxes first, then weak ones, with one Hungarian assignment per frame. The cost is the distance to the prediction in the filter's uncertainty (gated), box overlap, a penalty for the other cap colour once a track's colour is settled, and a head-region colour histogram. `--matcher greedy` runs the first version (greedy overlap, centre-only velocity) for A/B. |
| Join | `tracking.py` | After the whole clip, `stitch_tracks` joins a track that ended to one that started within 3 s at the same camera-corrected spot, if the cap colours don't conflict. Each join is listed in `joined_at_s`. |
| Pipeline | `track_players.py` | Samples every 6th frame (10 fps at 59.94), writes the JSON, then draws the overlay from the final tracks. |

## Results (game A, 10 fps)

Checked by eye and with two counts, not against hand-labelled IDs. "Colour
flips" counts places where a track's cap colour changes from clearly red to
clearly white over 1.5 s windows. It is a stand-in for ID swaps between
teams; swaps between two swimmers of one team don't show in it.

| Clip | Version | Tracks | Colour flips |
| --- | --- | --- | --- |
| 30 s from 25:00 | first version | 26 | 10 |
| 30 s from 25:00 | one box per swimmer + joins | 17 | 10 |
| 60 s from 20:00 (counterattack) | first version | 47 | 29 |
| 60 s from 20:00 (counterattack) | one box per swimmer + joins | 29 | 24 |

About 14 swimmers are in view, so 17 tracks on the 30 s clip is close to one
ID each. Most of the gain is from no longer merging overlapping guesses into
one box around two swimmers, which used to break both IDs when they split.
Joining after tracking adds one join here; looser settings joined more but
one of those joins, checked by eye, was the wrong swimmer.

Cap colour is right on about 12 of the 17 tracks on the 30 s clip, judged by
eye from one crop per track. Caps are only 10 to 15 pixels wide at 1080p, so
the colour vote is noisy; tracking caps directly was tried and dropped for
the same reason.

## ID swaps when swimmers cross

IDs swapped when two swimmers passed each other, also across teams. Without
hand-labelled IDs there are two ways to measure it:

- `swapsim.py`: synthetic crossings with known truth. Pairs of swimmers cross
  at random angles (half of them same team), with noisy boxes, head-only
  boxes, misses, the far swimmer hidden or boxed together with the near one,
  a panning camera, 80%-right colour votes and an appearance vector. Every
  number in it is a guess; it shows whether a change helps on crossings.
- `swapcheck.py`: proxy counts on a real players JSON. Crossings (centres
  within 0.8 box heights), crossings after which each track heads the way the
  other one did ("head_sw") or the clear cap colours exchange ("col_sw"),
  crossings where a track ends ("ended"), and colour flips.

```bash
uv run python -m cliptread_ml.swapsim                    # synthetic table below
uv run python -m cliptread_ml.track_players data/clip.mp4 \
    --out data/clip.greedy.players.json
uv run python -m cliptread_ml.track_players data/clip.mp4 --matcher hungarian \
    --out data/clip.hungarian.players.json --overlay data/clip.hungarian.mp4
uv run python -m cliptread_ml.swapcheck data/clip.greedy.players.json \
    data/clip.hungarian.players.json --list
```

Synthetic benchmark, 50 scenes of 8 swimmers in 4 crossing pairs, 12 s at
10 fps, after stitching. "Swaps": a track moved to another swimmer and stayed
there 5 boxes or more. "Blips": every change of swimmer, including one box
taken from a neighbour while one's own swimmer is hidden. "idsw" is the MOT
ID switch count, "frags" extra tracks per swimmer.

| Tracker | Swaps | Blips | idsw | Frags | Tracks (400 swimmers) |
| --- | --- | --- | --- | --- | --- |
| greedy (first version) | 158 | 567 | 608 | 232 | 480 |
| Hungarian + Kalman | 12 | 505 | 524 | 13 | 401 |
| Hungarian + Kalman + appearance | 6 | 383 | 405 | 8 | 400 |

Most of the gain is the Kalman filter carrying each swimmer's motion through
the frames where one is hidden, and the joint assignment. A cost for leaving
things unmatched stops a hidden swimmer's track from being forced onto a
neighbour. Dropping box overlap from the cost when tracks overlap was tried
and made it worse. The appearance weight helps more the higher it is on
synthetic data (2 swaps at weight 2), but synthetic appearance is cleaner than
real HSV histograms, so the default stays at 0.5; `--appearance-weight 0`
turns it off. On the same synthetic runs `swapcheck` ranks the trackers the
same way (head_sw 29 vs 1, ended 37 vs 3), but it finds only about one in
five true swaps, mostly those at wide crossing angles: use it to compare runs,
not as a swap count. On film (game A, 2026-12-20) the result reversed, so `greedy` is the default
again:

| Clip | Matcher | Tracks | Under 5 s | Colour flips | Ended at a crossing |
| --- | --- | --- | --- | --- | --- |
| 30 s | greedy | 16 | 2 | 21 | 1 |
| 30 s | hungarian | 24 | 7 | 17 | 0 |
| 60 s | greedy | 30 | 4 | 30 | 3 |
| 60 s | hungarian | 48 | 15 | 39 | 0 |
| 30 s | hungarian + size slack | 14 | 1 | 17 | 1 |
| 60 s | hungarian + size slack | 25 | 3 | 29 | 0 |
| game B 90 s | greedy | 49 | 9 | 48 | 4 |
| game B 90 s | hungarian + size slack | 48 | 11 | 46 | 1 |

In about 17 of 20 places checked by eye where a hungarian track ended and the
greedy one carried on, it was the same swimmer getting a new ID. The cause: the
detector's box jumps between a swimmer's head and their whole stretched-out
body, which moves the box centre past the Kalman gate. `size_slack` lets the
centre move as far as the size change alone can explain (the last two rows).
The swimmer at 57-58 s of the 60 s clip who had three IDs keeps one; of 24
spots where it and greedy disagree, it was right in about 18, unclear in 4 and
swapped in 2. On a game B clip (not used for tuning) it is about level with greedy
(48 vs 49 tracks; without the slack it splits into 75), so greedy stays the
default. Most swaps left are wrestling pairs; measuring them needs a short clip
with hand-labelled IDs. Measuring at the head instead of the box centre
didn't help; a wider gate also worked (13 and 22 tracks) but made more jumps
between boxes that don't overlap. The appearance weight made almost no
difference.

## Learned cap colour (optional)

The colour rule misses many caps, so there is a small classifier trained on
hand labels instead. Without a model nothing changes; with `--cap-model` each
frame's vote comes from the classifier and votes count once each.

```bash
# 1. crops: a few per track, spread over time; neutral game and clip ids only
uv run python -m cliptread_ml.capset export data/a.mp4 data/a.players.json \
    --game game-a --clip a1 --dir data/capset
uv run python -m cliptread_ml.capset export data/b.mp4 data/b.players.json \
    --game game-b --clip b1 --dir data/capset
# 2. one HTML page with every crop inside; open it, press R / W / U, Export
uv run python -m cliptread_ml.capset page data/capset --out data/capset/label.html
# 3. score by game (train on one game, test on the other), then train on all
uv run python -m cliptread_ml.capclf evaluate data/capset cap-labels.json
uv run python -m cliptread_ml.capclf train data/capset cap-labels.json --out data/cap-model.json
# 4. use it
uv run python -m cliptread_ml.track_players data/clip.mp4 --team red=home --team white=away \
    --cap-model data/cap-model.json
```

| Step | Module | What it does |
| --- | --- | --- |
| Crops | `capset.py` | Up to 6 crops per track, 1.5 s apart, skipping boxes under 16 px. Each is a square 2.2 times the box, shrunk to 224 px at most, saved as JPG with `manifest.json` (game, clip, time, track, box). |
| Page | `capset_page.html` | Offline page: one crop at a time, pixelated and large, with the box dashed. R red, W white, U unsure or not one swimmer, Backspace undo. Progress stays in the browser; Export downloads `cap-labels.json` (crop id to label). |
| Model | `capclf.py` | 25 colour numbers per box from its non-water pixels (share and biggest blob of red, maroon, white, beige, skin and dark; coarse hue, saturation and value histograms), then a class-balanced logistic regression in numpy. No vote when P(red) is between 0.35 and 0.65. The model is a small JSON file. |

Crops, labels, the page and the model come from game film: keep them in `data/`,
out of git and off the web.

Results on a coach's labels: 338 crops (169 red, 156 white, 13 unsure),
game A 1080p and game B 540p. Train on one game, test on the other:

| Test game | Method | Red P / R / F1 | White P / R / F1 | Right | No vote |
| --- | --- | --- | --- | --- | --- |
| A (195 crops) | colour rule | 0.89 / 0.64 / 0.74 | 0.75 / 0.44 / 0.56 | 55% | 34% |
| A | classifier | 0.83 / 0.75 / 0.79 | 0.78 / 0.75 / 0.76 | 75% | 7% |
| A | classifier, always votes | 0.80 / 0.79 / 0.79 | 0.74 / 0.76 / 0.75 | 77% | 0% |
| B (130 crops) | colour rule | 1.00 / 0.29 / 0.45 | 0.64 / 0.57 / 0.60 | 44% | 39% |
| B | classifier | 0.71 / 0.85 / 0.77 | 0.97 / 0.50 / 0.66 | 67% | 15% |
| B | classifier, always votes | 0.64 / 0.89 / 0.74 | 0.84 / 0.54 / 0.66 | 71% | 0% |

An earlier stand-in set labelled by Claude agreed with the coach on 104 of
105 crops; it scored higher only because it left the hard crops out as unsure.

Per shooter (game A 19:00-24:00, model trained on game B only, so no crop of
game A was seen in training): the colour of the shooter's whole track was
right on 6 of 9 shots for both the rule and the classifier, because an ID
that swapped swimmers earlier carries the other swimmer's votes. Voting only
within 1.5 s of the release, the classifier got 6 of 7 checkable shots plus
one tie, the rule 4 of 7. So `track_players` now keeps each box's vote
(`box_votes`), and `assign.py` takes the shooter's colour from the votes
around the release (`colour_window`).

### More labels: three games at 1080p

Two more labelling rounds by the coach: 647 crops from game B (three 60-90 s
clips) and game C (two 60 s clips), then 216 from two new game A clips, all
cut from the 1080p source. In all, 1,201 crops (587 red, 559 white, 55 unsure).
Train on two games and test on the third:

| Test game | Method | Red P / R / F1 | White P / R / F1 | Right | No vote |
| --- | --- | --- | --- | --- | --- |
| A (401 crops) | colour rule | 0.92 / 0.70 / 0.80 | 0.84 / 0.54 / 0.66 | 62% | 30% |
| A | classifier | 0.89 / 0.74 / 0.81 | 0.84 / 0.86 / 0.85 | 80% | 8% |
| A | classifier, always votes | 0.89 / 0.80 / 0.84 | 0.81 / 0.89 / 0.85 | 84% | 0% |
| B (541 crops) | colour rule | 0.96 / 0.39 / 0.56 | 0.63 / 0.70 / 0.66 | 54% | 25% |
| B | classifier | 0.96 / 0.71 / 0.81 | 0.83 / 0.85 / 0.84 | 78% | 12% |
| B | classifier, always votes | 0.90 / 0.78 / 0.83 | 0.80 / 0.91 / 0.85 | 84% | 0% |
| C (204 crops) | colour rule | 0.98 / 0.57 / 0.73 | 0.67 / 0.91 / 0.77 | 73% | 6% |
| C | classifier | 0.87 / 0.83 / 0.85 | 0.93 / 0.58 / 0.72 | 72% | 20% |
| C | classifier, always votes | 0.80 / 0.93 / 0.86 | 0.90 / 0.74 / 0.81 | 84% | 0% |

Adding games helps more than adding crops of one game: the game B clips at
1080p scored 74% (always votes) with a model trained on game A alone and 81%
with game A plus game C.

How a track adds up its frame votes barely matters. On the 222 tracks whose
labelled crops all agree, the current rule (majority of confident frames) gets
93% right with a model that never saw that game; mean probability, mean
log-odds, only very confident frames, weighting by box size and the median all
land between 92% and 93%. What remains is ID swaps: a quarter of the labelled
tracks hold crops of both colours.

## Scoring trackers on real film (`trackscore.py`)

The labelled crops double as a test of the tracker. Each one says which cap one
swimmer wore at one moment, so any tracker's output for that clip can be
matched to them by box overlap at the same time (IoU >= 0.5), even though the
crops came from another run. Per clip it reports the tracks that hold labels of
both colours (swaps), the share of labels that agree with their track's
majority (purity), and the share that match the track's `cap_colour` (what a
stats page would get right).

```bash
uv run python -m cliptread_ml.trackscore data/capset cap-labels.json \
    data/a08.players.json:a08 data/b18.players.json:b18
```

Greedy against Hungarian matching, with #28's box-jump fix, the same cap
model and the optional untangle pass from #29, on eight clips from three games
(game A 8:00, 25:00, 32:00; game B 10:00, 18:00, 30:00; game C 8:00, 25:00),
about 890 labelled moments:

| Matcher | Tracks | Tracks with both colours | Purity | Colour right |
| --- | --- | --- | --- | --- |
| greedy | 255 | 52 of 222 | 92.6% | 88.3% |
| hungarian | 230 | 44 of 204 | 93.6% | 89.1% |
| hungarian + untangle | 230 | 40 of 204 | 94.2% | 90.2% |

On the six clips untangle was not tuned on, hungarian has 169 tracks against
greedy's 194 and 31 against 37 tracks with both colours; untangle trades 4 IDs
there (all on game C 8:00) and lowers that to 29. Untangle on greedy traded 8
IDs on the same clips without changing the count. Before #28, hungarian made a
third more tracks than greedy, which is why greedy became the default again.

## Goalies (`goalies.py`, optional)

A track that stays in front of one goal is that goal's goalie, and its team is
the goal's `defended_by` (swapped after `switch_ends_at_s`), not its cap colour.

```bash
uv run python -m cliptread_ml.track_players data/clip.mp4 --team red=home --team white=away \
    --goals goals.json --goals-width 960 --overlay data/clip.players.mp4
```

- Same `goals.json` as `detect-shots`. `--goals-width` scales the boxes when they
  were drawn on a smaller copy. With `ref_time_s`, each sampled frame is matched
  to the goal's reference frame (`camera.Registrar`, SIFT off the water) and box
  centres are mapped there; unmatched frames count as "not near".
- A goalie: box centre within 0.05 frame widths of the goal box (about 1.5 m when
  the whole pool is in view) for at least 70% of the track's boxes and at least
  4 s. One goalie per goal at a time: the closest track (median distance) wins,
  so a hole set 2 m out loses to the goalie in the mouth; overlaps under 1 s are
  allowed so a goalie whose ID breaks keeps both pieces.
- Output: `role: "goalie"`, `goal` and the defending `team`; `cap_colour` keeps
  what the cap read. The overlay draws goalies with a yellow outer box and
  `ID GK team`.
- On film (game A 30 s and 60 s, game B 90 s): 8 s named 3 goalie stints, all
  right; 4 s names 4, all right, and no hole set or field player. 30% instead
  of 70% would catch the home goalie at game A 20:00 too, but on game B it named
  a field defender (20 s near the goal, 39% of the track) once the real
  goalie's track was removed, so 70% stays.

## Known gaps and guesses

- Goalkeeper caps are red with panels in the team colour, so a goalie's cap
  reads red (home) whichever team they are on. `--goals` names goalies by
  position instead (below); without it, mark goalies by hand.
- A swimmer who leaves the picture during a pan comes back with a new ID. Fixing
  that needs appearance re-identification or cap numbers (phase 3).
- All thresholds are guesses tuned on one 30 s clip from one game. Both games
  so far are red against white; a dark or blue cap team will need the `dark`
  colour or a new one checked.
- Some IDs jumped from one swimmer to another when two crossed, about 10
  red/white flips per 30 s with the greedy matcher. The Hungarian + Kalman
  matcher cuts lasting swaps by about 90% on synthetic crossings (see above);
  real film still to measure. A small re-ID model is the next step if not.
- Next step to measure properly: hand-label IDs on a 30 s clip, then count
  ID switches and misses (MOTA/IDF1) per change.

## Who took the shot (`assign.py`)

Links each shot from `detect-shots` to the swimmer track closest to the ball
at release. It reads output files only, so it runs without the video or
PyTorch:

```bash
uv run python -m cliptread_ml detect-shots data/clip960.mp4 --goals goals.json \
    --track-csv data/clip.ball.csv --out data/clip.events.json
uv run python -m cliptread_ml.assign data/clip.events.json data/clip.players.json \
    --ball-csv data/clip.ball.csv --ball-width 960 \
    --out data/clip.assigned.events.json --assignments data/clip.assign.json
```

- Ball and boxes are in the same frame's pixels at the same moment, so a
  panning camera needs no registration. Use the ball CSV (`--track-csv`),
  not `release_xy` from `--evidence`: with `ref_time_s` goals, `release_xy` is
  in the goal's reference frame, not the frame on screen. `--evidence` is a
  fallback for a fixed camera only.
- `--ball-width` scales the ball when shots were found on a smaller copy
  (960 px) and tracks on the 1080p film.
- For each track: its box at the nearest sampled time (within 0.2 s), the
  distance from the ball to the upper half of the box (the ball leaves from
  above the head), over ball positions from 0.2 s before release up to
  release, divided by box size. Further than 1 box size: not a candidate.
  Confidence is closeness times how clear the gap to the next swimmer is.
- The schema has no field for a track ID, so the shooter goes into `notes`
  (`shooter: track 13 (red cap, home), ...`). `cap_number` stays null and
  `team` keeps the detector's value (from the goal attacked); a mismatch with
  the track's cap colour is flagged in `notes`. The full result per shot is in
  `--assignments`.

Results on game A, checked by eye on the release frames:

| Shot (game time) | Label | Chosen track | Cap | Runner-up | By eye |
| --- | --- | --- | --- | --- | --- |
| 20:00.4 | shot, away, blocked | 1 | white | none | right: white cap holds the ball overhead, red defender's arm up beside him |
| 20:33.5 | shot, home, blocked by goalie | 13 | red | 14 | right: red cap with arm up and ball in hand, white defender in front |
| 25:19.4 | shot, away, saved (label not yet checked by David) | 5 | white | 15 | right: white cap shoots past a red defender's raised arm |

3 of 3 right, every one with the ball inside the chosen box's upper half.
All cap-colour teams agree with the team from the goal attacked. Only three
shots, so this says the rule works when ball and tracks are found, not how
often it does. Gaps: a blocked shot whose release is logged late can sit
closer to the blocker (25:19 had the blocker as runner-up); goalies wear red
whatever their team; and a swapped track ID names the wrong track even when
the box is right.
