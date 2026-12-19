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
| Track | `tracking.py` | ByteTrack-style: move last boxes by the camera motion and each swimmer's velocity (centre only, box size is not motion), match confident boxes first, then weak ones. A track whose cap colour is settled pays a penalty to take a box of the other colour. |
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

## Known gaps and guesses

- Goalkeepers wear red caps, so the goalie of the white-capped team reads as
  red. Mark goalies by hand for now. A later rule could use time spent near a goal.
- A swimmer who leaves the picture during a pan comes back with a new ID. Fixing
  that needs appearance re-identification or cap numbers (phase 3).
- All thresholds are guesses tuned on one 30 s clip from one game. Both games
  so far are red against white; a dark or blue cap team will need the `dark`
  colour or a new one checked.
- Some IDs still jump from one swimmer to another when two cross, about 10
  red/white flips per 30 s. Appearance features (a small re-ID model) are the
  usual next step.
- Next step to measure properly: hand-label IDs on a 30 s clip, then count
  ID switches and misses (MOTA/IDF1) per change.
