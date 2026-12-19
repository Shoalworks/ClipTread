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
| Detect | `swimmers.py` | COCO-pretrained RF-DETR, people only, score 0.2 and up. Keeps a box only if most of the ring around it is pool water, which drops the bench, referees and crowd. Merges head and body boxes of one swimmer. |
| Cap colour | `caps.py` | In each box, ignores water, finds the biggest cap-sized red, white or dark blob (splash is bigger, so it is skipped), and votes once per frame. A track's colour is the weighted majority; red counts double because red caps carry white numbers. |
| Camera | `motion.py` | ORB corners plus a RANSAC similarity fit give the pan and zoom between sampled frames. |
| Track | `tracking.py` | ByteTrack-style: move last boxes by the camera motion and each swimmer's velocity, match confident boxes first, then weak ones. A track whose cap colour is settled pays a penalty to take a box of the other colour, so crossing swimmers swap IDs less. |
| Pipeline | `track_players.py` | Samples every 6th frame (10 fps at 59.94), writes the JSON and the optional overlay. |

## First results (game A, 30 s from 25:00, 10 fps)

Checked by eye from the overlay and one crop per track, not against labels:

- 11 to 13 swimmer boxes per sampled frame, with about 14 swimmers in view.
- 26 tracks for about 14 swimmers: IDs break when swimmers overlap or splash
  hides them for more than 2 s.
- Cap colour right on 14 of the 20 tracks that last 2 s or more, wrong on 2, and
  unclear on 4. The unclear ones are boxes that covered two swimmers, or IDs that
  switched between a red and a white cap.

## Known gaps and guesses

- Goalkeepers wear red caps, so the goalie of the white-capped team reads as
  red. Mark goalies by hand for now. A later rule could use time spent near a goal.
- A swimmer who leaves the picture during a pan comes back with a new ID. Fixing
  that needs appearance re-identification or cap numbers (phase 3).
- All thresholds are guesses tuned on one 30 s clip from one game. Both games
  so far are red against white; a dark or blue cap team will need the `dark`
  colour or a new one checked.
- Next step to measure properly: hand-label IDs on a 30 s clip, then count
  ID switches and misses (MOTA/IDF1) per change.
