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

Run the placeholder tests:

```bash
cd ml
uv run pytest
```
