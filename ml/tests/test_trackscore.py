"""Scoring tracks against labelled cap crops, on made-up tracks and crops."""

import json

from cliptread_ml.capset import CropInfo
from cliptread_ml.trackscore import main, score_tracks


def crop(i, t, box, clip="a1"):
    return CropInfo(f"c{i}", "game-a", clip, t, 0, box, [0, 0, 1, 1], f"c{i}.jpg")


BOX_A = [100.0, 100.0, 140.0, 140.0]
BOX_B = [300.0, 100.0, 340.0, 140.0]


def track(tid, colour, boxes):
    return {"id": tid, "cap_colour": colour, "boxes": [[t, *b, 0.9] for t, b in boxes]}


def test_clean_tracks_score_perfect():
    tracks = [
        track(1, "red", [(0.0, BOX_A), (1.0, BOX_A)]),
        track(2, "white", [(0.0, BOX_B), (1.0, BOX_B)]),
    ]
    crops = [crop(0, 0.0, BOX_A), crop(1, 1.0, BOX_A), crop(2, 0.0, BOX_B), crop(3, 1.0, BOX_B)]
    labels = {"c0": "red", "c1": "red", "c2": "white", "c3": "white"}
    s = score_tracks(tracks, crops, labels, "a1")
    assert (s.matched, s.multi, s.mixed) == (4, 2, 0)
    assert s.purity == 1.0 and s.colour_right == 1.0


def test_swap_shows_as_mixed_track():
    # track 1 follows the red swimmer, then jumps to the white one at t=1
    tracks = [track(1, "red", [(0.0, BOX_A), (1.0, BOX_B)])]
    crops = [crop(0, 0.0, BOX_A), crop(1, 1.0, BOX_B)]
    labels = {"c0": "red", "c1": "white"}
    s = score_tracks(tracks, crops, labels, "a1")
    assert (s.multi, s.mixed) == (1, 1)
    assert s.purity == 0.5 and s.colour_right == 0.5


def test_skips_unsure_other_clips_and_far_boxes():
    tracks = [track(1, "red", [(0.0, BOX_A)])]
    crops = [
        crop(0, 0.0, BOX_A),
        crop(1, 0.0, BOX_A, clip="b1"),  # another clip
        crop(2, 0.0, BOX_B),  # no track there
        crop(3, 0.0, BOX_A),  # unsure
    ]
    labels = {"c0": "red", "c1": "white", "c2": "white", "c3": "unsure"}
    s = score_tracks(tracks, crops, labels, "a1")
    assert (s.labelled, s.matched) == (2, 1)


def test_cli(tmp_path, capsys):
    folder = tmp_path / "crops"
    folder.mkdir()
    c = crop(0, 0.0, BOX_A)
    (folder / "manifest.json").write_text(json.dumps({"crops": [c.__dict__]}))
    (tmp_path / "labels.json").write_text(json.dumps({"c0": "red"}))
    players = tmp_path / "p.json"
    players.write_text(json.dumps({"tracks": [track(1, "red", [(0.0, BOX_A)])]}))
    assert main([str(folder), str(tmp_path / "labels.json"), f"{players}:a1"]) == 0
    assert "colour right 100%" in capsys.readouterr().out
