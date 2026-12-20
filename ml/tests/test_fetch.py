import json
import sys
import types

import pytest

from cliptread_ml import fetch


def test_game_id_must_be_neutral_slug():
    assert fetch.check_game_id("game-d") == "game-d"
    for bad in ["Game D", "../x", "", "a" * 65, "school_vs_school"]:
        with pytest.raises(ValueError):
            fetch.check_game_id(bad)


def test_format_caps_height_and_options_write_under_game_id(tmp_path):
    sel = fetch.format_selector(720)
    assert "height<=720" in sel and sel.endswith("/b")
    opts = fetch.ydl_options(tmp_path, "game-d", 1080)
    assert opts["outtmpl"] == str(tmp_path / "game-d.%(ext)s")
    assert opts["merge_output_format"] == "mp4" and opts["noplaylist"]
    assert "cookiesfrombrowser" not in opts and "cookiefile" not in opts


def test_fetch_video_with_fake_yt_dlp(tmp_path, monkeypatch):
    seen = {}

    class FakeYDL:
        def __init__(self, opts):
            seen["opts"] = opts

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def extract_info(self, url, download):
            seen["url"], seen["download"] = url, download
            path = tmp_path / "game-d.mp4"
            path.write_bytes(b"")
            info = {"title": "t", "duration": 60.0, "width": 1920, "height": 1080, "fps": 30.0}
            return {**info, "requested_downloads": [{"filepath": str(path)}]}

    monkeypatch.setitem(sys.modules, "yt_dlp", types.SimpleNamespace(YoutubeDL=FakeYDL))
    f = fetch.fetch_video("https://youtu.be/x", "game-d", tmp_path)
    assert seen["download"] and seen["url"] == "https://youtu.be/x"
    assert f.path == str(tmp_path / "game-d.mp4") and f.height == 1080
    meta = json.loads((tmp_path / "game-d.source.json").read_text(encoding="utf-8"))
    assert meta["game_id"] == "game-d" and meta["fps"] == 30.0
