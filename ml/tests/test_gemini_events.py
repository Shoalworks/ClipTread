import types

import pytest

from cliptread_ml import gemini_events as ge
from cliptread_ml.cli import main


def test_parse_and_format_time():
    assert ge.parse_time("12:34") == 754
    assert ge.parse_time("1:02:03") == 3723
    assert ge.parse_time("05:01.5") == 301.5
    assert ge.parse_time("90") == 90
    with pytest.raises(ValueError):
        ge.parse_time("1:2:3:4")
    assert ge.format_time(754) == "12:34" and ge.format_time(3723) == "1:02:03"


def test_youtube_urls():
    assert ge.is_youtube_url("https://www.youtube.com/watch?v=abc")
    assert ge.is_youtube_url("https://youtu.be/abc")
    assert ge.is_youtube_url("https://www.youtube.com/live/abc")
    assert not ge.is_youtube_url("data/videos/game-d.mp4")
    assert not ge.is_youtube_url("http://evil.example/youtube.com/watch?v=1")


def test_prompt_mentions_caps_window_and_types():
    p = ge.build_prompt("blue", "white", ["shot"], 60, 120)
    assert "blue caps" in p and "01:00 to 02:00" in p and "types: shot." in p


def test_to_events_maps_schema_and_skips_bad_rows():
    data = {
        "summary": "s",
        "events": [
            {"time": "02:10", "type": "goal", "team": "home", "cap_number": 7,
             "confidence": 0.9, "description": "lob"},
            {"time": "01:05", "type": "shot", "team": "away", "cap_number": 140,
             "confidence": 1.4, "description": "saved"},
            {"time": "01:30", "type": "steal", "team": "home", "confidence": 0.5,
             "description": "x"},
            {"time": "bad", "type": "shot", "team": "home", "confidence": 0.5,
             "description": "x"},
        ],
    }  # fmt: skip
    r = ge.to_events(data, "game-d", "m")
    assert [e.time_s for e in r.events] == [65, 130]
    first, second = r.events
    assert first.id == "gem_game-d_001" and first.cap_number is None and first.confidence == 1.0
    assert second.type == "goal" and second.cap_number == 7 and second.source == "model"
    assert second.notes == "gemini (m): lob"
    assert len(r.skipped) == 2


def test_local_file_needs_upload_flag(tmp_path, capsys):
    rc = main(["gemini-events", str(tmp_path / "v.mp4"), "--game-id", "g", "--out", "o.json"])
    assert rc == 2 and "--upload" in capsys.readouterr().err


def test_ask_gemini_sends_video_then_prompt_and_deletes_upload(tmp_path):
    pytest.importorskip("google.genai")
    video = tmp_path / "v.mp4"
    video.write_bytes(b"")
    calls = {}

    class Files:
        def upload(self, file):
            calls["upload"] = file
            return types.SimpleNamespace(
                name="files/1", uri="u", mime_type="video/mp4",
                state=types.SimpleNamespace(name="ACTIVE"),
            )  # fmt: skip

        def delete(self, name):
            calls["delete"] = name

    class Models:
        def generate_content(self, model, contents, config):
            calls["parts"] = contents.parts
            calls["config"] = config
            return types.SimpleNamespace(text='{"summary": "", "events": []}')

    client = types.SimpleNamespace(files=Files(), models=Models())
    out = ge.ask_gemini(str(video), "p", "m", start_s=60, end_s=120, client=client)
    assert out == {"summary": "", "events": []}
    video_part, text_part = calls["parts"]
    assert video_part.video_metadata.start_offset == "60s" and text_part.text == "p"
    assert calls["config"]["response_mime_type"] == "application/json"
    assert calls["delete"] == "files/1"
