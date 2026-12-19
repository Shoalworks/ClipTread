from cliptread_ml.events import Event, load_events, save_events


def test_save_load_round_trip_with_turnover(tmp_path):
    events = [
        Event("e1", "g", "shot", 12.5, "home", 7, "human", None, None),
        Event("e2", "g", "turnover", 40.0, "away", None, "model", 0.7, "bad pass"),
    ]
    path = tmp_path / "game.events.json"
    save_events(events, path)
    assert load_events(path) == events
