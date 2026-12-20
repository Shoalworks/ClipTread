import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.events import Event
from app.main import app

client = TestClient(app)


def test_health() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_event_types() -> None:
    res = client.get("/event-types")
    assert res.json() == ["shot", "goal", "exclusion", "counterattack", "turnover", "fast_break"]


def test_event_rejects_unknown_type() -> None:
    with pytest.raises(ValidationError):
        Event(id="e1", game_id="g1", type="penalty", time_s=12.5, team="home")
