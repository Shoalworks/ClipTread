import httpx
import pytest
from fastapi.testclient import TestClient

from app.drive import drive_url, get_http_client
from app.main import app

FILE_ID = "1AbCdEfGhIjKlMnOpQrStUvWxYz012345"
VIDEO = bytes(range(256)) * 4


def _client_with(handler) -> TestClient:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app.dependency_overrides[get_http_client] = lambda: client
    return TestClient(app)


@pytest.fixture(autouse=True)
def _clear_overrides():
    yield
    app.dependency_overrides.pop(get_http_client, None)


def test_streams_range_and_drops_browser_headers() -> None:
    seen: dict[str, str | None] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["range"] = req.headers.get("range")
        seen["origin"] = req.headers.get("origin")
        seen["host"] = req.url.host
        return httpx.Response(
            206,
            stream=httpx.ByteStream(VIDEO[10:20]),
            headers={
                "content-type": "video/mp4",
                "content-range": f"bytes 10-19/{len(VIDEO)}",
                "accept-ranges": "bytes",
                "set-cookie": "secret=1",
            },
        )

    res = _client_with(handler).get(
        f"/drive/{FILE_ID}/video",
        headers={"Range": "bytes=10-19", "Origin": "http://localhost:3000"},
    )
    assert res.status_code == 206
    assert res.content == VIDEO[10:20]
    assert res.headers["content-range"] == f"bytes 10-19/{len(VIDEO)}"
    assert res.headers["content-type"] == "video/mp4"
    assert "set-cookie" not in res.headers
    assert seen == {"range": "bytes=10-19", "origin": None, "host": "drive.usercontent.google.com"}


def test_quota_page_becomes_clear_error() -> None:
    page = "<html>Sorry, you can't view or download this file at this time. quota exceeded</html>"

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=page, headers={"content-type": "text/html"})

    res = _client_with(handler).get(f"/drive/{FILE_ID}/video")
    assert res.status_code == 502
    assert "quota" in res.json()["detail"]


def test_not_shared_becomes_clear_error() -> None:
    res = _client_with(lambda req: httpx.Response(403, text="denied")).get(
        f"/drive/{FILE_ID}/video"
    )
    assert res.status_code == 502
    assert "Anyone with the link" in res.json()["detail"]


def test_rejects_bad_file_id() -> None:
    res = _client_with(lambda req: httpx.Response(200)).get("/drive/short/video")
    assert res.status_code == 422


def test_api_key_uses_drive_api() -> None:
    assert drive_url(FILE_ID, None).startswith("https://drive.usercontent.google.com/")
    assert drive_url(FILE_ID, "k").startswith(
        f"https://www.googleapis.com/drive/v3/files/{FILE_ID}"
    )
