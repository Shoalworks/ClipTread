"""Stream a Google Drive video through the backend so the browser can play it.

Browsers can't play Drive files directly: Drive answers 403 to requests that carry a browser's
cross-site headers. The backend fetches the file itself, forwarding only the Range header, and
streams the bytes back, so seeking works and no API key is needed for files shared as
"Anyone with the link".

Set GOOGLE_API_KEY (Drive API enabled) to use the Drive API instead, which is more reliable for
large or popular files. The key stays on the server.
"""

import os
from typing import Annotated

import httpx
from fastapi import APIRouter, Depends, HTTPException, Path, Request
from fastapi.responses import StreamingResponse
from starlette.background import BackgroundTask

router = APIRouter()

FileId = Annotated[str, Path(min_length=20, max_length=100, pattern=r"^[A-Za-z0-9_-]+$")]

# Headers from Drive worth passing to the browser's <video> element.
_PASS_HEADERS = ("content-type", "content-length", "content-range", "accept-ranges")


def drive_url(file_id: str, api_key: str | None) -> str:
    if api_key:
        return f"https://www.googleapis.com/drive/v3/files/{file_id}?alt=media&key={api_key}"
    return f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"


_client: httpx.AsyncClient | None = None


def get_http_client() -> httpx.AsyncClient:
    """FastAPI dependency: one shared client, overridden in tests with a mock transport.

    Shared rather than per request, because the response keeps streaming after the endpoint
    returns and a per-request client would already be closed.
    """
    global _client
    if _client is None:
        # Read timeout per chunk; a long video can take as long as it needs overall.
        _client = httpx.AsyncClient(follow_redirects=True, timeout=httpx.Timeout(30, connect=10))
    return _client


def _refusal_message(status: int, body: str) -> str:
    text = body.lower()
    if "quota" in text or "too many users" in text or status == 429:
        return (
            "Google Drive has blocked this video for now (download quota exceeded). "
            "This can last up to 24 hours. Download the file and pick it with Choose File instead."
        )
    if status in (401, 403, 404) or "sign in" in text or "accounts.google.com" in text:
        return (
            "Google Drive refused this video. Check the link, and that the file is shared as "
            '"Anyone with the link".'
        )
    return f"Google Drive returned an unexpected response (HTTP {status})."


@router.get("/drive/{file_id}/video")
async def drive_video(
    file_id: FileId,
    request: Request,
    client: Annotated[httpx.AsyncClient, Depends(get_http_client)],
) -> StreamingResponse:
    """Stream a link-shared Drive video, passing Range through so the player can seek."""
    headers = {}
    if "range" in request.headers:
        headers["Range"] = request.headers["range"]
    upstream_request = client.build_request(
        "GET", drive_url(file_id, os.getenv("GOOGLE_API_KEY")), headers=headers
    )
    try:
        upstream = await client.send(upstream_request, stream=True)
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Could not reach Google Drive: {exc}") from exc

    content_type = upstream.headers.get("content-type", "")
    if upstream.status_code not in (200, 206) or content_type.startswith("text/html"):
        # Drive answers refusals (quota, not shared, virus-scan page) with an HTML page.
        body = (await upstream.aread())[:20_000].decode("utf-8", errors="replace")
        await upstream.aclose()
        raise HTTPException(502, _refusal_message(upstream.status_code, body))

    passed = {k: v for k, v in upstream.headers.items() if k.lower() in _PASS_HEADERS}
    return StreamingResponse(
        upstream.aiter_raw(),
        status_code=upstream.status_code,
        headers=passed,
        background=BackgroundTask(upstream.aclose),
    )
