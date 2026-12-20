"""Download game film from YouTube (or any site yt-dlp supports) for the local pipeline.

Run it on your own computer: cloud machines are usually stopped by YouTube's
"sign in to confirm you're not a bot" check. It never reads browser cookies.

The video lands in a git-ignored folder (default `data/videos/`) under a neutral
game id, next to a small `<game_id>.source.json` with where it came from. With
`cfr_fps` it is also re-encoded to a constant frame rate, which the shot detector
needs for correct timestamps.

Needs the optional extra: `uv sync --extra fetch` (yt-dlp), and ffmpeg on PATH
to merge video and audio streams.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

GAME_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")


@dataclass
class Fetched:
    game_id: str
    path: str
    source_url: str
    title: str | None
    duration_s: float | None
    width: int | None
    height: int | None
    fps: float | None


def check_game_id(game_id: str) -> str:
    """Game ids end up in file names and events, so keep them short and neutral."""
    if not GAME_ID_RE.match(game_id):
        raise ValueError(
            f"game id {game_id!r} must be lowercase letters, digits and dashes, e.g. game-d"
        )
    return game_id


def format_selector(max_height: int) -> str:
    """Best mp4-friendly video at or below max_height plus best audio, else best single file."""
    h = int(max_height)
    return f"bv*[height<={h}][ext=mp4]+ba[ext=m4a]/bv*[height<={h}]+ba/b[height<={h}]/b"


def ydl_options(out_dir: Path, game_id: str, max_height: int) -> dict[str, Any]:
    return {
        "format": format_selector(max_height),
        "outtmpl": str(out_dir / f"{game_id}.%(ext)s"),
        "merge_output_format": "mp4",
        "noplaylist": True,
        "restrictfilenames": True,
        "quiet": False,
        "noprogress": False,
    }


def _final_path(info: dict[str, Any], fallback: Path) -> Path:
    for d in info.get("requested_downloads") or []:
        if d.get("filepath"):
            return Path(d["filepath"])
    return fallback


def to_cfr(src: Path, dst: Path, fps: float, crf: int = 20) -> Path:
    """Re-encode to a constant frame rate (phone and web video is often variable)."""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found on PATH")
    cmd = [
        "ffmpeg", "-y", "-i", str(src),
        "-vf", f"fps={fps:g}",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
        "-an", str(dst),
    ]  # fmt: skip
    subprocess.run(cmd, check=True)
    return dst


def fetch_video(
    url: str,
    game_id: str,
    out_dir: str | Path = "data/videos",
    max_height: int = 1080,
    cfr_fps: float | None = None,
) -> Fetched:
    """Download one video and return where it went. Raises if yt-dlp is missing."""
    try:
        import yt_dlp
    except ImportError as e:  # pragma: no cover - depends on the optional extra
        raise RuntimeError("yt-dlp is not installed: cd ml && uv sync --extra fetch") from e

    check_game_id(game_id)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    with yt_dlp.YoutubeDL(ydl_options(out, game_id, max_height)) as ydl:
        info = ydl.extract_info(url, download=True)
    path = _final_path(info, out / f"{game_id}.mp4")

    if cfr_fps:
        cfr_path = out / f"{game_id}.cfr{cfr_fps:g}.mp4"
        path = to_cfr(path, cfr_path, cfr_fps)

    fetched = Fetched(
        game_id=game_id,
        path=str(path),
        source_url=url,
        title=info.get("title"),
        duration_s=info.get("duration"),
        width=info.get("width"),
        height=info.get("height"),
        fps=cfr_fps or info.get("fps"),
    )
    (out / f"{game_id}.source.json").write_text(json.dumps(asdict(fetched), indent=2) + "\n")
    return fetched
