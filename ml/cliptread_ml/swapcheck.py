"""Count likely ID swaps in a players JSON, without hand-labelled IDs.

    uv run python -m cliptread_ml.swapcheck data/clip.old.players.json data/clip.new.players.json

Reads one or more files from `track_players` and prints one row each, so an
old and a new run of the same clip can be compared. The counts are proxies:

- crossings: two tracks whose centres come within `close` box heights of
  each other (one event per stretch of closeness, both tracks seen before
  and after).
- heading swaps: crossings after which each track moves the way the other
  one moved before, and not the way it moved itself. That is what an
  exchange of IDs looks like; two swimmers who really turn back on each
  other look the same, so this over-counts a little.
- colour swaps: crossings where both tracks had a clear, different cap colour
  before, and each has the other's after.
- colour flips: changes from one clear cap colour to another between
  consecutive 1.5 s windows of one track (a stand-in for swaps across teams,
  as in players.md).
- ended at crossing: crossings where one of the two tracks ends within 1 s
  (the ID broke instead of swapping).

Positions are frame pixels, so a camera pan moves both swimmers of a crossing
alike and headings are compared within one crossing only.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CheckParams:
    close: float = 0.8  # centres closer than this many box heights: a crossing
    window_s: float = 1.0  # headings and colours before and after a crossing
    min_move: float = 0.5  # box heights moved in the window to have a heading
    min_turn_deg: float = 30.0  # both tracks must turn at least this much
    flip_window_s: float = 1.5
    clear_votes: int = 2  # votes a window needs for a clear colour
    clear_share: float = 0.7


@dataclass
class Crossing:
    a: int
    b: int
    start_s: float
    end_s: float
    heading_swap: bool = False
    colour_swap: bool = False
    ended: bool = False


@dataclass
class Report:
    file: str
    tracks: int
    crossings: int
    heading_swaps: int
    colour_swaps: int
    either_swap: int
    ended_at_crossing: int
    colour_flips: int
    events: list[Crossing]

    def row(self) -> str:
        return (
            f"{self.file:40} {self.tracks:6d} {self.crossings:9d} {self.heading_swaps:8d}"
            f" {self.colour_swaps:7d} {self.either_swap:7d} {self.ended_at_crossing:6d}"
            f" {self.colour_flips:6d}"
        )


HEADER = (
    f"{'file':40} {'tracks':>6} {'crossings':>9} {'head_sw':>8} {'col_sw':>7}"
    f" {'either':>7} {'ended':>6} {'flips':>6}"
)


class _Track:
    def __init__(self, raw: dict) -> None:
        self.id: int = raw["id"]
        rows = np.array(raw["boxes"], dtype=float).reshape(-1, 6)
        self.t = rows[:, 0]
        self.c = np.stack([(rows[:, 1] + rows[:, 3]) / 2, (rows[:, 2] + rows[:, 4]) / 2], 1)
        self.h = rows[:, 4] - rows[:, 2]
        votes = raw.get("box_votes") or [None] * len(rows)
        self.votes: list[str | None] = list(votes)

    def span(self, t0: float, t1: float) -> np.ndarray:
        return (self.t >= t0) & (self.t <= t1)

    def heading(self, t0: float, t1: float, min_move: float) -> np.ndarray | None:
        """Unit direction of travel over [t0, t1], None when it barely moved."""
        m = self.span(t0, t1)
        if m.sum() < 2:
            return None
        c, h = self.c[m], float(np.median(self.h[m]))
        d = c[-1] - c[0]
        n = float(np.linalg.norm(d))
        return d / n if n >= min_move * max(h, 1.0) else None

    def colour(self, t0: float, t1: float, p: CheckParams) -> str | None:
        m = self.span(t0, t1)
        votes = [v for v, keep in zip(self.votes, m, strict=True) if keep and v]
        if len(votes) < p.clear_votes:
            return None
        best = max(set(votes), key=votes.count)
        return best if votes.count(best) / len(votes) >= p.clear_share else None


def colour_flips(tr: _Track, p: CheckParams) -> int:
    if not len(tr.t):
        return 0
    t, flips, last = tr.t[0], 0, None
    while t <= tr.t[-1]:
        c = tr.colour(t, t + p.flip_window_s - 1e-6, p)
        if c and last and c != last:
            flips += 1
        last = c or last
        t += p.flip_window_s
    return flips


def _crossings(a: _Track, b: _Track, p: CheckParams) -> list[tuple[float, float]]:
    times, ia, ib = np.intersect1d(a.t, b.t, return_indices=True)
    if not len(times):
        return []
    d = np.linalg.norm(a.c[ia] - b.c[ib], axis=1)
    near = d <= p.close * (a.h[ia] + b.h[ib]) / 2
    out = []
    i = 0
    while i < len(near):
        if near[i]:
            j = i
            while j + 1 < len(near) and near[j + 1]:
                j += 1
            out.append((float(times[i]), float(times[j])))
            i = j + 1
        else:
            i += 1
    return out


def _cos(u: np.ndarray, v: np.ndarray) -> float:
    return float(u @ v)


def check(players: dict, p: CheckParams | None = None, name: str = "") -> Report:
    """Proxy swap counts for one players JSON (as loaded with json.load)."""
    p = p or CheckParams()
    tracks = [_Track(t) for t in players["tracks"]]
    w = p.window_s
    events: list[Crossing] = []
    for i, a in enumerate(tracks):
        for b in tracks[i + 1 :]:
            if a.t[-1] < b.t[0] or b.t[-1] < a.t[0]:
                continue
            for s, e in _crossings(a, b, p):
                # both tracks must have been seen before the crossing
                if not (a.span(s - w, s).sum() >= 2 and b.span(s - w, s).sum() >= 2):
                    continue
                ev = Crossing(a.id, b.id, round(s, 3), round(e, 3))
                ev.ended = bool(a.t[-1] <= e + w or b.t[-1] <= e + w)
                ha0, hb0 = a.heading(s - w, s, p.min_move), b.heading(s - w, s, p.min_move)
                ha1, hb1 = a.heading(e, e + w, p.min_move), b.heading(e, e + w, p.min_move)
                if all(h is not None for h in (ha0, hb0, ha1, hb1)):
                    assert ha0 is not None and hb0 is not None
                    assert ha1 is not None and hb1 is not None
                    turn = np.cos(np.deg2rad(p.min_turn_deg))
                    ev.heading_swap = bool(
                        _cos(ha1, hb0) > _cos(ha1, ha0)
                        and _cos(hb1, ha0) > _cos(hb1, hb0)
                        and _cos(ha1, ha0) < turn
                        and _cos(hb1, hb0) < turn
                    )
                ca0, cb0 = a.colour(s - w, s, p), b.colour(s - w, s, p)
                ca1, cb1 = a.colour(e, e + w, p), b.colour(e, e + w, p)
                ev.colour_swap = bool(ca0 and cb0 and ca0 != cb0 and ca1 == cb0 and cb1 == ca0)
                events.append(ev)
    return Report(
        file=name,
        tracks=len(tracks),
        crossings=len(events),
        heading_swaps=sum(e.heading_swap for e in events),
        colour_swaps=sum(e.colour_swap for e in events),
        either_swap=sum(e.heading_swap or e.colour_swap for e in events),
        ended_at_crossing=sum(e.ended for e in events),
        colour_flips=sum(colour_flips(t, p) for t in tracks),
        events=sorted(events, key=lambda e: e.start_s),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cliptread_ml.swapcheck", description=__doc__)
    ap.add_argument("players", nargs="+", help="players JSON files from track_players")
    ap.add_argument("--json", help="also write every report, with each crossing, here")
    ap.add_argument("--list", action="store_true", help="print the likely swaps by time")
    args = ap.parse_args(argv)
    reports = [
        check(json.loads(Path(f).read_text(encoding="utf-8")), name=Path(f).name)
        for f in args.players
    ]
    print(HEADER)
    for r in reports:
        print(r.row())
        if args.list:
            for e in r.events:
                if e.heading_swap or e.colour_swap:
                    kind = "+".join(
                        k
                        for k, on in (("heading", e.heading_swap), ("colour", e.colour_swap))
                        if on
                    )
                    print(f"    {e.start_s:8.1f}s  tracks {e.a} and {e.b}  ({kind})")
    if args.json:
        Path(args.json).write_text(json.dumps([asdict(r) for r in reports], indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
