"""Name a swimmer's cap colour from the pixels in their box.

Water, skin and splash fill most of a swimmer's box. In each frame we ignore
water pixels, find the biggest cap-sized red, white or dark blob, and that
colour gets the frame's vote. One frame is noisy, so the colour is chosen by
majority over the whole track. Colour names, not team names, come out of here; the
`--team` option of `track_players` maps colours to teams.

Guesses to check on more film: the HSV thresholds, and that two of red,
white and dark cover the caps of every game. Goalkeepers wear red caps, so a
goalie on a white-capped team reads as red; mark them by hand for now.
"""

from __future__ import annotations

from collections.abc import Iterable

import cv2
import numpy as np

from .swimmers import WATER_HIGH, WATER_LOW, Box

COLOURS = ("red", "white", "dark")


def colour_masks(crop: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean masks of red, white and dark non-water pixels in a BGR crop."""
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    water = cv2.inRange(hsv, np.array(WATER_LOW), np.array(WATER_HIGH)) > 0
    # Red caps are more saturated than skin, which sits around H 5..20.
    red = ((hue <= 6) | (hue >= 165)) & (sat >= 130) & (val >= 60)
    white = (sat <= 45) & (val >= 190)
    dark = val <= 60
    return {"red": red & ~water, "white": white & ~water, "dark": dark & ~water}


def largest_blob(mask: np.ndarray, max_area: float) -> int:
    """Area of the biggest connected blob no larger than `max_area` (splash is bigger)."""
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    areas = [int(a) for a in stats[1:n, cv2.CC_STAT_AREA] if a <= max_area]
    return max(areas, default=0)


def cap_vote(
    frame: np.ndarray,
    box: Box,
    colours: Iterable[str] = COLOURS,
    min_area: int = 12,
    max_share: float = 0.2,
) -> str | None:
    """The colour of the biggest cap-sized blob in the box, or None if there is none.

    A cap is one compact blob; splash is white too, but large and ragged, so
    blobs bigger than `max_share` of the box are ignored, and one vote per
    frame stops a splashy frame from outweighing the rest of the track.
    """
    h, w = frame.shape[:2]
    x1, y1 = int(max(0, box.x1)), int(max(0, box.y1))
    x2, y2 = int(min(w, box.x2)), int(min(h, box.y2))
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    masks = colour_masks(crop)
    max_area = max_share * crop.shape[0] * crop.shape[1]
    areas = {c: largest_blob(masks[c], max_area) for c in colours}
    best = max(areas, key=lambda c: areas[c])
    return best if areas[best] >= min_area else None


# Red caps carry white numbers and ear guards, so a red cap often shows a white
# blob, while a white cap almost never shows a red one. Red votes count double.
VOTE_WEIGHT = {"red": 2.0, "white": 1.0, "dark": 1.0}


def cap_colour(
    votes: dict[str, int],
    colours: Iterable[str] = COLOURS,
    min_votes: int = 3,
    weights: dict[str, float] | None = None,
) -> str:
    """The colour with the most (weighted) frame votes among `colours`.

    "unknown" when fewer than `min_votes` frames voted. Pass only the colours
    the two teams wear (for example red and white) so that shadows don't vote
    for a colour nobody is wearing. `weights` defaults to `VOTE_WEIGHT`; pass {}
    to count every vote once (the learned classifier needs no red bonus).
    """
    weights = VOTE_WEIGHT if weights is None else weights
    if sum(votes.get(c, 0) for c in colours) < min_votes:
        return "unknown"
    candidates = {c: votes.get(c, 0) * weights.get(c, 1.0) for c in colours}
    return max(candidates, key=lambda c: candidates[c])
