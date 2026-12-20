from cliptread_ml.swimmers import Box
from cliptread_ml.tracking import Track
from cliptread_ml.untangle import UntangleParams, untangle

N, MEET = 60, range(27, 34)  # the two swimmers are close in these frames


def pair(after_a: str, after_b: str, before=("red", "white")) -> list[Track]:
    """Two tracks that come together in the middle and part again."""
    out = []
    for i, (first, last) in enumerate(zip(before, (after_a, after_b), strict=True)):
        obs, labels = [], []
        for f in range(N):
            gap = 30 if f in MEET else 200
            x = 500 + (gap if i else -gap) / 2
            obs.append((f, Box(x - 20, 300, x + 20, 340, 0.9)))
            labels.append(first if f <= 30 else last)
        votes = {c: labels.count(c) for c in set(labels)}
        box = obs[-1][1].as_array()
        out.append(Track(i + 1, box, 0.9, observations=obs, votes=votes, labels=labels))
    return out


def test_swapped_tails_are_traded_back():
    tracks = pair("white", "red")
    (e,) = untangle(tracks)
    assert e.cut == 31
    assert set(tracks[0].labels) == {"red"} and set(tracks[1].labels) == {"white"}
    assert tracks[0].votes == {"red": N} and tracks[1].votes == {"white": N}
    assert all(len(t.observations) == N for t in tracks)
    assert [f for f, _ in tracks[0].observations] == list(range(N))


def test_right_ids_are_left_alone():
    tracks = pair("red", "white")
    (e,) = untangle(tracks)
    assert e.cut is None and e.colour is not None and e.colour < 0
    assert set(tracks[0].labels) == {"red"}


def test_same_team_is_never_traded_by_default():
    tracks = pair("red", "red", before=("red", "red"))
    assert [e.cut for e in untangle(tracks)] == [None]


def test_one_track_changing_colour_alone_is_not_a_swap():
    assert [e.cut for e in untangle(pair("white", "white"))] == [None]


def test_too_few_votes_means_no_trade():
    tracks = pair("white", "red")
    assert [e.cut for e in untangle(tracks, UntangleParams(min_votes=40))] == [None]


def test_no_tracks():
    assert untangle([]) == []
