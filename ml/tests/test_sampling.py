import pytest

from cliptread_ml.sampling import sample_timestamps


def test_samples_at_requested_rate() -> None:
    assert sample_timestamps(1.0, fps=4) == [0.0, 0.25, 0.5, 0.75, 1.0]


def test_rejects_bad_fps() -> None:
    with pytest.raises(ValueError):
        sample_timestamps(10, fps=0)
