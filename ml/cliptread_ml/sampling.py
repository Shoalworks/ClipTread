"""Frame sampling helpers shared by every pipeline stage."""


def sample_timestamps(duration_s: float, fps: float = 5.0) -> list[float]:
    """Timestamps (seconds) to sample from a video of the given length.

    The plan samples at 5-10 fps to keep GPU cost down.
    """
    if duration_s < 0 or fps <= 0:
        raise ValueError("duration_s must be >= 0 and fps > 0")
    step = 1.0 / fps
    count = int(duration_s * fps) + 1
    return [round(i * step, 6) for i in range(count) if i * step <= duration_s]
