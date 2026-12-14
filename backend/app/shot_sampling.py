from bisect import bisect_left
from collections.abc import Callable, Sequence
from typing import TypeVar


Shot = TypeVar("Shot")


def sample_shots_by_time(shots: Sequence[Shot], limit: int, midpoint: Callable[[Shot], float]) -> list[Shot]:
    """Sample ordered shots across the timeline, retaining its endpoints when possible."""
    if len(shots) <= limit:
        return list(shots)

    times = [midpoint(shot) for shot in shots]
    first, last = times[0], times[-1]
    selected = []
    previous = -1
    for slot in range(limit):
        fraction = slot / (limit - 1) if limit > 1 else 0.5
        target = first + fraction * (last - first)
        earliest = previous + 1
        latest = len(shots) - limit + slot
        right = min(bisect_left(times, target, earliest, latest + 1), latest)
        left = max(earliest, right - 1)
        previous = min((right, left), key=lambda index: abs(times[index] - target))
        selected.append(shots[previous])
    return selected
