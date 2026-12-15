import math

import numpy as np
from numba import njit
from numpy.typing import NDArray


@njit(cache=True)
def place_boundaries(
    scores: NDArray[np.float64],
    anchors: NDArray[np.int64],
    window: float,
    penalty: float,
    minimum: int,
) -> NDArray[np.int64] | None:
    width = min(len(scores), math.ceil(2 * window) + 2)
    count = anchors.size
    backtrack = np.empty((count, width), dtype=np.int32)
    previous = np.empty(width, dtype=np.float64)
    current = np.empty_like(previous)
    path = np.empty(count, dtype=np.int64)
    previous_low = 0
    previous_high = -1
    max_position = 0
    for i in range(count):
        side = i % 2
        anchor = anchors[i // 2, side]
        low = max(0, math.floor(anchor - window))
        high = min(len(scores) - 1, math.ceil(anchor + window))
        path[i] = low
        gap = minimum if side else 0
        best = -np.inf
        best_position = previous_low
        candidate = previous_low
        max_value = -np.inf
        max_position = low
        for position in range(low, high + 1):
            while candidate <= min(position - gap, previous_high):
                value = previous[candidate - previous_low]
                if value >= best:
                    best = value
                    best_position = candidate
                candidate += 1
            value = scores[position, side] - penalty * abs(position - anchor)
            if i:
                value += best
            current[position - low] = value
            backtrack[i, position - low] = best_position
            if value > max_value:
                max_value = value
                max_position = position
        if max_value == -np.inf:
            return None
        previous, current = current, previous
        previous_low, previous_high = low, high
    position = max_position
    for i in range(count - 1, -1, -1):
        parent = backtrack[i, position - path[i]]
        path[i] = position
        position = parent
    return path.reshape(-1, 2)
