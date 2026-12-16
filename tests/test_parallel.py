from collections.abc import Iterator

import numpy as np

from cohere.backend.features import AudioChunk
from cohere.backend.parallel import prioritize_batches


def test_priority_uses_bounded_lookahead_and_keeps_batches_intact() -> None:
    sizes = [(2, 2), (4, 4), (7,), (20,), (5, 5)]
    original = [[AudioChunk(owner, index, 0, np.zeros(size, dtype=np.float32)) for index, size in enumerate(lengths)] for owner, lengths in enumerate(sizes)]
    consumed = []

    def batches() -> Iterator[list[AudioChunk]]:
        for owner, batch in enumerate(original):
            consumed.append(owner)
            yield batch

    ranked = prioritize_batches(batches(), lookahead=2)
    assert next(ranked) is original[2]
    assert consumed == [0, 1, 2]
    assert all(batch is original[index] for batch, index in zip(ranked, (3, 4, 1, 0), strict=True))
