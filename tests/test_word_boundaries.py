import numpy as np
import pytest
from transformers.models.cohere_asr_v2.processing_cohere_asr_v2 import _place_word_boundaries

from cohere.backend.word_boundaries import place_boundaries


@pytest.mark.parametrize("flat_scores", [False, True])
def test_compiled_boundaries_match_reference(flat_scores: bool) -> None:
    generator = np.random.default_rng(42)
    scores = np.zeros((160, 2)) if flat_scores else generator.standard_normal((160, 2))
    for gap in (2, 6, 12, 20):
        anchors = [(i, i + 5) for i in range(1, 148, gap)]
        expected = _place_word_boundaries(scores[:, 0], scores[:, 1], anchors, 16.5, 0.05, 6)
        result = place_boundaries(scores, np.asarray(anchors), 16.5, 0.05, 6)
        if expected is None:
            assert result is None
        else:
            np.testing.assert_array_equal(result, expected)
