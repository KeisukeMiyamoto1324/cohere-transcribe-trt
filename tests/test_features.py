import numpy as np
import pytest
import torch

from cohere.backend.features import CudaFeatures
from cohere.backend.models import processor, snapshot


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="NVIDIA CUDA required")
@torch.inference_mode()
def test_gpu_features_match_cpu_masks_and_prompts_for_chunked_audio() -> None:
    proc = processor(snapshot("cohere-transcribe-2.0-nano"))
    proc.feature_extractor.dither = 0.0
    proc.feature_extractor.max_audio_clip_s = 0.2
    proc.feature_extractor.overlap_chunk_second = 0.0
    rng = np.random.default_rng(0)
    waves = [rng.standard_normal(length, dtype=np.float32) for length in (840, 4900)]
    languages = ["ja", None]
    modes = ["clean", "verbatim"]
    expected = proc.apply_transcription_request(waves, language=languages, transcript_mode=modes).to("cuda", dtype=torch.float16)
    actual = CudaFeatures(proc, batch_size=2).prepare(waves, languages, modes)

    assert actual["audio_chunk_index"] == expected["audio_chunk_index"] == [(0, None), (1, 0), (1, 1)]
    torch.testing.assert_close(actual["attention_mask"], expected["attention_mask"])
    torch.testing.assert_close(actual["decoder_input_ids"], expected["decoder_input_ids"])
    torch.testing.assert_close(actual["input_features"], expected["input_features"], rtol=0.003, atol=0.002)
