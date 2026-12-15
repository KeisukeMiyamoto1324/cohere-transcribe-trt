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


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="NVIDIA CUDA required")
def test_chunk_windows_restore_exact_sample_ranges() -> None:
    proc = processor(snapshot("cohere-transcribe-2.0-nano"))
    proc.feature_extractor.max_audio_clip_s = 0.203
    proc.feature_extractor.overlap_chunk_second = 0.061
    waves = [np.linspace(-1, 1, size, dtype=np.float32) for size in (18700, 740, 4000)]
    features = CudaFeatures(proc, batch_size=2)
    batches = list(features.batches(waves, 2))
    assert len(batches) > 2 and all(0 < len(batch) <= 2 for batch in batches)
    chunks = [chunk for batch in batches for chunk in batch]
    assert [(c.owner, c.start_sample) for c in chunks] != sorted((c.owner, c.start_sample) for c in chunks)
    for owner, wave in enumerate(waves):
        rows = sorted((chunk for chunk in chunks if chunk.owner == owner), key=lambda chunk: chunk.start_sample)
        reference = proc.feature_extractor._split_audio_chunks_energy(torch.from_numpy(wave))
        cursor = 0
        for row, expected in zip(rows, reference, strict=True):
            assert cursor == row.start_sample
            np.testing.assert_array_equal(row.waveform, expected.numpy())
            cursor += len(row.waveform)
        assert cursor == len(wave)
