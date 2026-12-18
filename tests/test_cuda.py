import gc
import socket
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
import torch
from huggingface_hub import constants, hf_hub_download
from rapidfuzz.distance import Levenshtein
from transformers import AutoModelForSpeechSeq2Seq

import cohere
from benchmarks.fleurs import normalize
from cohere.audio.input import read_audio
from cohere.audio.transcriptions.types import FullTokenLogprobsChunk, TopTokenLogprobsChunk
from cohere.backend.engine import cached_plan
from cohere.backend.features import CudaFeatures
from cohere.backend.models import NVFP4_REVISIONS, REVISIONS, hub_token, processor, snapshot
from cohere.backend.runtime import Transcriber

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="NVIDIA CUDA required"),
]


def prohibit_network(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("Unexpected network access")


@pytest.mark.parametrize("model", NVFP4_REVISIONS)
@torch.inference_mode()
def test_nvfp4_transcription(model: str) -> None:
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("NVFP4 requires NVIDIA Blackwell")
    base = model.removesuffix("-NVFP4")
    fixture = hf_hub_download(
        "CohereLabs/" + base,
        "tests/audio/en_us-1671__row_000110.wav",
        revision=REVISIONS[base],
        token=hub_token(),
    )
    audio = Path(fixture).read_bytes()
    api = cohere.CohereTranscribe2Client().audio.transcriptions
    expected = api.create(model=base, language="en", file=audio)
    result = api.create(model=model, language="en", file=audio, timestamp_resolution=80)
    assert normalize(expected.text) and normalize(result.text)
    assert Levenshtein.normalized_distance(normalize(result.text), normalize(expected.text)) < 0.05
    assert result.chunks and result.alignment_error is None


@pytest.mark.parametrize("model", REVISIONS)
@torch.inference_mode()
def test_transcription(model: str, monkeypatch: pytest.MonkeyPatch) -> None:
    path = snapshot(model)
    audio = [
        Path(
            hf_hub_download(
                "CohereLabs/" + model,
                "tests/audio/" + name,
                revision=REVISIONS[model],
                token=hub_token(),
            )
        ).read_bytes()
        for name in ("en_us-1671__row_000110.wav", "en_us-1852__row_000300.wav")
    ]
    proc = processor(path)
    waves = [read_audio(data, 16000) for data in audio]
    assert len(waves[0]) != len(waves[1])
    inputs = proc.apply_transcription_request(waves, language="en").to("cuda", dtype=torch.float16)
    baseline = AutoModelForSpeechSeq2Seq.from_pretrained(str(path), dtype=torch.float16, local_files_only=True).eval().to("cuda")
    expected = proc.decode(
        baseline.generate(**inputs).cpu(),
        skip_special_tokens=True,
        audio_chunk_index=inputs["audio_chunk_index"],
    )
    beam_ids = baseline.generate(**inputs, num_beams=3)
    beam_texts = proc.decode(beam_ids.cpu(), skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])
    timestamp_output = baseline.generate(**inputs, return_alignment_logits=True)
    expected_timestamps = proc.align_word_timestamps(
        expected, timestamp_output.alignment_logits, inputs["attention_mask"], language="en", audio_chunk_index=inputs["audio_chunk_index"]
    )
    del timestamp_output, beam_ids
    del baseline
    gc.collect()
    torch.cuda.empty_cache()
    client = cohere.CohereTranscribe2Client()
    api = client.audio.transcriptions
    batch = api.create_batch(model=model, language="en", files=audio, temperature=0)
    for response, reference in zip(batch, expected, strict=True):
        assert reference and response.text
        assert Levenshtein.normalized_distance(normalize(response.text), normalize(reference)) < 0.05
    mixed = api.create_batch(model=model, language="en", audios=[waves[0], audio[1]], sample_rate=16000, temperature=0)
    assert [response.text for response in mixed] == [response.text for response in batch]
    engine = client._client_wrapper.engine
    assert engine is not None and engine.alignment is None
    encoder = engine.encoder
    timed = api.create_batch(model=model, files=audio, language=["en", "en"], timestamp_resolution=10)
    assert engine.encoder is encoder
    alignment = engine.alignment
    assert alignment is not None
    for response, reference in zip(timed, expected_timestamps, strict=True):
        assert response.chunks and response.alignment_error is None
        first = response.chunks[0]
        assert first.text == reference["chunks"][0]["text"]
        assert first.timestamp == pytest.approx(reference["chunks"][0]["timestamp"], abs=0.08)
    coarse = api.align_batch(model=model, audios=waves, sample_rate=16000, texts=expected, language=["en", "en"], timestamp_resolution=80)
    assert all(result.chunks and result.alignment_error is None for result in coarse)
    beam_batch = api.create_batch(model=model, files=audio, language=["en", "en"], num_beams=3)
    for response, reference in zip(beam_batch, beam_texts, strict=True):
        assert Levenshtein.normalized_distance(normalize(response.text), normalize(reference)) < 0.05
    assert engine.encoder is encoder and engine.alignment is alignment
    del api, client, engine, encoder, alignment
    gc.collect()
    torch.cuda.empty_cache()
    plans = [cached_plan(path, kind) for kind in ("encoder", "decoder")]
    mtimes = [p.stat().st_mtime_ns for p in plans]
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(socket.socket, "connect", prohibit_network)
    single = cohere.CohereTranscribe2Client().audio.transcriptions.create(model=model, language="en", file=audio[0])
    assert Levenshtein.normalized_distance(normalize(single.text), normalize(expected[0])) < 0.05
    assert [p.stat().st_mtime_ns for p in plans] == mtimes


@torch.inference_mode()
def test_chunked_audio_and_large_batch() -> None:
    model = "cohere-transcribe-2.0-nano"
    snapshot(model)
    data = Path(
        hf_hub_download(
            "CohereLabs/" + model,
            "tests/audio/en_us-1671__row_000110.wav",
            revision=REVISIONS[model],
            token=hub_token(),
        )
    ).read_bytes()
    wave = read_audio(data, 16000)
    repeated = np.tile(wave, 1 + 35 * 16000 // len(wave))
    audio = BytesIO()
    sf.write(audio, repeated, 16000, format="WAV")
    client = cohere.CohereTranscribe2Client()
    api = client.audio.transcriptions
    with patch.object(Transcriber, "decode", autospec=True, side_effect=Transcriber.decode) as decode:
        results = api.create_batch(
            model=model,
            language="auto",
            files=[data] * 32 + [audio.getvalue()],
            transcript_mode="clean",
            batch_size=32,
        )
        assert [call.args[2].shape[0] for call in decode.call_args_list] == [32, 2]
        engine = client._client_wrapper.engine
        assert engine is not None
        encoder = engine.encoder
        decode.reset_mock()
        smaller = api.create_batch(model=model, files=[data] * 3, batch_size=2)
        assert [call.args[2].shape[0] for call in decode.call_args_list] == [2, 1]
        assert engine.encoder is encoder
        assert all(result.text for result in smaller)
    assert len(results) == 33
    assert results[0].text and results[0].text == results[31].text
    assert len(results[32].text) > len(results[0].text)


@torch.inference_mode()
def test_teacher_logprobs_match_full_vocabulary() -> None:
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("NVFP4 requires NVIDIA Blackwell")

    base = "cohere-transcribe-2.0-nano"
    model = base + "-NVFP4"
    audio = [
        Path(hf_hub_download("CohereLabs/" + base, "tests/audio/" + name, revision=REVISIONS[base], token=hub_token())).read_bytes()
        for name in ("en_us-1671__row_000110.wav", "en_us-1852__row_000300.wav")
    ]
    api = cohere.CohereTranscribe2Client().audio.transcriptions
    plain = api.create_batch(model=model, files=audio, language="en")
    top = api.create_batch(model=model, files=audio, language="en", token_logprobs=16, timestamp_resolution=80)
    full = api.create_batch(model=model, files=audio, language="en", token_logprobs="full")
    for a, b, c in zip(plain, top, full, strict=True):
        assert a.text == b.text == c.text and b.chunks
        assert a.token_logprobs is None and b.token_logprobs is not None and c.token_logprobs is not None
        assert b.token_logprobs.model_revision == NVFP4_REVISIONS[model]
        assert b.token_logprobs.mode == "top_k" and c.token_logprobs.mode == "full"
        sparse, dense = b.token_logprobs.chunks[0], c.token_logprobs.chunks[0]
        assert isinstance(sparse, TopTokenLogprobsChunk) and isinstance(dense, FullTokenLogprobsChunk)
        assert sparse.token_ids.device.type == "cpu" and sparse.token_ids.dtype == torch.int32
        assert dense.logprobs.dtype == torch.float32
        torch.testing.assert_close(sparse.prompt_token_ids, dense.prompt_token_ids)
        torch.testing.assert_close(sparse.token_ids, dense.token_ids)
        torch.testing.assert_close(dense.logprobs.gather(1, dense.token_ids[:, None].long()).flatten(), sparse.token_logprobs)
        torch.testing.assert_close(dense.logprobs.gather(1, sparse.top_token_ids.long()), sparse.top_logprobs)
        torch.testing.assert_close(sparse.top_logprobs.exp().sum(1) + sparse.tail_probability, torch.ones(len(sparse.token_ids)))
        torch.testing.assert_close(dense.logprobs.logsumexp(1), torch.zeros(len(dense.token_ids)), atol=1e-6, rtol=0)


@torch.inference_mode()
def test_long_audio_batches_keep_timestamps_and_teacher_tokens() -> None:
    model = "cohere-transcribe-2.0-nano"
    fixture = hf_hub_download("CohereLabs/" + model, "tests/audio/en_us-1671__row_000110.wav", revision=REVISIONS[model], token=hub_token())
    wave = read_audio(Path(fixture).read_bytes(), 16000)
    long_wave = np.tile(np.concatenate([wave, np.zeros(367, dtype=np.float32)]), 7)
    buffer = BytesIO()
    sf.write(buffer, long_wave, 16000, format="WAV", subtype="FLOAT")
    client = cohere.CohereTranscribe2Client()
    api = client.audio.transcriptions
    api.create(model=model, file=Path(fixture).read_bytes())
    features = client._client_wrapper.features
    assert features is not None
    features.extractor.max_audio_clip_s = len(wave) / 16000 + 0.23
    features.extractor.overlap_chunk_second = 0.17
    chunks = list(features.split([long_wave, wave]))
    with patch.object(CudaFeatures, "prepare_chunks", autospec=True, side_effect=CudaFeatures.prepare_chunks) as prepare:
        long, short = api.create_batch(
            model=model, files=[buffer.getvalue(), Path(fixture).read_bytes()], language="en", batch_size=2, timestamp_resolution=10, token_logprobs=8
        )
    assert len(prepare.call_args_list) > 2
    assert all(len(call.args[1]) <= 2 for call in prepare.call_args_list)
    assert long.token_logprobs is not None and short.token_logprobs is not None
    long_chunks = [chunk for chunk in chunks if chunk.owner == 0]
    assert len(long.token_logprobs.chunks) == len(long_chunks) > 4
    assert len(short.token_logprobs.chunks) == 1
    proc = features.processor
    decoded = [proc.decode(row.token_ids, skip_special_tokens=True) for row in long.token_logprobs.chunks]
    assert long.text == " ".join(text for text in decoded if text)
    assert long.chunks and short.chunks and long.alignment_error is None
    stamps = [chunk.timestamp for chunk in long.chunks]
    assert stamps == sorted(stamps)
    assert stamps[-1][1] > long_chunks[-1].start_sample / 16000
    assert stamps[-1][1] <= len(long_wave) / 16000 + 0.01
    forced = api.align(model=model, file=buffer.getvalue(), language="en", text=long.text, timestamp_resolution=80)
    assert forced.text == long.text and forced.chunks and forced.alignment_error is None
    assert forced.chunks[-1].timestamp[1] > long_chunks[-1].start_sample / 16000


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="Two NVIDIA CUDA devices required")
def test_multi_gpu_results_keep_file_order_and_token_scores() -> None:
    model = "cohere-transcribe-2.0-nano"
    audio = [
        Path(
            hf_hub_download(
                "CohereLabs/" + model,
                "tests/audio/" + name,
                revision=REVISIONS[model],
                token=hub_token(),
            )
        ).read_bytes()
        for name in ("en_us-1671__row_000110.wav", "en_us-1852__row_000300.wav")
    ]
    files = [audio[1], audio[0], audio[1]]
    current_device = torch.cuda.current_device()
    with cohere.CohereTranscribe2Client(devices=[1]) as single:
        expected = single.audio.transcriptions.create_batch(model=model, files=files, language="en", batch_size=1)
        engine = single._client_wrapper.engine
        assert engine is not None and engine.device == torch.device("cuda:1")
        assert torch.cuda.current_device() == current_device
        del engine
        features = single._client_wrapper.features
        assert features is not None
        wave = read_audio(audio[0], 16000)
        clip_samples = round(features.extractor.max_audio_clip_s * 16000)
        long_wave = np.tile(wave, 2 + 2 * clip_samples // len(wave))
        buffer = BytesIO()
        sf.write(buffer, long_wave, 16000, format="WAV", subtype="FLOAT")
        mixed_files = [audio[0], buffer.getvalue(), audio[1]]
        mixed_expected = single.audio.transcriptions.create_batch(model=model, files=mixed_files, language="en", batch_size=1)
        assert len(mixed_expected[1].text) > len(mixed_expected[0].text)
    with cohere.CohereTranscribe2Client(devices=[1, 0]) as multi:
        api = multi.audio.transcriptions
        actual = api.create_batch(model=model, files=files, language="en", batch_size=1, timestamp_resolution=80, token_logprobs=8)
        aligned = api.align_batch(model=model, files=files, language="en", texts=[result.text for result in expected], timestamp_resolution=80)
        mixed = api.create_batch(model=model, files=mixed_files, language="en", batch_size=1)
    assert expected[0].text != expected[1].text
    assert [result.text for result in actual] == [result.text for result in expected]
    assert [result.text for result in mixed] == [result.text for result in mixed_expected]
    for result, forced in zip(actual, aligned, strict=True):
        assert result.chunks and forced.chunks and result.alignment_error is None and forced.alignment_error is None
        assert result.token_logprobs is not None
        assert result.token_logprobs.chunks[0].token_ids.device.type == "cpu"
