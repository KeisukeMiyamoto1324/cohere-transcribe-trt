import gc
import socket
from pathlib import Path
from typing import Any

import pytest
import torch
from huggingface_hub import constants, hf_hub_download
from rapidfuzz.distance import Levenshtein
from transformers import AutoModelForSpeechSeq2Seq

import cohere
from benchmarks.fleurs import normalize
from cohere.audio.input import read_audio
from cohere.backend.engine import cached_plan
from cohere.backend.models import REVISIONS, hub_token, processor, snapshot

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="NVIDIA CUDA required"),
]


def prohibit_network(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("Unexpected network access")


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
    inputs = proc.apply_transcription_request(waves, language="en").to(
        "cuda", dtype=torch.float16
    )
    baseline = (
        AutoModelForSpeechSeq2Seq.from_pretrained(
            str(path), dtype=torch.float16, local_files_only=True
        )
        .eval()
        .to("cuda")
    )
    expected = proc.decode(
        baseline.generate(**inputs).cpu(),
        skip_special_tokens=True,
        audio_chunk_index=inputs["audio_chunk_index"],
    )
    del baseline
    gc.collect()
    torch.cuda.empty_cache()
    api = cohere.ClientV2().audio.transcriptions
    batch = api.create_batch(model=model, language="en", files=audio, temperature=0)
    for response, reference in zip(batch, expected, strict=True):
        assert reference and response.text
        assert (
            Levenshtein.normalized_distance(
                normalize(response.text), normalize(reference)
            )
            < 0.05
        )
    del api
    gc.collect()
    torch.cuda.empty_cache()
    plans = [cached_plan(path, kind) for kind in ("encoder", "decoder")]
    mtimes = [p.stat().st_mtime_ns for p in plans]
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    monkeypatch.setattr(socket.socket, "connect", prohibit_network)
    single = cohere.Client().audio.transcriptions.create(
        model=model, language="en", file=audio[0]
    )
    assert (
        Levenshtein.normalized_distance(normalize(single.text), normalize(expected[0]))
        < 0.05
    )
    assert [p.stat().st_mtime_ns for p in plans] == mtimes


@torch.inference_mode()
def test_chunked_audio_and_large_batch() -> None:
    from io import BytesIO

    import numpy as np
    import soundfile as sf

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
    api = cohere.Client().audio.transcriptions
    results = api.create_batch(
        model=model,
        language="auto",
        files=[data] * 16 + [audio.getvalue()],
        request_options={"additional_body_parameters": {"transcript_mode": "clean"}},
    )
    assert len(results) == 17
    assert results[0].text and results[0].text == results[15].text
    assert len(results[16].text) > len(results[0].text)
