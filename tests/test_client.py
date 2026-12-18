from io import BytesIO
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

import cohere
from cohere.audio.input import PCM, prefetch_audio, read_audio
from cohere.audio.transcriptions.types import AudioTranscriptionsCreateResponse
from cohere.audio.transcriptions.types.audio_transcriptions_create_response import WordTimestamp
from cohere.core.client_wrapper import SyncClientWrapper


def test_local_create() -> None:
    client = cohere.CohereTranscribe2Client()
    api = client.audio.transcriptions
    audio = BytesIO(b"audio")
    with patch.object(SyncClientWrapper, "transcribe", return_value=[AudioTranscriptionsCreateResponse(text="hello")]) as mock:
        response = api.create(model="m", file=audio, language="en", temperature=0, transcript_mode="clean", timestamp_resolution=80, num_beams=2)
        mock.assert_called_once_with(
            model="m", language="en", files=[audio], temperature=0, transcript_mode="clean", timestamp_resolution=80, num_beams=2, batch_size=None, token_logprobs=None
        )
        assert isinstance(response, AudioTranscriptionsCreateResponse)
        assert response.model_dump() == {"text": "hello"}


def test_create_batch() -> None:
    api = cohere.CohereTranscribe2Client().audio.transcriptions
    with patch.object(SyncClientWrapper, "transcribe", side_effect=[[AudioTranscriptionsCreateResponse(text=value) for value in row] for row in (["a", "b"], ["c"])]) as mock:
        batch = api.create_batch(model="m", language="auto", files=[b"one", b"two"], batch_size=32)
        mock.assert_called_once_with(
            model="m",
            language="auto",
            files=[b"one", b"two"],
            temperature=None,
            transcript_mode="verbatim",
            timestamp_resolution=None,
            num_beams=1,
            batch_size=32,
            token_logprobs=None,
        )
        assert [x.text for x in batch] == ["a", "b"]
        single = api.create(model="m", language="en", file=b"three")
        assert single.text == "c"


def test_invalid_requests() -> None:
    api = cohere.CohereTranscribe2Client().audio.transcriptions
    with pytest.raises(ValueError, match="Temperature"):
        api.create(model="m", language="en", file=b"", temperature=-0.2)
    with pytest.raises(ValueError, match="at least one"):
        api.create_batch(model="m", language="en", files=[])
    with pytest.raises(ValueError, match="Unsupported model"):
        api.create(model="other", language="en", file=b"")


def test_stereo_resampling() -> None:
    buffer = BytesIO()
    signal = np.sin(np.arange(800) * 0.01)
    sf.write(buffer, np.stack([signal, -signal], axis=1), 8000, format="WAV", subtype="FLOAT")
    data = buffer.getvalue()
    for file in [data, BytesIO(data), ("a.wav", data, "audio/wav")]:
        wave = read_audio(file, 16000)
        np.testing.assert_allclose(wave, np.zeros(1600), atol=1e-6)


def test_array_transcription_and_alignment_use_memory() -> None:
    api = cohere.CohereTranscribe2Client().audio.transcriptions
    waveform = (16000 * np.sin(np.arange(1200) * 0.1)).astype(np.int16)
    stereo = np.stack((waveform, waveform // 2), axis=1)
    buffer = BytesIO()
    sf.write(buffer, stereo, 24000, format="WAV", subtype="PCM_16")
    expected = read_audio(buffer.getvalue(), 16000)
    response = AudioTranscriptionsCreateResponse(text="hello")

    with (
        patch.object(SyncClientWrapper, "transcribe", return_value=[response]) as transcribe,
        patch.object(SyncClientWrapper, "align", return_value=[response]) as align,
        patch.object(sf, "read", side_effect=AssertionError("Unexpected file decoding")),
    ):
        assert api.create(model="m", audio=stereo, sample_rate=24000) is response
        assert api.align(model="m", audio=stereo, sample_rate=24000, text="hello") is response
        for call in (transcribe.call_args, align.call_args):
            (source,) = call.kwargs["files"]
            assert isinstance(source, PCM) and source.samples is stereo
            np.testing.assert_array_equal(read_audio(source, 16000), expected)


def test_audio_batches_mix_arrays_and_files_in_order() -> None:
    api = cohere.CohereTranscribe2Client().audio.transcriptions
    samples = np.full(800, 0.25, dtype=np.float32)
    buffer = BytesIO()
    sf.write(buffer, -samples, 16000, format="WAV", subtype="FLOAT")
    audios = [samples, buffer.getvalue()]
    responses = [AudioTranscriptionsCreateResponse(text=text) for text in ("first", "second")]
    with (
        patch.object(SyncClientWrapper, "transcribe", return_value=responses) as transcribe,
        patch.object(SyncClientWrapper, "align", return_value=responses) as align,
        patch.object(sf, "read", wraps=sf.read) as decode,
    ):
        assert api.create_batch(model="m", audios=audios, sample_rate=16000) == responses
        assert api.align_batch(model="m", audios=audios, sample_rate=16000, texts=["first", "second"]) == responses
        for call in (transcribe.call_args, align.call_args):
            first, second = prefetch_audio(call.kwargs["files"], 16000)
            assert first is samples
            np.testing.assert_array_equal(second, -samples)
        assert decode.call_count == 2


def test_audio_input_selection_is_validated() -> None:
    api = cohere.CohereTranscribe2Client().audio.transcriptions
    waveform = np.ones(800, dtype=np.float32)
    with pytest.raises(ValueError, match="sample_rate"):
        api.create(model="m", audio=waveform)
    with pytest.raises(ValueError, match="sample_rate"):
        api.align(model="m", audio=waveform, sample_rate=0, text="hello")
    with pytest.raises(ValueError, match="exactly one"):
        api.create(model="m", file="speech.wav", audio=waveform, sample_rate=16000)
    with pytest.raises(ValueError, match="exactly one"):
        api.align_batch(model="m", texts=["hello"])


def test_alignment_response() -> None:
    api = cohere.CohereTranscribe2Client().audio.transcriptions
    aligned = AudioTranscriptionsCreateResponse(text="a", chunks=[WordTimestamp(text="a", timestamp=(0.0, 0.08))])
    with patch.object(SyncClientWrapper, "align", return_value=[aligned]) as mock:
        response = api.align(model="m", language=None, file=b"audio", text="a", timestamp_resolution=80)
        mock.assert_called_once_with(model="m", language=None, files=[b"audio"], texts=["a"], timestamp_resolution=80)
        assert response.model_dump(mode="json")["chunks"] == [{"text": "a", "timestamp": [0.0, 0.08]}]


def test_language_count_and_beam_temperature() -> None:
    api = cohere.CohereTranscribe2Client().audio.transcriptions
    with pytest.raises(ValueError, match="one language"):
        api.create_batch(model="m", files=[b"one", b"two"], language=["en"])
    with pytest.raises(ValueError, match="positive integer"):
        api.create_batch(model="m", files=[b"audio"], batch_size=0)
    with pytest.raises(ValueError, match="cannot exceed batch_size"):
        api.create_batch(model="m", files=[b"audio"], batch_size=2, num_beams=3)
    with pytest.raises(ValueError, match="temperature=0"):
        api.create(model="m", file=b"audio", num_beams=2, temperature=0.5)


@pytest.mark.parametrize("devices", [[], [0, 0], [-1], [True]])
def test_invalid_cuda_device_selections(devices: list[int]) -> None:
    with pytest.raises(ValueError, match="devices"):
        cohere.CohereTranscribe2Client(devices=devices)


def test_closed_client_rejects_new_requests() -> None:
    with cohere.CohereTranscribe2Client(devices=[0, 1]) as client:
        api = client.audio.transcriptions
    client.close()
    with pytest.raises(RuntimeError, match="closed"):
        api.create(model="cohere-transcribe-2.0", file=b"audio")
