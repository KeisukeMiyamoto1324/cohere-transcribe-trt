import asyncio
from io import BytesIO
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf

import cohere
from cohere.audio.input import read_audio
from cohere.audio.transcriptions.types import AudioTranscriptionsCreateResponse
from cohere.core.client_wrapper import SyncClientWrapper


@pytest.mark.parametrize("client_type", [cohere.Client, cohere.ClientV2])
def test_local_create(client_type: type[cohere.Client]) -> None:
    client = client_type(api_key=None, client_name="local")
    api = client.audio.transcriptions
    options: cohere.RequestOptions = {
        "additional_body_parameters": {"transcript_mode": "clean"}
    }
    audio = BytesIO(b"audio")
    with patch.object(SyncClientWrapper, "transcribe", return_value=["hello"]) as mock:
        response = api.create(
            model="m", file=audio, language="en", temperature=0, request_options=options
        )
        mock.assert_called_once_with("m", "en", [audio], 0, options)
        assert isinstance(response, AudioTranscriptionsCreateResponse)
        raw = api.with_raw_response.create(model="m", file=b"audio", language="en")
        assert raw.data == response
        assert raw.response.json() == response.model_dump() == {"text": "hello"}
        raw.close()


@pytest.mark.parametrize("client_type", [cohere.AsyncClient, cohere.AsyncClientV2])
def test_async(client_type: type[cohere.AsyncClient]) -> None:
    api = client_type().audio.transcriptions
    with patch.object(SyncClientWrapper, "transcribe", side_effect=[["a", "b"], ["c"]]):
        batch = asyncio.run(
            api.create_batch(model="m", language="auto", files=[b"one", b"two"])
        )
        assert [x.text for x in batch] == ["a", "b"]
        single = asyncio.run(api.create(model="m", language="en", file=b"three"))
        assert single.text == "c"


def test_invalid_requests() -> None:
    api = cohere.Client().audio.transcriptions
    with pytest.raises(ValueError, match="Temperature"):
        api.create(model="m", language="en", file=b"", temperature=-0.2)
    with pytest.raises(ValueError, match="at least one"):
        api.create_batch(model="m", language="en", files=[])
    with pytest.raises(ValueError, match="Unsupported model"):
        api.create(model="other", language="en", file=b"")


def test_stereo_resampling() -> None:
    buffer = BytesIO()
    signal = np.sin(np.arange(800) * 0.01)
    sf.write(
        buffer, np.stack([signal, -signal], axis=1), 8000, format="WAV", subtype="FLOAT"
    )
    data = buffer.getvalue()
    for file in [data, BytesIO(data), ("a.wav", data, "audio/wav")]:
        wave = read_audio(file, 16000)
        np.testing.assert_allclose(wave, np.zeros(1600), atol=1e-6)
