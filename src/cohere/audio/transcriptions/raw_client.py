from collections.abc import Sequence

import httpx

from ... import core
from ...core.client_wrapper import Language, SyncClientWrapper, TimestampResolution, TranscriptMode
from ...core.http_response import HttpResponse
from .types import AudioTranscriptionsCreateResponse


class RawTranscriptionsClient:
    def __init__(self, *, client_wrapper: SyncClientWrapper) -> None:
        self._client_wrapper = client_wrapper

    def create(
        self,
        *,
        model: str,
        file: core.File,
        language: Language = "auto",
        temperature: float | None = None,
        transcript_mode: TranscriptMode = "verbatim",
        timestamp_resolution: TimestampResolution | None = None,
        num_beams: int = 1,
    ) -> HttpResponse[AudioTranscriptionsCreateResponse]:
        results = self.create_batch(
            model=model,
            files=[file],
            language=language,
            temperature=temperature,
            transcript_mode=transcript_mode,
            timestamp_resolution=timestamp_resolution,
            num_beams=num_beams,
        )
        data = results[0]
        return HttpResponse(httpx.Response(200, json=data.model_dump(mode="json")), data)

    def create_batch(
        self,
        *,
        model: str,
        files: Sequence[core.File],
        language: Language | Sequence[Language] = "auto",
        temperature: float | None = None,
        transcript_mode: TranscriptMode | Sequence[TranscriptMode] = "verbatim",
        timestamp_resolution: TimestampResolution | None = None,
        num_beams: int = 1,
        batch_size: int | None = None,
    ) -> list[AudioTranscriptionsCreateResponse]:
        return self._client_wrapper.transcribe(model, language, files, temperature, transcript_mode, timestamp_resolution, num_beams, batch_size)

    def align(
        self,
        *,
        model: str,
        file: core.File,
        language: Language = "auto",
        text: str,
        timestamp_resolution: TimestampResolution = 10,
    ) -> HttpResponse[AudioTranscriptionsCreateResponse]:
        results = self.align_batch(model=model, files=[file], language=language, texts=[text], timestamp_resolution=timestamp_resolution)
        data = results[0]
        return HttpResponse(httpx.Response(200, json=data.model_dump(mode="json")), data)

    def align_batch(
        self,
        *,
        model: str,
        files: Sequence[core.File],
        language: Language | Sequence[Language] = "auto",
        texts: Sequence[str],
        timestamp_resolution: TimestampResolution = 10,
    ) -> list[AudioTranscriptionsCreateResponse]:
        return self._client_wrapper.align(model, language, files, texts, timestamp_resolution)
