from collections.abc import Sequence

from ... import core
from ...core.client_wrapper import AsyncClientWrapper, Language, SyncClientWrapper, TimestampResolution, TranscriptMode
from .raw_client import AsyncRawTranscriptionsClient, RawTranscriptionsClient
from .types import AudioTranscriptionsCreateResponse


class TranscriptionsClient:
    def __init__(self, *, client_wrapper: SyncClientWrapper) -> None:
        self._raw_client = RawTranscriptionsClient(client_wrapper=client_wrapper)

    @property
    def with_raw_response(self) -> RawTranscriptionsClient:
        return self._raw_client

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
    ) -> AudioTranscriptionsCreateResponse:
        response = self._raw_client.create(
            model=model, file=file, language=language, temperature=temperature, transcript_mode=transcript_mode, timestamp_resolution=timestamp_resolution, num_beams=num_beams
        )
        return response.data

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
        return self._raw_client.create_batch(
            model=model,
            files=files,
            language=language,
            temperature=temperature,
            transcript_mode=transcript_mode,
            timestamp_resolution=timestamp_resolution,
            num_beams=num_beams,
            batch_size=batch_size,
        )

    def align(
        self,
        *,
        model: str,
        file: core.File,
        language: Language = "auto",
        text: str,
        timestamp_resolution: TimestampResolution = 10,
    ) -> AudioTranscriptionsCreateResponse:
        response = self._raw_client.align(model=model, file=file, language=language, text=text, timestamp_resolution=timestamp_resolution)
        return response.data

    def align_batch(
        self,
        *,
        model: str,
        files: Sequence[core.File],
        language: Language | Sequence[Language] = "auto",
        texts: Sequence[str],
        timestamp_resolution: TimestampResolution = 10,
    ) -> list[AudioTranscriptionsCreateResponse]:
        return self._raw_client.align_batch(model=model, files=files, language=language, texts=texts, timestamp_resolution=timestamp_resolution)


class AsyncTranscriptionsClient:
    def __init__(self, *, client_wrapper: AsyncClientWrapper) -> None:
        self._raw_client = AsyncRawTranscriptionsClient(client_wrapper=client_wrapper)

    @property
    def with_raw_response(self) -> AsyncRawTranscriptionsClient:
        return self._raw_client

    async def create(
        self,
        *,
        model: str,
        file: core.File,
        language: Language = "auto",
        temperature: float | None = None,
        transcript_mode: TranscriptMode = "verbatim",
        timestamp_resolution: TimestampResolution | None = None,
        num_beams: int = 1,
    ) -> AudioTranscriptionsCreateResponse:
        response = await self._raw_client.create(
            model=model, file=file, language=language, temperature=temperature, transcript_mode=transcript_mode, timestamp_resolution=timestamp_resolution, num_beams=num_beams
        )
        return response.data

    async def create_batch(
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
        return await self._raw_client.create_batch(
            model=model,
            files=files,
            language=language,
            temperature=temperature,
            transcript_mode=transcript_mode,
            timestamp_resolution=timestamp_resolution,
            num_beams=num_beams,
            batch_size=batch_size,
        )

    async def align(
        self,
        *,
        model: str,
        file: core.File,
        language: Language = "auto",
        text: str,
        timestamp_resolution: TimestampResolution = 10,
    ) -> AudioTranscriptionsCreateResponse:
        response = await self._raw_client.align(model=model, file=file, language=language, text=text, timestamp_resolution=timestamp_resolution)
        return response.data

    async def align_batch(
        self,
        *,
        model: str,
        files: Sequence[core.File],
        language: Language | Sequence[Language] = "auto",
        texts: Sequence[str],
        timestamp_resolution: TimestampResolution = 10,
    ) -> list[AudioTranscriptionsCreateResponse]:
        return await self._raw_client.align_batch(model=model, files=files, language=language, texts=texts, timestamp_resolution=timestamp_resolution)
