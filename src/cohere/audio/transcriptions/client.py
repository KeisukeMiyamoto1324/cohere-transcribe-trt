from collections.abc import Sequence

from ... import core
from ...core.client_wrapper import Language, SyncClientWrapper, TimestampResolution, TranscriptMode
from ..input import AudioArray, audio_inputs
from .types import AudioTranscriptionsCreateResponse, TokenLogprobsOption


class TranscriptionsClient:
    def __init__(self, *, client_wrapper: SyncClientWrapper) -> None:
        self._client_wrapper = client_wrapper

    def create(
        self,
        *,
        model: str,
        file: core.File | None = None,
        audio: AudioArray | None = None,
        sample_rate: int | None = None,
        language: Language = "auto",
        temperature: float | None = None,
        transcript_mode: TranscriptMode = "verbatim",
        timestamp_resolution: TimestampResolution | None = None,
        num_beams: int = 1,
        token_logprobs: TokenLogprobsOption | None = None,
    ) -> AudioTranscriptionsCreateResponse:
        return self.create_batch(
            model=model,
            files=[file] if file is not None else None,
            audios=[audio] if audio is not None else None,
            sample_rate=sample_rate,
            language=language,
            temperature=temperature,
            transcript_mode=transcript_mode,
            timestamp_resolution=timestamp_resolution,
            num_beams=num_beams,
            token_logprobs=token_logprobs,
        )[0]

    def create_batch(
        self,
        *,
        model: str,
        files: Sequence[core.File] | None = None,
        audios: Sequence[core.File | AudioArray] | None = None,
        sample_rate: int | None = None,
        language: Language | Sequence[Language] = "auto",
        temperature: float | None = None,
        transcript_mode: TranscriptMode | Sequence[TranscriptMode] = "verbatim",
        timestamp_resolution: TimestampResolution | None = None,
        num_beams: int = 1,
        batch_size: int | None = None,
        token_logprobs: TokenLogprobsOption | None = None,
    ) -> list[AudioTranscriptionsCreateResponse]:
        return self._client_wrapper.transcribe(
            model=model,
            files=audio_inputs(files, audios, sample_rate),
            language=language,
            temperature=temperature,
            transcript_mode=transcript_mode,
            timestamp_resolution=timestamp_resolution,
            num_beams=num_beams,
            batch_size=batch_size,
            token_logprobs=token_logprobs,
        )

    def align(
        self,
        *,
        model: str,
        file: core.File | None = None,
        audio: AudioArray | None = None,
        sample_rate: int | None = None,
        language: Language = "auto",
        text: str,
        timestamp_resolution: TimestampResolution = 10,
    ) -> AudioTranscriptionsCreateResponse:
        return self.align_batch(
            model=model,
            files=[file] if file is not None else None,
            audios=[audio] if audio is not None else None,
            sample_rate=sample_rate,
            language=language,
            texts=[text],
            timestamp_resolution=timestamp_resolution,
        )[0]

    def align_batch(
        self,
        *,
        model: str,
        files: Sequence[core.File] | None = None,
        audios: Sequence[core.File | AudioArray] | None = None,
        sample_rate: int | None = None,
        language: Language | Sequence[Language] = "auto",
        texts: Sequence[str],
        timestamp_resolution: TimestampResolution = 10,
    ) -> list[AudioTranscriptionsCreateResponse]:
        return self._client_wrapper.align(
            model=model, files=audio_inputs(files, audios, sample_rate), language=language, texts=texts, timestamp_resolution=timestamp_resolution
        )
