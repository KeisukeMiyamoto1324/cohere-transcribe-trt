import asyncio
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal

from .file import File

if TYPE_CHECKING:
    from ..audio.transcriptions.types import AudioTranscriptionsCreateResponse
    from ..backend.runtime import Transcriber

Language = str | None
TranscriptMode = Literal["verbatim", "clean"]
TimestampResolution = Literal[10, 80]


def normalize_languages(language: Language | Sequence[Language], count: int) -> list[Language]:
    languages = [language] * count if isinstance(language, str) or language is None else list(language)
    if len(languages) != count:
        raise ValueError("Provide one language per audio file")
    return [None if item == "auto" else item for item in languages]


class SyncClientWrapper:
    def __init__(self, executor: ThreadPoolExecutor) -> None:
        self.executor = executor
        self.lock = Lock()
        self.engine: Transcriber | None = None
        self.model = ""
        self.processor: Any = None

    def transcribe(
        self,
        model: str,
        language: Language | Sequence[Language],
        files: Sequence[File],
        temperature: float | None,
        transcript_mode: TranscriptMode | Sequence[TranscriptMode],
        timestamp_resolution: TimestampResolution | None,
        num_beams: int,
        batch_size: int | None = None,
    ) -> list["AudioTranscriptionsCreateResponse"]:
        value = 0.0 if temperature is None else temperature
        if not 0 <= value <= 1:
            raise ValueError("Temperature must be between 0 and 1")
        return self._infer(model, language, files, value, transcript_mode, timestamp_resolution, num_beams, None, batch_size)

    def align(
        self,
        model: str,
        language: Language | Sequence[Language],
        files: Sequence[File],
        texts: Sequence[str],
        timestamp_resolution: TimestampResolution,
    ) -> list["AudioTranscriptionsCreateResponse"]:
        if len(texts) != len(files):
            raise ValueError("Provide one reference text per audio file")
        if timestamp_resolution not in (10, 80):
            raise ValueError("timestamp_resolution must be 10 or 80 for alignment")
        return self._infer(model, language, files, 0.0, "verbatim", timestamp_resolution, 1, list(texts), None)

    def _infer(
        self,
        model: str,
        language: Language | Sequence[Language],
        files: Sequence[File],
        temperature: float,
        transcript_mode: TranscriptMode | Sequence[TranscriptMode],
        timestamp_resolution: TimestampResolution | None,
        num_beams: int,
        references: list[str] | None,
        batch_size: int | None,
    ) -> list["AudioTranscriptionsCreateResponse"]:
        if not files:
            raise ValueError("Provide at least one audio file")
        if timestamp_resolution not in (None, 10, 80):
            raise ValueError("timestamp_resolution must be 10, 80, or None")
        if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
            raise ValueError("batch_size must be a positive integer")
        if not isinstance(num_beams, int) or not 1 <= num_beams <= 16:
            raise ValueError("num_beams must be between 1 and 16")
        if batch_size is not None and num_beams > batch_size:
            raise ValueError("num_beams cannot exceed batch_size")
        if num_beams > 1 and temperature:
            raise ValueError("Beam search requires temperature=0")
        languages = normalize_languages(language, len(files))
        modes = transcript_mode if isinstance(transcript_mode, str) else list(transcript_mode)
        import torch

        from ..audio.input import read_audio
        from ..audio.transcriptions.types import AudioTranscriptionsCreateResponse
        from ..backend.models import processor, snapshot
        from ..backend.runtime import Transcriber

        with self.lock, torch.inference_mode():
            name = model.removeprefix("CohereLabs/")
            if self.engine is None or name != self.model:
                path = snapshot(model)
                self.engine = None
                self.processor = processor(path)
                self.engine = Transcriber(path)
                self.model = name
            waves = [read_audio(file, self.processor.feature_extractor.sampling_rate) for file in files]
            inputs = self.processor.apply_transcription_request(waves, language=languages, transcript_mode=modes).to("cuda", dtype=torch.float16)
            chunks = inputs["audio_chunk_index"]
            ids, logits = self.engine.run(
                inputs["input_features"],
                inputs["attention_mask"],
                inputs["decoder_input_ids"] if references is None else None,
                temperature,
                num_beams,
                timestamp_resolution,
                batch_size=batch_size,
            )
            texts = references if ids is None else self.processor.decode(ids.cpu(), skip_special_tokens=True, audio_chunk_index=chunks)
            if timestamp_resolution is None:
                return [AudioTranscriptionsCreateResponse(text=text) for text in texts]

            from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2AlignmentLogits

            alignment_languages = languages
            if ids is not None:
                texts_for_alignment = self.processor.decode(ids.cpu(), skip_special_tokens=True)
                alignment_languages = [languages[sample] for sample, _ in chunks]
            else:
                texts_for_alignment = texts
            results = self.processor.align_word_timestamps(
                texts_for_alignment,
                CohereAsrV2AlignmentLogits(**logits),
                inputs["attention_mask"].cpu(),
                language=alignment_languages,
                audio_chunk_index=chunks,
            )
            return [AudioTranscriptionsCreateResponse.model_validate({**result, "text": text}) for text, result in zip(texts, results, strict=True)]


class AsyncClientWrapper(SyncClientWrapper):
    async def transcribe_async(
        self,
        model: str,
        language: Language | Sequence[Language],
        files: Sequence[File],
        temperature: float | None,
        transcript_mode: TranscriptMode | Sequence[TranscriptMode],
        timestamp_resolution: TimestampResolution | None,
        num_beams: int,
        batch_size: int | None = None,
    ) -> list["AudioTranscriptionsCreateResponse"]:
        return await asyncio.get_running_loop().run_in_executor(
            self.executor, self.transcribe, model, language, files, temperature, transcript_mode, timestamp_resolution, num_beams, batch_size
        )

    async def align_async(
        self, model: str, language: Language | Sequence[Language], files: Sequence[File], texts: Sequence[str], timestamp_resolution: TimestampResolution
    ) -> list["AudioTranscriptionsCreateResponse"]:
        return await asyncio.get_running_loop().run_in_executor(self.executor, self.align, model, language, files, texts, timestamp_resolution)
