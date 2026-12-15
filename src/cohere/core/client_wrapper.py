from collections.abc import Sequence
from threading import Lock
from typing import TYPE_CHECKING, Any, Literal

from .file import File

if TYPE_CHECKING:
    from ..audio.transcriptions.types import AudioTranscriptionsCreateResponse, TokenLogprobsOption
    from ..backend.features import CudaFeatures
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
    def __init__(self) -> None:
        self.lock = Lock()
        self.engine: Transcriber | None = None
        self.features: CudaFeatures | None = None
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
        token_logprobs: "TokenLogprobsOption | None" = None,
    ) -> list["AudioTranscriptionsCreateResponse"]:
        value = 0.0 if temperature is None else temperature
        if not 0 <= value <= 1:
            raise ValueError("Temperature must be between 0 and 1")
        if token_logprobs is not None:
            if token_logprobs != "full" and (type(token_logprobs) is not int or token_logprobs < 1):
                raise ValueError('token_logprobs must be a positive integer or "full"')
            if num_beams != 1 or value:
                raise ValueError("token_logprobs requires num_beams=1 and temperature=0")
        return self._infer(model, language, files, value, transcript_mode, timestamp_resolution, num_beams, None, batch_size, token_logprobs)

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
        token_logprobs: "TokenLogprobsOption | None" = None,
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
        from ..audio.transcriptions.types import AudioTranscriptionsCreateResponse, TokenLogprobs
        from ..backend.features import CudaFeatures
        from ..backend.models import model_name, processor, snapshot
        from ..backend.runtime import Transcriber
        from ..backend.token_scores import TokenScoreCollector

        with self.lock, torch.inference_mode():
            name = model_name(model)
            if self.engine is None or name != self.model:
                path = snapshot(model)
                self.engine = None
                proc = processor(path)
                engine = Transcriber(path)
                self.features = CudaFeatures(proc, batch_size=engine.batch_size)
                self.processor = proc
                self.engine = engine
                self.model = name
            if isinstance(token_logprobs, int) and token_logprobs > self.engine.vocab:
                raise ValueError(f"token_logprobs cannot exceed the vocabulary size ({self.engine.vocab})")
            collector = None if token_logprobs is None else TokenScoreCollector(token_logprobs)
            waves = [read_audio(file, self.processor.feature_extractor.sampling_rate) for file in files]
            assert self.features is not None
            inputs = self.features.prepare(waves, language=languages, transcript_mode=modes)
            chunks = inputs["audio_chunk_index"]
            ids, states = self.engine.run(
                inputs["input_features"],
                inputs["attention_mask"],
                inputs["decoder_input_ids"] if references is None else None,
                temperature,
                num_beams,
                timestamp_resolution,
                batch_size=batch_size,
                collector=collector,
            )
            ids_cpu = ids.cpu() if ids is not None else None
            texts = references if ids_cpu is None else self.processor.decode(ids_cpu, skip_special_tokens=True, audio_chunk_index=chunks)
            assert texts is not None
            distributions: list[TokenLogprobs | None] = [None] * len(texts)
            if collector is not None:
                grouped = [[] for _ in texts]
                for (sample, _), chunk in zip(chunks, collector.chunks, strict=True):
                    grouped[sample].append(chunk)
                revision = self.engine.path.name
                mode = "full" if token_logprobs == "full" else "top_k"
                distributions = [TokenLogprobs(mode, name, revision, revision, group) for group in grouped]
            if timestamp_resolution is None:
                return [AudioTranscriptionsCreateResponse(text=text, token_logprobs=scores) for text, scores in zip(texts, distributions, strict=True)]

            from ..backend.word_alignment import align_words

            alignment_languages = languages
            if ids_cpu is not None:
                texts_for_alignment = self.processor.decode(ids_cpu, skip_special_tokens=True)
                alignment_languages = [languages[sample] for sample, _ in chunks]
            else:
                texts_for_alignment = texts
            results = align_words(
                self.processor,
                self.engine,
                inputs,
                states,
                texts_for_alignment,
                alignment_languages,
                timestamp_resolution,
                reference=ids_cpu is None,
            )
            return [
                AudioTranscriptionsCreateResponse.model_validate({**result, "text": text, "token_logprobs": scores})
                for text, result, scores in zip(texts, results, distributions, strict=True)
            ]
