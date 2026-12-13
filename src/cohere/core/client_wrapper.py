from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from typing import TYPE_CHECKING, Any

from .file import File
from .request_options import RequestOptions

if TYPE_CHECKING:
    from ..backend.runtime import Transcriber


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
        language: str,
        files: Sequence[File],
        temperature: float | None,
        options: RequestOptions | None,
    ) -> list[str]:
        if not files:
            raise ValueError("Provide at least one audio file")
        value = 0.0 if temperature is None or temperature is ... else temperature
        if not 0 <= value <= 1:
            raise ValueError("Temperature must be between 0 and 1")
        params = options.get("additional_body_parameters", {}) if options else {}
        if params.keys() - {"transcript_mode"}:
            raise ValueError(
                "Only transcript_mode is supported in additional_body_parameters"
            )
        import torch

        from ..audio.input import read_audio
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
            waves = [
                read_audio(file, self.processor.feature_extractor.sampling_rate)
                for file in files
            ]
            inputs = self.processor.apply_transcription_request(
                waves, language=None if language == "auto" else language, **params
            ).to("cuda", dtype=torch.float16)
            ids = self.engine.generate(**inputs, temperature=value)
            return self.processor.decode(
                ids.cpu(),
                skip_special_tokens=True,
                audio_chunk_index=inputs["audio_chunk_index"],
            )


class AsyncClientWrapper(SyncClientWrapper):
    async def transcribe_async(
        self,
        model: str,
        language: str,
        files: Sequence[File],
        temperature: float | None,
        options: RequestOptions | None,
    ) -> list[str]:
        import asyncio

        return await asyncio.get_running_loop().run_in_executor(
            self.executor, self.transcribe, model, language, files, temperature, options
        )
