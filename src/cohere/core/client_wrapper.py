import json
from collections.abc import Sequence
from contextlib import ExitStack, closing
from functools import partial
from pathlib import Path
from threading import Lock
from typing import Literal

import torch

from ..audio.input import AudioInput, prefetch_audio
from ..audio.transcriptions.types import AudioTranscriptionsCreateResponse, TokenLogprobsOption
from ..backend.batching import BatchOptions, RunBatches, infer_batches, run_local_batches
from ..backend.features import AudioFeatures, CudaFeatures
from ..backend.models import NVFP4_REVISIONS, model_name, processor, snapshot
from ..backend.network import DEFAULT_BATCH_SIZE
from ..backend.parallel import DevicePool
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
    def __init__(self, devices: Sequence[int] | None = None) -> None:
        self.devices = None if devices is None else tuple(devices)
        if self.devices is not None:
            if not self.devices or any(type(device) is not int or device < 0 for device in self.devices):
                raise ValueError("devices must contain non-negative CUDA device indices")
            if len(set(self.devices)) != len(self.devices):
                raise ValueError("devices must contain unique CUDA device indices")
        self.lock = Lock()
        self.closed = False
        self.device: int | None = None
        self.pool: DevicePool | None = None
        self.engine: Transcriber | None = None
        self.features: CudaFeatures | None = None
        self.audio_features: AudioFeatures | None = None
        self.path: Path | None = None
        self.model = ""
        self.pad = 0
        self.vocab = 0

    def close(self) -> None:
        with self.lock:
            self.closed = True
            if self.pool is not None:
                self.pool.close()
                self.pool = None
            if self.engine is not None:
                with torch.cuda.device(self.engine.device):
                    self.engine = None
                    self.features = None
            self.audio_features = None

    def _select_devices(self, resources: ExitStack) -> None:
        if self.devices is not None and len(self.devices) > 1:
            if self.pool is None:
                self.pool = DevicePool(self.devices, partial(Transcriber))
            return
        if self.device is None:
            self.device = torch.cuda.current_device() if self.devices is None else self.devices[0]
        resources.enter_context(torch.cuda.device(self.device))

    def _load_model(self, name: str) -> None:
        if name == self.model and self.path is not None:
            return
        path = snapshot(name)
        proc = processor(path)
        config = json.loads((path / "config.json").read_text())
        if self.pool is None:
            self.engine = None
            self.features = None
            self.path = None
            engine = Transcriber(path)
            self.features = CudaFeatures(proc, engine.batch_size)
            self.engine = engine
            self.audio_features = self.features
        else:
            self.audio_features = AudioFeatures(proc)
        self.pad = config["pad_token_id"]
        self.vocab = config["decoder_config"]["vocab_size"]
        self.path = path
        self.model = name

    def transcribe(
        self,
        model: str,
        language: Language | Sequence[Language],
        files: Sequence[AudioInput],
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
        files: Sequence[AudioInput],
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
        files: Sequence[AudioInput],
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
        with self.lock, torch.inference_mode(), ExitStack() as resources:
            if self.closed:
                raise RuntimeError("The client is closed")
            name = model_name(model)
            if self.path is None or name != self.model:
                if not torch.cuda.is_available() or torch.version.cuda is None:
                    raise RuntimeError("An NVIDIA CUDA device is required")
                if self.devices is not None:
                    if max(self.devices) >= torch.cuda.device_count():
                        raise ValueError("devices contains an unavailable CUDA device index")
                    if name in NVFP4_REVISIONS and any(torch.cuda.get_device_capability(device)[0] < 10 for device in self.devices):
                        raise RuntimeError("NVFP4 requires an NVIDIA Blackwell or newer GPU on every selected device")
            self._select_devices(resources)
            self._load_model(name)
            if isinstance(token_logprobs, int) and token_logprobs > self.vocab:
                raise ValueError(f"token_logprobs cannot exceed the vocabulary size ({self.vocab})")
            assert self.audio_features is not None and self.path is not None
            run: RunBatches
            if self.pool is None:
                assert self.engine is not None and self.features is not None
                run = partial(run_local_batches, self.features, self.engine)
            else:
                run = partial(self.pool.run_batches, self.path)
            options = BatchOptions(DEFAULT_BATCH_SIZE if batch_size is None else batch_size, temperature, num_beams, timestamp_resolution, token_logprobs)
            with closing(prefetch_audio(files, self.audio_features.extractor.sampling_rate)) as waves:
                return infer_batches(self.audio_features, run, waves, languages, modes, name, self.path.name, self.pad, options, references, decode_early=self.pool is not None)
