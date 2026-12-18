from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from io import BytesIO
from math import gcd
from typing import BinaryIO, TypeAlias, cast

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from scipy.signal import resample_poly

from ..core.file import File

AudioArray: TypeAlias = NDArray[np.floating] | NDArray[np.int16]


@dataclass(frozen=True, slots=True)
class PCM:
    samples: AudioArray
    sample_rate: int

    def __post_init__(self) -> None:
        rate = self.sample_rate
        if not isinstance(rate, (int, np.integer)) or isinstance(rate, bool) or rate <= 0:
            raise ValueError("sample_rate must be a positive integer")


AudioInput: TypeAlias = File | PCM


def audio_inputs(files: Sequence[File] | None, audios: Sequence[File | AudioArray] | None, sample_rate: int | None) -> Sequence[AudioInput]:
    if files is not None and audios is None:
        return files
    if audios is None or files is not None:
        raise ValueError("Pass exactly one of files or audios")

    inputs: list[AudioInput] = []
    for audio in audios:
        if isinstance(audio, np.ndarray):
            if sample_rate is None:
                raise ValueError("sample_rate is required for a NumPy array")
            inputs.append(PCM(audio, sample_rate))
        else:
            inputs.append(audio)
    return inputs


def read_audio(file: AudioInput, target_rate: int) -> NDArray[np.float32]:
    if isinstance(file, PCM):
        wave, rate = file.samples, file.sample_rate
        if wave.ndim not in (1, 2) or (wave.ndim == 2 and wave.shape[1] == 0):
            raise ValueError("Expected audio shaped (samples,) or (samples, channels)")
        if wave.dtype == np.int16:
            wave = wave.astype(np.float32) * np.float32(1 / 32768)
        elif np.issubdtype(wave.dtype, np.floating):
            wave = wave.astype(np.float32, copy=False)
        else:
            raise ValueError("Audio samples must be floating point or int16")
    else:
        source = file[1] if isinstance(file, tuple) else file
        if isinstance(source, bytes):
            source = BytesIO(source)
        wave, rate = sf.read(cast(str | BinaryIO, source), dtype="float32", always_2d=True)

    if wave.ndim == 2:
        wave = wave.mean(axis=1)
    if rate != target_rate and wave.size:
        factor = gcd(rate, target_rate)
        wave = resample_poly(wave, target_rate // factor, rate // factor)
    if len(wave) < 320 or not np.isfinite(wave).all():
        raise ValueError("Audio must contain at least 20 ms of finite samples")
    return np.ascontiguousarray(wave, dtype=np.float32)


def prefetch_audio(files: Sequence[AudioInput], target_rate: int) -> Iterator[NDArray[np.float32]]:
    workers = min(len(files), 4)
    if workers < 2:
        for file in files:
            yield read_audio(file, target_rate)
        return
    pending: deque[Future[NDArray[np.float32]]] = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for file in files:
            source = file[1] if isinstance(file, tuple) else file
            if not isinstance(source, (str, bytes, PCM)):
                # ---------------------------------------------------------
                # File handles have mutable seek positions and may appear
                # more than once in the request.
                # ---------------------------------------------------------
                while pending:
                    yield pending.popleft().result()
                yield read_audio(file, target_rate)
                continue
            pending.append(pool.submit(read_audio, file, target_rate))
            if len(pending) == workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()
