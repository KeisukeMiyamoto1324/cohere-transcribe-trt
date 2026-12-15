from collections import deque
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from io import BytesIO
from math import gcd
from typing import BinaryIO, cast

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from ..core import File


def read_audio(file: File, target_rate: int) -> np.ndarray:
    source = file[1] if isinstance(file, tuple) else file
    if isinstance(source, bytes):
        source = BytesIO(source)
    samples, rate = sf.read(cast(str | BinaryIO, source), dtype="float32", always_2d=True)
    wave = samples.mean(axis=1)
    if rate != target_rate:
        factor = gcd(rate, target_rate)
        wave = resample_poly(wave, target_rate // factor, rate // factor)
    if len(wave) < 320 or not np.isfinite(wave).all():
        raise ValueError("Audio must contain at least 20 ms of finite samples")
    return wave


def prefetch_audio(files: Sequence[File], target_rate: int) -> Iterator[np.ndarray]:
    workers = min(len(files), 4)
    if workers < 2:
        for file in files:
            yield read_audio(file, target_rate)
        return
    pending: deque[Future[np.ndarray]] = deque()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for file in files:
            source = file[1] if isinstance(file, tuple) else file
            if not isinstance(source, (str, bytes)):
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
