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
    samples, rate = sf.read(
        cast(str | BinaryIO, source), dtype="float32", always_2d=True
    )
    wave = samples.mean(axis=1)
    if rate != target_rate:
        factor = gcd(rate, target_rate)
        wave = resample_poly(wave, target_rate // factor, rate // factor)
    if len(wave) < 320 or not np.isfinite(wave).all():
        raise ValueError("Audio must contain at least 20 ms of finite samples")
    return wave
