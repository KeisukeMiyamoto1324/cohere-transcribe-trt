from io import BytesIO
from threading import Event
from unittest.mock import patch

import numpy as np
import pytest

from cohere.audio.input import prefetch_audio
from cohere.core import File


def test_prefetch_reads_concurrently_and_returns_in_order() -> None:
    second_started = Event()

    def read(file: File, rate: int) -> np.ndarray:
        assert rate == 16000
        if file == "first":
            assert second_started.wait(timeout=5)
            return np.array([1], dtype=np.float32)
        second_started.set()
        return np.array([2], dtype=np.float32)

    with patch("cohere.audio.input.read_audio", side_effect=read):
        assert [wave.item() for wave in prefetch_audio(["first", "second"], 16000)] == [1, 2]


def test_prefetch_serializes_file_handles_and_propagates_errors() -> None:
    handle = BytesIO(b"ab")

    def read(file: File, rate: int) -> np.ndarray:
        if file == "bad":
            raise ValueError("broken audio")
        assert file is handle
        return np.frombuffer(handle.read(1), dtype=np.uint8).astype(np.float32)

    with patch("cohere.audio.input.read_audio", side_effect=read):
        waves = prefetch_audio([handle, handle, "bad"], 16000)
        assert next(waves).item() == ord("a")
        assert next(waves).item() == ord("b")
        with pytest.raises(ValueError, match="broken audio"):
            next(waves)
