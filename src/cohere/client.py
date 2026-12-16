from collections.abc import Sequence
from types import TracebackType
from typing import Self

from .audio.client import AudioClient
from .core.client_wrapper import SyncClientWrapper


class CohereTranscribe2Client:
    def __init__(self, *, devices: Sequence[int] | None = None) -> None:
        self._client_wrapper = SyncClientWrapper(devices)
        self._audio: AudioClient | None = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: type[BaseException] | None, exc_value: BaseException | None, traceback: TracebackType | None) -> None:
        self.close()

    def close(self) -> None:
        self._client_wrapper.close()

    @property
    def audio(self) -> AudioClient:
        if self._audio is None:
            self._audio = AudioClient(client_wrapper=self._client_wrapper)
        return self._audio
