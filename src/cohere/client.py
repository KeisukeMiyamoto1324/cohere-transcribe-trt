from .audio.client import AudioClient
from .core.client_wrapper import SyncClientWrapper


class CohereTranscribe2Client:
    def __init__(self) -> None:
        self._client_wrapper = SyncClientWrapper()
        self._audio: AudioClient | None = None

    @property
    def audio(self) -> AudioClient:
        if self._audio is None:
            self._audio = AudioClient(client_wrapper=self._client_wrapper)
        return self._audio
