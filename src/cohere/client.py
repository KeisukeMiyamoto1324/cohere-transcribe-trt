import os
import typing

import httpx

from .audio.client import AudioClient
from .core.client_wrapper import SyncClientWrapper
from .environment import ClientEnvironment


class Client:
    def __init__(
        self,
        api_key: str | typing.Callable[[], str] | None = None,
        *,
        base_url: str | None = os.getenv("CO_API_URL"),
        environment: ClientEnvironment = ClientEnvironment.PRODUCTION,
        client_name: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        httpx_client: httpx.Client | None = None,
        log_warning_experimental_features: bool = True,
    ) -> None:
        self._client_wrapper = SyncClientWrapper()
        self._audio: AudioClient | None = None

    @property
    def audio(self) -> AudioClient:
        if self._audio is None:
            self._audio = AudioClient(client_wrapper=self._client_wrapper)
        return self._audio
