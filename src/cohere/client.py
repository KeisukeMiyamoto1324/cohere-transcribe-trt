import os
import typing
from concurrent.futures import ThreadPoolExecutor

import httpx

from .audio.client import AsyncAudioClient, AudioClient
from .core.client_wrapper import AsyncClientWrapper, SyncClientWrapper
from .environment import ClientEnvironment

_EXECUTOR = ThreadPoolExecutor(64)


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
        thread_pool_executor: ThreadPoolExecutor = _EXECUTOR,
        log_warning_experimental_features: bool = True,
    ) -> None:
        self._executor = thread_pool_executor
        self._client_wrapper = SyncClientWrapper(thread_pool_executor)
        self._audio: AudioClient | None = None

    @property
    def audio(self) -> AudioClient:
        if self._audio is None:
            self._audio = AudioClient(client_wrapper=self._client_wrapper)
        return self._audio


class AsyncClient:
    def __init__(
        self,
        api_key: str | typing.Callable[[], str] | None = None,
        *,
        base_url: str | None = os.getenv("CO_API_URL"),
        environment: ClientEnvironment = ClientEnvironment.PRODUCTION,
        client_name: str | None = None,
        timeout: float | None = None,
        max_retries: int | None = None,
        httpx_client: httpx.AsyncClient | None = None,
        thread_pool_executor: ThreadPoolExecutor = _EXECUTOR,
        log_warning_experimental_features: bool = True,
    ) -> None:
        self._executor = thread_pool_executor
        self._client_wrapper = AsyncClientWrapper(thread_pool_executor)
        self._audio: AsyncAudioClient | None = None

    @property
    def audio(self) -> AsyncAudioClient:
        if self._audio is None:
            self._audio = AsyncAudioClient(client_wrapper=self._client_wrapper)
        return self._audio
