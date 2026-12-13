import typing

import httpx

from ... import core
from ...core.client_wrapper import AsyncClientWrapper, SyncClientWrapper
from ...core.http_response import AsyncHttpResponse, HttpResponse
from ...core.request_options import RequestOptions
from .types.audio_transcriptions_create_response import (
    AudioTranscriptionsCreateResponse,
)

OMIT = typing.cast(typing.Any, ...)


class RawTranscriptionsClient:
    def __init__(self, *, client_wrapper: SyncClientWrapper) -> None:
        self._client_wrapper = client_wrapper

    def create(
        self,
        *,
        model: str,
        language: str,
        file: core.File,
        temperature: float | None = OMIT,
        request_options: RequestOptions | None = None,
    ) -> HttpResponse[AudioTranscriptionsCreateResponse]:

        texts = self._client_wrapper.transcribe(
            model, language, [file], temperature, request_options
        )
        data = AudioTranscriptionsCreateResponse(text=texts[0])
        return HttpResponse(httpx.Response(200, json=data.model_dump()), data)

    def create_batch(
        self,
        *,
        model: str,
        language: str,
        files: typing.Sequence[core.File],
        temperature: float | None = OMIT,
        request_options: RequestOptions | None = None,
    ) -> list[AudioTranscriptionsCreateResponse]:
        texts = self._client_wrapper.transcribe(
            model, language, files, temperature, request_options
        )
        return [AudioTranscriptionsCreateResponse(text=text) for text in texts]


class AsyncRawTranscriptionsClient:
    def __init__(self, *, client_wrapper: AsyncClientWrapper) -> None:
        self._client_wrapper = client_wrapper

    async def create(
        self,
        *,
        model: str,
        language: str,
        file: core.File,
        temperature: float | None = OMIT,
        request_options: RequestOptions | None = None,
    ) -> AsyncHttpResponse[AudioTranscriptionsCreateResponse]:

        texts = await self._client_wrapper.transcribe_async(
            model, language, [file], temperature, request_options
        )
        data = AudioTranscriptionsCreateResponse(text=texts[0])
        return AsyncHttpResponse(httpx.Response(200, json=data.model_dump()), data)

    async def create_batch(
        self,
        *,
        model: str,
        language: str,
        files: typing.Sequence[core.File],
        temperature: float | None = OMIT,
        request_options: RequestOptions | None = None,
    ) -> list[AudioTranscriptionsCreateResponse]:
        texts = await self._client_wrapper.transcribe_async(
            model, language, files, temperature, request_options
        )
        return [AudioTranscriptionsCreateResponse(text=text) for text in texts]
