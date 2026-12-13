import typing
from typing import NotRequired


class RequestOptions(typing.TypedDict, total=False):
    timeout: NotRequired[float]
    timeout_in_seconds: NotRequired[int]
    max_retries: NotRequired[int]
    retry_remote_protocol_errors: NotRequired[bool]
    additional_headers: NotRequired[dict[str, typing.Any]]
    additional_query_parameters: NotRequired[dict[str, typing.Any]]
    additional_body_parameters: NotRequired[dict[str, typing.Any]]
    chunk_size: NotRequired[int]
    stream_reconnection_enabled: NotRequired[bool]
    max_stream_reconnection_attempts: NotRequired[int]
