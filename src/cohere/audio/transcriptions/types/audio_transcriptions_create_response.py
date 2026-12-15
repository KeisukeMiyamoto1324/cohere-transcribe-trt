import pydantic

from .token_logprobs import TokenLogprobs


class WordTimestamp(pydantic.BaseModel):
    text: str
    timestamp: tuple[float, float]


class UnalignedWord(pydantic.BaseModel):
    text: str
    index: int


def omit_none(value: object) -> bool:
    return value is None


class AudioTranscriptionsCreateResponse(pydantic.BaseModel):
    text: str = pydantic.Field()
    chunks: list[WordTimestamp] | None = pydantic.Field(default=None, exclude_if=omit_none)
    unaligned_words: list[UnalignedWord] | None = pydantic.Field(default=None, exclude_if=omit_none)
    alignment_error: str | None = pydantic.Field(default=None, exclude_if=omit_none)
    token_logprobs: TokenLogprobs | None = pydantic.Field(default=None, exclude_if=omit_none)
    model_config = pydantic.ConfigDict(extra="allow")
