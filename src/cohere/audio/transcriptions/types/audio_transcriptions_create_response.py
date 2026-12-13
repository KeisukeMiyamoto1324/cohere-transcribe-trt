from typing import Any

import pydantic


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
    model_config = pydantic.ConfigDict(extra="allow")

    def json(self, **kwargs: Any) -> str:
        return self.model_dump_json(**{"by_alias": True, "exclude_unset": True, **kwargs})

    def dict(self, **kwargs: Any) -> dict[str, Any]:
        return self.model_dump(**{"by_alias": True, "exclude_unset": True, **kwargs})
