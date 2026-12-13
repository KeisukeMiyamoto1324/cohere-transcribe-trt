from typing import Any

import pydantic


class AudioTranscriptionsCreateResponse(pydantic.BaseModel):
    text: str = pydantic.Field()
    model_config = pydantic.ConfigDict(extra="allow")

    def json(self, **kwargs: Any) -> str:
        return self.model_dump_json(
            **{"by_alias": True, "exclude_unset": True, **kwargs}
        )

    def dict(self, **kwargs: Any) -> dict[str, Any]:
        return self.model_dump(**{"by_alias": True, "exclude_unset": True, **kwargs})
