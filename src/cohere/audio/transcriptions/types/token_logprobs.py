from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from torch import Tensor as TorchTensor

if TYPE_CHECKING:
    Tensor = TorchTensor
else:
    Tensor = Any

TokenLogprobsOption = int | Literal["full"]


@dataclass(frozen=True)
class TokenLogprobsChunk:
    prompt_token_ids: Tensor
    token_ids: Tensor
    token_logprobs: Tensor


@dataclass(frozen=True)
class FullTokenLogprobsChunk(TokenLogprobsChunk):
    logprobs: Tensor


@dataclass(frozen=True)
class TopTokenLogprobsChunk(TokenLogprobsChunk):
    top_token_ids: Tensor
    top_logprobs: Tensor
    tail_probability: Tensor


@dataclass(frozen=True)
class TokenLogprobs:
    mode: Literal["top_k", "full"]
    model: str
    model_revision: str
    tokenizer_revision: str
    chunks: list[FullTokenLogprobsChunk | TopTokenLogprobsChunk]
