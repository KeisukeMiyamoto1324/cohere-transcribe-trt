import torch
from torch import Tensor

from ..audio.transcriptions.types.token_logprobs import FullTokenLogprobsChunk, TokenLogprobsOption, TopTokenLogprobsChunk

ScoreChunk = FullTokenLogprobsChunk | TopTokenLogprobsChunk


class TokenScoreCollector:
    def __init__(self, option: TokenLogprobsOption) -> None:
        self.option = option
        self.chunks: list[ScoreChunk] = []


class ScoreBuffer:
    def __init__(self, prompt: Tensor, vocab: int, first: int, steps: int, option: TokenLogprobsOption) -> None:
        batch = len(prompt)
        self.first = first
        self.full = option == "full"
        width = vocab if option == "full" else option
        if width > vocab:
            raise ValueError(f"token_logprobs cannot exceed the vocabulary size ({vocab})")
        row_bytes = 4 * (width + 1 if self.full else 2 * width + 2) * batch
        self.capacity = min(max(steps, 1), max(1, (64 << 20) // row_bytes))
        self.scores = prompt.new_empty((batch, self.capacity, width), dtype=torch.float32)
        self.selected = prompt.new_empty((batch, self.capacity, 1), dtype=torch.float32)
        self.indices = None if self.full else prompt.new_empty(self.scores.shape, dtype=torch.int32)
        self.tail = None if self.full else torch.empty_like(self.selected)
        self.blocks: list[dict[str, Tensor]] = []
        self.flushed = 0

    def record(self, logits: Tensor, token: Tensor, position: Tensor) -> None:
        row = (position[:1].long() - self.first).remainder(self.capacity)
        scores = logits.log_softmax(-1, dtype=torch.float32)
        self.selected.index_copy_(1, row, scores.gather(1, token[:, None]).unsqueeze(1))
        if self.indices is not None and self.tail is not None:
            values, indices = scores.topk(self.scores.shape[-1], dim=-1)
            self.indices.index_copy_(1, row, indices.to(torch.int32).unsqueeze(1))
            mass = -torch.expm1(values.logsumexp(-1, keepdim=True).clamp_max(0))
            if self.scores.shape[-1] == logits.shape[-1]:
                mass.zero_()
            self.tail.index_copy_(1, row, mass.unsqueeze(1))
            scores = values
        self.scores.index_copy_(1, row, scores.unsqueeze(1))

    def flush(self, steps: int) -> None:
        size = steps - self.flushed
        if not size:
            return
        block = {"scores": self.scores[:, :size].cpu(), "selected": self.selected[:, :size].cpu()}
        if self.indices is not None and self.tail is not None:
            block.update(indices=self.indices[:, :size].cpu(), tail=self.tail[:, :size].cpu())
        self.blocks.append(block)
        self.flushed = steps

    def get(self, name: str, row: int, size: int) -> Tensor:
        slices = [block[name][row, : min(size - offset, self.capacity)] for offset, block in zip(range(0, size, self.capacity), self.blocks)]
        return slices[0] if len(slices) == 1 else torch.cat(slices)

    def finish(self, ids: Tensor, prompt: Tensor, eos: int, steps: int) -> list[ScoreChunk]:
        self.flush(steps)
        start = prompt.shape[1]
        ids_cpu = ids.cpu()
        chunks: list[ScoreChunk] = []
        for row, tokens in enumerate(ids_cpu.tolist()):
            end = tokens.index(eos, start) + 1 if eos in tokens[start:] else len(tokens)
            size = end - start
            prefix = ids_cpu[row, :start]
            generated = ids_cpu[row, start:end]
            if not size:
                width = self.scores.shape[-1]
                empty = torch.empty((0, width), dtype=torch.float32)
                selected = torch.empty(0, dtype=torch.float32)
                chunk = (
                    FullTokenLogprobsChunk(prefix, generated, selected, empty)
                    if self.full
                    else TopTokenLogprobsChunk(prefix, generated, selected, torch.empty((0, width), dtype=torch.int32), empty, selected)
                )
            elif self.full:
                chunk = FullTokenLogprobsChunk(prefix, generated, self.get("selected", row, size).flatten(), self.get("scores", row, size))
            else:
                chunk = TopTokenLogprobsChunk(
                    prefix,
                    generated,
                    self.get("selected", row, size).flatten(),
                    self.get("indices", row, size),
                    self.get("scores", row, size),
                    self.get("tail", row, size).flatten(),
                )
            chunks.append(chunk)
        return chunks
