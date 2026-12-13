import torch
from torch import Tensor


class BeamSearch:
    def __init__(self, ids: Tensor, beams: int, eos: int, prompt_length: int) -> None:
        self.beams = beams
        self.eos = eos
        self.prompt_length = prompt_length
        self.scores = torch.full((len(ids) // beams, beams), -torch.inf, device=ids.device)
        self.scores[:, 0] = 0
        self.best_scores = torch.full_like(self.scores[:, 0], -torch.inf)
        self.best_ids = ids[::beams].clone()
        self.offsets = torch.arange(len(self.scores), device=ids.device)[:, None] * beams

    def step(self, logits: Tensor, ids: Tensor, position: int) -> Tensor:
        vocab = logits.shape[-1]
        generated_length = position + 1 - self.prompt_length
        candidates = logits.float().log_softmax(-1).reshape(-1, self.beams, vocab) + self.scores[:, :, None]
        ranked_scores, ranked_indices = candidates.flatten(1).topk(2 * self.beams, dim=1)
        parents = ranked_indices // vocab
        tokens = ranked_indices % vocab
        completed = ranked_scores[:, : self.beams].masked_fill(tokens[:, : self.beams] != self.eos, -torch.inf)
        new_scores, new_index = completed.max(dim=1)
        new_scores = new_scores / generated_length
        improved = new_scores > self.best_scores
        parent = parents.gather(1, new_index[:, None]) + self.offsets
        completed_ids = ids.index_select(0, parent.flatten())
        completed_ids[:, position] = self.eos
        self.best_scores = torch.maximum(self.best_scores, new_scores)
        self.best_ids = torch.where(improved[:, None], completed_ids, self.best_ids)

        alive = ranked_scores.masked_fill(tokens == self.eos, -torch.inf)
        self.scores, alive_index = alive.topk(self.beams, dim=1)
        parent = (parents.gather(1, alive_index) + self.offsets).flatten()
        ids.copy_(ids.index_select(0, parent))
        ids[:, position] = tokens.gather(1, alive_index).flatten()
        return parent

    def done(self, max_length: int) -> bool:
        upper_bound = self.scores[:, 0] / (max_length - self.prompt_length)
        return bool((self.best_scores >= upper_bound).all().item())

    def result(self, ids: Tensor, length: int) -> Tensor:
        active = self.scores[:, 0] / (length - self.prompt_length)
        return torch.where((active > self.best_scores)[:, None], ids[:: self.beams, :length], self.best_ids[:, :length])
