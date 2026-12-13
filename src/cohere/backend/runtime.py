import json
from pathlib import Path

import torch
from torch import Tensor

from .engine import Engine
from .network import CACHE, DEFAULT_BATCH_SIZE, FRAMES


def rotary_tables(dim: int, theta: float, length: int) -> tuple[Tensor, Tensor]:
    frequency = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    angles = torch.arange(length)[:, None] * frequency[None, :]
    cosine = angles.cos().repeat(1, 2)
    sine = torch.cat((-angles.sin(), angles.sin()), dim=-1)
    return cosine.to("cuda", torch.float16), sine.to("cuda", torch.float16)


class Transcriber:
    def __init__(
        self,
        path: Path,
        *,
        graphs: bool = True,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_batch_size: int = DEFAULT_BATCH_SIZE,
        encoder_batch_size: int | None = None,
    ) -> None:
        if not torch.cuda.is_available() or torch.version.cuda is None:
            raise RuntimeError("An NVIDIA CUDA device is required")
        if not 1 <= batch_size <= max_batch_size:
            raise ValueError("Batch size must be within the engine profile")
        self.batch_size = batch_size
        self.encoder_batch_size = max_batch_size if encoder_batch_size is None else encoder_batch_size
        if self.encoder_batch_size < 1:
            raise ValueError("Encoder batch size must be positive")
        config = json.loads((path / "config.json").read_text())
        generation = json.loads((path / "generation_config.json").read_text())
        self.limit = generation["max_length"]
        self.pad = config["pad_token_id"]
        self.eos = config["eos_token_id"]
        enc = config["encoder_config"]
        dec = config["decoder_config"]
        self.factor = enc["subsampling_factor"]
        self.layers = dec["num_hidden_layers"]
        self.kv = dec["num_key_value_heads"]
        self.dim = dec["head_dim"]
        self.graphs = graphs
        self.encoder = Engine(path, "encoder", self.encoder_batch_size)
        self.decoder = Engine(path, "decoder", max_batch_size)
        self.stream = torch.cuda.Stream()
        self.frames = rotary_tables(
            enc["hidden_size"] // enc["num_attention_heads"],
            enc["rope_parameters"]["rope_theta"],
            FRAMES[2],
        )
        self.positions = rotary_tables(self.dim, dec["rope_parameters"]["rope_theta"], self.limit)

    def encode(self, features: Tensor, mask: Tensor) -> dict[str, Tensor]:
        valid = mask[:, :: self.factor].bool()
        length = valid.shape[1]
        bias = torch.zeros_like(valid, dtype=torch.float16).masked_fill_(~valid, -torch.inf)[:, None, None, :]
        inputs = {
            "features": features[:, None].contiguous(),
            "half_mask": mask[:, None, ::2, None].to(torch.float16).contiguous(),
            "quarter_mask": mask[:, None, ::4, None].to(torch.float16).contiguous(),
            "frame_mask": valid[:, None, :, None].to(torch.float16).contiguous(),
            "audio_bias": bias,
            "cos": self.frames[0][None, None, :length],
            "sin": self.frames[1][None, None, :length],
        }
        outputs = self.encoder.bind(inputs)
        self.encoder.execute(self.stream.cuda_stream)
        outputs["audio_bias"] = bias
        return outputs

    def encode_batch(self, features: Tensor, mask: Tensor) -> dict[str, Tensor]:
        if len(features) <= self.encoder_batch_size:
            return self.encode(features, mask)
        encoded = [
            self.encode(features[rows], mask[rows]) for rows in (slice(index, index + self.encoder_batch_size) for index in range(0, len(features), self.encoder_batch_size))
        ]
        return {name: torch.cat([part[name] for part in encoded]) for name in encoded[0]}

    def decode(self, audio: dict[str, Tensor], prompt: Tensor, temperature: float) -> Tensor:
        batch, start = prompt.shape
        ids = torch.full((batch, self.limit), self.pad, device="cuda", dtype=torch.int32)
        ids[:, :start] = prompt
        finished = torch.zeros(batch, device="cuda", dtype=torch.bool)
        tokens = torch.empty((batch, 1), device="cuda", dtype=torch.int32)
        cos = torch.empty((1, 1, 1, self.dim), device="cuda", dtype=torch.float16)
        sin = torch.empty_like(cos)
        inputs = dict(audio, tokens=tokens, cos=cos, sin=sin)
        cache = torch.empty(0, device="cuda", dtype=torch.float16)
        offset = 0
        for capacity in (CACHE[1], self.limit):
            new_cache = torch.zeros(
                (2 * self.layers, batch, self.kv, capacity, self.dim),
                device="cuda",
                dtype=torch.float16,
            )
            if offset:
                new_cache[:, :, :, :offset].copy_(cache)
            cache = new_cache
            causal = torch.zeros((1, 1, 1, capacity + 1), device="cuda", dtype=torch.float16)
            causal[..., offset:capacity] = -torch.inf
            inputs["causal"] = causal
            for i in range(self.layers):
                inputs[f"past_k_{i}"] = cache[2 * i]
                inputs[f"past_v_{i}"] = cache[2 * i + 1]
            outputs = self.decoder.bind(inputs)
            graph = torch.cuda.CUDAGraph() if self.graphs else None
            for pos in range(offset, min(capacity, self.limit - 1)):
                tokens[:, 0].copy_(ids[:, pos])
                cos.copy_(self.positions[0][pos])
                sin.copy_(self.positions[1][pos])
                if graph is None or pos == offset:
                    self.decoder.execute(self.stream.cuda_stream)
                else:
                    if pos == offset + 1:
                        graph.capture_begin()
                        self.decoder.execute(self.stream.cuda_stream)
                        graph.capture_end()
                    graph.replay()
                cache[:, :, :, pos : pos + 1].copy_(outputs["updates"])
                causal[..., pos] = 0
                if pos + 1 < start:
                    continue
                logits = outputs["logits"][:, 0]
                if temperature:
                    token = torch.multinomial((logits.float() / temperature).softmax(-1), 1)[:, 0]
                else:
                    token = logits.argmax(-1)
                ids[:, pos + 1] = token.masked_fill(finished, self.pad)
                finished.logical_or_(token == self.eos)
                if (pos + 2) % 4 == 0 and finished.all().item():
                    return ids[:, : pos + 2]
            offset = capacity
        return ids

    @torch.inference_mode()
    def generate(
        self,
        input_features: Tensor,
        attention_mask: Tensor,
        decoder_input_ids: Tensor,
        audio_chunk_index: list[tuple[int, int | None]],
        temperature: float = 0.0,
    ) -> Tensor:
        caller = torch.cuda.current_stream()
        self.stream.wait_stream(caller)
        parts = []
        with torch.cuda.stream(self.stream):
            for index in range(0, len(input_features), self.batch_size):
                rows = slice(index, index + self.batch_size)
                audio = self.encode_batch(input_features[rows], attention_mask[rows])
                parts.append(self.decode(audio, decoder_input_ids[rows], temperature))
            width = max(part.shape[1] for part in parts)
            result = torch.cat([torch.nn.functional.pad(p, (0, width - p.shape[1]), value=self.pad) for p in parts])
        caller.wait_stream(self.stream)
        result.record_stream(caller)
        return result
