import json
from pathlib import Path

import torch
from torch import Tensor

from .alignment import BOUNDARY_LOGITS, BOUNDARY_STATES, TIMESTAMP_LOGITS, TIMESTAMP_STATES
from .beam import BeamSearch
from .engine import Engine
from .network import CACHE, DEFAULT_BATCH_SIZE, FRAMES
from .token_scores import ScoreBuffer, TokenScoreCollector


def rotary_tables(dim: int, theta: float, length: int, device: torch.device) -> tuple[Tensor, Tensor]:
    frequency = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    angles = torch.arange(length)[:, None] * frequency[None, :]
    cosine = angles.cos().repeat(1, 2)
    sine = torch.cat((-angles.sin(), angles.sin()), dim=-1)
    return cosine.to(device, torch.float16), sine.to(device, torch.float16)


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
        self.device = torch.device("cuda", torch.cuda.current_device())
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
        self.vocab = dec["vocab_size"]
        self.factor = enc["subsampling_factor"]
        self.layers = dec["num_hidden_layers"]
        self.kv = dec["num_key_value_heads"]
        self.dim = dec["head_dim"]
        self.graphs = graphs
        self.path = path
        self.encoder = Engine(path, "encoder", self.encoder_batch_size)
        self.alignment: Engine | None = None
        self.max_batch_size = max_batch_size
        self.decoder_profile = max_batch_size
        self.decoder: Engine | None = Engine(path, "decoder", max_batch_size)
        self.stream = torch.cuda.Stream(device=self.device)
        self.frames = rotary_tables(
            enc["hidden_size"] // enc["num_attention_heads"],
            enc["rope_parameters"]["rope_theta"],
            FRAMES[2],
            self.device,
        )
        cosine, sine = rotary_tables(self.dim, dec["rope_parameters"]["rope_theta"], self.limit, self.device)
        self.cosine = cosine[:, : self.dim // 2].contiguous()
        self.sine = sine[:, self.dim // 2 :].contiguous()
        self.indices = torch.arange(self.limit, device=self.device, dtype=torch.int32)

    def encode(self, features: Tensor, mask: Tensor, alignment: bool = False) -> dict[str, Tensor]:
        valid = mask[:, :: self.factor].bool()
        length = valid.shape[1]
        bias = valid[:, None, None, :].contiguous()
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
        if not alignment:
            for name in (TIMESTAMP_STATES, BOUNDARY_STATES):
                outputs.pop(name)
        outputs["audio_bias"] = bias
        return outputs

    def align_frames(self, features: Tensor, mask: Tensor, states: dict[str, Tensor]) -> dict[str, Tensor]:
        if self.alignment is None:
            self.alignment = Engine(self.path, "alignment", self.encoder_batch_size)
        padding = -features.shape[1] % self.factor
        features = torch.nn.functional.pad(features, (0, 0, 0, padding))
        mask = torch.nn.functional.pad(mask, (0, padding))
        inputs = {
            **states,
            "features": features[:, None].contiguous(),
            "mel_mask": mask[:, None, :, None].to(torch.float16).contiguous(),
        }
        outputs = self.alignment.bind(inputs)
        self.alignment.execute(torch.cuda.current_stream(self.device).cuda_stream)
        return outputs

    def alignment_scores(self, features: Tensor, mask: Tensor, states: dict[str, Tensor], columns: Tensor, resolution: int) -> tuple[Tensor, Tensor | None]:
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        probabilities = []
        boundaries = []
        # ---------------------------------------------------------
        # Bound the temporary full-vocabulary tensors independently
        # of the transcription batch size.
        # ---------------------------------------------------------
        size = min(self.encoder_batch_size, 16)
        with torch.cuda.stream(self.stream):
            for start in range(0, len(features), size):
                rows = slice(start, start + size)
                logits = self.align_frames(features[rows], mask[rows], {name: tensor[rows] for name, tensor in states.items()})
                scores = logits.pop(TIMESTAMP_LOGITS)
                indices = columns[rows, None, :].expand(-1, scores.size(1), -1)
                probabilities.append(scores.log_softmax(-1).gather(2, indices))
                if resolution == 10:
                    boundaries.append(logits[BOUNDARY_LOGITS][:, : features.shape[1]])
                del scores
            probabilities_cpu = (probabilities[0] if len(probabilities) == 1 else torch.cat(probabilities)).cpu()
            boundary_cpu = (boundaries[0] if len(boundaries) == 1 else torch.cat(boundaries)).cpu() if boundaries else None
        return probabilities_cpu, boundary_cpu

    def encode_batch(self, features: Tensor, mask: Tensor, alignment: bool = False) -> dict[str, Tensor]:
        if len(features) <= self.encoder_batch_size:
            return self.encode(features, mask, alignment)
        encoded = [
            self.encode(features[rows], mask[rows], alignment)
            for rows in (slice(index, index + self.encoder_batch_size) for index in range(0, len(features), self.encoder_batch_size))
        ]
        return {name: torch.cat([part[name] for part in encoded]) for name in encoded[0]}

    def decode(self, audio: dict[str, Tensor], prompt: Tensor, temperature: float, num_beams: int = 1, collector: TokenScoreCollector | None = None) -> Tensor:
        assert self.decoder is not None
        if num_beams > 1:
            prompt = prompt.repeat_interleave(num_beams, dim=0)
            audio = {name: value.repeat_interleave(num_beams, dim=0) for name, value in audio.items()}
        batch, start = prompt.shape
        ids = torch.full((batch, self.limit), self.pad, device=self.device, dtype=torch.int32)
        ids[:, :start] = prompt
        first = max(start - 1, 0)
        scores_out = None if collector is None else ScoreBuffer(prompt, self.vocab, first, self.limit - start, collector.option)
        if start == self.limit:
            if collector is not None and scores_out is not None:
                collector.chunks.extend(scores_out.finish(ids, prompt, self.eos, 0))
            return ids[::num_beams]
        beam = BeamSearch(ids, num_beams, self.eos, start) if num_beams > 1 else None
        finished = torch.zeros(batch, device=self.device, dtype=torch.bool)
        tokens = torch.empty((batch, 1), device=self.device, dtype=torch.int32)
        position = torch.zeros(batch, device=self.device, dtype=torch.int32)
        inputs = dict(audio, tokens=tokens, cos=self.cosine, sin=self.sine, position=position, positions=position[:, None])
        cache = torch.zeros(
            (2 * self.layers, batch, self.kv, CACHE[2], self.dim),
            device=self.device,
            dtype=torch.float16,
        )
        for i in range(self.layers):
            inputs[f"past_k_{i}"] = cache[2 * i]
            inputs[f"past_v_{i}"] = cache[2 * i + 1]
        prefill_logits = None
        if start > 1:
            prefill = dict(inputs, tokens=ids[:, :start].contiguous(), positions=self.indices[:start].expand(batch, -1).contiguous())
            prefill_logits = self.decoder.bind(prefill)["logits"][:, 0]
            self.decoder.execute(self.stream.cuda_stream)
        outputs = self.decoder.bind(inputs, profile=int(batch == min(self.decoder_profile, 64)), stream=self.stream.cuda_stream)
        logits = outputs["logits"][:, 0]
        graph = torch.cuda.CUDAGraph() if self.graphs else None
        warmup = first + int(prefill_logits is not None)
        position.fill_(first)
        for pos in range(first, self.limit - 1):
            if (graph is not None or scores_out is not None) and beam is None and not temperature:
                if pos == first and prefill_logits is not None:
                    self.advance_greedy(prefill_logits, ids, position, finished, scores_out)
                elif graph is None or pos == warmup:
                    self.greedy_step(tokens, logits, ids, position, finished, scores_out)
                else:
                    if pos == warmup + 1:
                        graph.capture_begin()
                        self.greedy_step(tokens, logits, ids, position, finished, scores_out)
                        graph.capture_end()
                    graph.replay()
                steps = pos - first + 1
                if scores_out is not None and steps % scores_out.capacity == 0:
                    scores_out.flush(steps)
                if (pos + 2) % 4 == 0 and finished.all().item():
                    ids = ids[:, : pos + 2]
                    break
                continue
            if pos == first and prefill_logits is not None:
                scores = prefill_logits
            else:
                tokens[:, 0].copy_(ids[:, pos])
                position.fill_(pos)
                if graph is None or pos == warmup:
                    self.decoder.execute(self.stream.cuda_stream)
                else:
                    if pos == warmup + 1:
                        graph.capture_begin()
                        self.decoder.execute(self.stream.cuda_stream)
                        graph.capture_end()
                    graph.replay()
                scores = logits
            if beam is not None:
                parents = beam.step(scores, ids, pos + 1)
                if (pos + 2) % 4 == 0 and beam.done(self.limit):
                    return beam.result(ids, pos + 2)
                active_cache = cache[:, :, :, : pos + 1]
                active_cache.copy_(active_cache.index_select(1, parents))
                continue
            token = torch.multinomial((scores.float() / temperature).softmax(-1), 1)[:, 0] if temperature else scores.argmax(-1)
            ids[:, pos + 1] = token.masked_fill(finished, self.pad)
            finished.logical_or_(token == self.eos)
            if (pos + 2) % 4 == 0 and finished.all().item():
                return ids[:, : pos + 2]
        if collector is not None and scores_out is not None:
            collector.chunks.extend(scores_out.finish(ids, prompt, self.eos, ids.shape[1] - start))
        return ids if beam is None else beam.result(ids, self.limit)

    def greedy_step(self, tokens: Tensor, logits: Tensor, ids: Tensor, position: Tensor, finished: Tensor, scores: ScoreBuffer | None = None) -> None:
        assert self.decoder is not None
        tokens.copy_(ids.index_select(1, position[:1].long()))
        self.decoder.execute(self.stream.cuda_stream)
        self.advance_greedy(logits, ids, position, finished, scores)

    def advance_greedy(self, logits: Tensor, ids: Tensor, position: Tensor, finished: Tensor, scores: ScoreBuffer | None = None) -> None:
        token = logits.argmax(-1)
        if scores is not None:
            scores.record(logits, token, position)
        index = (position.long() + 1)[:, None]
        ids.scatter_(1, index, token.masked_fill(finished, self.pad).to(torch.int32)[:, None])
        finished.logical_or_(token == self.eos)
        position.add_(1)

    @torch.inference_mode()
    def generate(
        self,
        input_features: Tensor,
        attention_mask: Tensor,
        decoder_input_ids: Tensor,
        audio_chunk_index: list[tuple[int, int | None]],
        temperature: float = 0.0,
        num_beams: int = 1,
    ) -> Tensor:
        ids, _ = self.run(input_features, attention_mask, decoder_input_ids, temperature, num_beams)
        assert ids is not None
        return ids

    @torch.inference_mode()
    def run(
        self,
        input_features: Tensor,
        attention_mask: Tensor,
        prompt: Tensor | None,
        temperature: float,
        num_beams: int,
        timestamp_resolution: int | None = None,
        *,
        batch_size: int | None = None,
        collector: TokenScoreCollector | None = None,
    ) -> tuple[Tensor | None, dict[str, Tensor]]:
        size = self.batch_size if batch_size is None else batch_size
        if not 1 <= num_beams <= size:
            raise ValueError(f"num_beams must be between 1 and {size}")
        if temperature and num_beams != 1:
            raise ValueError("Beam search requires temperature=0")
        profile = max(self.max_batch_size, size)
        if prompt is not None and (self.decoder is None or self.decoder_profile != profile):
            self.decoder = None
            self.decoder = Engine(self.path, "decoder", profile)
            self.decoder_profile = profile
        caller = torch.cuda.current_stream(self.device)
        self.stream.wait_stream(caller)
        parts = []
        timestamps: dict[str, list[Tensor]] = {}
        batch = size // num_beams
        with torch.cuda.stream(self.stream):
            for index in range(0, len(input_features), batch):
                rows = slice(index, index + batch)
                audio = self.encode_batch(input_features[rows], attention_mask[rows], timestamp_resolution is not None)
                if timestamp_resolution is not None:
                    for name in (TIMESTAMP_STATES, BOUNDARY_STATES):
                        timestamps.setdefault(name, []).append(audio.pop(name))
                if prompt is not None:
                    parts.append(self.decode(audio, prompt[rows], temperature, num_beams, collector))
            result = None
            if parts:
                width = max(part.shape[1] for part in parts)
                result = torch.cat([torch.nn.functional.pad(p, (0, width - p.shape[1]), value=self.pad) for p in parts])
            states = {name: values[0] if len(values) == 1 else torch.cat(values) for name, values in timestamps.items()}
        caller.wait_stream(self.stream)
        if result is not None:
            result.record_stream(caller)
        for tensor in states.values():
            tensor.record_stream(caller)
        return result, states
