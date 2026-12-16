from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from itertools import islice
from typing import Any, TypedDict

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor
from transformers.models.cohere_asr.feature_extraction_cohere_asr import EPSILON, LOG_ZERO_GUARD_VALUE


class TranscriptionInputs(TypedDict):
    input_features: Tensor
    attention_mask: Tensor
    decoder_input_ids: Tensor
    audio_chunk_index: list[tuple[int, int | None]]


@dataclass(frozen=True)
class AudioChunk:
    owner: int
    index: int | None
    start_sample: int
    waveform: NDArray[np.float32]


class AudioFeatures:
    def __init__(self, processor: Any) -> None:
        self.processor = processor
        self.extractor = processor.feature_extractor

    def prompts(self, count: int, language: str | list[str | None] | None, transcript_mode: str | Sequence[str]) -> Tensor:
        proc = self.processor
        placeholders = [np.empty(0, dtype=np.float32)] * count
        prompts = proc.apply_transcription_request(placeholders, language=language, transcript_mode=transcript_mode, tokenize=False)
        tokens = proc.tokenizer(prompts, **proc.text_kwargs).input_ids
        return torch.cat((torch.full_like(tokens[:, :1], proc.decoder_start_token_id), tokens), dim=1)

    def split(self, waves: Iterable[NDArray[np.float32]]) -> Iterator[AudioChunk]:
        extractor = self.extractor
        limit = max(1, round(extractor.max_audio_clip_s * extractor.sampling_rate))
        search = max(1, round(extractor.overlap_chunk_second * extractor.sampling_rate))
        for owner, wave in enumerate(waves):
            if len(wave) <= limit:
                yield AudioChunk(owner, None, 0, wave)
                continue
            waveform = torch.from_numpy(wave)
            start = index = 0
            while start + limit < len(wave):
                end = extractor._find_split_point_energy(waveform, max(start, start + limit - search), start + limit)
                end = max(start + 1, end)
                yield AudioChunk(owner, index, start, wave[start:end])
                start, index = end, index + 1
            yield AudioChunk(owner, index, start, wave[start:])

    def batches(self, waves: Iterable[NDArray[np.float32]], size: int) -> Iterator[list[AudioChunk]]:
        chunks = self.split(waves)
        while window := list(islice(chunks, 2 * size)):
            if len(window) > size:
                window.sort(key=lambda chunk: len(chunk.waveform))
            for start in range(0, len(window), size):
                yield window[start : start + size]


class CudaFeatures(AudioFeatures):
    def __init__(self, processor: Any, batch_size: int) -> None:
        super().__init__(processor)
        self.batch_size = batch_size
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.window = torch.hann_window(self.extractor.win_length, periodic=False, device=self.device)
        self.mel_filters = self.extractor.mel_filters.to(self.device)
        self.noise_generator = torch.Generator(device=self.device)

    def prepare(
        self,
        waves: Sequence[NDArray[np.float32]],
        language: str | list[str | None] | None,
        transcript_mode: str | Sequence[str] = "verbatim",
    ) -> TranscriptionInputs:
        return self.prepare_chunks(list(self.split(waves)), self.prompts(len(waves), language, transcript_mode))

    def prepare_chunks(self, audio: list[AudioChunk], prompts: Tensor) -> TranscriptionInputs:
        chunks = [chunk.waveform for chunk in audio]
        chunk_index = [(chunk.owner, chunk.index) for chunk in audio]
        width = max(map(len, chunks))
        batches = [self.extract(chunks[start : start + self.batch_size], width) for start in range(0, len(chunks), self.batch_size)]
        features, masks = zip(*batches, strict=True)
        return {
            "input_features": features[0] if len(features) == 1 else torch.cat(features),
            "attention_mask": masks[0] if len(masks) == 1 else torch.cat(masks),
            "decoder_input_ids": prompts[[owner for owner, _ in chunk_index]].to(self.device),
            "audio_chunk_index": chunk_index,
        }

    def extract(self, chunks: Sequence[NDArray[np.float32]], width: int) -> tuple[Tensor, Tensor]:
        extractor = self.extractor
        lengths = [len(wave) for wave in chunks]
        staging = torch.empty((len(chunks), width), dtype=torch.float32, pin_memory=True)
        for row, wave, length in zip(staging.numpy(), chunks, lengths, strict=True):
            row[:length] = wave
            row[length:] = extractor.padding_value
        waveform = staging.to(self.device, non_blocking=True)
        valid_samples = torch.tensor(lengths, device=self.device)

        if extractor.dither > 0:
            for row, length in enumerate(lengths):
                self.noise_generator.manual_seed(length)
                noise = torch.randn(length, device=self.device, generator=self.noise_generator)
                waveform[row, :length].add_(noise, alpha=extractor.dither)
        if extractor.preemphasis is not None:
            emphasized = waveform[:, 1:] - extractor.preemphasis * waveform[:, :-1]
            waveform = torch.cat((waveform[:, :1], emphasized), dim=1)
            waveform.masked_fill_(torch.arange(width, device=self.device)[None, :] >= valid_samples[:, None], 0.0)

        spectrum = torch.stft(
            waveform,
            extractor.n_fft,
            hop_length=extractor.hop_length,
            win_length=extractor.win_length,
            window=self.window,
            return_complex=True,
            pad_mode="constant",
        )
        power = spectrum.real.square().add_(spectrum.imag.square())
        mel = (self.mel_filters @ power).transpose(1, 2)
        mel.add_(LOG_ZERO_GUARD_VALUE).log_()

        frame_counts = (valid_samples + 2 * (extractor.n_fft // 2) - extractor.n_fft) // extractor.hop_length
        mask = torch.arange(mel.shape[1], device=self.device)[None, :] < frame_counts[:, None]
        invalid = ~mask[:, :, None]
        mel.masked_fill_(invalid, 0)
        count = frame_counts[:, None, None]
        centered = mel - mel.sum(dim=1, keepdim=True) / count
        centered.masked_fill_(invalid, 0)
        deviation = (centered.square().sum(dim=1, keepdim=True) / (count - 1)).sqrt_()
        normalized = centered / (deviation + EPSILON)
        normalized.masked_fill_(invalid, 0)
        return normalized.to(torch.float16).contiguous(), mask
