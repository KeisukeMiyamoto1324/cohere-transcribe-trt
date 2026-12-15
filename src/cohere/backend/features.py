from collections.abc import Sequence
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


class CudaFeatures:
    def __init__(self, processor: Any, batch_size: int) -> None:
        self.processor = processor
        self.extractor = processor.feature_extractor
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
        proc = self.processor
        prompts = proc.apply_transcription_request(waves, language=language, transcript_mode=transcript_mode, tokenize=False)
        tokens = proc.tokenizer(prompts, **proc.text_kwargs).input_ids
        prompts_ids = torch.cat((torch.full_like(tokens[:, :1], proc.decoder_start_token_id), tokens), dim=1)

        chunks, chunk_index = self.split(waves)
        width = max(map(len, chunks))
        batches = [self.extract(chunks[start : start + self.batch_size], width) for start in range(0, len(chunks), self.batch_size)]
        features, masks = zip(*batches, strict=True)
        return {
            "input_features": features[0] if len(features) == 1 else torch.cat(features),
            "attention_mask": masks[0] if len(masks) == 1 else torch.cat(masks),
            "decoder_input_ids": prompts_ids[[owner for owner, _ in chunk_index]].to(self.device),
            "audio_chunk_index": chunk_index,
        }

    def split(self, waves: Sequence[NDArray[np.float32]]) -> tuple[list[NDArray[np.float32]], list[tuple[int, int | None]]]:
        extractor = self.extractor
        threshold = max(0.0, extractor.max_audio_clip_s - extractor.overlap_chunk_second)
        chunks = []
        index = []
        for owner, wave in enumerate(waves):
            if len(wave) / extractor.sampling_rate <= threshold:
                chunks.append(wave)
                index.append((owner, None))
                continue
            parts = extractor._split_audio_chunks_energy(torch.from_numpy(wave))
            chunks.extend(part.numpy() for part in parts)
            index.extend((owner, chunk) for chunk in range(len(parts)))
        return chunks, index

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
