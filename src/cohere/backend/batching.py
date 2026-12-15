from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass
from itertools import accumulate
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ..audio.transcriptions.types import AudioTranscriptionsCreateResponse, TokenLogprobs, TokenLogprobsOption
from .features import AudioChunk, CudaFeatures
from .runtime import Transcriber
from .token_scores import ScoreChunk, TokenScoreCollector

if TYPE_CHECKING:
    from .word_alignment import Alignment, ChunkAlignmentScores, Targets


@dataclass
class ChunkResult:
    owner: int
    index: int | None
    start_sample: int
    ids: Tensor | None
    tokens: ScoreChunk | None
    alignment: "Alignment | None" = None
    reference_scores: "ChunkAlignmentScores | None" = None


def render_alignment(alignments: list[tuple[float, "Alignment"]]) -> dict[str, Any]:
    chunks = []
    unaligned_words = []
    errors = []
    for offset, (timed, unaligned, error) in alignments:
        position = len(chunks) + len(unaligned_words)
        chunks.extend({"text": word, "timestamp": (round(offset + start, 2), round(offset + end, 2))} for word, start, end in timed)
        unaligned_words.extend({**word, "index": position + word["index"]} for word in unaligned)
        if error is not None:
            errors.append(error)
    return {"chunks": chunks, "unaligned_words": unaligned_words, "alignment_error": " ".join(errors) or None}


def align_reference(proc: Any, target: "Targets", rows: list[ChunkResult], rate: int) -> "Alignment":
    from .word_alignment import align_word_chunks

    scores = [row.reference_scores for row in rows]
    assert all(score is not None for score in scores)
    scores = [score for score in scores if score is not None]
    timed, unaligned, error = align_word_chunks(proc, target, scores)
    # ---------------------------------------------------------
    # Map the concatenated alignment frames back to sample offsets,
    # including the partial hop discarded at each chunk boundary.
    # ---------------------------------------------------------
    hop = proc.feature_extractor.hop_length / rate
    boundaries = list(accumulate(score.length for score in scores))
    origins = [0, *boundaries[:-1]]
    offsets = [row.start_sample / rate - frame * hop for row, frame in zip(rows, origins, strict=True)]
    return (
        [
            (
                word,
                start + offsets[min(bisect_right(boundaries, round(start / hop)), len(rows) - 1)],
                end + offsets[bisect_left(boundaries, round(end / hop))],
            )
            for word, start, end in timed
        ],
        unaligned,
        error,
    )


def prefetch_batches(batches: Iterator[list[AudioChunk]]) -> Iterator[list[AudioChunk]]:
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(next, batches, None)
        while (batch := pending.result()) is not None:
            pending = pool.submit(next, batches, None)
            yield batch


@torch.inference_mode()
def finish_alignments(proc: Any, rows: list[ChunkResult], targets: list["Targets"], scores: list["ChunkAlignmentScores"]) -> None:
    from .word_alignment import align_word_chunks

    for row, target, score in zip(rows, targets, scores, strict=True):
        row.alignment = align_word_chunks(proc, target, [score])


def infer_batches(
    features: CudaFeatures,
    engine: Transcriber,
    waves: Iterator[NDArray[np.float32]],
    languages: list[str | None],
    modes: str | list[str],
    model: str,
    temperature: float,
    num_beams: int,
    batch_size: int | None,
    resolution: int | None,
    token_logprobs: TokenLogprobsOption | None,
    references: list[str] | None,
) -> list[AudioTranscriptionsCreateResponse]:
    proc = features.processor
    rate = features.extractor.sampling_rate
    size = (engine.batch_size if batch_size is None else batch_size) // num_beams
    prompts = features.prompts(len(languages), languages, modes)
    collected: list[list[ChunkResult]] = [[] for _ in languages]
    reference_targets = None
    if resolution is not None and references is not None:
        from .word_alignment import make_targets

        reference_targets = make_targets(proc, references, languages)

    with ExitStack() as resources:
        batches = features.batches(waves, size)
        concurrent_batches = len(languages) > size
        alignment_worker = None
        pending: Future[None] | None = None
        if concurrent_batches:
            batches = resources.enter_context(closing(prefetch_batches(batches)))
            if resolution is not None and references is None:
                alignment_worker = resources.enter_context(ThreadPoolExecutor(max_workers=1))
        for batch in batches:
            inputs = features.prepare_chunks(batch, prompts)
            collector = None if token_logprobs is None else TokenScoreCollector(token_logprobs)
            ids, states = engine.run(
                inputs["input_features"],
                inputs["attention_mask"],
                inputs["decoder_input_ids"] if references is None else None,
                temperature,
                num_beams,
                resolution,
                batch_size=batch_size,
                collector=collector,
            )
            ids_cpu = ids.cpu() if ids is not None else [None] * len(batch)
            tokens = collector.chunks if collector is not None else [None] * len(batch)
            rows = [ChunkResult(chunk.owner, chunk.index, chunk.start_sample, row_ids, score) for chunk, row_ids, score in zip(batch, ids_cpu, tokens, strict=True)]
            if resolution is not None:
                from .word_alignment import chunk_alignment_scores, make_targets

                targets = (
                    make_targets(proc, proc.decode(ids_cpu, skip_special_tokens=True), [languages[chunk.owner] for chunk in batch])
                    if reference_targets is None
                    else [reference_targets[chunk.owner] for chunk in batch]
                )
                scores = chunk_alignment_scores(proc, engine, inputs, states, targets, resolution)
                if reference_targets is not None:
                    for row, score in zip(rows, scores, strict=True):
                        row.reference_scores = score
                elif alignment_worker is None:
                    finish_alignments(proc, rows, targets, scores)
                else:
                    if pending is not None:
                        pending.result()
                    pending = alignment_worker.submit(finish_alignments, proc, rows, targets, scores)
            for row in rows:
                collected[row.owner].append(row)
            del inputs, ids, states
        if pending is not None:
            pending.result()

    for rows in collected:
        rows.sort(key=lambda row: row.start_sample)
    if references is None:
        ordered = [row for rows in collected for row in rows]
        ids = torch.nn.utils.rnn.pad_sequence([row.ids for row in ordered if row.ids is not None], batch_first=True, padding_value=engine.pad)
        index = [(row.owner, row.index) for row in ordered]
        texts = proc.decode(ids, skip_special_tokens=True, audio_chunk_index=index)
    else:
        texts = references
    results = []
    for owner, (text, rows) in enumerate(zip(texts, collected, strict=True)):
        distribution = None
        if token_logprobs is not None:
            revision = engine.path.name
            mode = "full" if token_logprobs == "full" else "top_k"
            distribution = TokenLogprobs(mode, model, revision, revision, [row.tokens for row in rows if row.tokens is not None])
        alignment = {}
        if reference_targets is not None:
            alignment = render_alignment([(0.0, align_reference(proc, reference_targets[owner], rows, rate))])
        elif resolution is not None:
            alignment = render_alignment([(row.start_sample / rate, row.alignment) for row in rows if row.alignment is not None])
        results.append(AudioTranscriptionsCreateResponse(text=text, token_logprobs=distribution, **alignment))
    return results
