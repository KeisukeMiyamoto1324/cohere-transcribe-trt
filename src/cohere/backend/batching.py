from bisect import bisect_left, bisect_right
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass
from itertools import accumulate
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import Tensor

from ..audio.transcriptions.types import AudioTranscriptionsCreateResponse, TokenLogprobs, TokenLogprobsOption
from .features import AudioChunk, AudioFeatures, CudaFeatures
from .runtime import Transcriber
from .token_scores import ScoreChunk, TokenScoreCollector
from .word_alignment import Alignment, ChunkAlignmentScores, Targets, align_word_chunks, chunk_alignment_scores, make_targets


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
    for row, target, score in zip(rows, targets, scores, strict=True):
        row.alignment = align_word_chunks(proc, target, [score])


@dataclass(frozen=True)
class BatchOptions:
    batch_size: int
    temperature: float
    num_beams: int
    resolution: int | None
    token_logprobs: TokenLogprobsOption | None


@dataclass(frozen=True)
class BatchRequest:
    prompts: Tensor
    languages: list[str | None]
    reference_targets: list["Targets"] | None
    options: BatchOptions


BatchResults = Generator[list[ChunkResult], None, None]
RunBatches = Callable[[Iterator[list[AudioChunk]], BatchRequest], BatchResults]
PendingAlignment = tuple[list["Targets"], list["ChunkAlignmentScores"]]


def infer_batch(features: CudaFeatures, engine: Transcriber, batch: list[AudioChunk], request: BatchRequest) -> tuple[list[ChunkResult], PendingAlignment | None]:
    options = request.options
    reference_targets = request.reference_targets
    inputs = features.prepare_chunks(batch, request.prompts)
    collector = None if options.token_logprobs is None else TokenScoreCollector(options.token_logprobs)
    ids, states = engine.run(
        inputs["input_features"],
        inputs["attention_mask"],
        inputs["decoder_input_ids"] if reference_targets is None else None,
        options.temperature,
        options.num_beams,
        options.resolution,
        batch_size=options.batch_size,
        collector=collector,
    )
    ids_cpu = ids.cpu() if ids is not None else [None] * len(batch)
    tokens = collector.chunks if collector is not None else [None] * len(batch)
    rows = [ChunkResult(chunk.owner, chunk.index, chunk.start_sample, row_ids, score) for chunk, row_ids, score in zip(batch, ids_cpu, tokens, strict=True)]
    if options.resolution is None:
        return rows, None

    proc = features.processor
    targets = (
        make_targets(proc, proc.decode(ids_cpu, skip_special_tokens=True), [request.languages[chunk.owner] for chunk in batch])
        if reference_targets is None
        else [reference_targets[chunk.owner] for chunk in batch]
    )
    scores = chunk_alignment_scores(proc, engine, inputs, states, targets, options.resolution)
    if reference_targets is None:
        return rows, (targets, scores)
    for row, score in zip(rows, scores, strict=True):
        row.reference_scores = score
    return rows, None


def run_local_batches(features: CudaFeatures, engine: Transcriber, batches: Iterator[list[AudioChunk]], request: BatchRequest) -> BatchResults:
    options = request.options
    concurrent = len(request.languages) > options.batch_size // options.num_beams
    with ExitStack() as resources:
        alignment_worker = None
        pending: Future[None] | None = None
        if concurrent and options.resolution is not None and request.reference_targets is None:
            alignment_worker = resources.enter_context(ThreadPoolExecutor(max_workers=1))
        for batch in batches:
            rows, alignment = infer_batch(features, engine, batch, request)
            if alignment is not None:
                if alignment_worker is None:
                    finish_alignments(features.processor, rows, *alignment)
                else:
                    if pending is not None:
                        pending.result()
                    pending = alignment_worker.submit(finish_alignments, features.processor, rows, *alignment)
            yield rows
        if pending is not None:
            pending.result()


def decode_single_chunks(proc: Any, rows: list[ChunkResult], texts: dict[int, str]) -> None:
    complete = [(row.owner, row.ids.tolist()) for row in rows if row.index is None and row.ids is not None]
    if complete:
        owners, tokens = zip(*complete, strict=True)
        texts.update(zip(owners, proc.decode(list(tokens), skip_special_tokens=True), strict=True))


def complete_texts(proc: Any, collected: list[list[ChunkResult]], pad: int, texts: dict[int, str]) -> list[str]:
    remaining = [owner for owner in range(len(collected)) if owner not in texts]
    if remaining:
        ordered = [(owner, row) for owner, original in enumerate(remaining) for row in collected[original]]
        ids = torch.nn.utils.rnn.pad_sequence([row.ids for _, row in ordered if row.ids is not None], batch_first=True, padding_value=pad)
        index = [(owner, row.index) for owner, row in ordered]
        texts.update(zip(remaining, proc.decode(ids, skip_special_tokens=True, audio_chunk_index=index), strict=True))
    return [texts[owner] for owner in range(len(collected))]


def infer_batches(
    features: AudioFeatures,
    run_batches: RunBatches,
    waves: Iterator[NDArray[np.float32]],
    languages: list[str | None],
    modes: str | list[str],
    model: str,
    revision: str,
    pad: int,
    options: BatchOptions,
    references: list[str] | None = None,
    *,
    decode_early: bool = False,
) -> list[AudioTranscriptionsCreateResponse]:
    proc = features.processor
    rate = features.extractor.sampling_rate
    size = options.batch_size // options.num_beams
    prompts = features.prompts(len(languages), languages, modes)
    collected: list[list[ChunkResult]] = [[] for _ in languages]
    reference_targets = None if references is None else make_targets(proc, references, languages)
    request = BatchRequest(prompts, languages, reference_targets, options)
    decoded: dict[int, str] = {}

    with ExitStack() as resources:
        batches = features.batches(waves, size)
        if len(languages) > size:
            batches = resources.enter_context(closing(prefetch_batches(batches)))
        with closing(run_batches(batches, request)) as outputs:
            for rows in outputs:
                if decode_early and references is None:
                    decode_single_chunks(proc, rows, decoded)
                for row in rows:
                    collected[row.owner].append(row)

    for rows in collected:
        rows.sort(key=lambda row: row.start_sample)
    texts = complete_texts(proc, collected, pad, decoded) if references is None else references
    token_logprobs = options.token_logprobs
    results = []
    for owner, (text, rows) in enumerate(zip(texts, collected, strict=True)):
        distribution = None
        if token_logprobs is not None:
            mode = "full" if token_logprobs == "full" else "top_k"
            distribution = TokenLogprobs(mode, model, revision, revision, [row.tokens for row in rows if row.tokens is not None])
        alignment = {}
        if reference_targets is not None:
            alignment = render_alignment([(0.0, align_reference(proc, reference_targets[owner], rows, rate))])
        elif options.resolution is not None:
            alignment = render_alignment([(row.start_sample / rate, row.alignment) for row in rows if row.alignment is not None])
        results.append(AudioTranscriptionsCreateResponse(text=text, token_logprobs=distribution, **alignment))
    return results
