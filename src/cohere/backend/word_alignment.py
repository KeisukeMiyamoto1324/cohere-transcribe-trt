import re
import unicodedata
from dataclasses import dataclass
from itertools import accumulate, groupby
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.nn.functional import logsigmoid
from torchaudio.functional import forced_align, merge_tokens
from transformers.models.cohere_asr_v2.processing_cohere_asr_v2 import (
    _NO_SPACE_LANGS,
    _is_chinese_or_japanese_script,
    _rows_by_audio,
    _unaligned_words,
)

from .features import TranscriptionInputs
from .runtime import Transcriber
from .word_boundaries import place_boundaries

Span = tuple[int, int]
Words = list[tuple[str, list[int]]]
Alignment = tuple[list[tuple[str, float, float]], list[dict[str, Any]], str | None]
BYTE_TOKEN = re.compile(r"<0x[0-9A-Fa-f]{2}>")


@dataclass
class Targets:
    words: Words
    columns: list[int]
    ids: list[int]
    repeats: int

    @property
    def blank(self) -> int:
        return len(self.columns) - 1


@dataclass
class ChunkAlignmentScores:
    probabilities: Tensor
    length: int
    boundaries: Tensor | None


def _split_alignment_words(proc: Any, text: str, no_space: bool) -> list[str]:
    if not no_space:
        return proc._split_words(text, False)

    tokenizer = proc.tokenizer
    words = []
    # ---------------------------------------------------------
    # Decode consecutive byte tokens together to recover UTF-8 characters.
    # ---------------------------------------------------------
    for byte_run, tokens in groupby(tokenizer.tokenize(text), lambda token: BYTE_TOKEN.fullmatch(token) is not None):
        if byte_run:
            words.extend(tokenizer.convert_tokens_to_string(list(tokens)))
        else:
            words.extend(tokenizer.convert_tokens_to_string([token]) for token in tokens)
    return words


def _attach_punctuation(entries: Words) -> Words:
    words: Words = []
    prefix = ""
    for word, labels in entries:
        punctuation = word.strip()
        if punctuation and all(unicodedata.category(char).startswith("P") for char in punctuation):
            for char in punctuation:
                if not words or prefix or unicodedata.category(char) in ("Ps", "Pi"):
                    prefix += char
                else:
                    previous, previous_labels = words[-1]
                    words[-1] = (previous + char, previous_labels)
            continue
        if labels:
            words.append((prefix + word, labels))
            prefix = ""
    if prefix and words:
        word, labels = words[-1]
        words[-1] = (word + prefix, labels)
    return words


def make_targets(proc: Any, texts: list[str], languages: list[str | None]) -> list[Targets]:
    tokenizer = proc.alignment_tokenizer
    blank = tokenizer.convert_tokens_to_ids(proc.word_start_token)
    words = [
        _split_alignment_words(proc, text, language in _NO_SPACE_LANGS or (language is None and _is_chinese_or_japanese_script(text)))
        for text, language in zip(texts, languages, strict=True)
    ]
    normalized = [unicodedata.normalize("NFKC", word).casefold() for row in words for word in row]
    encodings = iter(tokenizer.backend_tokenizer.encode_batch_fast(normalized, add_special_tokens=False))
    targets = []
    for row in words:
        entries = _attach_punctuation([(word, [label for label in next(encodings).ids if label != blank]) for word in row])
        labels = [label for _, ids in entries for label in ids]
        columns = sorted(set(labels)) + [blank]
        indexes = {label: index for index, label in enumerate(columns)}
        repeats = sum(a == b for a, b in zip(labels, labels[1:]))
        targets.append(Targets(entries, columns, [indexes[label] for label in labels], repeats))
    return targets


def time_words(proc: Any, words: Words, spans: list[Span], lengths: list[int], boundary: Tensor | None) -> tuple[list[tuple[str, float, float]], str | None]:
    hop = proc.feature_extractor.hop_length / proc.feature_extractor.sampling_rate
    words_with_labels = [(word, len(labels)) for word, labels in words if labels]
    ends = list(accumulate(count for _, count in words_with_labels))
    anchors = [(spans[start][0], spans[end - 1][1]) for start, end in zip([0, *ends], ends)]
    limit = sum(lengths)
    error = None
    if boundary is not None and anchors:
        scores = boundary.numpy().astype(np.float64)
        scores = np.concatenate((scores, scores[-1:]))
        refined = place_boundaries(
            scores, np.asarray(anchors, dtype=np.int64), proc.word_boundary_window_frames, proc.word_boundary_penalty, proc.word_boundary_min_duration_frames
        )
        if refined is not None:
            anchors = [tuple(span) for span in refined.tolist()]
        else:
            error = (
                f"Infeasible word boundary placement: {len(anchors)} words in {limit} spectrogram frames "
                f"with `word_boundary_min_duration_frames={proc.word_boundary_min_duration_frames}` and "
                f"`word_boundary_window_frames={proc.word_boundary_window_frames}`; the words keep the word timestamp head's times."
            )
    return [(word, start * hop, min(end, limit) * hop) for (word, _), (start, end) in zip(words_with_labels, anchors, strict=True)], error


def align_chunk(proc: Any, target: Targets, scores: Tensor, length: int, boundary: Tensor | None) -> Alignment:
    if not target.ids:
        return [], [], None
    frames = len(scores)
    required = len(target.ids) + target.repeats
    if frames * 2 < required:
        return (
            [],
            _unaligned_words(target.words),
            (f"{frames} frames are too few for {len(target.ids)} CTC labels with {target.repeats} adjacent repeats, even with each frame split in two."),
        )
    split = 1 if frames >= required else 2
    step = proc.subsampling_factor // split
    if split == 2:
        scores = scores.repeat_interleave(2, dim=0)
    path, confidence = forced_align(scores[None], torch.tensor([target.ids]), blank=target.blank)
    spans = [(s.start * step, s.end * step) for s in merge_tokens(path[0], confidence[0], blank=target.blank)]
    timed, error = time_words(proc, target.words, spans, [length], boundary)
    return timed, [], error


def align_across_chunks(proc: Any, target: Targets, scores: list[Tensor], lengths: list[int], boundaries: list[Tensor] | None) -> Alignment:
    spans = []
    first_chunk = first_label = 0
    frames = list(map(len, scores))
    for cut in range(1, len(scores) + 1):
        if first_label == len(target.ids):
            break
        stop = min(cut + 2, len(scores))
        reaches_end = stop == len(scores)
        window = torch.cat(scores[first_chunk:stop])
        labels = target.ids[first_label:] if reaches_end else target.ids[first_label : first_label + len(window)]
        required = len(labels) + sum(a == b for a, b in zip(labels, labels[1:]))
        if not reaches_end or len(window) < required:
            window = torch.cat((window, window.new_zeros(required, window.shape[1])))
        path, confidence = forced_align(window[None], torch.tensor([labels]), blank=target.blank)
        end = sum(frames[first_chunk:cut])
        if cut < len(scores) and not path[0, end - 1] == path[0, end] == target.blank:
            continue
        offset = sum(frames[:first_chunk])
        kept = merge_tokens(path[0, :end], confidence[0, :end], blank=target.blank)
        spans.extend((span.start + offset, span.end + offset) for span in kept)
        first_chunk, first_label = cut, first_label + len(kept)
    words = []
    count = 0
    for word, labels in target.words:
        if count + len(labels) > len(spans):
            break
        count += len(labels)
        words.append((word, labels))
    boundary = torch.cat(boundaries) if boundaries is not None else None
    timed, error = time_words(proc, words, proc._spectrogram_spans(spans[:count], lengths, frames), lengths, boundary)
    unaligned = _unaligned_words(target.words, first=len(timed))
    if unaligned:
        message = f"The last {len(unaligned)} words of the text could not be aligned; it may not match the audio."
        error = message if error is None else f"{message} {error}"
    return timed, unaligned, error


def chunk_alignment_scores(
    proc: Any,
    engine: Transcriber,
    inputs: TranscriptionInputs,
    states: dict[str, Tensor],
    targets: list[Targets],
    resolution: int,
) -> list[ChunkAlignmentScores]:
    mask = inputs["attention_mask"]
    width = max(len(target.columns) for target in targets)
    columns = [target.columns + [target.columns[-1]] * (width - len(target.columns)) for target in targets]
    probabilities, boundaries = engine.alignment_scores(inputs["input_features"], mask, states, torch.tensor(columns, device=mask.device), resolution)
    lengths = mask.sum(-1).tolist()
    counts = [-(-length // proc.subsampling_factor) for length in lengths]
    if boundaries is not None:
        boundaries = logsigmoid(boundaries.float())
    return [
        ChunkAlignmentScores(
            probabilities[row, : counts[row], : len(target.columns)].contiguous(),
            length,
            boundaries[row, :length] if boundaries is not None else None,
        )
        for row, (target, length) in enumerate(zip(targets, lengths, strict=True))
    ]


def align_word_chunks(proc: Any, target: Targets, scores: list[ChunkAlignmentScores]) -> Alignment:
    if len(scores) == 1:
        score = scores[0]
        return align_chunk(proc, target, score.probabilities, score.length, score.boundaries)
    boundaries = [score.boundaries for score in scores if score.boundaries is not None]
    return align_across_chunks(proc, target, [score.probabilities for score in scores], [score.length for score in scores], boundaries or None)


def align_words(
    proc: Any,
    engine: Transcriber,
    inputs: TranscriptionInputs,
    states: dict[str, Tensor],
    texts: list[str],
    languages: list[str | None],
    resolution: int,
    *,
    reference: bool = False,
) -> list[dict[str, Any]]:
    chunks = inputs["audio_chunk_index"]
    groups = list(_rows_by_audio(chunks).values()) if reference else [[row] for row in range(len(chunks))]
    targets = make_targets(proc, texts, languages)
    row_targets = dict.fromkeys(range(len(chunks)), targets[0])
    for rows, target in zip(groups, targets, strict=True):
        for row in rows:
            row_targets[row] = target
    scores = chunk_alignment_scores(proc, engine, inputs, states, list(row_targets.values()), resolution)
    mask_cpu = inputs["attention_mask"].cpu()
    aligned = []
    for rows, target in zip(groups, targets, strict=True):
        aligned.append(align_word_chunks(proc, target, [scores[row] for row in rows]))
    if reference:
        alignment_mask = torch.nn.utils.rnn.pad_sequence([torch.cat([mask_cpu[row, : scores[row].length] for row in rows]) for rows in groups], batch_first=True)
        return proc._audio_outputs(texts, languages, aligned, alignment_mask, None)
    return proc._audio_outputs(texts, languages, aligned, mask_cpu, chunks)
