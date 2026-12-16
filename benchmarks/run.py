import argparse
import hashlib
import json
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from dataclasses import replace
from functools import partial
from itertools import accumulate, chain, islice
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from rapidfuzz.distance import Levenshtein
from transformers import AutoModelForSpeechSeq2Seq

from cohere.audio.transcriptions.types import AudioTranscriptionsCreateResponse
from cohere.backend.batching import BatchOptions, RunBatches, infer_batches, run_local_batches
from cohere.backend.features import AudioChunk, AudioFeatures, CudaFeatures
from cohere.backend.models import NVFP4_REVISIONS, REVISIONS, model_name, processor, snapshot
from cohere.backend.parallel import DevicePool
from cohere.backend.runtime import Transcriber
from cohere.backend.word_alignment import align_words

from .fleurs import SUBSETS, normalize, samples


class LanguageBatches(AudioFeatures):
    def __init__(self, proc: Any, counts: list[int]) -> None:
        super().__init__(proc)
        self.counts = counts

    def batches(self, waves: Iterable[NDArray[np.float32]], size: int) -> Iterator[list[AudioChunk]]:
        stream = iter(waves)
        offset = 0
        for count in self.counts:
            for batch in super().batches(islice(stream, count), size):
                yield [replace(chunk, owner=chunk.owner + offset) for chunk in batch]
            offset += count


def score_outputs(
    waves: tuple[NDArray[np.float32], ...],
    refs: tuple[str, ...],
    outputs: list[AudioTranscriptionsCreateResponse],
    resolution: int | None,
) -> dict[str, Any]:
    row = {
        "samples": len(waves),
        "seconds": sum(map(len, waves)) / 16000,
        "edits": sum(Levenshtein.distance(ref, normalize(output.text)) for ref, output in zip(refs, outputs, strict=True)),
        "chars": sum(map(len, refs)),
    }
    if resolution is not None:
        row.update(
            timed_samples=sum(bool(output.chunks) for output in outputs),
            alignment_errors=sum(output.alignment_error is not None for output in outputs),
            timed_units=sum(len(output.chunks or ()) for output in outputs),
        )
    return row


def evaluate_devices(
    path: Path,
    model: str,
    proc: Any,
    devices: list[int],
    data: Path | None,
    results: Path,
    languages: list[str],
    runtime: partial[Transcriber],
    batch_size: int,
    resolution: int | None,
    continuous: bool,
) -> None:
    if len(set(devices)) != len(devices) or any(not 0 <= device < torch.cuda.device_count() for device in devices):
        raise ValueError("--devices requires unique, available CUDA device indices")
    features = AudioFeatures(proc)
    config = json.loads((path / "config.json").read_text())
    options = BatchOptions(batch_size, 0.0, 1, resolution, None)
    with ExitStack() as resources:
        run: RunBatches
        if len(devices) == 1:
            resources.enter_context(torch.cuda.device(devices[0]))
            engine = runtime(path)
            run = partial(run_local_batches, CudaFeatures(proc, batch_size), engine)
        else:
            pool = DevicePool(tuple(devices), runtime)
            resources.callback(pool.close)
            run = partial(pool.run_batches, path)
        parallel = len(devices) > 1
        groups = [languages] if continuous else [[language] for language in languages]
        for group in groups:
            items = [samples(language, data) for language in group]
            counts = [len(rows) for rows in items]
            waves, refs = zip(*chain.from_iterable(items), strict=True)
            input_languages = [language for language, count in zip(group, counts, strict=True) for _ in range(count)]
            warmup = batch_size * len(devices)
            infer_batches(features, run, iter(waves[:warmup]), input_languages[:warmup], "verbatim", model, path.name, config["pad_token_id"], options, decode_early=parallel)
            timed_features = LanguageBatches(proc, counts) if continuous else features
            start = perf_counter()
            outputs = infer_batches(timed_features, run, iter(waves), input_languages, "verbatim", model, path.name, config["pad_token_id"], options, decode_early=parallel)
            duration = perf_counter() - start
            row = score_outputs(waves, refs, outputs, resolution)
            row.update(end_to_end_time=duration, devices=devices)
            label = "overall" if continuous else group[0]
            if continuous:
                ends = list(accumulate(counts, initial=0))
                row["languages"] = {
                    language: score_outputs(waves[left:right], refs[left:right], outputs[left:right], resolution)
                    for language, left, right in zip(group, ends[:-1], ends[1:], strict=True)
                }
            print(model, "tensorrt", label, row, flush=True)
            (results / f"{model}-tensorrt-{label}.json").write_text(json.dumps(row))


@torch.inference_mode()
def evaluate(
    model: str,
    backend: str,
    data: Path | None,
    results: Path,
    languages: list[str],
    batch_size: int = 16,
    max_batch_size: int | None = None,
    encoder_batch_size: int | None = None,
    timestamp_resolution: int | None = None,
    devices: list[int] | None = None,
    continuous: bool = False,
) -> None:
    model = model_name(model)
    if model in NVFP4_REVISIONS and backend != "tensorrt":
        raise ValueError("NVFP4 checkpoints require the TensorRT backend")
    if timestamp_resolution is not None and backend != "tensorrt":
        raise ValueError("Timestamp benchmarking requires the TensorRT backend")
    if devices is not None and backend != "tensorrt":
        raise ValueError("--devices requires the TensorRT backend")
    if continuous and devices is None:
        raise ValueError("--continuous requires --devices")
    if batch_size != 16:
        results /= f"batch-{batch_size}"
    if timestamp_resolution is not None:
        results /= f"timestamps-{timestamp_resolution}ms"
    if devices is not None:
        results /= "devices-" + "-".join(map(str, devices))
    if continuous:
        results /= "continuous"
    results.mkdir(exist_ok=True, parents=True)
    path = snapshot(model)
    proc = processor(path)
    runtime = partial(
        Transcriber,
        batch_size=batch_size,
        max_batch_size=batch_size if max_batch_size is None else max_batch_size,
        encoder_batch_size=encoder_batch_size,
    )
    if devices is not None:
        evaluate_devices(path, model, proc, devices, data, results, languages, runtime, batch_size, timestamp_resolution, continuous)
        return
    engine: Any
    if backend == "transformers":
        engine = AutoModelForSpeechSeq2Seq.from_pretrained(str(path), dtype=torch.float16, local_files_only=True).eval().to("cuda")
        gpu_features = None
    else:
        gpu_features = CudaFeatures(proc, batch_size)
        engine = runtime(path)

    def prepare(waves: list[NDArray[np.float32]], language: str) -> Any:
        if gpu_features is not None:
            return gpu_features.prepare(waves, language)
        return proc.apply_transcription_request(waves, language=language).to("cuda", dtype=torch.float16)

    for language in languages:
        items = samples(language, data)
        seconds = sum(len(wave) for wave, _ in items) / 16000
        elapsed = end_to_end = 0.0
        max_chunks = 0
        peak_used_bytes = 0
        edits = chars = 0
        timed_samples = alignment_errors = timed_units = 0
        timestamps_hash = hashlib.sha256()
        for batch, i in enumerate(chain((0,), range(0, len(items), batch_size))):
            waves, refs = zip(*items[i : i + batch_size])
            torch.cuda.synchronize()
            batch_start = perf_counter()
            inputs = prepare(list(waves), language)
            torch.cuda.synchronize()
            start = perf_counter()
            if timestamp_resolution is None:
                ids = engine.generate(**inputs)
            else:
                ids, states = engine.run(inputs["input_features"], inputs["attention_mask"], inputs["decoder_input_ids"], 0.0, 1, timestamp_resolution)
                assert ids is not None
            torch.cuda.synchronize()
            inference = perf_counter() - start
            ids_cpu = ids.cpu()
            texts = proc.decode(
                ids_cpu,
                skip_special_tokens=True,
                audio_chunk_index=inputs["audio_chunk_index"],
            )
            if timestamp_resolution is not None:
                rows = proc.decode(ids_cpu, skip_special_tokens=True)
                timestamps = align_words(proc, engine, inputs, states, rows, [language] * len(rows), timestamp_resolution)
            duration = perf_counter() - batch_start
            if batch == 0:
                continue
            if timestamp_resolution is not None:
                timed_samples += sum(bool(output["chunks"]) for output in timestamps)
                alignment_errors += sum(output["alignment_error"] is not None for output in timestamps)
                timed_units += sum(len(output["chunks"]) for output in timestamps)
                timestamps_hash.update(json.dumps(timestamps, sort_keys=True).encode())
            elapsed += inference
            end_to_end += duration
            max_chunks = max(max_chunks, len(inputs["input_features"]))
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            peak_used_bytes = max(peak_used_bytes, total_bytes - free_bytes)
            for ref, text in zip(refs, texts, strict=True):
                edits += Levenshtein.distance(ref, normalize(text))
                chars += len(ref)
            if i % 160 == 0:
                print(language, i, elapsed, edits / chars, flush=True)
        row = {
            "samples": len(items),
            "seconds": seconds,
            "edits": edits,
            "chars": chars,
            "time": elapsed,
            "end_to_end_time": end_to_end,
            "max_chunks": max_chunks,
            "peak_used_mib": round(peak_used_bytes / 2**20),
        }
        if timestamp_resolution is not None:
            row.update(timed_samples=timed_samples, alignment_errors=alignment_errors, timed_units=timed_units, timestamps_sha256=timestamps_hash.hexdigest())
        print(model, backend, language, row, flush=True)
        (results / f"{model}-{backend}-{language}.json").write_text(json.dumps(row))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=(*REVISIONS, *NVFP4_REVISIONS))
    parser.add_argument("backend", choices=("transformers", "tensorrt"))
    parser.add_argument("--data", type=Path)
    parser.add_argument("--results", type=Path, default=Path("benchmarks/results"))
    parser.add_argument("--languages", nargs="+", choices=SUBSETS, default=list(SUBSETS))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-batch-size", type=int)
    parser.add_argument("--encoder-batch-size", type=int)
    parser.add_argument("--devices", nargs="+", type=int)
    parser.add_argument("--continuous", action="store_true")
    parser.add_argument("--timestamp-resolution", type=int, choices=(10, 80))
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    torch.set_num_threads(4)
    evaluate(**vars(args))
