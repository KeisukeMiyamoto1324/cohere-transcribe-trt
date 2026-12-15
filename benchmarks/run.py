import argparse
import json
from itertools import chain
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from rapidfuzz.distance import Levenshtein
from transformers import AutoModelForSpeechSeq2Seq

from cohere.backend.models import NVFP4_REVISIONS, REVISIONS, model_name, processor, snapshot

from .fleurs import SUBSETS, normalize, samples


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
) -> None:
    model = model_name(model)
    if model in NVFP4_REVISIONS and backend != "tensorrt":
        raise ValueError("NVFP4 checkpoints require the TensorRT backend")
    path = snapshot(model)
    proc = processor(path)
    engine: Any
    if backend == "transformers":
        engine = AutoModelForSpeechSeq2Seq.from_pretrained(str(path), dtype=torch.float16, local_files_only=True).eval().to("cuda")
        gpu_features = None
    else:
        from cohere.backend.features import CudaFeatures
        from cohere.backend.runtime import Transcriber

        gpu_features = CudaFeatures(proc, batch_size)
        engine = Transcriber(
            path,
            batch_size=batch_size,
            max_batch_size=batch_size if max_batch_size is None else max_batch_size,
            encoder_batch_size=encoder_batch_size,
        )

    def prepare(waves: list[NDArray[np.float32]], language: str) -> Any:
        if gpu_features is not None:
            return gpu_features.prepare(waves, language)
        return proc.apply_transcription_request(waves, language=language).to("cuda", dtype=torch.float16)

    if batch_size != 16:
        results /= f"batch-{batch_size}"
    results.mkdir(exist_ok=True, parents=True)
    for language in languages:
        items = samples(language, data)
        seconds = sum(len(wave) for wave, _ in items) / 16000
        elapsed = end_to_end = 0.0
        max_chunks = 0
        peak_used_bytes = 0
        edits = chars = 0
        for batch, i in enumerate(chain((0,), range(0, len(items), batch_size))):
            waves, refs = zip(*items[i : i + batch_size])
            torch.cuda.synchronize()
            batch_start = perf_counter()
            inputs = prepare(list(waves), language)
            torch.cuda.synchronize()
            start = perf_counter()
            ids = engine.generate(**inputs)
            torch.cuda.synchronize()
            inference = perf_counter() - start
            texts = proc.decode(
                ids.cpu(),
                skip_special_tokens=True,
                audio_chunk_index=inputs["audio_chunk_index"],
            )
            duration = perf_counter() - batch_start
            if batch == 0:
                continue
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
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    torch.set_num_threads(4)
    evaluate(**vars(args))
