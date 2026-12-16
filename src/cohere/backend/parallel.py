from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from functools import partial
from heapq import heapify, heappop, heappushpop
from itertools import accumulate, islice
from pathlib import Path

import torch
from torch import Tensor
from torch.multiprocessing import get_context

from .batching import BatchRequest, BatchResults, ChunkResult, finish_alignments, infer_batch
from .features import AudioChunk, CudaFeatures
from .models import processor
from .runtime import Transcriber

ChunkSpan = tuple[int, int | None, int, int]
PackedAudio = tuple[Tensor, list[ChunkSpan]]


def batch_priority(batch: list[AudioChunk]) -> int:
    return max(len(chunk.waveform) for chunk in batch) ** 2 * len(batch)


def prioritize_batches(batches: Iterator[list[AudioChunk]], lookahead: int) -> Iterator[list[AudioChunk]]:
    ranked = ((-batch_priority(batch), order, batch) for order, batch in enumerate(batches))
    waiting = list(islice(ranked, lookahead))
    heapify(waiting)
    for entry in ranked:
        yield heappushpop(waiting, entry)[2]
    while waiting:
        yield heappop(waiting)[2]


class SharedAudio:
    def __init__(self) -> None:
        self.samples = torch.empty(0, dtype=torch.float32, device="cpu")

    def pack(self, batch: list[AudioChunk]) -> PackedAudio:
        ends = list(accumulate(len(chunk.waveform) for chunk in batch))
        size = ends[-1]
        capacity = self.samples.numel()
        if capacity < size:
            self.samples = torch.empty(max(size, capacity + capacity // 2), dtype=torch.float32, device="cpu").share_memory_()
        samples = self.samples[:size]
        waveform = samples.numpy()
        for chunk, start, end in zip(batch, [0, *ends[:-1]], ends, strict=True):
            waveform[start:end] = chunk.waveform
        return samples, [(chunk.owner, chunk.index, chunk.start_sample, end) for chunk, end in zip(batch, ends, strict=True)]


class DeviceWorker:
    def __init__(self, device: int, runtime: partial[Transcriber]) -> None:
        torch.cuda.set_device(device)
        torch.set_num_threads(1)
        self.runtime = runtime
        self.engine: Transcriber | None = None
        self.features: CudaFeatures | None = None

    @torch.inference_mode()
    def infer(self, path: Path, samples: Tensor, spans: list[ChunkSpan], request: BatchRequest) -> list[ChunkResult]:
        if self.engine is None or self.engine.path != path:
            self.engine = None
            self.features = None
            engine = self.runtime(path)
            self.features = CudaFeatures(processor(path), engine.batch_size)
            self.engine = engine
        assert self.features is not None
        waveform = samples.numpy()
        starts = [0, *(span[-1] for span in spans[:-1])]
        batch = [AudioChunk(owner, index, offset, waveform[start:end]) for (owner, index, offset, end), start in zip(spans, starts, strict=True)]
        rows, alignment = infer_batch(self.features, self.engine, batch, request)
        if alignment is not None:
            finish_alignments(self.features.processor, rows, *alignment)
        return rows


_worker: DeviceWorker | None = None


def initialize_worker(device: int, runtime: partial[Transcriber]) -> None:
    global _worker
    _worker = DeviceWorker(device, runtime)


def run_worker(path: Path, samples: Tensor, spans: list[ChunkSpan], request: BatchRequest) -> list[ChunkResult]:
    assert _worker is not None
    return _worker.infer(path, samples, spans, request)


class DevicePool:
    def __init__(self, devices: tuple[int, ...], runtime: partial[Transcriber]) -> None:
        self.workers = [ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"), initializer=initialize_worker, initargs=(device, runtime)) for device in devices]
        self.buffers = [SharedAudio() for _ in range(len(devices) + 1)]

    def run_batches(self, path: Path, batches: Iterator[list[AudioChunk]], request: BatchRequest) -> BatchResults:
        pending: dict[Future[list[ChunkResult]], tuple[ProcessPoolExecutor, SharedAudio]] = {}
        available = self.buffers.copy()
        ranked = iter(prioritize_batches(batches, max(16, 2 * len(self.workers))))

        def stage() -> tuple[SharedAudio, PackedAudio] | None:
            batch = next(ranked, None)
            if batch is None:
                return None
            buffer = available.pop()
            return buffer, buffer.pack(batch)

        def submit(worker: ProcessPoolExecutor, staged: tuple[SharedAudio, PackedAudio]) -> None:
            buffer, (samples, spans) = staged
            pending[worker.submit(run_worker, path, samples, spans, request)] = worker, buffer

        # ---------------------------------------------------------
        # Pack the next batch while workers run. Recycle a worker's audio
        # buffer only after its future completes.
        # ---------------------------------------------------------
        try:
            for worker in self.workers:
                staged = stage()
                if staged is None:
                    break
                submit(worker, staged)
            staged = stage()
            while pending:
                completed, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in completed:
                    worker, buffer = pending.pop(future)
                    available.append(buffer)
                    rows = future.result()
                    if staged is not None:
                        submit(worker, staged)
                        staged = stage()
                    yield rows
        finally:
            for future in pending:
                future.cancel()
            wait(pending)

    def close(self) -> None:
        for worker in self.workers:
            worker.shutdown(cancel_futures=True)
        self.workers.clear()
        self.buffers.clear()
