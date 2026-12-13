import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from cohere.backend.models import REVISIONS, processor, snapshot
from cohere.backend.runtime import Transcriber

from .fleurs import samples


@torch.inference_mode()
def compare(model: str, data: Path | None) -> None:
    path = snapshot(model)
    engine = Transcriber(path)
    items = samples("en", data)
    waves = [wave for wave, _ in items[300:316]]
    inputs = (
        processor(path)
        .apply_transcription_request(waves, language="en")
        .to("cuda", dtype=torch.float16)
    )
    times: dict[bool, list[float]] = {False: [], True: []}
    reference = engine.generate(**inputs)
    for use_graphs in [False, True] * 6:
        engine.graphs = use_graphs
        torch.cuda.synchronize()
        start = perf_counter()
        ids = engine.generate(**inputs)
        torch.cuda.synchronize()
        times[use_graphs].append(perf_counter() - start)
        torch.testing.assert_close(ids, reference)
    for enabled, runs in times.items():
        print(model, enabled, median(runs[1:]), runs, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    for name in REVISIONS:
        compare(name, args.data)
