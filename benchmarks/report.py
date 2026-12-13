import csv
import json
from pathlib import Path
from typing import TextIO

from cohere.backend.models import REVISIONS

from .fleurs import SUBSETS


def comparison(results: Path, model: str, output: TextIO) -> None:
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        [
            "Language",
            "Transformers CER",
            "TensorRT CER",
            "Transformers Time",
            "TensorRT Time",
            "Speedup",
            "Transformers RTF",
            "TensorRT RTF",
            "Samples",
            "Audio Seconds",
        ]
    )
    values = {}
    for backend in ("transformers", "tensorrt"):
        records = {
            lang: json.loads((results / f"{model}-{backend}-{lang}.json").read_text())
            for lang in SUBSETS
        }
        records["Overall"] = {
            key: sum(row[key] for row in records.values())
            for key in ("samples", "seconds", "edits", "chars", "time")
        }
        values[backend] = records
    for lang in [*SUBSETS, "Overall"]:
        a, b = values["transformers"][lang], values["tensorrt"][lang]
        if any(a[key] != b[key] for key in ("chars", "seconds", "samples")):
            raise ValueError(f"Dataset mismatch in {lang}")
        writer.writerow(
            [
                lang,
                f"{a['edits'] / a['chars']:.6%}",
                f"{b['edits'] / b['chars']:.6%}",
                f"{a['time']:.6f}",
                f"{b['time']:.6f}",
                f"{a['time'] / b['time']:.4f}",
                f"{a['time'] / a['seconds']:.8f}",
                f"{b['time'] / b['seconds']:.8f}",
                a["samples"],
                f"{a['seconds']:.6f}",
            ]
        )


if __name__ == "__main__":
    for model in REVISIONS:
        with Path(f"benchmarks/{model}.csv").open("w", newline="") as output:
            comparison(Path("benchmarks/results"), model, output)
