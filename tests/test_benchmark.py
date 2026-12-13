import csv
import json
from io import StringIO
from pathlib import Path

from benchmarks.fleurs import SUBSETS, normalize
from benchmarks.report import comparison


def test_normalization() -> None:
    assert normalize("  Ｈｅｌｌｏ、 世界! ") == normalize("hello世界")
    assert normalize("é") == normalize("e\u0301")


def test_weighted_aggregate(tmp_path: Path) -> None:
    for backend, seconds in [("transformers", 4), ("tensorrt", 2)]:
        for lang in SUBSETS:
            info = {
                "chars": 100 if lang == "en" else 10,
                "edits": 1,
                "seconds": 10,
                "time": seconds,
                "samples": 2,
            }
            (tmp_path / f"m-{backend}-{lang}.json").write_text(json.dumps(info))
    out = StringIO()
    comparison(tmp_path, "m", out)
    rows = list(csv.DictReader(StringIO(out.getvalue())))
    assert len(rows) == len(SUBSETS) + 1
    assert rows[-1]["TensorRT CER"] == f"{len(SUBSETS) / (90 + 10 * len(SUBSETS)):.6%}"
    assert float(rows[-1]["Speedup"]) == 2
    assert float(rows[-1]["TensorRT RTF"]) == 0.2
