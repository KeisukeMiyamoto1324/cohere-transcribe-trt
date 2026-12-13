import io
import tarfile
import unicodedata
from pathlib import Path

import numpy as np
import soundfile as sf
from huggingface_hub import hf_hub_download

from cohere.backend.models import hub_token

SUBSETS = {
    "ar": "ar_eg",
    "de": "de_de",
    "el": "el_gr",
    "en": "en_us",
    "es": "es_419",
    "fr": "fr_fr",
    "it": "it_it",
    "ja": "ja_jp",
    "ko": "ko_kr",
    "nl": "nl_nl",
    "pl": "pl_pl",
    "pt": "pt_br",
    "vi": "vi_vn",
    "zh": "cmn_hans_cn",
}
REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(
        c
        for c in text
        if not c.isspace() and not unicodedata.category(c).startswith("P")
    )


def samples(language: str, directory: Path | None) -> list[tuple[np.ndarray, str]]:
    subset = SUBSETS[language]
    if directory is None:
        tsv, audio = (
            Path(
                hf_hub_download(
                    "google/fleurs",
                    f"data/{subset}/{filename}",
                    repo_type="dataset",
                    revision=REVISION,
                    token=hub_token(),
                )
            )
            for filename in ("test.tsv", "audio/test.tar.gz")
        )
    else:
        tsv, audio = directory / f"{subset}.tsv", directory / f"{subset}.tar"
    rows = [line.split("\t") for line in tsv.read_text().split("\n") if line]
    recordings = {}
    with tarfile.open(audio, "r|*") as archive:
        for entry in archive:
            if not entry.isfile():
                continue
            stream = archive.extractfile(entry)
            assert stream is not None
            waveform, rate = sf.read(io.BytesIO(stream.read()), dtype="float32")
            if rate != 16000 or waveform.ndim != 1:
                raise ValueError(entry.name)
            recordings[Path(entry.name).name] = waveform
    return sorted(
        [(recordings[row[1]], normalize(row[2])) for row in rows],
        key=lambda pair: len(pair[0]),
    )
