# ---------------------------------------------------------
# Compare two styles of speech-to-text using Cohere Transcribe 2 Nano on an NVIDIA GPU.
# Verbatim keeps fillers and repetitions. Clean removes them from the transcript.
# $ python examples/transcript_modes.py speech.wav --language en
# ---------------------------------------------------------
import argparse
from typing import Literal

from cohere import CohereTranscribe2Client


def main() -> None:
    parser = argparse.ArgumentParser(description="Print the verbatim and clean transcripts of the same recording.")
    parser.add_argument("audio")
    parser.add_argument("--language", default="auto")
    args = parser.parse_args()

    api = CohereTranscribe2Client().audio.transcriptions
    modes: tuple[Literal["verbatim"], Literal["clean"]] = ("verbatim", "clean")
    for mode in modes:
        result = api.create(model="cohere-transcribe-2.0-nano", file=args.audio, language=args.language, transcript_mode=mode)
        print(f"{mode}\n{result.text}")


if __name__ == "__main__":
    main()
