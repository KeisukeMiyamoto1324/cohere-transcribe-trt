# ---------------------------------------------------------
# Transcribe two recordings in one batch with Cohere Transcribe 2 Nano on an NVIDIA GPU.
# Set a separate language for each recording. Use auto to let the model detect a language.
# $ python examples/mixed_languages.py english.wav french.wav --languages en fr
# ---------------------------------------------------------
import argparse

from cohere import CohereTranscribe2Client


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe two files and choose the language of each file.")
    parser.add_argument("files", nargs=2)
    parser.add_argument("--languages", nargs=2, default=["en", "auto"])
    args = parser.parse_args()

    api = CohereTranscribe2Client().audio.transcriptions
    results = api.create_batch(model="cohere-transcribe-2.0-nano", files=args.files, language=args.languages)
    for file, result in zip(args.files, results, strict=True):
        print(f"{file}\n{result.text}")


if __name__ == "__main__":
    main()
