# ---------------------------------------------------------
# Transcribe an audio file locally with Cohere Transcribe 2 Nano on an NVIDIA GPU.
# Print the start and end of each recognized word in seconds. Japanese and Chinese use tokens.
# $ python examples/word_timestamps.py speech.wav --language en --resolution 10
# ---------------------------------------------------------
import argparse

from cohere import CohereTranscribe2Client


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe audio and print word timestamps.")
    parser.add_argument("audio")
    parser.add_argument("--language", default="auto")
    parser.add_argument("--resolution", type=int, choices=(10, 80), default=10, help="Timestamp resolution in milliseconds")
    args = parser.parse_args()

    api = CohereTranscribe2Client().audio.transcriptions
    result = api.create(model="cohere-transcribe-2.0-nano", file=args.audio, language=args.language, timestamp_resolution=args.resolution)
    print(result.text)
    for chunk in result.chunks or ():
        start, end = chunk.timestamp
        print(f"{start:.2f}–{end:.2f} s  {chunk.text}")
    if result.alignment_error:
        print(result.alignment_error)


if __name__ == "__main__":
    main()
