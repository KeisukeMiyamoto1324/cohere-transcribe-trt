# ---------------------------------------------------------
# Match an existing transcript to the recording with Cohere Transcribe 2 Nano on an NVIDIA GPU.
# The output shows when each matched word was spoken and lists words the model could not place.
# $ python examples/forced_alignment.py speech.wav "Words spoken in the file." --language en
# ---------------------------------------------------------
import argparse

from cohere import CohereTranscribe2Client


def main() -> None:
    parser = argparse.ArgumentParser(description="Find word timestamps for a transcript you already have.")
    parser.add_argument("audio")
    parser.add_argument("transcript")
    parser.add_argument("--language", default="auto")
    args = parser.parse_args()

    api = CohereTranscribe2Client().audio.transcriptions
    result = api.align(model="cohere-transcribe-2.0-nano", file=args.audio, language=args.language, text=args.transcript)
    for chunk in result.chunks or ():
        start, end = chunk.timestamp
        print(f"{start:.2f}–{end:.2f} s  {chunk.text}")
    for word in result.unaligned_words or ():
        print(f"Unaligned word {word.index + 1}  {word.text}")
    if result.alignment_error:
        print(result.alignment_error)


if __name__ == "__main__":
    main()
