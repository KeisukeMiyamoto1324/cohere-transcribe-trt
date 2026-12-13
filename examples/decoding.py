# ---------------------------------------------------------
# Choose how Cohere Transcribe 2 Nano selects words when transcribing audio on an NVIDIA GPU.
# Beam search compares several candidates. Temperature sampling adds randomness to the output.
# $ python examples/decoding.py speech.wav --num-beams 3
# ---------------------------------------------------------
import argparse

from cohere import CohereTranscribe2Client


def main() -> None:
    parser = argparse.ArgumentParser(description="Choose beam search or temperature sampling for transcription.")
    parser.add_argument("audio")
    parser.add_argument("--language", default="auto")
    decoding = parser.add_mutually_exclusive_group()
    decoding.add_argument("--num-beams", type=int, choices=range(1, 17), default=1, metavar="1–16")
    decoding.add_argument("--temperature", type=float, default=0.0)
    args = parser.parse_args()

    api = CohereTranscribe2Client().audio.transcriptions
    result = api.create(model="cohere-transcribe-2.0-nano", file=args.audio, language=args.language, num_beams=args.num_beams, temperature=args.temperature)
    print(result.text)


if __name__ == "__main__":
    main()
