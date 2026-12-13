# ---------------------------------------------------------
# Turn one or more audio files into text with Cohere Transcribe 2 on your NVIDIA GPU.
# The model runs locally without a Cohere API key. Use --batch-size to control decoder batch size.
# $ python examples/transcribe.py first.wav second.wav --language en --batch-size 16
# ---------------------------------------------------------
import argparse

from cohere import CohereTranscribe2Client


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="+")
    parser.add_argument("--model", default="cohere-transcribe-2.0-nano")
    parser.add_argument("--language", default="auto")
    parser.add_argument("--batch-size", type=int, help="Maximum decoder batch size (default: 16)")
    args = parser.parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be a positive integer")
    client = CohereTranscribe2Client()
    for response in client.audio.transcriptions.create_batch(model=args.model, language=args.language, files=args.audio, temperature=0, batch_size=args.batch_size):
        print(response.text)


if __name__ == "__main__":
    main()
