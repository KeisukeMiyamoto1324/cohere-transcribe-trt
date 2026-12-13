import argparse

from cohere import ClientV2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", nargs="+")
    parser.add_argument("--model", default="cohere-transcribe-2.0-nano")
    parser.add_argument("--language", default="auto")
    args = parser.parse_args()
    client = ClientV2()
    for response in client.audio.transcriptions.create_batch(
        model=args.model, language=args.language, files=args.audio, temperature=0
    ):
        print(response.text)


if __name__ == "__main__":
    main()
