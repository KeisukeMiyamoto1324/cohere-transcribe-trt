# ---------------------------------------------------------
# Transcribe a file with Cohere Transcribe 2 Nano from a Python asyncio application.
# The model runs locally on an NVIDIA GPU while the app awaits the result.
# $ python examples/async_transcribe.py speech.wav --language en
# ---------------------------------------------------------
import argparse
import asyncio

from cohere import AsyncClientV2


async def transcribe(audio: str, language: str) -> None:
    api = AsyncClientV2().audio.transcriptions
    result = await api.create(model="cohere-transcribe-2.0-nano", file=audio, language=language)
    print(result.text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe a file using the asynchronous client.")
    parser.add_argument("audio")
    parser.add_argument("--language", default="auto")
    args = parser.parse_args()
    asyncio.run(transcribe(args.audio, args.language))


if __name__ == "__main__":
    main()
