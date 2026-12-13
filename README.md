# Cohere Transcribe 2 TensorRT

Transcribe audio locally with Cohere Transcribe 2 or Transcribe 2 Nano using NVIDIA TensorRT. A Cohere API key is not required.

## Installation

Python 3.11 or later, an NVIDIA CUDA GPU, and a driver compatible with CUDA 13 are required.

```bash
python -m pip install "cohere-transcribe-trt @ git+https://github.com/KeisukeMiyamoto1324/cohere-transcribe-trt.git"
```

The first request downloads the model from Hugging Face and builds TensorRT engines. To provide a Hugging Face token, put `HF_TOKEN=your_token` in a `.env` file in the current directory. Once the model and engines are cached, set `HF_HUB_OFFLINE=1` before starting Python to use them offline.

## Transcribe audio

```python
from cohere import CohereTranscribe2Client

client = CohereTranscribe2Client()
result = client.audio.transcriptions.create(
    model="cohere-transcribe-2.0-nano",
    file="speech.wav",
    language="en",
)
print(result.text)
```

Choose `cohere-transcribe-2.0` for the larger model. Set `language="auto"` for automatic language selection. The supported language codes are `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, and `zh`.

## Transcribe a batch

```python
results = client.audio.transcriptions.create_batch(
    model="cohere-transcribe-2.0-nano",
    files=["first.wav", "second.wav"],
    language=["en", "auto"],
    transcript_mode="clean",
    batch_size=16,
)
for result in results:
    print(result.text)
```

The default `transcript_mode="verbatim"` retains fillers and repetitions. Use `"clean"` to remove them. The default decoder batch size is 16. Larger sizes require more GPU memory and a new TensorRT engine on first use.

## Word timestamps

```python
result = client.audio.transcriptions.create(
    model="cohere-transcribe-2.0-nano",
    file="speech.wav",
    language="en",
    timestamp_resolution=10,
)
print(result.text)
for word in result.chunks or []:
    print(word.text, word.timestamp)
```

Choose a timestamp resolution of 10 or 80 milliseconds. Japanese and Chinese timestamps are per token.

## Align an existing transcript

```python
result = client.audio.transcriptions.align(
    model="cohere-transcribe-2.0-nano",
    file="speech.wav",
    language="en",
    text="Words spoken in the recording.",
)
for word in result.chunks or []:
    print(word.text, word.timestamp)
print(result.unaligned_words, result.alignment_error)
```

Additional examples for decoding and batch processing are available in [examples](examples/).
