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

Long recordings are split automatically near quiet points. The client keeps only a limited number of chunks ready for inference, returns one result per input file, and reports timestamps on the original recording's timeline.

## Transcribe in-memory audio

```python
api = client.audio.transcriptions
result = api.create(model="cohere-transcribe-2.0-nano", audio=waveform, sample_rate=48000)
results = api.create_batch(
    model="cohere-transcribe-2.0-nano",
    audios=[waveform, "second.wav"],
    sample_rate=48000,
)
```

Pass normalized floating-point or `int16` PCM arrays shaped `(samples,)` or `(samples, channels)`. The client averages channels and resamples the waveform to the model's input rate as needed. In a mixed batch, `sample_rate` applies to arrays and each file supplies its own rate. Use the same `audio` and `audios` arguments with `align` and `align_batch`.

## Use multiple GPUs

Set `devices` on the client to select CUDA device indices as seen by the process. For example, `devices=[1]` selects one GPU and `devices=[0, 1]` distributes audio chunk batches across two GPUs. Omitting `devices` uses the current CUDA device. Each GPU holds its own copy of the model and builds its own TensorRT plans. `batch_size` is the decoder batch size per GPU. Results follow input file order.

With multiple GPUs, the client prioritizes higher-cost batches from a limited window and prepares the next batch while the GPUs work. A single `create_batch` call can supply one language per file to keep the workers busy across languages.

Run multi-GPU calls inside the entry-point guard because CUDA workers start in separate Python processes. The context manager stops the workers when the client is finished.

```python
from cohere import CohereTranscribe2Client

if __name__ == "__main__":
    with CohereTranscribe2Client(devices=[0, 1]) as client:
        results = client.audio.transcriptions.create_batch(
            model="cohere-transcribe-2.0-NVFP4",
            files=["first.wav", "second.wav"],
            batch_size=1,
        )
        print([result.text for result in results])
```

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

Choose a timestamp resolution of 10 or 80 milliseconds. Japanese and Chinese timestamps are per token or reconstructed character. Standalone punctuation is attached to neighboring timestamped text.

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

## Token probe

```python
result = client.audio.transcriptions.create(
    model="cohere-transcribe-2.0",
    file="speech.wav",
    language="en",
    token_logprobs=64,
)

teacher = result.token_logprobs
chunk = teacher.chunks[0]
print(chunk.token_ids, chunk.top_token_ids, chunk.top_logprobs)
```

Pass a positive integer for the top candidates at each step, or `token_logprobs="full"` for `chunk.logprobs` over the full vocabulary. This option also works with `create_batch` and timestamps. Use greedy decoding (`num_beams=1`, `temperature=0`).

Each audio chunk includes its prompt, generated token IDs through EOS, and a log probability for each generated token. Score rows predict the corresponding token given the prompt and previous tokens. Top-K scores are normalized over the full vocabulary, and `tail_probability` is the probability outside those candidates. The result also includes the pinned model and tokenizer revisions.

IDs and scores are CPU tensors (`int32` and `float32`). Save them as tensors, for example with `safetensors`, for training. Full distributions require substantially more storage and transfer bandwidth than top-K scores.

## NVFP4

Use an NVIDIA Blackwell GPU with either of these model identifiers. The released checkpoints include packed 4-bit linear weights and calibrated scales for dynamic 4-bit activation quantization. TensorRT engine plans are built and cached locally on first use.

- [cohere-transcribe-2.0-NVFP4](https://huggingface.co/KeisukeMiyamoto/cohere-transcribe-2.0-NVFP4)
- [cohere-transcribe-2.0-nano-NVFP4](https://huggingface.co/KeisukeMiyamoto/cohere-transcribe-2.0-nano-NVFP4)

```python
from cohere import CohereTranscribe2Client

client = CohereTranscribe2Client()
result = client.audio.transcriptions.create(
    model="cohere-transcribe-2.0-NVFP4",
    file="audio.wav",
    language="auto",
)
print(result.text)
```

## Benchmarks

The TensorRT benchmark uses the [FLEURS test split](benchmarks/fleurs.py) in all 14 supported languages. Each run processes 9,911 mono recordings at 16 kHz, totaling 32.73 hours of audio. Within each language, recordings are sorted by duration and processed with GPU feature extraction, FP16 or NVFP4 TensorRT inference, and greedy decoding in verbatim mode.

| Model | Batch size | Model inference | Waveform to text | CER ↓ | Real-time speed | Max observed VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cohere Transcribe 2 | 16 | 52.53 s | 55.36 s | 1.686% | 2,128× | 11.0 GiB |
| Cohere Transcribe 2 | 32 | 42.10 s | 44.67 s | 1.687% | 2,638× | 13.8 GiB |
| Cohere Transcribe 2 | 64 | 40.33 s | 42.85 s | 1.682% | 2,750× | 18.9 GiB |
| Cohere Transcribe 2 (NVFP4) | 64 | 30.13 s | 32.66 s | 1.729% | 3,608× | 15.8 GiB |
| Cohere Transcribe 2 (NVFP4, 10 ms timestamps) | 64 | 30.12 s | 40.27 s | 1.729% | 2,926× | 16.6 GiB |
| Cohere Transcribe 2 Nano | 16 | 21.07 s | 23.82 s | 2.407% | 4,947× | 7.6 GiB |
| Cohere Transcribe 2 Nano (NVFP4) | 16 | 22.26 s | 25.15 s | 2.469% | 4,685× | 6.9 GiB |

- **Model inference** measures TensorRT encoding and decoding after feature extraction.
- **Waveform to text** measures the pipeline from in-memory waveform to decoded text, including feature extraction and GPU transfers. For the timestamped row, it also includes 10 ms timestamp alignment. Both timings exclude audio file loading, engine construction, and one warm-up batch per language.
- **CER** is the total character edit distance divided by the total reference character count after Unicode NFKC normalization, case folding, and removal of punctuation and whitespace.
- **Real-time speed** divides total audio duration by total waveform-to-text time. It measures aggregate batch throughput. VRAM is the highest observation taken after a measured batch.

### Test environment

- NVIDIA GeForce RTX 5090 with 32 GB VRAM and NVIDIA driver 615.71.09
- AMD Ryzen 9 5900X on Ubuntu 24.04.5 LTS
- Python 3.12.16, PyTorch 2.15.0 with CUDA 13.2, and TensorRT 11.5.0.63

### Reproduce the results

From the repository root, install the benchmark dependencies and set `HF_TOKEN` in `.env` as described above.

```bash
python -m pip install -e ".[benchmark]"
for size in 16 32 64; do
    python -m benchmarks.run cohere-transcribe-2.0 tensorrt --batch-size "$size"
done
python -m benchmarks.run cohere-transcribe-2.0-nano tensorrt --batch-size 16
python -m benchmarks.run cohere-transcribe-2.0-NVFP4 tensorrt --batch-size 64
python -m benchmarks.run cohere-transcribe-2.0-nano-NVFP4 tensorrt --batch-size 16
```

The runner writes one JSON file per language under `benchmarks/results/`, with separate subdirectories for batch sizes 32 and 64. See the [batch-16 comparison CSV](benchmarks/gpu-features-batch-16.csv) for per-language results against fast-gpu-asr.

To include word timestamps in the waveform-to-result timing, pass `--timestamp-resolution 10` or `--timestamp-resolution 80` to the TensorRT benchmark. Timestamp runs use a separate results directory and report alignment errors.

Use `--devices` to measure waveform-to-text time and CER through the same batching pipeline on one or more GPUs. Each language has an unmeasured warm-up before the timed run.

```bash
python -m benchmarks.run cohere-transcribe-2.0-NVFP4 tensorrt --batch-size 64 --devices 0
python -m benchmarks.run cohere-transcribe-2.0-NVFP4 tensorrt --batch-size 64 --devices 0 1
```

Add `--continuous` to process all selected languages in one request. Each batch retains its language and original grouping. The benchmark writes one combined timing and per-language CER counts under the `continuous/` subdirectory.

```bash
python -m benchmarks.run cohere-transcribe-2.0-NVFP4 tensorrt --batch-size 64 --devices 0 --continuous
python -m benchmarks.run cohere-transcribe-2.0-NVFP4 tensorrt --batch-size 64 --devices 0 1 --continuous
```
