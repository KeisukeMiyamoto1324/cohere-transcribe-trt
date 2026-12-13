# Cohere Transcribe 2 for TensorRT

Run [Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and [Transcribe 2 Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) locally on an NVIDIA GPU. This independent package adapts the audio portion of [Cohere's Python SDK](https://github.com/cohere-ai/cohere-python/tree/e1a0e33) under its MIT license. The application sends no audio to a service and needs no Cohere API key.

## Installation

Use a separate virtual environment because this package and the official SDK both install the `cohere` module. Use Python 3.11 or later, CUDA-enabled PyTorch, an NVIDIA driver compatible with CUDA 13 and a GPU supported by TensorRT 10.16.1. The test machine ran Linux x86-64 with Python 3.12, a GeForce RTX 5080 with 16 GB of VRAM and driver 620.70.06.

From the source checkout, run

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
```

The first request downloads a pinned checkpoint from Hugging Face and builds the FP16 encoder and decoder engines. For authenticated downloads set `HF_TOKEN` in the environment or in a local `.env`. Allow space for the weights and engines, approximately 11 GB for both models with a fresh cache, in addition to the CUDA libraries and build workspace.

The Hugging Face cache holds the processor and weights. Engines are stored in `~/.cache/cohere-transcribe-trt` or `COHERE_TRT_CACHE`, keyed by checkpoint revision, GPU model, TensorRT version and graph version. Use a trusted cache directory. After the initial run set `HF_HUB_OFFLINE=1` before starting Python for offline operation. Engine files and model weights are excluded from both distribution formats.

## Transcription

```python
import cohere

client = cohere.ClientV2()
api = client.audio.transcriptions
with open("speech.wav", "rb") as audio:
    result = api.create(model="cohere-transcribe-2.0", language="en", file=audio, temperature=0)
print(result.text)

results = api.create_batch(
    model="cohere-transcribe-2.0-nano",
    language=["en", "auto"],
    files=["first.wav", "second.flac"],
    transcript_mode="clean",
    timestamp_resolution=10,
    batch_size=32,
)
for item in results:
    print(item.text, item.chunks)

aligned = api.align(
    model="cohere-transcribe-2.0-nano",
    file="first.wav",
    language="en",
    text="A transcript you already have.",
    timestamp_resolution=80,
)
print(aligned.chunks, aligned.unaligned_words, aligned.alignment_error)
```

`Client` and `ClientV2` expose the same audio methods. With `AsyncClient` or `AsyncClientV2`, await the corresponding calls. One client serializes requests and holds one model in GPU memory. Reuse the client for repeated requests. Switching the model reloads its engines. The full model IDs with the `CohereLabs/` prefix also work.

Files may be paths, encoded bytes, binary file objects or SDK file tuples. Audio is mixed to mono and resampled to 16 kHz. For batches, pass a shared language or a list with one language per file. Results are returned in input order. The official processor splits long recordings into chunks of up to 35 seconds and rejoins their text. `create_batch(batch_size=32)` sets the maximum decoder batch size to 32. The default is 16. Each beam counts as one slot, so beam search handles up to `batch_size // num_beams` chunks at once. The shared encoder continues to run up to 16 chunks at a time. Sizes above 16 build a separate decoder profile on first use and require more GPU memory.

```sh
python examples/transcribe.py --batch-size 32 --language en first.wav second.flac
```

Choose `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi` or `zh`. Use `auto` for language detection. The default transcript mode is `verbatim`. Omitted or zero temperature uses greedy decoding. Values above zero through one enable sampling. Use `num_beams=2` through `16` with zero temperature for beam search. Each beam counts toward the decoder batch limit.

## Examples

Each script runs locally on an NVIDIA GPU. Run the commands from the repository root after installing the package.

| Example | What it shows |
|---|---|
| [Transcription](examples/transcribe.py) | One or more files with an optional decoder batch size |
| [Transcript modes](examples/transcript_modes.py) | Verbatim and clean text for the same recording |
| [Word timestamps](examples/word_timestamps.py) | Start and end times for generated words or tokens |
| [Forced alignment](examples/forced_alignment.py) | Timing words in a supplied transcript |
| [Mixed languages](examples/mixed_languages.py) | A separate language for each file in a batch |
| [Decoding](examples/decoding.py) | Beam search and temperature sampling |
| [Asynchronous transcription](examples/async_transcribe.py) | Awaiting a result with asyncio |

## Implementation and limits

The encoder uses a convolutional subsampler, FastConformer blocks and a projection into per-layer cross-attention keys and values. The decoder uses grouped-query self-attention with a KV cache. Both networks are built directly in TensorRT from the safetensors checkpoint. The SDK uses Transformers for processing and PyTorch for conversion, tensor management and token selection. Model execution requires TensorRT and CUDA.

Pass `timestamp_resolution=10` for boundary refinement or `timestamp_resolution=80` for CTC-based timing. A timed response includes `chunks` with start and end times in seconds. For Chinese and Japanese, timing is per token. Use `align()` or `align_batch()` with reference transcripts for forced alignment. The SDK uses the same TensorRT encoder for all requests and runs a separate alignment engine only for timed requests. It builds that engine on first use. Existing caches build the shared encoder once because it exposes two additional hidden states.

Streaming, URLs and unrelated Cohere endpoints are outside this SDK. Transport configuration is accepted for compatibility and has no effect on local inference. The raw single-file API wraps the local result in an in-memory HTTP response. Decoding is limited to 512 tokens per chunk including the prompt. SoundFile must support the input encoding and clips must be at least 20 ms long.

## FLEURS results

The following results predate the shared encoder. Measured on the RTX 5080 with PyTorch 2.15.0+cu132, Transformers 5.27.1 and TensorRT 10.16.1.11. Each model processed 117,835.84 seconds of audio. The model links open the per-language CSVs.

| Model | Transformers CER | TensorRT CER | Transformers seconds | TensorRT seconds | Speedup | Transformers RTF | TensorRT RTF |
|---|---:|---:|---:|---:|---:|---:|---:|
| [Transcribe 2](benchmarks/cohere-transcribe-2.0.csv) | 1.683525% | 1.683622% | 226.83 | 102.23 | 2.22× | 0.00192500 | 0.00086755 |
| [Transcribe 2 Nano](benchmarks/cohere-transcribe-2.0-nano.csv) | 2.401809% | 2.403862% | 104.91 | 42.59 | 2.46× | 0.00089029 | 0.00036142 |

These are single full-split runs. FP16 rounding can change greedy token choices. The Transcribe 2 encoder was built with a 1 GiB workspace limit. The Nano encoder required a 2 GiB limit, now used for new builds.

## Reproducing the benchmark

```sh
python -m pip install -e '.[benchmark]'
for model in cohere-transcribe-2.0 cohere-transcribe-2.0-nano; do
    python -m benchmarks.run "$model" transformers
    python -m benchmarks.run "$model" tensorrt
done
python -m benchmarks.report
python -m benchmarks.graphs
```

The benchmark uses all 9,911 recordings in the 14 supported [Google FLEURS](https://huggingface.co/datasets/google/fleurs) test subsets. Within each language it sorts by duration and keeps the final partial batch. Both backends use identical checkpoint revisions, processor inputs, language prompts, FP16 on CUDA, batch size 16 and greedy decoding at temperature zero. The baseline calls the official Transformers model's `generate` method.

Each language gets an untimed warm-up batch. CUDA synchronization brackets generation. Times exclude downloading, building, loading, feature extraction, text conversion and scoring. CER is total character edits divided by total reference characters after NFKC normalization, case folding and removal of punctuation and whitespace. RTF is generation seconds divided by audio seconds. Speedup is baseline time divided by TensorRT time.

The decoder replays TensorRT work on a dedicated CUDA stream using CUDA Graphs. On 16 English test recordings (indices 300–315 after sorting), the median of five warmed runs fell from 111.40 ms to 110.70 ms for Transcribe 2 and from 45.68 ms to 45.42 ms for Nano. Tokens were identical with and without graph replay. These small differences are specific to this batch. TensorRT handles operator fusion and kernel selection.

## Development

```sh
python -m pip install -e '.[dev,benchmark]'
pytest
ruff check . --fix
ruff format .
pyright
python -m build
```

The CUDA tests download two English audio samples per checkpoint and compare single and batched results to Transformers. Use `pytest -m 'not cuda'` for the unit tests.
