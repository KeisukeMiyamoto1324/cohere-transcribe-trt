from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from huggingface_hub import snapshot_download
from transformers import AutoProcessor

REVISIONS = {
    "cohere-transcribe-2.0": "e317dfd3fbb332e2478a9d8f6672a5a73731ce6b",
    "cohere-transcribe-2.0-nano": "bb5db01cc62986c11ea68c7e141ca95a262cc35b",
}


def hub_token() -> str | None:
    return dotenv_values(".env").get("HF_TOKEN")


def snapshot(model: str) -> Path:
    name = model.removeprefix("CohereLabs/")
    if name not in REVISIONS:
        raise ValueError(f"Unsupported model: {model}")
    return Path(
        snapshot_download(
            f"CohereLabs/{name}",
            revision=REVISIONS[name],
            token=hub_token(),
            allow_patterns=[
                "config.json",
                "generation_config.json",
                "model.safetensors",
                "processor_config.json",
                "tokenizer*.json",
                "special_tokens_map.json",
                "chat_template.jinja",
                "alignment_tokenizer/*.json",
            ],
        )
    )


def processor(path: Path) -> Any:
    return AutoProcessor.from_pretrained(str(path), local_files_only=True)
