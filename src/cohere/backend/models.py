from pathlib import Path
from typing import Any

from dotenv import dotenv_values
from huggingface_hub import snapshot_download
from transformers import AutoProcessor

REVISIONS = {
    "cohere-transcribe-2.0": "e317dfd3fbb332e2478a9d8f6672a5a73731ce6b",
    "cohere-transcribe-2.0-nano": "bb5db01cc62986c11ea68c7e141ca95a262cc35b",
}
NVFP4_OWNER = "KeisukeMiyamoto"
NVFP4_REVISIONS = {
    "cohere-transcribe-2.0-NVFP4": "359004ff90659ccd32965e33cb5456da86a267fa",
    "cohere-transcribe-2.0-nano-NVFP4": "14764fdcd6c84111843cf6fc7c0badd7ba50a4bd",
}
MODEL_FILES = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "processor_config.json",
    "tokenizer*.json",
    "special_tokens_map.json",
    "chat_template.jinja",
    "alignment_tokenizer/*.json",
)


def hub_token() -> str | None:
    return dotenv_values(".env").get("HF_TOKEN")


def model_name(model: str) -> str:
    owner, _, name = model.rpartition("/")
    if name in REVISIONS and owner in ("", "CohereLabs"):
        return name
    if name in NVFP4_REVISIONS and owner in ("", NVFP4_OWNER):
        return name
    raise ValueError(f"Unsupported model: {model}")


def snapshot(model: str) -> Path:
    name = model_name(model)
    if name in NVFP4_REVISIONS:
        owner, revision = NVFP4_OWNER, NVFP4_REVISIONS[name]
    else:
        owner, revision = "CohereLabs", REVISIONS[name]
    return Path(
        snapshot_download(
            f"{owner}/{name}",
            revision=revision,
            token=hub_token(),
            allow_patterns=list(MODEL_FILES),
        )
    )


def processor(path: Path) -> Any:
    return AutoProcessor.from_pretrained(str(path), local_files_only=True)
