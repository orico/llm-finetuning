"""The models the bench can use, each pinned to one exact version, and where their files are."""

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import snapshot_download

from ftbench.settings import Settings


@dataclass(frozen=True)
class ModelInfo:
    """A Hugging Face model pinned to a commit, so every run uses the same files."""

    short_name: str
    hf_id: str
    revision: str


MODELS: dict[str, ModelInfo] = {
    model.short_name: model
    for model in (
        ModelInfo(
            short_name="gemma270m",
            hf_id="google/gemma-3-270m-it",
            revision="ac82b4e820549b854eebf28ce6dedaf9fdfa17b3",
        ),
        ModelInfo(
            short_name="qwen3-0.6b",
            hf_id="Qwen/Qwen3-0.6B",
            revision="c1899de289a04d12100db370d81485cdf75e47ca",
        ),
    )
}


class UnknownModelError(KeyError):
    """No model is registered under this short name."""


def get_model(short_name: str) -> ModelInfo:
    try:
        return MODELS[short_name]
    except KeyError:
        raise UnknownModelError(f"unknown model {short_name!r}; known: {sorted(MODELS)}") from None


def local_files(model: ModelInfo, settings: Settings) -> Path:
    """The folder holding the model's files at its pinned revision, downloaded if needed.

    Every library (Transformers, MLX, lm-eval) loads the model from this folder,
    so none of them can fetch a different version.
    """
    token = settings.hf_token.get_secret_value() if settings.hf_token else None
    return Path(snapshot_download(model.hf_id, revision=model.revision, token=token))


QUANT_BITS = 4


def quantized_dir(model: ModelInfo, settings: Settings) -> Path:
    """Where the `quantize` job keeps the 4-bit MLX copy of the pinned model (for QLoRA)."""
    return settings.data_dir / "models" / f"{model.short_name}-{model.revision[:12]}-q{QUANT_BITS}"


class MissingQuantizedModelError(FileNotFoundError):
    """The 4-bit copy has not been made; the `quantize` job makes it."""


def existing_quantized_dir(model: ModelInfo, settings: Settings) -> Path:
    """The 4-bit copy's folder, refusing early with a clear message if it is not there."""
    folder = quantized_dir(model, settings)
    if not folder.exists():
        raise MissingQuantizedModelError(f"{folder} is missing; the 'quantize' job makes it")
    return folder


SAFETENSORS_HEADER_SIZE_BYTES = 8


def parameter_count(model_dir: Path) -> int:
    """Number of weights in the model's safetensors files, read from their headers only."""
    total = 0
    for path in sorted(model_dir.glob("*.safetensors")):
        with path.open("rb") as handle:
            (size,) = struct.unpack("<Q", handle.read(SAFETENSORS_HEADER_SIZE_BYTES))
            header = json.loads(handle.read(size))
        total += sum(
            math.prod(entry["shape"]) for name, entry in header.items() if name != "__metadata__"
        )
    return total
