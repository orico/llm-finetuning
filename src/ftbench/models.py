"""The models the bench can use, each pinned to one exact version, and where their files are."""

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
