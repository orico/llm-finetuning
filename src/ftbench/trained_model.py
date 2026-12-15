"""Where a run's answers and forgetting check come from: the base model or its 4-bit copy,
a trained copy, add-on weights, or the 4-bit copy with QLoRA add-ons."""

from dataclasses import dataclass
from pathlib import Path

from ftbench.generation import Generator, HfGenerator, MlxGenerator
from ftbench.models import ModelInfo, local_files, quantized_dir
from ftbench.runs import RunFolder
from ftbench.settings import Settings
from ftbench.weights import WeightsMethod

ADAPTER_CONFIG = "adapter_config.json"
"""Present when the trained weights are add-ons; a full trained copy has config.json instead."""


@dataclass(frozen=True)
class TrainedModel:
    base_dir: Path
    weights: WeightsMethod | None
    """None for the untrained baselines."""
    folder: RunFolder
    quantized: Path
    on_quantized: bool
    """The untrained baseline answers with the 4-bit copy instead of the original."""

    @property
    def uses_quantized(self) -> bool:
        return self.on_quantized or self.weights is WeightsMethod.QLORA

    @property
    def forgetting_model(self) -> tuple[Path, Path | None]:
        """(model folder, add-on folder or None) for lm-eval, which needs Transformers files."""
        if self.uses_quantized:
            return self.folder.full_precision_dir, None
        if self.weights is None:
            return self.base_dir, None
        if (self.folder.weights_dir / ADAPTER_CONFIG).exists():
            return self.base_dir, self.folder.weights_dir
        return self.folder.weights_dir, None

    def generator(self, *, batch_size: int, max_new_tokens: int) -> Generator:
        if self.uses_quantized:
            return MlxGenerator(
                self.quantized,
                self.folder.weights_dir if self.weights is WeightsMethod.QLORA else None,
                batch_size=batch_size,
                max_new_tokens=max_new_tokens,
            )
        model_dir, adapter_dir = self.forgetting_model
        return HfGenerator(
            model_dir,
            self.base_dir,
            adapter_dir=adapter_dir,
            batch_size=batch_size,
            max_new_tokens=max_new_tokens,
        )


def trained_model(
    model: ModelInfo,
    weights: WeightsMethod | None,
    folder: RunFolder,
    settings: Settings,
    *,
    on_quantized: bool = False,
) -> TrainedModel:
    return TrainedModel(
        base_dir=local_files(model, settings),
        weights=weights,
        folder=folder,
        quantized=quantized_dir(model, settings),
        on_quantized=on_quantized,
    )
