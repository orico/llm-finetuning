"""Where a run's answers and forgetting check come from: the base model, a trained copy,
add-on weights, or the 4-bit model with QLoRA add-ons."""

from dataclasses import dataclass
from pathlib import Path

from ftbench.generation import Generator, HfGenerator, MlxGenerator
from ftbench.models import ModelInfo, local_files, quantized_dir
from ftbench.runs import RunFolder
from ftbench.settings import Settings
from ftbench.weights import WeightsMethod, plan


@dataclass(frozen=True)
class TrainedModel:
    base_dir: Path
    weights: WeightsMethod | None
    """None for the untrained baselines."""
    folder: RunFolder
    quantized: Path
    merged: bool = False
    """The run saved a full copy with its add-ons merged in (runs started from another run)."""

    @property
    def forgetting_model(self) -> tuple[Path, Path | None]:
        """(model folder, add-on folder or None) for lm-eval, which needs Transformers files."""
        if self.weights is None:
            return self.base_dir, None
        if self.weights is WeightsMethod.QLORA:
            return self.folder.path / "fused", None
        if self.merged:
            return self.folder.weights_dir, None
        if plan(self.weights, str(self.base_dir)).peft_config is None:
            return self.folder.weights_dir, None
        return self.base_dir, self.folder.weights_dir

    def generator(self, *, batch_size: int, max_new_tokens: int) -> Generator:
        if self.weights is WeightsMethod.QLORA:
            return MlxGenerator(
                self.quantized,
                self.folder.weights_dir,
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
    merged: bool = False,
) -> TrainedModel:
    return TrainedModel(
        base_dir=local_files(model, settings),
        weights=weights,
        folder=folder,
        quantized=quantized_dir(model, settings),
        merged=merged,
    )
