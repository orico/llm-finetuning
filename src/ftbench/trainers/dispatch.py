"""Pick the training backend for a run and record what it trained."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ftbench.models import ModelInfo, local_files, parameter_count, quantized_dir
from ftbench.runs import RunFolder, atomic
from ftbench.settings import Settings
from ftbench.signals import Signal, supervised
from ftbench.tasks import Banking77, Example
from ftbench.tracking import Tracker
from ftbench.trainers import mlx_backend
from ftbench.trainers.trl_backend import TrainResult, TrainSettings, train_supervised
from ftbench.weights import WeightsMethod, plan


@dataclass(frozen=True)
class TrainingRequest:
    task: Banking77
    model: ModelInfo
    signal: Signal
    weights: WeightsMethod
    train_examples: list[Example]
    check_examples: list[Example]
    settings: TrainSettings
    folder: RunFolder
    tracker: Tracker
    bench: Settings


class UnsupportedTrainingError(ValueError):
    """This signal and weights method are not wired to a backend."""


def train(request: TrainingRequest) -> dict[str, Any]:
    """Train, save the best weights in the run folder, and return the training record."""
    if request.weights is WeightsMethod.QLORA:
        result = _train_qlora(request)
    elif request.signal is Signal.SUPERVISED:
        model_dir = local_files(request.model, request.bench)
        result = train_supervised(
            model_dir,
            plan(request.weights, str(model_dir)),
            supervised(request.task, request.train_examples),
            supervised(request.task, request.check_examples),
            request.settings,
            checkpoints=request.folder.checkpoints_dir,
            weights_dir=request.folder.weights_dir,
            tracker=request.tracker,
        )
    else:
        raise UnsupportedTrainingError(f"{request.signal.value} with {request.weights.value}")
    return {
        **asdict(result),
        "trainable_share": result.trainable_parameters / result.total_parameters,
        "learning_rate": request.settings.learning_rate,
        "weights_bytes": _bytes(request.folder.weights_dir),
    }


def _bytes(folder: Path) -> int:
    return sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())


def _train_qlora(request: TrainingRequest) -> TrainResult:
    if request.signal is not Signal.SUPERVISED:
        raise UnsupportedTrainingError(
            f"QLoRA is wired for supervised training only, not {request.signal.value}"
        )
    data = request.folder.path / "mlx-data"
    data.mkdir(exist_ok=True)
    for name, examples in (("train", request.train_examples), ("valid", request.check_examples)):
        chats = [
            [
                *request.task.prompt(e, [], list_labels=False),
                {"role": "assistant", "content": request.task.target(e)},
            ]
            for e in examples
        ]
        mlx_backend.write_chats(data / f"{name}.jsonl", chats)
    quantized = quantized_dir(request.model, request.bench)
    if not quantized.exists():
        raise FileNotFoundError(f"{quantized} is missing; the 'quantize' job makes it")
    result = mlx_backend.train_qlora(
        quantized,
        parameter_count(local_files(request.model, request.bench)),
        data,
        len(request.train_examples),
        request.settings,
        checkpoints=request.folder.checkpoints_dir,
        weights_dir=request.folder.weights_dir,
        tracker=request.tracker,
    )
    mlx_backend.fuse_dequantized(
        quantized, request.folder.weights_dir, request.folder.path / "fused"
    )
    atomic.write_json(
        request.folder.path / "fused" / "ftbench-note.json",
        {"what": "QLoRA add-ons merged into a full-precision copy, for the forgetting check"},
    )
    return result
