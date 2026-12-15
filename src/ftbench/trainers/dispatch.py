"""Pick the training backend and data for a run, train, and record what was trained."""

import random
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ftbench import signals
from ftbench.models import ModelInfo, local_files, parameter_count, quantized_dir
from ftbench.runs import RunFolder, atomic
from ftbench.settings import Settings
from ftbench.signals import Signal
from ftbench.tasks import Banking77, Example
from ftbench.tasks.splits import Splits
from ftbench.tracking import Tracker
from ftbench.trainers import mlx_backend
from ftbench.trainers.trl_backend import StartFrom, TrainResult, TrainSettings, train_trl
from ftbench.weights import WeightsMethod, plan

TEACHER_LABELS_FILE = "teacher_labels.parquet"
MISTAKES_FILE = "start_model_mistakes.parquet"


@dataclass(frozen=True)
class TrainingRequest:
    task: Banking77
    splits: Splits
    model: ModelInfo
    signal: Signal
    weights: WeightsMethod
    train_limit: int | None
    spare_messages: int | None
    """How many spare-pool messages the signal uses (continued pre-training, DPO, GRPO)."""
    start_from: str | None
    """Job whose trained weights this run starts from (DPO and GRPO start from run 5)."""
    labels_from: str | None
    """Job whose labels this run learns from (distillation: the teacher job)."""
    settings: TrainSettings
    folder: RunFolder
    tracker: Tracker
    bench: Settings
    inputs: Mapping[str, RunFolder]
    eval_batch_size: int
    max_new_tokens: int


class UnsupportedTrainingError(ValueError):
    """This signal and weights method are not wired to a backend."""


def train(request: TrainingRequest) -> dict[str, Any]:
    """Train, save the best weights in the run folder, and return the training record."""
    extra: dict[str, Any] = {}
    if request.weights is WeightsMethod.QLORA:
        result = _train_qlora(request)
    else:
        result, extra = _train_trl(request)
    return {
        **asdict(result),
        **extra,
        "trainable_share": result.trainable_parameters / result.total_parameters,
        "learning_rate": request.settings.learning_rate,
        "weights_bytes": weight_file_bytes(request.folder.weights_dir),
    }


def weight_file_bytes(folder: Path) -> int:
    """Size of the weight files only (*.safetensors), not the tokenizer saved beside them."""
    return sum(f.stat().st_size for f in folder.rglob("*.safetensors"))


def _examples(request: TrainingRequest) -> tuple[list[Example], list[Example]]:
    task, splits = request.task, request.splits
    return (
        task.examples("train", splits.train[: request.train_limit]),
        task.examples("train", splits.check),
    )


def spare_sample(request: TrainingRequest) -> list[Example]:
    """A seeded sample of the spare pool (never training, check or test rows)."""
    count = request.spare_messages
    if count is None:
        raise ValueError(f"{request.signal.value} needs spare_messages")
    rows = sorted(random.Random(request.settings.seed).sample(request.splits.spare, count))
    return request.task.examples("train", tuple(rows))


def _input(request: TrainingRequest, name: str | None, what: str) -> RunFolder:
    if name is None or name not in request.inputs:
        raise UnsupportedTrainingError(f"{request.signal.value} needs {what} listed in depends_on")
    return request.inputs[name]


def _start_run(request: TrainingRequest) -> StartFrom:
    """Start from the run in ``start_from``: its add-ons merged into the model (fresh add-ons
    are then trained on top), or its full trained copy."""
    folder = _input(request, request.start_from, "start_from")
    if (folder.weights_dir / "adapter_config.json").exists():
        return StartFrom(adapter_dir=folder.weights_dir)
    return StartFrom(full_dir=folder.weights_dir)


def _mistakes(request: TrainingRequest, examples: list[Example]) -> dict[int, str]:
    """The start model's wrong answers on ``examples``, in its own words (readable or not),
    by row. Every answer is kept in a table in the run folder."""
    from ftbench.evaluation import predictions_table
    from ftbench.trained_model import trained_model

    start = _input(request, request.start_from, "start_from")
    start_weights = WeightsMethod(start.read_spec()["params"]["training"]["weights"])
    generator = trained_model(request.model, start_weights, start, request.bench).generator(
        batch_size=request.eval_batch_size, max_new_tokens=request.max_new_tokens
    )
    chats = [request.task.prompt(e, [], list_labels=False) for e in examples]
    answers = generator.answer(chats)
    parsed = [request.task.parse(a) for a in answers]
    table = predictions_table(examples, [c[-1]["content"] for c in chats], answers, parsed)
    table.to_parquet(request.folder.path / MISTAKES_FILE)
    mistakes = {
        e.row_id: answer.strip()
        for e, answer, p in zip(examples, answers, parsed, strict=True)
        if p.label != e.label and answer.strip()
    }
    if not mistakes:
        raise UnsupportedTrainingError("the start model made no mistakes to learn from")
    return mistakes


def _train_trl(request: TrainingRequest) -> tuple[TrainResult, dict[str, Any]]:
    task, folder, seed = request.task, request.folder, request.settings.seed
    model_dir = local_files(request.model, request.bench)
    weights_plan = plan(request.weights, str(model_dir))
    train_examples, check_examples = _examples(request)
    common: dict[str, Any] = {
        "settings": request.settings,
        "checkpoints": folder.checkpoints_dir,
        "weights_dir": folder.weights_dir,
        "tracker": request.tracker,
    }
    signal = request.signal
    if signal is Signal.SUPERVISED:
        data = (signals.supervised(task, train_examples), signals.supervised(task, check_examples))
        return train_trl(signal, model_dir, weights_plan, *data, **common), {}
    if signal is Signal.DISTILLATION:
        table = pd.read_parquet(
            _input(request, request.labels_from, "labels_from").path / TEACHER_LABELS_FILE
        )
        readable = table[table["parsed_label"].notna()]
        labels = {
            int(row): str(label)
            for row, label in zip(
                readable["row_id"].tolist(), readable["parsed_label"].tolist(), strict=True
            )
        }
        train_set = signals.supervised(task, train_examples, labels)
        result = train_trl(
            signal,
            model_dir,
            weights_plan,
            train_set,
            signals.supervised(task, check_examples),
            **common,
        )
        return result, {
            "teacher_labelled_messages": len(train_set),
            "teacher_unreadable": len(table) - len(labels),
        }
    if signal is Signal.CONTINUED_PRETRAINING:
        domain_dir = folder.path / "domain-adapter"
        if not (domain_dir / "adapter_config.json").exists():
            train_trl(
                signal,
                model_dir,
                weights_plan,
                signals.raw_text(spare_sample(request)),
                None,
                request.settings,
                checkpoints=folder.checkpoints_dir / "domain",
                weights_dir=domain_dir,
                tracker=request.tracker,
            )
        result = train_trl(
            Signal.SUPERVISED,
            model_dir,
            weights_plan,
            signals.supervised(task, train_examples),
            signals.supervised(task, check_examples),
            request.settings,
            checkpoints=folder.checkpoints_dir / "supervised",
            weights_dir=folder.weights_dir,
            tracker=request.tracker,
            start=StartFrom(adapter_dir=domain_dir, continue_adapter=True),
        )
        return result, {"domain_messages": request.spare_messages}
    if signal in (Signal.ORPO, Signal.KTO):
        build = signals.pairs if signal is Signal.ORPO else signals.marked
        wrong = signals.random_wrong_labels(task, train_examples + check_examples, seed)
        data = (build(task, train_examples, wrong), build(task, check_examples, wrong))
        return train_trl(signal, model_dir, weights_plan, *data, **common), {}
    if signal is Signal.DPO:
        mistakes = _mistakes(request, spare_sample(request))
        spare = request.task.examples("train", tuple(sorted(mistakes)))
        check_wrong = signals.random_wrong_labels(task, check_examples, seed)
        result = train_trl(
            signal,
            model_dir,
            weights_plan,
            signals.pairs(task, spare, mistakes),
            signals.pairs(task, check_examples, check_wrong),
            **common,
            start=_start_run(request),
            merge=True,
        )
        return result, {"pairs_from_start_model_mistakes": len(mistakes)}
    if signal is Signal.GRPO:
        result = train_trl(
            signal,
            model_dir,
            weights_plan,
            signals.questions_with_labels(task, spare_sample(request)),
            None,
            **common,
            start=_start_run(request),
            reward=signals.right_intent_reward(task),
            merge=True,
        )
        return result, {}
    raise UnsupportedTrainingError(f"{signal.value} with {request.weights.value}")


def _train_qlora(request: TrainingRequest) -> TrainResult:
    if request.signal is not Signal.SUPERVISED:
        raise UnsupportedTrainingError(
            f"QLoRA is wired for supervised training only, not {request.signal.value}"
        )
    train_examples, check_examples = _examples(request)
    data = request.folder.path / "mlx-data"
    data.mkdir(exist_ok=True)
    for name, examples in (("train", train_examples), ("valid", check_examples)):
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
        len(train_examples),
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
