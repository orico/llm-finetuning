"""Training through TRL (Hugging Face) on the Apple GPU: resumable, never deletes a checkpoint."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

from ftbench import stopping
from ftbench.tracking import Tracker
from ftbench.weights import WeightsPlan, count_parameters, freeze_all_but_last_layers

WARMUP_SHARE = 0.03
"""Share of all steps over which the learning rate ramps up from zero."""
LOG_EVERY_STEPS = 10


@dataclass(frozen=True)
class TrainSettings:
    epochs: float
    learning_rate: float
    batch_size: int
    max_length: int
    evaluations_per_epoch: int
    seed: int


@dataclass(frozen=True)
class TrainResult:
    trainable_parameters: int
    total_parameters: int
    steps: int
    best_checkpoint: str | None
    best_check_loss: float | None


class _ReportToTracker(TrainerCallback):
    """Every logged number (loss, check loss, learning rate) goes to the run's trackers."""

    def __init__(self, tracker: Tracker) -> None:
        self.tracker = tracker

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        numbers = {k: float(v) for k, v in (logs or {}).items() if isinstance(v, int | float)}
        if numbers:
            self.tracker.log_metrics(numbers, step=state.global_step)


class _SaveAndStopOnRequest(TrainerCallback):
    """On a polite stop, save a checkpoint now and end training; the run resumes from it."""

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        if stopping.stop_requested():
            control.should_save = True
            control.should_training_stop = True


def load_trainable_model(model_dir: Path, plan: WeightsPlan) -> PreTrainedModel:
    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager"
    )
    if plan.trainable_last_layers is not None:
        freeze_all_but_last_layers(model, plan.trainable_last_layers)
    return model


def steps_per_epoch(examples: int, batch_size: int) -> int:
    return math.ceil(examples / batch_size)


def common_arguments(settings: TrainSettings, examples: int, checkpoints: Path) -> dict[str, Any]:
    """Arguments every TRL trainer of the bench shares."""
    per_epoch = steps_per_epoch(examples, settings.batch_size)
    total = math.ceil(per_epoch * settings.epochs)
    every = max(1, per_epoch // settings.evaluations_per_epoch)
    return {
        "output_dir": str(checkpoints),
        "num_train_epochs": settings.epochs,
        "per_device_train_batch_size": settings.batch_size,
        "per_device_eval_batch_size": settings.batch_size,
        "learning_rate": settings.learning_rate,
        "lr_scheduler_type": "linear",
        "warmup_steps": math.ceil(total * WARMUP_SHARE),
        "logging_steps": LOG_EVERY_STEPS,
        "eval_strategy": "steps",
        "eval_steps": every,
        "save_strategy": "steps",
        "save_steps": every,
        "save_total_limit": None,  # never delete a checkpoint
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "report_to": "none",
        "seed": settings.seed,
        "dataloader_pin_memory": False,  # not supported on the Apple GPU
    }


def fit(trainer: Any, checkpoints: Path, weights_dir: Path, tokenizer_dir: Path) -> TrainResult:
    """Train (resuming from the last checkpoint if there is one), then save the best weights.
    A polite stop raises StopRequestedError after its checkpoint is saved."""
    trainer.add_callback(_SaveAndStopOnRequest())
    last = get_last_checkpoint(str(checkpoints))  # type: ignore[no-untyped-call]
    trainer.train(resume_from_checkpoint=last)
    stopping.raise_if_stop_requested()
    trainer.save_model(str(weights_dir))
    AutoTokenizer.from_pretrained(tokenizer_dir).save_pretrained(str(weights_dir))
    trainable, total = count_parameters(trainer.model)
    return TrainResult(
        trainable_parameters=trainable,
        total_parameters=total,
        steps=trainer.state.global_step,
        best_checkpoint=trainer.state.best_model_checkpoint,
        best_check_loss=trainer.state.best_metric,
    )


def train_supervised(
    model_dir: Path,
    plan: WeightsPlan,
    train: Dataset,
    check: Dataset,
    settings: TrainSettings,
    *,
    checkpoints: Path,
    weights_dir: Path,
    tracker: Tracker,
) -> TrainResult:
    """Supervised fine-tuning: learn the right answer, loss on the answer only."""
    trainer = SFTTrainer(
        model=load_trainable_model(model_dir, plan),
        args=SFTConfig(
            **common_arguments(settings, len(train), checkpoints),
            max_length=settings.max_length,
            completion_only_loss=True,
        ),
        train_dataset=train,
        eval_dataset=check,
        processing_class=AutoTokenizer.from_pretrained(model_dir),
        peft_config=plan.peft_config,
        callbacks=[_ReportToTracker(tracker)],
    )
    return fit(trainer, checkpoints, weights_dir, model_dir)
