"""Training through TRL (Hugging Face) on the Apple GPU: resumable; no checkpoint is deleted
during training; an ended experiment's are deleted by a command (decision 0009)."""

import dataclasses
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)
from transformers.trainer_utils import get_last_checkpoint
from trl import SFTConfig, SFTTrainer

from ftbench import stopping
from ftbench.signals import Signal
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
    """Messages per forward pass."""
    gradient_accumulation: int
    """Passes added up before each update: batch 4 x 2 updates on the same 8 messages as
    batch 8 x 1 with about half the memory (measured need on text-to-SQL, decision 0010)."""
    max_length: int
    """Longest training sequence in tokens (the task's)."""
    answer_tokens: int
    """Longest answer the model may write in GRPO's tries (the task's)."""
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


@dataclass(frozen=True)
class StartFrom:
    """Where training starts when it is not the untrained model."""

    full_dir: Path | None = None
    """A fully trained copy to start from."""
    adapter_dir: Path | None = None
    """Add-on weights of an earlier run."""
    continue_adapter: bool = False
    """Keep training those add-ons (continued pre-training, then supervised) instead of
    merging them into the model and adding fresh ones (DPO and GRPO after run 5)."""


def load_trainable_model(model_dir: Path, plan: WeightsPlan, start: StartFrom | None = None) -> Any:
    """The model to train: the base, or an earlier run merged into it, or an earlier run's
    add-ons to keep training."""
    model: Any = AutoModelForCausalLM.from_pretrained(
        start.full_dir if start and start.full_dir else model_dir,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    if start is not None and start.adapter_dir is not None:
        from peft import PeftModel

        if start.continue_adapter:
            return PeftModel.from_pretrained(model, start.adapter_dir, is_trainable=True)
        model = PeftModel.from_pretrained(model, start.adapter_dir).merge_and_unload()
    if plan.trainable_last_layers is not None:
        freeze_all_but_last_layers(model, plan.trainable_last_layers)
    return model


def steps_per_epoch(examples: int, batch_size: int) -> int:
    return math.ceil(examples / batch_size)


def common_arguments(settings: TrainSettings, examples: int, checkpoints: Path) -> dict[str, Any]:
    """Arguments every TRL trainer of the bench shares."""
    per_epoch = steps_per_epoch(examples, settings.batch_size * settings.gradient_accumulation)
    total = math.ceil(per_epoch * settings.epochs)
    every = max(1, per_epoch // settings.evaluations_per_epoch)
    return {
        "output_dir": str(checkpoints),
        "num_train_epochs": settings.epochs,
        "per_device_train_batch_size": settings.batch_size,
        "gradient_accumulation_steps": settings.gradient_accumulation,
        "per_device_eval_batch_size": settings.batch_size,
        "learning_rate": settings.learning_rate,
        "lr_scheduler_type": "linear",
        "warmup_steps": math.ceil(total * WARMUP_SHARE),
        "logging_steps": LOG_EVERY_STEPS,
        "eval_strategy": "steps",
        "eval_steps": every,
        "save_strategy": "steps",
        "save_steps": every,
        "save_total_limit": None,  # keep every checkpoint while the run may resume
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "report_to": "none",
        "seed": settings.seed,
        "dataloader_pin_memory": False,  # not supported on the Apple GPU
    }


def fit(
    trainer: Any, checkpoints: Path, weights_dir: Path, tokenizer_dir: Path, *, merge: bool
) -> TrainResult:
    """Train (resuming from the last checkpoint if there is one), then save the best weights:
    add-ons alone, or, with ``merge``, merged into a full copy. A polite stop raises
    StopRequestedError after its checkpoint is saved."""
    trainer.add_callback(_SaveAndStopOnRequest())
    last = get_last_checkpoint(str(checkpoints)) if checkpoints.exists() else None  # type: ignore[no-untyped-call]
    trainer.train(resume_from_checkpoint=last)
    stopping.raise_if_stop_requested()
    trainable, total = count_parameters(trainer.model)
    if merge and hasattr(trainer.model, "merge_and_unload"):
        trainer.model.merge_and_unload().save_pretrained(str(weights_dir))
    else:
        trainer.save_model(str(weights_dir))
    AutoTokenizer.from_pretrained(tokenizer_dir).save_pretrained(str(weights_dir))
    return TrainResult(
        trainable_parameters=trainable,
        total_parameters=total,
        steps=trainer.state.global_step,
        best_checkpoint=trainer.state.best_model_checkpoint,
        best_check_loss=trainer.state.best_metric,
    )


GRPO_GENERATIONS = 4
"""Tries per question in GRPO."""


def _trainer_and_config(signal: Signal, settings: TrainSettings) -> tuple[Any, Any, dict[str, Any]]:
    """TRL trainer class, its config class and the signal's own config values."""
    from trl import DPOConfig, DPOTrainer, GRPOConfig, GRPOTrainer, KTOConfig, KTOTrainer
    from trl.experimental.orpo import ORPOConfig, ORPOTrainer

    answer_only = {"completion_only_loss": True}
    choices: dict[Signal, tuple[Any, Any, dict[str, Any]]] = {
        Signal.SUPERVISED: (SFTTrainer, SFTConfig, answer_only),
        Signal.DISTILLATION: (SFTTrainer, SFTConfig, answer_only),
        Signal.CONTINUED_PRETRAINING: (SFTTrainer, SFTConfig, {"dataset_text_field": "text"}),
        Signal.ORPO: (ORPOTrainer, ORPOConfig, {}),
        Signal.KTO: (KTOTrainer, KTOConfig, {}),
        Signal.DPO: (DPOTrainer, DPOConfig, {}),
        Signal.GRPO: (
            GRPOTrainer,
            GRPOConfig,
            {
                "num_generations": GRPO_GENERATIONS,
                "max_completion_length": settings.answer_tokens,
                "eval_strategy": "no",
                "load_best_model_at_end": False,
            },
        ),
    }
    return choices[signal]


def train_trl(
    signal: Signal,
    model_dir: Path,
    plan: WeightsPlan,
    train: Dataset,
    check: Dataset | None,
    settings: TrainSettings,
    *,
    checkpoints: Path,
    weights_dir: Path,
    tracker: Tracker,
    start: StartFrom | None = None,
    reward: Any = None,
    merge: bool = False,
) -> TrainResult:
    """Train with the TRL trainer for ``signal``. Supervised-style signals put the loss on the
    answer only; continued pre-training on all text; GRPO learns from ``reward``."""
    trainer_class, config_class, own = _trainer_and_config(signal, settings)
    arguments = common_arguments(settings, len(train), checkpoints) | own
    if "max_length" in {field.name for field in dataclasses.fields(config_class)}:
        arguments["max_length"] = settings.max_length
    if check is None:
        arguments |= {"eval_strategy": "no", "load_best_model_at_end": False}
    keyword: dict[str, Any] = {"reward_funcs": reward} if signal is Signal.GRPO else {}
    trainer = trainer_class(
        model=load_trainable_model(model_dir, plan, start),
        args=config_class(**arguments),
        train_dataset=train,
        eval_dataset=check,
        processing_class=AutoTokenizer.from_pretrained(model_dir),
        peft_config=None if start and start.continue_adapter else plan.peft_config,
        callbacks=[_ReportToTracker(tracker)],
        **keyword,
    )
    return fit(trainer, checkpoints, weights_dir, model_dir, merge=merge)
