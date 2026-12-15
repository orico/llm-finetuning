"""The main experiment's job: one method on the task, from (optional) training to scores."""

import random

import pandas as pd
from pydantic import model_validator

from ftbench.evaluation import predictions_table, score
from ftbench.forgetting import run_in_fresh_process
from ftbench.jobs.base import Job, JobContext, JobParams, ResourceClass
from ftbench.jobs.registry import register
from ftbench.models import existing_quantized_dir, get_model
from ftbench.pipeline import Stage, run_stages
from ftbench.runs import atomic
from ftbench.signals import Signal
from ftbench.tasks import DEFAULT_TASK, Example, build_task
from ftbench.trained_model import trained_model
from ftbench.trainers import dispatch, mlx_backend
from ftbench.trainers.trl_backend import TrainSettings
from ftbench.weights import DEFAULT_LEARNING_RATE, WeightsMethod


class TrainingParams(JobParams):
    """How the model is trained; absent for the untrained baselines."""

    signal: Signal = Signal.SUPERVISED
    weights: WeightsMethod
    epochs: float = 2.0
    learning_rate: float | None = None
    """None means the weights method's default (decision 0007)."""
    batch_size: int | None = None
    """Messages per training pass; None means the task's (Banking77 8, SQL 4)."""
    gradient_accumulation: int | None = None
    """Passes per update; None means the task's (Banking77 1, SQL 2)."""
    max_length: int | None = None
    """Longest training sequence in tokens; None means the task's (Banking77 128)."""
    evaluations_per_epoch: int = 2
    """Check-set loss is measured, and a checkpoint saved, this often per pass."""
    train_limit: int | None = None
    """Train on only the first N training messages (quick checks); None means all 1,000."""
    spare_messages: int | None = None
    """Spare-pool messages the signal uses: continued pre-training 3,000, DPO 1,000, GRPO 300."""
    start_from: str | None = None
    """Job (in depends_on) whose trained weights this run starts from."""
    labels_from: str | None = None
    """Job (in depends_on) whose labels this run learns from (distillation)."""


class MethodParams(JobParams):
    task: str = DEFAULT_TASK
    """Which task the method is trained and tested on (`ftbench.tasks.TASKS`)."""
    model: str = "gemma270m"
    shots: int = 0
    """Solved training examples shown before each question (baselines)."""
    list_labels: bool = True
    """Name all 77 intents in the question (baselines); trained methods use the short question."""
    test_limit: int | None = None
    """Answer only the first N test messages (quick checks); None means all 1,000."""
    eval_batch_size: int = 16
    max_new_tokens: int | None = None
    """Longest answer in tokens; None means the task's (Banking77 24)."""
    forgetting_questions: int = 500
    forgetting_batch_size: int = 2
    """Measured: batch 16 took 8.8 GB of free memory (262,144-word score tables), batch 2 2.9 GB."""
    quantized: bool = False
    """Answer with the untrained 4-bit copy the `quantize` job makes (a baseline for QLoRA).
    Trained methods choose the 4-bit copy through their weights method (`qlora`) instead."""
    training: TrainingParams | None = None

    @model_validator(mode="after")
    def _quantized_only_untrained(self) -> "MethodParams":
        if self.quantized and self.training is not None:
            raise ValueError(
                "quantized is for untrained baselines; trained runs use weights: qlora"
            )
        return self


def pick_shots(train: list[Example], count: int, seed: int) -> list[Example]:
    """``count`` solved training examples with different labels, chosen with the seed."""
    shuffled = list(train)
    random.Random(seed).shuffle(shuffled)
    shots: list[Example] = []
    for example in shuffled:
        if len(shots) == count:
            break
        if example.label not in {shot.label for shot in shots}:
            shots.append(example)
    return shots


@register
class MethodJob(Job[MethodParams]):
    """Stages: answer the test messages, score them, run the forgetting check, finish."""

    kind = "method"
    default_resource_class = ResourceClass.GPU
    params_model = MethodParams

    def execute(self, context: JobContext) -> None:
        settings, folder, tracker = context.settings, context.folder, context.tracker
        task = build_task(self.params.task, settings)
        answer_tokens = self.params.max_new_tokens or task.answer_tokens
        splits = task.splits()
        model = get_model(self.params.model)
        training = self.params.training
        result_model = trained_model(
            model,
            training.weights if training else None,
            folder,
            settings,
            on_quantized=self.params.quantized,
        )
        test_rows = splits.test[: self.params.test_limit]
        predictions = folder.predictions_file
        forgetting = folder.path / "forgetting.json"
        training_file = folder.path / "training.json"

        def train() -> None:
            assert training is not None
            run_settings = TrainSettings(
                epochs=training.epochs,
                learning_rate=training.learning_rate or DEFAULT_LEARNING_RATE[training.weights],
                batch_size=training.batch_size or task.batch_size,
                gradient_accumulation=training.gradient_accumulation or task.gradient_accumulation,
                max_length=training.max_length or task.max_length,
                answer_tokens=answer_tokens,
                evaluations_per_epoch=training.evaluations_per_epoch,
                seed=self.spec.seed,
            )
            tracker.log_params({"learning_rate": run_settings.learning_rate})
            record = dispatch.train(
                dispatch.TrainingRequest(
                    task=task,
                    splits=splits,
                    model=model,
                    signal=training.signal,
                    weights=training.weights,
                    train_limit=training.train_limit,
                    spare_messages=training.spare_messages,
                    start_from=training.start_from,
                    labels_from=training.labels_from,
                    settings=run_settings,
                    folder=folder,
                    tracker=tracker,
                    bench=settings,
                    inputs=context.inputs,
                    eval_batch_size=self.params.eval_batch_size,
                    max_new_tokens=answer_tokens,
                )
            )
            atomic.write_json(training_file, record)

        def answer() -> None:
            shots = pick_shots(
                task.examples("train", splits.train), self.params.shots, self.spec.seed
            )
            examples = task.examples("test", test_rows)
            chats = [task.prompt(e, shots, list_labels=self.params.list_labels) for e in examples]
            generator = result_model.generator(
                batch_size=self.params.eval_batch_size, max_new_tokens=answer_tokens
            )
            answers = generator.answer(
                chats, progress=lambda n: tracker.log_metrics({"answered": n}, step=n)
            )
            parsed = [task.parse(a) for a in answers]
            prompts = [chat[-1]["content"] for chat in chats]
            predictions_table(examples, prompts, answers, parsed, task.is_right).to_parquet(
                predictions
            )

        def check_forgetting() -> None:
            model_dir, adapter_dir = result_model.forgetting_model
            run_in_fresh_process(
                {
                    "model_dir": str(model_dir),
                    "adapter_dir": str(adapter_dir) if adapter_dir else None,
                    "questions": self.params.forgetting_questions,
                    "seed": self.spec.seed,
                    "batch_size": self.params.forgetting_batch_size,
                },
                folder.path,
            )

        def dequantize() -> None:
            mlx_backend.dequantize(
                existing_quantized_dir(model, settings), folder.full_precision_dir
            )

        seconds = run_stages(
            folder,
            tracker,
            [
                *([Stage("train", train)] if training else []),
                *([Stage("dequantize", dequantize)] if self.params.quantized else []),
                Stage("answer", answer),
                Stage("forgetting", check_forgetting),
            ],
        )
        scores = score(pd.read_parquet(predictions), label_metrics=task.has_label_list)
        forgot = atomic.read_json(forgetting)
        tracker.log_metrics(
            {
                **scores.as_metrics(),
                **{f"{quiz}_accuracy": value["accuracy"] for quiz, value in forgot.items()},
            },
            step=0,
        )
        trained = atomic.read_json(training_file) if training else None
        if trained:
            tracker.log_metrics({"trainable_share": trained["trainable_share"]}, step=0)
        atomic.write_json(
            folder.result_file,
            {
                "scores": scores.as_metrics(),
                "forgetting": forgot,
                "training": trained,
                "seconds": seconds,
            },
        )
