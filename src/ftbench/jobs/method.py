"""The main experiment's job: one method on the task, from (optional) training to scores."""

import random
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from ftbench.evaluation import predictions_table, score
from ftbench.forgetting import run_in_fresh_process
from ftbench.generation import HfGenerator
from ftbench.jobs.base import Job, JobContext, JobParams, ResourceClass
from ftbench.jobs.registry import register
from ftbench.models import get_model, local_files
from ftbench.pipeline import Stage, run_stages
from ftbench.runs import atomic
from ftbench.signals import Signal, supervised
from ftbench.tasks import Banking77, Example
from ftbench.trainers.trl_backend import TrainSettings, train_supervised
from ftbench.weights import DEFAULT_LEARNING_RATE, WeightsMethod, plan

PREDICTIONS_FILE = "predictions.parquet"


class TrainingParams(JobParams):
    """How the model is trained; absent for the untrained baselines."""

    signal: Signal = Signal.SUPERVISED
    weights: WeightsMethod
    epochs: float = 2.0
    learning_rate: float | None = None
    """None means the weights method's default (decision 0007)."""
    batch_size: int = 8
    max_length: int = 128
    evaluations_per_epoch: int = 2
    """Check-set loss is measured, and a checkpoint saved, this often per pass."""
    train_limit: int | None = None
    """Train on only the first N training messages (quick checks); None means all 1,000."""


class MethodParams(JobParams):
    model: str = "gemma270m"
    shots: int = 0
    """Solved training examples shown before each question (baselines)."""
    list_labels: bool = True
    """Name all 77 intents in the question (baselines); trained methods use the short question."""
    test_limit: int | None = None
    """Answer only the first N test messages (quick checks); None means all 1,000."""
    eval_batch_size: int = 16
    max_new_tokens: int = 24
    forgetting_questions: int = 500
    forgetting_batch_size: int = 2
    """Measured: batch 16 took 8.8 GB of free memory (262,144-word score tables), batch 2 2.9 GB."""
    training: TrainingParams | None = None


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
        task = Banking77(settings)
        splits = task.splits()
        model_dir = local_files(get_model(self.params.model), settings)
        test_rows = splits.test[: self.params.test_limit]
        predictions = folder.path / PREDICTIONS_FILE
        forgetting = folder.path / "forgetting.json"

        training = self.params.training
        trained_model_dir, adapter_dir = self._trained_model(model_dir, folder.weights_dir)
        training_file = folder.path / "training.json"

        def train() -> None:
            assert training is not None
            train_examples = task.examples("train", splits.train[: training.train_limit])
            check_examples = task.examples("train", splits.check)
            settings_for_run = TrainSettings(
                epochs=training.epochs,
                learning_rate=training.learning_rate or DEFAULT_LEARNING_RATE[training.weights],
                batch_size=training.batch_size,
                max_length=training.max_length,
                evaluations_per_epoch=training.evaluations_per_epoch,
                seed=self.spec.seed,
            )
            tracker.log_params({"learning_rate": settings_for_run.learning_rate})
            result = train_supervised(
                model_dir,
                plan(training.weights, str(model_dir)),
                supervised(task, train_examples),
                supervised(task, check_examples),
                settings_for_run,
                checkpoints=folder.checkpoints_dir,
                weights_dir=folder.weights_dir,
                tracker=tracker,
            )
            atomic.write_json(
                training_file,
                {
                    **asdict(result),
                    "trainable_share": result.trainable_parameters / result.total_parameters,
                    "learning_rate": settings_for_run.learning_rate,
                    "weights_bytes": sum(
                        f.stat().st_size for f in folder.weights_dir.rglob("*") if f.is_file()
                    ),
                },
            )

        def answer() -> None:
            shots = pick_shots(
                task.examples("train", splits.train), self.params.shots, self.spec.seed
            )
            examples = task.examples("test", test_rows)
            chats = [task.prompt(e, shots, list_labels=self.params.list_labels) for e in examples]
            generator = HfGenerator(
                trained_model_dir,
                model_dir,
                adapter_dir=adapter_dir,
                batch_size=self.params.eval_batch_size,
                max_new_tokens=self.params.max_new_tokens,
            )
            answers = generator.answer(
                chats, progress=lambda n: tracker.log_metrics({"answered": n}, step=n)
            )
            parsed = [task.parse(a) for a in answers]
            prompts = [chat[-1]["content"] for chat in chats]
            predictions_table(examples, prompts, answers, parsed).to_parquet(predictions)

        def check_forgetting() -> None:
            run_in_fresh_process(
                {
                    "model_dir": str(trained_model_dir),
                    "adapter_dir": str(adapter_dir) if adapter_dir else None,
                    "questions": self.params.forgetting_questions,
                    "seed": self.spec.seed,
                    "batch_size": self.params.forgetting_batch_size,
                },
                folder.path,
            )

        seconds = run_stages(
            folder,
            tracker,
            [
                *([Stage("train", train)] if training else []),
                Stage("answer", answer),
                Stage("forgetting", check_forgetting),
            ],
        )
        scores = score(pd.read_parquet(predictions))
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

    def _trained_model(self, model_dir: Path, weights_dir: Path) -> tuple[Path, Path | None]:
        """Where answers come from: (model folder, add-on weights folder or None)."""
        training = self.params.training
        if training is None:
            return model_dir, None
        if plan(training.weights, str(model_dir)).peft_config is None:
            return weights_dir, None
        return model_dir, weights_dir
