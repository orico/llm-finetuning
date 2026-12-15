"""The main experiment's job: one method on the task, from (optional) training to scores."""

import random

import pandas as pd

from ftbench.evaluation import predictions_table, score
from ftbench.forgetting import run_in_fresh_process
from ftbench.generation import HfGenerator
from ftbench.jobs.base import Job, JobContext, JobParams, ResourceClass
from ftbench.jobs.registry import register
from ftbench.models import get_model, local_files
from ftbench.pipeline import Stage, run_stages
from ftbench.runs import atomic
from ftbench.tasks import Banking77, Example

PREDICTIONS_FILE = "predictions.parquet"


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
    forgetting_batch_size: int = 16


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

        def answer() -> None:
            shots = pick_shots(
                task.examples("train", splits.train), self.params.shots, self.spec.seed
            )
            examples = task.examples("test", test_rows)
            chats = [task.prompt(e, shots, list_labels=self.params.list_labels) for e in examples]
            generator = HfGenerator(
                model_dir,
                model_dir,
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
                    "model_dir": str(model_dir),
                    "adapter_dir": None,
                    "questions": self.params.forgetting_questions,
                    "seed": self.spec.seed,
                    "batch_size": self.params.forgetting_batch_size,
                },
                folder.path,
            )

        seconds = run_stages(
            folder,
            tracker,
            [Stage("answer", answer), Stage("forgetting", check_forgetting)],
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
        atomic.write_json(
            folder.result_file,
            {"scores": scores.as_metrics(), "forgetting": forgot, "seconds": seconds},
        )
