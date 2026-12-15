"""The teacher-labels job: a bigger model, in Ollama, labels the training messages."""

import pandas as pd

from ftbench.data.ollama import TEACHER, OllamaModel, installed
from ftbench.evaluation import predictions_table, score
from ftbench.generation import OllamaGenerator
from ftbench.jobs.base import Job, JobContext, JobParams, ResourceClass
from ftbench.jobs.registry import register
from ftbench.pipeline import Stage, run_stages
from ftbench.runs import atomic
from ftbench.tasks import DEFAULT_TASK, build_task

LABELS_FILE = "teacher_labels.parquet"


class TeacherLabelsParams(JobParams):
    task: str = DEFAULT_TASK
    teacher: str = TEACHER.name
    max_new_tokens: int | None = None
    """Longest answer in tokens; None means the task's."""
    request_timeout_s: float = 120.0
    train_limit: int | None = None
    """Label only the first N training messages (quick checks); None means all 1,000."""


@register
class TeacherLabelsJob(Job[TeacherLabelsParams]):
    """Every training message, the teacher's raw answer and the label read from it. Answers
    with no readable label are kept, with the reason; distillation trains on the others."""

    kind = "teacher-labels"
    default_resource_class = ResourceClass.GPU
    params_model = TeacherLabelsParams

    def execute(self, context: JobContext) -> None:
        task = build_task(self.params.task, context.settings)
        examples = task.examples("train", task.splits().train[: self.params.train_limit])
        table_path = context.folder.path / LABELS_FILE

        def label() -> None:
            chats = [task.prompt(e, [], list_labels=True) for e in examples]
            generator = OllamaGenerator(
                self.params.teacher,
                max_new_tokens=self.params.max_new_tokens or task.answer_tokens,
                seed=self.spec.seed,
                timeout_s=self.params.request_timeout_s,
            )
            answers = generator.answer(
                chats, progress=lambda n: context.tracker.log_metrics({"labelled": n}, step=n)
            )
            parsed = [task.parse(a) for a in answers]
            prompts = [chat[-1]["content"] for chat in chats]
            predictions_table(examples, prompts, answers, parsed, task.is_right).to_parquet(
                table_path
            )

        seconds = run_stages(context.folder, context.tracker, [Stage("label", label)])
        agreement = score(pd.read_parquet(table_path), label_metrics=task.has_label_list)
        context.tracker.log_metrics(
            {"teacher_agreement": agreement.accuracy, "teacher_unreadable": agreement.unreadable},
            step=0,
        )
        atomic.write_json(
            context.folder.result_file,
            {
                "teacher": installed(OllamaModel(self.params.teacher)),
                "agreement_with_official_labels": agreement.as_metrics(),
                "seconds": seconds,
            },
        )
