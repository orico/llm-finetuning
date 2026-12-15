"""The data-fetch job: download every dataset and model in full, make the splits, count tokens."""

import statistics

from transformers import AutoTokenizer

from ftbench.data import ollama, sources
from ftbench.jobs.base import Job, JobContext, JobParams, ResourceClass
from ftbench.jobs.registry import register
from ftbench.models import get_model, local_files
from ftbench.runs import atomic
from ftbench.settings import Settings
from ftbench.tasks import TASKS, Task, build_task
from ftbench.tasks.splits import Splits, splits_path


class SplitsChangedError(RuntimeError):
    """Saved splits differ from the ones the code makes now; they are never overwritten."""


class DataFetchParams(JobParams):
    model: str = "gemma270m"
    ollama_models: tuple[str, ...] = (ollama.TEACHER.name,)


@register
class DataFetchJob(Job[DataFetchParams]):
    """Every file of every pinned dataset, the pinned model, Ollama models; then every task's
    splits (made once, then only checked) and measured token counts."""

    kind = "data-fetch"
    default_resource_class = ResourceClass.CPU
    params_model = DataFetchParams

    def execute(self, context: JobContext) -> None:
        settings = context.settings
        result: dict[str, object] = {"datasets": {}, "ollama": {}}
        datasets: dict[str, object] = {}
        for source in sources.SOURCES:
            folder = sources.fetch(source, settings)
            datasets[source.name] = {
                "repo_id": source.repo_id,
                "revision": source.revision,
                "folder": str(folder),
                "files": sources.file_manifest(folder),
            }
        result["datasets"] = datasets
        model_dir = local_files(get_model(self.params.model), settings)
        result["model"] = {"name": self.params.model, "files": sources.file_manifest(model_dir)}
        result["ollama"] = {
            name: ollama.pull(ollama.OllamaModel(name)) for name in self.params.ollama_models
        }
        split_summaries: dict[str, object] = {}
        token_summaries: dict[str, object] = {}
        for name in TASKS:
            task = build_task(name, settings)
            splits = save_splits(task, settings)
            split_summaries[name] = {k: v for k, v in splits.to_json().items() if k != "rows"}
            tokens = token_counts(task, splits, str(model_dir))
            token_summaries[name] = tokens
            context.tracker.log_metrics(
                {f"tokens_{name}_{k}": float(v) for k, v in tokens.items()}, step=0
            )
        result["splits"], result["tokens"] = split_summaries, token_summaries
        atomic.write_json(context.folder.result_file, result)


def save_splits(task: Task, settings: Settings) -> Splits:
    """Make the task's splits; save them the first time, afterwards only check them."""
    splits = task.make_splits()
    path = splits_path(settings.data_dir, task.name)
    if path.exists():
        if task.splits() != splits:
            raise SplitsChangedError(f"{path} differs from the splits made now")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_json(path, splits.to_json())
    return splits


def token_counts(task: Task, splits: Splits, model_dir: str) -> dict[str, float]:
    """Measured token lengths with the model's own tokenizer and chat format."""
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    train = task.examples("train", splits.train)
    messages = [len(tokenizer(e.text)["input_ids"]) for e in train]
    labels = [len(tokenizer(e.label)["input_ids"]) for e in train]

    def chat_tokens(shots: int, list_labels: bool) -> int:
        chat = task.prompt(train[shots], train[:shots], list_labels=list_labels)
        text = tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
        return len(tokenizer(text, add_special_tokens=False)["input_ids"])

    return {
        "message_mean": statistics.mean(messages),
        "message_max": max(messages),
        "label_mean": statistics.mean(labels),
        "label_max": max(labels),
        "zero_shot_prompt": chat_tokens(0, list_labels=True),
        "five_shot_prompt": chat_tokens(5, list_labels=True),
        "short_prompt": chat_tokens(0, list_labels=False),
    }
