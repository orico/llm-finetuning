"""Training signals: what a run learns from, turned into a training dataset."""

from enum import StrEnum

from datasets import Dataset

from ftbench.tasks import Banking77, Example


class Signal(StrEnum):
    SUPERVISED = "supervised"
    DISTILLATION = "distillation"
    CONTINUED_PRETRAINING = "continued-pretraining"
    ORPO = "orpo"
    KTO = "kto"
    DPO = "dpo"
    GRPO = "grpo"


def supervised(task: Banking77, examples: list[Example]) -> Dataset:
    """Prompt-completion pairs: the short question, then the right intent. The loss counts
    only the completion (the answer), not the question."""
    return Dataset.from_list(
        [
            {
                "prompt": task.prompt(example, [], list_labels=False),
                "completion": [{"role": "assistant", "content": task.target(example)}],
            }
            for example in examples
        ]
    )
