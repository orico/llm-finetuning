"""Training signals: what a run learns from, turned into training datasets."""

import random
from collections.abc import Mapping
from enum import StrEnum
from typing import Any

from datasets import Dataset

from ftbench.tasks import Banking77, Example, Messages


class Signal(StrEnum):
    SUPERVISED = "supervised"
    DISTILLATION = "distillation"
    CONTINUED_PRETRAINING = "continued-pretraining"
    ORPO = "orpo"
    KTO = "kto"
    DPO = "dpo"
    GRPO = "grpo"


def _question(task: Banking77, example: Example) -> Messages:
    return task.prompt(example, [], list_labels=False)


def _answer(label: str) -> Messages:
    return [{"role": "assistant", "content": label}]


def supervised(
    task: Banking77, examples: list[Example], labels: Mapping[int, str] | None = None
) -> Dataset:
    """Question and answer, loss on the answer only. ``labels`` replaces the official labels
    by row (distillation: the teacher's); rows without a replacement are left out of training
    (they stay in the teacher's table with the reason)."""
    rows = [
        {
            "prompt": _question(task, e),
            "completion": _answer(labels[e.row_id] if labels else e.label),
        }
        for e in examples
        if labels is None or e.row_id in labels
    ]
    return Dataset.from_list(rows)


def raw_text(examples: list[Example]) -> Dataset:
    """Messages as plain text, no labels: the model learns the domain's language."""
    return Dataset.from_list([{"text": e.text} for e in examples])


def random_wrong_labels(task: Banking77, examples: list[Example], seed: int) -> dict[int, str]:
    """One wrong intent per message, picked at random with the seed."""
    rng = random.Random(seed)
    return {
        e.row_id: rng.choice([label for label in task.labels if label != e.label]) for e in examples
    }


def pairs(task: Banking77, examples: list[Example], wrong: Mapping[int, str]) -> Dataset:
    """Preference pairs: the right intent is chosen, a wrong one rejected (ORPO, DPO)."""
    return Dataset.from_list(
        [
            {
                "prompt": _question(task, e),
                "chosen": _answer(e.label),
                "rejected": _answer(wrong[e.row_id]),
            }
            for e in examples
            if e.row_id in wrong
        ]
    )


def marked(task: Banking77, examples: list[Example], wrong: Mapping[int, str]) -> Dataset:
    """Single answers marked good or bad, two per message (KTO)."""
    rows: list[dict[str, Any]] = []
    for e in examples:
        rows.append({"prompt": _question(task, e), "completion": _answer(e.label), "label": True})
        rows.append(
            {"prompt": _question(task, e), "completion": _answer(wrong[e.row_id]), "label": False}
        )
    return Dataset.from_list(rows)


def questions_with_labels(task: Banking77, examples: list[Example]) -> Dataset:
    """Questions only; the right label travels along for the reward (GRPO)."""
    return Dataset.from_list([{"prompt": _question(task, e), "label": e.label} for e in examples])


def right_intent_reward(task: Banking77) -> Any:
    """GRPO's reward: 1 when the answer names the right intent, else 0."""

    def reward(completions: list[Messages], label: list[str], **_: Any) -> list[float]:
        return [
            float(task.parse(completion[0]["content"]).label == right)
            for completion, right in zip(completions, label, strict=True)
        ]

    return reward
