"""Score answers (accuracy, macro-F1, noise band) and run the forgetting check."""

import math
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ftbench.tasks import Example, ParsedAnswer, Task

Z_95 = 1.96
"""Normal-distribution factor for a 95% band."""

FORGETTING_QUIZZES = {"hellaswag": 10042, "piqa": 1838}
"""lm-eval quiz name -> number of questions in the split it scores (validation)."""


@dataclass(frozen=True)
class Scores:
    n: int
    accuracy: float
    accuracy_band: float
    """Half-width of the 95% band: accuracy is within ± this of the true value."""
    macro_precision: float | None
    macro_recall: float | None
    macro_f1: float | None
    """Macro scores only for tasks with a fixed label list; None for written answers."""
    unreadable: int
    """Answers in which no answer could be read; counted as wrong."""

    def as_metrics(self) -> dict[str, float]:
        return {key: float(value) for key, value in asdict(self).items() if value is not None}


def noise_band(proportion: float, n: int) -> float:
    return Z_95 * math.sqrt(proportion * (1 - proportion) / n)


@dataclass(frozen=True)
class MacroScores:
    """Each score worked out per intent, then averaged, so every intent counts equally."""

    precision: float
    """When the model names an intent, how often it is right."""
    recall: float
    """Of the messages that truly have an intent, how many the model finds."""
    f1: float
    """The balance of precision and recall (their harmonic mean)."""


def macro_scores(truth: list[str], predicted: list[str | None]) -> MacroScores:
    """Averages over the true labels; an unreadable answer (None) counts against recall only."""
    labels = sorted(set(truth))
    true_positive = Counter(t for t, p in zip(truth, predicted, strict=True) if t == p)
    predicted_count = Counter(p for p in predicted if p is not None)
    truth_count = Counter(truth)
    precisions, recalls, f1s = [], [], []
    for label in labels:
        tp = true_positive[label]
        precision = tp / predicted_count[label] if predicted_count[label] else 0.0
        recall = tp / truth_count[label]
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(2 * precision * recall / (precision + recall) if tp else 0.0)
    return MacroScores(
        precision=sum(precisions) / len(labels),
        recall=sum(recalls) / len(labels),
        f1=sum(f1s) / len(labels),
    )


IsRight = Callable[[ParsedAnswer, str], bool]
"""Whether a read answer counts as the reference answer (``Task.is_right``)."""


def _parsed_columns(
    parsed: list[ParsedAnswer], references: list[str], is_right: IsRight
) -> dict[str, list[Any]]:
    """The answer read from each model answer, why, and whether it is the right one."""
    return {
        "parsed_label": [p.label for p in parsed],
        "parse_reason": [p.reason for p in parsed],
        "correct": [is_right(p, ref) for p, ref in zip(parsed, references, strict=True)],
    }


def predictions_table(
    examples: list[Example],
    prompts: list[str],
    answers: list[str],
    parsed: list[ParsedAnswer],
    is_right: IsRight,
) -> pd.DataFrame:
    """Every test answer, raw and parsed, with whether it is right."""
    return pd.DataFrame(
        {
            "row_id": [e.row_id for e in examples],
            "text": [e.text for e in examples],
            "label": [e.label for e in examples],
            "prompt": prompts,
            "answer": answers,
            **_parsed_columns(parsed, [e.label for e in examples], is_right),
        }
    )


def reparse(table: pd.DataFrame, task: Task) -> pd.DataFrame:
    """The saved answers read and judged again by ``task``, so a fixed reader rescores a run
    without running the model again. The saved table itself is not changed."""
    parsed = [task.parse(answer) for answer in table["answer"]]
    return table.assign(**_parsed_columns(parsed, list(table["label"]), task.is_right))


def score(table: pd.DataFrame, *, label_metrics: bool) -> Scores:
    """Accuracy and its band; macro precision, recall and F1 when ``label_metrics`` (tasks
    with a fixed label list)."""
    n = len(table)
    accuracy = float(table["correct"].mean())
    macro = macro_scores(list(table["label"]), parsed_labels(table)) if label_metrics else None
    return Scores(
        n=n,
        accuracy=accuracy,
        accuracy_band=noise_band(accuracy, n),
        macro_precision=macro.precision if macro else None,
        macro_recall=macro.recall if macro else None,
        macro_f1=macro.f1 if macro else None,
        unreadable=int(table["parsed_label"].isna().sum()),
    )


def parsed_labels(table: pd.DataFrame) -> list[str | None]:
    """The label read from each saved answer; None where no intent could be read."""
    return [None if pd.isna(label) else label for label in table["parsed_label"]]


def forgetting_samples(questions: int, seed: int) -> dict[str, list[int]]:
    """The same fixed, spread-out question positions for every run."""
    rng = random.Random(seed)
    return {
        quiz: sorted(rng.sample(range(size), questions))
        for quiz, size in FORGETTING_QUIZZES.items()
    }


def forgetting_check(
    model_dir: Path,
    *,
    adapter_dir: Path | None,
    questions: int,
    seed: int,
    batch_size: int,
) -> dict[str, Any]:
    """Accuracy and its band on HellaSwag and PIQA, scored by lm-eval on the Apple GPU."""
    from lm_eval import simple_evaluate

    model_args: dict[str, object] = {
        "pretrained": str(model_dir),
        "device": "mps",
        "dtype": "float32",
    }
    if adapter_dir is not None:
        model_args["peft"] = str(adapter_dir)
    output = simple_evaluate(
        model="hf",
        model_args=model_args,
        tasks=list(FORGETTING_QUIZZES),
        samples=forgetting_samples(questions, seed),
        batch_size=batch_size,
    )
    assert output is not None
    result: dict[str, Any] = {}
    for quiz in FORGETTING_QUIZZES:
        accuracy = float(output["results"][quiz]["acc,none"])
        result[quiz] = {
            "accuracy": accuracy,
            "band": noise_band(accuracy, questions),
            "n": questions,
        }
    return result
