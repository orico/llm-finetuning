"""Score answers (accuracy, macro-F1, noise band) and run the forgetting check."""

import math
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ftbench.tasks import Example, ParsedAnswer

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
    macro_f1: float
    unreadable: int
    """Answers in which no label could be found; counted as wrong."""

    def as_metrics(self) -> dict[str, float]:
        return {key: float(value) for key, value in asdict(self).items()}


def noise_band(proportion: float, n: int) -> float:
    return Z_95 * math.sqrt(proportion * (1 - proportion) / n)


def macro_f1(truth: list[str], predicted: list[str | None]) -> float:
    """Average over the true labels of each label's F1 score."""
    labels = sorted(set(truth))
    true_positive = Counter(t for t, p in zip(truth, predicted, strict=True) if t == p)
    predicted_count = Counter(p for p in predicted if p is not None)
    truth_count = Counter(truth)
    scores = []
    for label in labels:
        tp = true_positive[label]
        precision = tp / predicted_count[label] if predicted_count[label] else 0.0
        recall = tp / truth_count[label]
        scores.append(2 * precision * recall / (precision + recall) if tp else 0.0)
    return sum(scores) / len(scores)


def _parsed_columns(parsed: list[ParsedAnswer], labels: list[str]) -> dict[str, list[Any]]:
    """The label read from each answer, why, and whether it is the right one."""
    return {
        "parsed_label": [p.label for p in parsed],
        "parse_reason": [p.reason for p in parsed],
        "correct": [p.label == label for p, label in zip(parsed, labels, strict=True)],
    }


def predictions_table(
    examples: list[Example], prompts: list[str], answers: list[str], parsed: list[ParsedAnswer]
) -> pd.DataFrame:
    """Every test answer, raw and parsed, with whether it is right."""
    return pd.DataFrame(
        {
            "row_id": [e.row_id for e in examples],
            "text": [e.text for e in examples],
            "label": [e.label for e in examples],
            "prompt": prompts,
            "answer": answers,
            **_parsed_columns(parsed, [e.label for e in examples]),
        }
    )


def reparse(table: pd.DataFrame, parse: Callable[[str], ParsedAnswer]) -> pd.DataFrame:
    """The saved answers read again with ``parse``, so a fixed reader rescores a run without
    running the model again. The saved table itself is not changed."""
    parsed = [parse(answer) for answer in table["answer"]]
    return table.assign(**_parsed_columns(parsed, list(table["label"])))


def score(table: pd.DataFrame) -> Scores:
    n = len(table)
    accuracy = float(table["correct"].mean())
    return Scores(
        n=n,
        accuracy=accuracy,
        accuracy_band=noise_band(accuracy, n),
        macro_f1=macro_f1(
            list(table["label"]), [None if pd.isna(p) else p for p in table["parsed_label"]]
        ),
        unreadable=int(table["parsed_label"].isna().sum()),
    )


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
