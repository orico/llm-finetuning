from dataclasses import dataclass

import pandas as pd

from ftbench.comparison import Light, compare_with, significance_markdown
from ftbench.evaluation import Scores, score

MESSAGES = 200


@dataclass(frozen=True)
class Method:
    name: str
    answers: pd.DataFrame

    @property
    def scores(self) -> Scores:
        return score(self.answers, label_metrics=True)


def method(name: str, right: int) -> Method:
    """Right on the first ``right`` messages; two intents, alternating."""
    labels = ["a" if i % 2 else "b" for i in range(MESSAGES)]
    parsed = [label if i < right else None for i, label in enumerate(labels)]
    return Method(
        name,
        pd.DataFrame(
            {
                "row_id": list(range(MESSAGES)),
                "label": labels,
                "parsed_label": parsed,
                "correct": [p == label for p, label in zip(parsed, labels, strict=True)],
            }
        ).sample(frac=1, random_state=0),  # saved order does not matter
    )


METHODS = [method("zero-shot", 10), method("lora", 120), method("full", 160), method("dora", 118)]


def test_lights_show_better_same_and_worse_than_the_reference() -> None:
    comparisons = compare_with(METHODS, "lora", label_metrics=True)

    assert {name: c.light for name, c in comparisons.items()} == {
        "zero-shot": Light.WORSE,
        "full": Light.BETTER,
        "dora": Light.SAME,
    }
    assert comparisons["full"].accuracy.only_first_right == 40
    full_f1 = comparisons["full"].f1
    assert full_f1 is not None and full_f1.difference > 0


def test_no_reference_run_means_no_comparisons() -> None:
    assert compare_with(METHODS, "missing", label_metrics=True) == {}


def test_table_is_best_first_with_the_reference_marked() -> None:
    table = significance_markdown(METHODS, label_metrics=True)
    names = [line.split(" | ")[1] for line in table.splitlines() if line.startswith("| ")][1:]

    assert names == ["full", "lora", "dora", "zero-shot"]
    assert "| ⚪ | lora |" in table
    assert "| 🟢 | full |" in table


def test_without_a_label_list_only_accuracy_is_compared() -> None:
    comparisons = compare_with(METHODS, "lora", label_metrics=False)
    table = significance_markdown(METHODS, label_metrics=False)

    assert comparisons["full"].light is Light.BETTER
    assert comparisons["full"].f1 is None
    assert "| 🟢 | full | 80.0% | 1.000 |" in table  # precision still from the scores
