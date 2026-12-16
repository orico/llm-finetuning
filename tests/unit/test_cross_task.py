from dataclasses import dataclass

import pandas as pd

from ftbench.cross_task import cross_task_markdown
from ftbench.evaluation import Scores, score

MESSAGES = 200


@dataclass(frozen=True)
class Method:
    name: str
    answers: pd.DataFrame

    @property
    def scores(self) -> Scores:
        return score(self.answers, label_metrics=False)


def method(name: str, right: int) -> Method:
    labels = ["a"] * MESSAGES
    parsed = ["a" if i < right else None for i in range(MESSAGES)]
    return Method(
        name,
        pd.DataFrame(
            {
                "row_id": list(range(MESSAGES)),
                "label": labels,
                "parsed_label": parsed,
                "correct": [p == "a" for p in parsed],
            }
        ),
    )


def test_positions_move_verdicts_compare_and_missing_methods_are_marked() -> None:
    before = [method("zero-shot", 5), method("lora", 120), method("full", 170), method("orpo", 90)]
    after = [method("zero-shot", 5), method("lora", 120), method("full", 118)]

    table = cross_task_markdown("First", before, "Second", after)
    rows = {line.split(" | ")[0].strip("| "): line for line in table.splitlines()}

    assert "| 2 ↓ (was 1) |" in rows["full"], "best before, second now"
    assert "| 1 ↑ (was 2) |" in rows["lora"]
    assert rows["full"].endswith("| **no** |"), "better than LoRA before, the same now"
    assert rows["zero-shot"].endswith("| yes |")
    assert "not run" in rows["orpo"]
    assert "Same verdict against lora for 1 of 2 methods" in table
