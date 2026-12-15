from pathlib import Path

import pytest

from ftbench.settings import Settings
from ftbench.tasks import Banking77, Example, ParsedAnswer, UnknownTaskError, build_task


def test_the_registry_builds_known_tasks_and_refuses_unknown_ones(tmp_path: Path) -> None:
    settings = Settings(home=tmp_path)

    assert isinstance(build_task("banking77", settings), Banking77)
    with pytest.raises(UnknownTaskError):
        build_task("no-such-task", settings)


def test_banking77_wrong_answers_are_other_intents_and_repeatable(tmp_path: Path) -> None:
    task = Banking77(Settings(home=tmp_path))
    task.__dict__["labels"] = ("a", "b", "c")  # skip loading the dataset
    examples = [Example(i, "text", "abc"[i % 3]) for i in range(30)]

    wrong = task.wrong_answers(examples, seed=0)

    assert all(wrong[e.row_id] != e.label for e in examples)
    assert wrong == task.wrong_answers(examples, seed=0)
    assert task.is_right(ParsedAnswer("a", "exact"), "a")
    assert not task.is_right(ParsedAnswer(None, "no intent name found"), "a")
