import math

import pandas as pd
import pytest

from ftbench.evaluation import (
    forgetting_samples,
    macro_scores,
    noise_band,
    predictions_table,
    score,
)
from ftbench.jobs.method import pick_shots
from ftbench.tasks import Example, ParsedAnswer


def test_noise_band_at_half_on_a_thousand() -> None:
    assert noise_band(0.5, 1000) == pytest.approx(0.031, abs=0.0005)


def test_macro_scores_average_per_label_and_count_unreadable_against_recall() -> None:
    truth = ["a", "a", "b", "b"]
    predicted: list[str | None] = ["a", None, "b", "a"]
    # a: precision 1/2, recall 1/2 -> F1 0.5; b: precision 1, recall 1/2 -> F1 2/3
    macro = macro_scores(truth, predicted)

    assert macro.precision == pytest.approx((0.5 + 1) / 2)
    assert macro.recall == pytest.approx((0.5 + 0.5) / 2)
    assert macro.f1 == pytest.approx((0.5 + 2 / 3) / 2)


def test_score_reads_the_predictions_table() -> None:
    examples = [Example(1, "x", "a"), Example(2, "y", "b")]
    parsed = [ParsedAnswer("a", "exact"), ParsedAnswer(None, "no intent name found")]
    table = predictions_table(
        examples, ["p1", "p2"], ["a", "??"], parsed, lambda p, ref: p.label == ref
    )

    scores = score(table, label_metrics=True)

    assert (scores.n, scores.accuracy, scores.unreadable) == (2, 0.5, 1)
    assert list(table["correct"]) == [True, False]
    assert scores.accuracy_band == pytest.approx(1.96 * math.sqrt(0.25 / 2))
    assert isinstance(table, pd.DataFrame)


def test_forgetting_questions_are_fixed_spread_and_within_each_quiz() -> None:
    first, again = forgetting_samples(500, 0), forgetting_samples(500, 0)

    assert first == again
    assert len(first["piqa"]) == 500 and max(first["piqa"]) < 1838
    assert len(set(first["hellaswag"])) == 500


def test_shots_have_different_labels_and_depend_on_the_seed() -> None:
    train = [Example(i, f"t{i}", f"l{i % 3}") for i in range(30)]

    shots = pick_shots(train, 3, seed=0)

    assert len({s.label for s in shots}) == 3
    assert shots == pick_shots(train, 3, seed=0)


def test_a_task_without_a_label_list_gets_no_macro_scores() -> None:
    examples = [Example(1, "x", "SELECT a"), Example(2, "y", "SELECT b")]
    parsed = [ParsedAnswer("select a", "code"), ParsedAnswer("SELECT c", "code")]
    table = predictions_table(
        examples,
        ["p1", "p2"],
        ["x", "y"],
        parsed,
        lambda p, ref: (p.label or "").lower() == ref.lower(),
    )

    scores = score(table, label_metrics=False)

    assert scores.accuracy == 0.5
    assert (scores.macro_precision, scores.macro_recall, scores.macro_f1) == (None, None, None)
    assert "macro_f1" not in scores.as_metrics()
