from collections.abc import Callable, Sequence

import pytest

from ftbench.significance import holm, mcnemar_exact, paired_bootstrap, spearman


def test_mcnemar_counts_only_the_messages_the_two_methods_disagree_on() -> None:
    first = [True, True, True, False, True, False]
    second = [True, False, False, False, True, True]

    result = mcnemar_exact(first, second)

    assert (result.only_first_right, result.only_second_right) == (2, 1)
    # 3 disagreements, 1 for the smaller side: 2 * (1 + 3) / 8 = 1.0
    assert result.p_value == pytest.approx(1.0)


def test_mcnemar_finds_a_clear_winner() -> None:
    first = [True] * 20
    second = [False] * 20

    assert mcnemar_exact(first, second).p_value == pytest.approx(2 / 2**20)


def test_mcnemar_with_no_disagreement_is_not_significant() -> None:
    assert mcnemar_exact([True, False], [True, False]).p_value == 1.0


def accuracy_of(right: list[bool]) -> Callable[[Sequence[int]], float]:
    def score(rows: Sequence[int]) -> float:
        return sum(right[i] for i in rows) / len(rows)

    return score


def test_bootstrap_separates_a_real_gap_and_not_a_tiny_one() -> None:
    better = [True] * 80 + [False] * 20
    worse = [True] * 50 + [False] * 50
    nearly = [True] * 79 + [False] * 21

    clear = paired_bootstrap(100, accuracy_of(better), accuracy_of(worse), resamples=500, seed=0)
    unclear = paired_bootstrap(100, accuracy_of(better), accuracy_of(nearly), resamples=500, seed=0)

    assert clear.difference == pytest.approx(0.30)
    assert clear.low > 0 and clear.p_value == 0.0
    assert unclear.difference == pytest.approx(0.01)
    assert unclear.low <= 0 <= unclear.high and unclear.p_value > 0.05


def test_holm_raises_each_p_value_by_its_rank_and_keeps_the_order() -> None:
    adjusted = holm({"a": 0.01, "b": 0.04, "c": 0.03})

    assert adjusted == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_spearman_is_one_for_the_same_order_and_minus_one_for_the_reverse() -> None:
    same = spearman([1, 2, 3, 4, 5, 6], [10, 20, 30, 40, 50, 60], shuffles=2000, seed=0)
    reverse = spearman([1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1], shuffles=2000, seed=0)

    assert same.rho == pytest.approx(1.0) and same.p_value < 0.01
    assert reverse.rho == pytest.approx(-1.0)


def test_spearman_handles_ties_and_finds_no_link_in_unrelated_orders() -> None:
    tied = spearman([1, 1, 2, 3], [5, 5, 6, 7], shuffles=500, seed=0)
    unrelated = spearman([1, 2, 3, 4, 5, 6, 7, 8], [3, 8, 1, 6, 2, 7, 4, 5], shuffles=2000, seed=0)

    assert tied.rho == pytest.approx(1.0)
    assert unrelated.p_value > 0.05
