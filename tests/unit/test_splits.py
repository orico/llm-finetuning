import random
from collections import Counter

import pytest

from ftbench.tasks.splits import Splits, balanced_sample, make_splits

LABELS = [f"intent_{i}" for i in range(7)]
TRAIN = {row: LABELS[row % 7] for row in range(700)}
TEST = {row: LABELS[row % 7] for row in range(140)}


def splits() -> Splits:
    return make_splits(TRAIN, TEST, train_size=70, check_size=21, test_size=35, seed=0)


def test_no_row_is_in_two_lists_and_every_training_row_is_used() -> None:
    s = splits()
    train, check, spare = set(s.train), set(s.check), set(s.spare)

    assert not (train & check) and not (train & spare) and not (check & spare)
    assert train | check | spare == set(TRAIN)
    assert (len(s.train), len(s.check), len(s.test)) == (70, 21, 35)


def test_every_label_gets_an_equal_share() -> None:
    counts = Counter(TRAIN[row] for row in splits().train)

    assert set(counts.values()) == {10}


def test_same_seed_same_splits_and_json_round_trip() -> None:
    s = splits()

    assert s == splits()
    assert Splits.from_json(s.to_json()) == s
    assert s.to_json()["sizes"] == {"train": 70, "check": 21, "spare": 609, "test": 35}


def test_asking_for_more_rows_than_exist_fails() -> None:
    with pytest.raises(ValueError, match="only 3 rows"):
        balanced_sample({1: "a", 2: "b", 3: "a"}, 4, random.Random(0))
