"""Seeded, label-balanced splits, saved as lists of row positions with their hashes."""

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path


def balanced_sample(labels: Mapping[int, str], size: int, rng: random.Random) -> list[int]:
    """``size`` row ids spread as evenly as possible over the labels.

    Rows of each label are shuffled, then taken one label at a time in a shuffled
    label order, round after round, so every label gets ``size // labels`` rows
    or one more.
    """
    by_label: dict[str, list[int]] = defaultdict(list)
    for row_id in sorted(labels):
        by_label[labels[row_id]].append(row_id)
    for rows in by_label.values():
        rng.shuffle(rows)
    order = sorted(by_label)
    rng.shuffle(order)
    picked: list[int] = []
    while len(picked) < size:
        progressed = False
        for label in order:
            if by_label[label] and len(picked) < size:
                picked.append(by_label[label].pop())
                progressed = True
        if not progressed:
            raise ValueError(f"only {len(picked)} rows available, {size} asked")
    return sorted(picked)


def splits_path(data_dir: Path, task_name: str) -> Path:
    """Where a task's saved splits live."""
    return data_dir / "splits" / f"{task_name}.json"


def list_hash(row_ids: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps(list(row_ids)).encode()).hexdigest()


@dataclass(frozen=True)
class Splits:
    train: tuple[int, ...]
    check: tuple[int, ...]
    spare: tuple[int, ...]
    """Every other official training row: the only source of extra data."""
    test: tuple[int, ...]
    seed: int

    def to_json(self) -> dict[str, object]:
        lists = {"train": self.train, "check": self.check, "spare": self.spare, "test": self.test}
        return {
            "seed": self.seed,
            "rows": {name: list(rows) for name, rows in lists.items()},
            "sha256": {name: list_hash(rows) for name, rows in lists.items()},
            "sizes": {name: len(rows) for name, rows in lists.items()},
        }

    @classmethod
    def from_json(cls, data: Mapping[str, object]) -> "Splits":
        rows = data["rows"]
        assert isinstance(rows, dict)
        seed = data["seed"]
        assert isinstance(seed, int)
        return cls(
            train=tuple(rows["train"]),
            check=tuple(rows["check"]),
            spare=tuple(rows["spare"]),
            test=tuple(rows["test"]),
            seed=seed,
        )


def make_splits(
    train_labels: Mapping[int, str],
    test_labels: Mapping[int, str],
    *,
    train_size: int,
    check_size: int,
    test_size: int,
    seed: int,
) -> Splits:
    """Training and check rows from the official training file, the rest as the spare
    pool; test rows from the official test file. No row is in two lists."""
    rng = random.Random(seed)
    train = balanced_sample(train_labels, train_size, rng)
    left = {row: label for row, label in train_labels.items() if row not in set(train)}
    check = balanced_sample(left, check_size, rng)
    spare = sorted(set(left) - set(check))
    test = balanced_sample(test_labels, test_size, rng)
    return Splits(tuple(train), tuple(check), tuple(spare), tuple(test), seed)


def make_grouped_splits(
    groups: Sequence[Sequence[int]],
    *,
    train_size: int,
    check_size: int,
    test_size: int,
    seed: int,
) -> Splits:
    """Splits from a dataset with one file and no labels to balance. Rows that share a group
    (for example the same question about the same table) always land in the same list, so a
    test question never also appears in training. Groups are taken in a seeded random order;
    a group that would overflow a list goes to the next one, and the rest is the spare pool."""
    order = list(range(len(groups)))
    random.Random(seed).shuffle(order)
    sizes = {"test": test_size, "train": train_size, "check": check_size}
    filled: dict[str, list[int]] = {name: [] for name in sizes}
    spare: list[int] = []
    for index in order:
        rows = list(groups[index])
        target = next((n for n in sizes if len(filled[n]) + len(rows) <= sizes[n]), None)
        (filled[target] if target else spare).extend(rows)
    short = {n: len(filled[n]) for n in sizes if len(filled[n]) < sizes[n]}
    if short:
        raise ValueError(f"not enough rows: {short} of {sizes}")
    return Splits(
        tuple(sorted(filled["train"])),
        tuple(sorted(filled["check"])),
        tuple(sorted(spare)),
        tuple(sorted(filled["test"])),
        seed,
    )
