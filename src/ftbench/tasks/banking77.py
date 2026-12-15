"""Banking77: sort a bank customer's message into one of 77 intents."""

import random
import re
from functools import cached_property
from pathlib import Path

from datasets import DatasetDict, load_dataset

from ftbench.data.sources import BANKING77, local_dir
from ftbench.runs import atomic
from ftbench.settings import Settings
from ftbench.tasks.base import Example, Messages, ParsedAnswer
from ftbench.tasks.splits import Splits, make_splits, splits_path

TRAIN_SIZE = 1000
CHECK_SIZE = 300
TEST_SIZE = 1000
SPLIT_SEED = 0

LISTED_INSTRUCTION = (
    "Sort this bank customer's message into exactly one of these intents:\n{labels}\n\n"
    "Reply with the intent name only.\n\nMessage: {text}"
)
"""For the untrained baselines, which cannot know the 77 intent names otherwise."""
SHORT_INSTRUCTION = (
    "Sort this bank customer's message into its intent. Reply with the intent name only."
    "\n\nMessage: {text}"
)
"""For trained models, which learn the names from their training answers (decision 0006)."""
FOLLOW_UP = "Message: {text}"
"""Each later message in the same chat (solved examples, then the question)."""


def normalise(text: str) -> str:
    """Lower case, words joined by underscores, no surrounding quotes or punctuation."""
    words = re.findall(r"[a-z0-9]+", text.lower().replace("'", ""))
    return "_".join(words)


def parse_label(answer: str, labels: tuple[str, ...]) -> ParsedAnswer:
    """Read a label from a model's answer: an exact name on its first line first, then the
    longest label name contained anywhere in it. Answer and names are compared after the same
    cleaning, since some official names are not in clean form ("Refund_not_showing_up",
    "reverted_card_payment?"); the name is returned as the dataset writes it."""
    by_cleaned = {normalise(label): label for label in labels}
    first_line = next((line for line in answer.strip().splitlines() if line.strip()), "")
    cleaned = normalise(first_line)
    if cleaned in by_cleaned:
        return ParsedAnswer(by_cleaned[cleaned], "exact")
    whole = normalise(answer)
    contained = [name for name in by_cleaned if name in whole]
    if contained:
        return ParsedAnswer(by_cleaned[max(contained, key=len)], "contains")
    return ParsedAnswer(None, "no intent name found")


class Banking77:
    """The task over the downloaded official files; splits are made once and saved."""

    name = "banking77"
    display_name = "Banking77"
    answer_tokens = 24
    """An intent name is at most a handful of tokens."""
    max_length = 128
    """Question and intent name fit well inside this (decision 0007)."""
    batch_size = 8
    gradient_accumulation = 1
    has_label_list = True

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def splits_file(self) -> Path:
        return splits_path(self.settings.data_dir, self.name)

    @cached_property
    def _dataset(self) -> DatasetDict:
        dataset: DatasetDict = load_dataset(str(local_dir(BANKING77, self.settings)))
        return dataset

    @cached_property
    def labels(self) -> tuple[str, ...]:
        names: list[str] = self._dataset["train"].features["label"].names
        return tuple(names)

    def _labels_by_row(self, split: str) -> dict[int, str]:
        return {i: self.labels[label] for i, label in enumerate(self._dataset[split]["label"])}

    def examples(self, split: str, row_ids: tuple[int, ...]) -> list[Example]:
        """Rows of the official ``train`` or ``test`` file, in the given order."""
        table = self._dataset[split]
        return [
            Example(row_id=i, text=table[i]["text"], label=self.labels[table[i]["label"]])
            for i in row_ids
        ]

    def make_splits(self) -> Splits:
        return make_splits(
            self._labels_by_row("train"),
            self._labels_by_row("test"),
            train_size=TRAIN_SIZE,
            check_size=CHECK_SIZE,
            test_size=TEST_SIZE,
            seed=SPLIT_SEED,
        )

    def splits(self) -> Splits:
        """The saved splits; ``ftbench data fetch`` makes them."""
        return Splits.from_json(atomic.read_json(self.splits_file))

    def prompt(self, example: Example, shots: list[Example], *, list_labels: bool) -> Messages:
        """One chat: the instruction with the first message, solved ``shots`` as earlier
        turns, then ``example``. ``list_labels`` puts the 77 intent names in the instruction."""
        instruction = LISTED_INSTRUCTION if list_labels else SHORT_INSTRUCTION
        messages: Messages = []
        for i, item in enumerate([*shots, example]):
            template = instruction if i == 0 else FOLLOW_UP
            content = template.format(labels=", ".join(self.labels), text=item.text)
            messages.append({"role": "user", "content": content})
            if item is not example:
                messages.append({"role": "assistant", "content": self.target(item)})
        return messages

    def target(self, example: Example) -> str:
        return example.label

    def parse(self, answer: str) -> ParsedAnswer:
        return parse_label(answer, self.labels)

    def is_right(self, parsed: ParsedAnswer, reference: str) -> bool:
        """The intent read from the answer is the reference intent."""
        return parsed.label == reference

    def wrong_answers(self, examples: list[Example], seed: int) -> dict[int, str]:
        """One wrong intent per message, picked at random with the seed."""
        rng = random.Random(seed)
        return {
            e.row_id: rng.choice([label for label in self.labels if label != e.label])
            for e in examples
        }
