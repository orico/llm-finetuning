"""The task interface: examples, prompts, reading answers and deciding whether they are right."""

from dataclasses import dataclass
from typing import Protocol

from ftbench.tasks.splits import Splits

Messages = list[dict[str, str]]
"""A chat: [{"role": "user" | "assistant", "content": ...}, ...]."""


@dataclass(frozen=True)
class Example:
    row_id: int
    """Position of the row in the official file it comes from."""
    text: str
    """What the model reads (for SQL: the table description and the question)."""
    label: str
    """The reference answer (an intent name, or a SQL query)."""


@dataclass(frozen=True)
class ParsedAnswer:
    label: str | None
    """The answer read from the model's text, as written; None if none could be read."""
    reason: str
    """How it was read ("exact", "contains", ...) or why it could not be."""


class Task(Protocol):
    name: str
    display_name: str
    """How reports name the task, for example "Banking77"."""
    answer_tokens: int
    """Longest answer the model may write, in tokens (measured per task)."""
    max_length: int
    """Longest training sequence, question and answer, in tokens."""
    batch_size: int
    """Messages per training pass."""
    gradient_accumulation: int
    """Passes per update. Every task updates on 8 messages; tasks with long sequences use
    smaller passes to fit in memory (decision 0010)."""
    has_label_list: bool
    """True when every answer is one of a fixed list (then macro precision, recall and F1
    mean something); False for written answers such as SQL queries."""

    def splits(self) -> Splits:
        """The saved splits; ``ftbench data fetch`` makes them."""
        ...

    def make_splits(self) -> Splits: ...

    def examples(self, split: str, row_ids: tuple[int, ...]) -> list[Example]: ...

    def prompt(self, example: Example, shots: list[Example], *, list_labels: bool) -> Messages:
        """The chat that asks for ``example``'s answer, after solved ``shots``; with
        ``list_labels`` the instruction names every label (tasks without a label list
        ignore it)."""
        ...

    def target(self, example: Example) -> str:
        """The answer the model should give."""
        ...

    def parse(self, answer: str) -> ParsedAnswer:
        """The answer read from the model's text, kept as written (distillation trains on it)."""
        ...

    def is_right(self, parsed: ParsedAnswer, reference: str) -> bool:
        """Whether the read answer counts as the reference answer."""
        ...

    def wrong_answers(self, examples: list[Example], seed: int) -> dict[int, str]:
        """One plausible wrong answer per example, chosen with the seed (ORPO, KTO)."""
        ...
