"""The task interface: examples, prompts and scoring of one answer."""

from dataclasses import dataclass
from typing import Protocol

Messages = list[dict[str, str]]
"""A chat: [{"role": "user" | "assistant", "content": ...}, ...]."""


@dataclass(frozen=True)
class Example:
    row_id: int
    """Position of the row in the official file it comes from."""
    text: str
    label: str


@dataclass(frozen=True)
class ParsedAnswer:
    label: str | None
    """The label read from the answer, or None if no label could be read."""
    reason: str
    """How it was read ("exact", "contains", ...) or why it could not be."""


class Task(Protocol):
    name: str
    labels: tuple[str, ...]

    def prompt(self, example: Example, shots: list[Example], *, list_labels: bool) -> Messages:
        """The chat that asks for ``example``'s label, after solved ``shots``; with
        ``list_labels`` the instruction names every label."""
        ...

    def target(self, example: Example) -> str:
        """The answer the model should give."""
        ...

    def parse(self, answer: str) -> ParsedAnswer: ...
