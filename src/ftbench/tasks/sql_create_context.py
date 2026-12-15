"""Text-to-SQL: write the SQLite query that answers a question about the tables described.

Data: `b-mc2/sql-create-context`, one file of 78,577 rows (question, table description,
answer query). There is no official test file, so all four lists come from the one file,
with repeated (question, table) pairs kept together.
"""

import random
import re
from collections import defaultdict
from functools import cached_property
from pathlib import Path

from datasets import Dataset, load_dataset

from ftbench.data.sources import SQL_CREATE_CONTEXT, local_dir
from ftbench.runs import atomic
from ftbench.settings import Settings
from ftbench.tasks.base import Example, Messages, ParsedAnswer
from ftbench.tasks.splits import Splits, make_grouped_splits, splits_path

TRAIN_SIZE = 1000
CHECK_SIZE = 300
TEST_SIZE = 1000
SPLIT_SEED = 0

INSTRUCTION = (
    "Write the SQLite query that answers the question about these tables. "
    "Reply with the query only.\n\n{text}"
)
FOLLOW_UP = "{text}"
"""Each later question in the same chat (solved examples, then the question)."""

CODE_BLOCK = re.compile(r"```(?:sql|sqlite)?\s*(.+?)```", re.IGNORECASE | re.DOTALL)
SELECT = re.compile(r"\bSELECT\b.*", re.IGNORECASE | re.DOTALL)
QUOTED = re.compile(r"('(?:[^']|'')*'|\"(?:[^\"]|\"\")*\")")
SPACES = re.compile(r"\s+")
TIGHT = re.compile(r"\s*([(),=<>])\s*")


STATEMENT_END = re.compile(r"[;\n]")


def _first_statement(text: str) -> str:
    """Up to the first `;` or line break outside quotes (a quoted value may hold either)."""
    text = text.strip()
    start = 0
    for quoted in QUOTED.finditer(text):
        end = STATEMENT_END.search(text, start, quoted.start())
        if end:
            return text[: end.start()].strip()
        start = quoted.end()
    end = STATEMENT_END.search(text, start)
    return (text[: end.start()] if end else text).strip()


def parse_query(answer: str) -> ParsedAnswer:
    """The query in the model's answer, as written: the first code block if there is one,
    else the text from the first SELECT to the end of that statement."""
    block = CODE_BLOCK.search(answer)
    if block:
        found = SELECT.search(block.group(1))
        if found:
            return ParsedAnswer(_first_statement(found.group(0)), "code block")
    found = SELECT.search(answer)
    if found:
        return ParsedAnswer(_first_statement(found.group(0)), "select")
    return ParsedAnswer(None, "no query found")


def clean_query(query: str) -> str:
    """The form two queries are compared in. Outside quotes: lower case, one space between
    words, none around ( ) , = < >, no trailing ;. Inside quotes: kept exactly, with "..."
    and '...' treated alike."""
    parts = QUOTED.split(query.strip().rstrip(";").strip())
    cleaned = []
    for i, part in enumerate(parts):
        if i % 2:  # quoted
            cleaned.append("'" + part[1:-1] + "'")
        else:
            cleaned.append(TIGHT.sub(r"\1", SPACES.sub(" ", part.lower())))
    return "".join(cleaned).strip()


class SqlCreateContext:
    """The task over the downloaded file; splits are made once and saved."""

    name = "sql"
    display_name = "Text-to-SQL"
    answer_tokens = 160
    """Measured: the longest answer is 143 tokens (2,000 random rows, Gemma tokenizer)."""
    max_length = 320
    """Measured: longest question + table 97 tokens, answer 143, about 40 for the wording."""
    batch_size = 4
    gradient_accumulation = 2
    """Measured: full fine-tuning with 8 of the longest sequences per pass dropped free memory
    by 5.9 GB, to the governor's 2.5 GB floor. 4 x 2 updates on the same 8 messages."""
    has_label_list = False

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @property
    def splits_file(self) -> Path:
        return splits_path(self.settings.data_dir, self.name)

    @cached_property
    def _rows(self) -> Dataset:
        rows: Dataset = load_dataset(
            str(local_dir(SQL_CREATE_CONTEXT, self.settings)), split="train"
        )
        return rows

    def examples(self, split: str, row_ids: tuple[int, ...]) -> list[Example]:
        """Rows of the one file, in the given order (``split`` only names the list)."""
        return [
            Example(
                row_id=i,
                text=f"Tables: {self._rows[i]['context']}\nQuestion: {self._rows[i]['question']}",
                label=self._rows[i]["answer"],
            )
            for i in row_ids
        ]

    def make_splits(self) -> Splits:
        groups: dict[tuple[str, str], list[int]] = defaultdict(list)
        for i, (question, context) in enumerate(
            zip(self._rows["question"], self._rows["context"], strict=True)
        ):
            groups[(question, context)].append(i)
        return make_grouped_splits(
            list(groups.values()),
            train_size=TRAIN_SIZE,
            check_size=CHECK_SIZE,
            test_size=TEST_SIZE,
            seed=SPLIT_SEED,
        )

    def splits(self) -> Splits:
        """The saved splits; ``ftbench data fetch`` makes them."""
        return Splits.from_json(atomic.read_json(self.splits_file))

    def prompt(self, example: Example, shots: list[Example], *, list_labels: bool) -> Messages:
        """One chat: the instruction with the first question, solved ``shots`` as earlier
        turns, then ``example``. ``list_labels`` has no effect: there is no label list."""
        messages: Messages = []
        for i, item in enumerate([*shots, example]):
            template = INSTRUCTION if i == 0 else FOLLOW_UP
            messages.append({"role": "user", "content": template.format(text=item.text)})
            if item is not example:
                messages.append({"role": "assistant", "content": self.target(item)})
        return messages

    def target(self, example: Example) -> str:
        return example.label

    def parse(self, answer: str) -> ParsedAnswer:
        return parse_query(answer)

    def is_right(self, parsed: ParsedAnswer, reference: str) -> bool:
        """The cleaned query equals the cleaned reference (exact match after cleaning)."""
        return parsed.label is not None and clean_query(parsed.label) == clean_query(reference)

    def wrong_answers(self, examples: list[Example], seed: int) -> dict[int, str]:
        """For each question, the correct query of another, randomly chosen question."""
        rng = random.Random(seed)
        cleaned = [clean_query(e.label) for e in examples]
        if len(set(cleaned)) < 2:
            raise ValueError("wrong answers need at least two different queries")
        wrong = {}
        for i, e in enumerate(examples):
            other = rng.randrange(len(examples))
            while cleaned[other] == cleaned[i]:
                other = rng.randrange(len(examples))
            wrong[e.row_id] = examples[other].label
        return wrong
