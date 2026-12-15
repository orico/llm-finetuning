"""Which methods differ from a reference method beyond chance, shown with traffic lights.

Every method answered the same test messages, so each comparison is paired: McNemar's
exact test for accuracy, a paired bootstrap for macro-F1, and Holm's correction because
many methods are compared at once.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import pandas as pd

from ftbench.evaluation import Scores, macro_scores, parsed_labels
from ftbench.significance import (
    BootstrapDifference,
    McNemar,
    Rows,
    holm,
    mcnemar_exact,
    paired_bootstrap,
)

REFERENCE = "lora"
"""Every method is compared with plain LoRA, the usual first choice."""
UNTRAINED = "zero-shot"
"""And with the untrained model, to show whether it learned anything at all."""
SIGNIFICANCE_LEVEL = 0.05
"""Adjusted p-values below this count as a real difference."""
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0


class Scored(Protocol):
    """A method's saved test answers and their scores (a report row)."""

    @property
    def name(self) -> str: ...
    @property
    def answers(self) -> pd.DataFrame: ...
    @property
    def scores(self) -> Scores: ...


class Light(StrEnum):
    BETTER = "🟢"
    SAME = "🟡"
    WORSE = "🔴"
    REFERENCE = "⚪"


@dataclass(frozen=True)
class Comparison:
    """One method against the reference, with p-values already corrected by Holm."""

    accuracy: McNemar
    accuracy_p: float
    f1: BootstrapDifference | None
    f1_p: float | None
    """None for tasks without a fixed label list, where F1 means nothing."""

    @property
    def significant(self) -> bool:
        """Decided by accuracy, the main score; macro-F1 is shown beside it."""
        return self.accuracy_p < SIGNIFICANCE_LEVEL

    @property
    def ahead(self) -> bool:
        """The method is right on more of the disputed messages than the reference."""
        return self.accuracy.only_first_right > self.accuracy.only_second_right

    @property
    def light(self) -> Light:
        if not self.significant:
            return Light.SAME
        return Light.BETTER if self.ahead else Light.WORSE


def _in_test_order(row: Scored) -> pd.DataFrame:
    return row.answers.sort_values("row_id").reset_index(drop=True)


def _f1_on(answers: pd.DataFrame) -> "_F1":
    return _F1(list(answers["label"]), parsed_labels(answers))


@dataclass(frozen=True)
class _F1:
    truth: list[str]
    predicted: list[str | None]

    def __call__(self, rows: Rows) -> float:
        return macro_scores([self.truth[i] for i in rows], [self.predicted[i] for i in rows]).f1


def compare_with(
    rows: Sequence[Scored], reference: str, *, label_metrics: bool
) -> dict[str, Comparison]:
    """Every method against ``reference``; empty if the reference has no finished run.
    F1 is compared only with ``label_metrics`` (tasks with a fixed label list)."""
    by_name = {row.name: _in_test_order(row) for row in rows}
    if reference not in by_name:
        return {}
    base = by_name[reference]
    accuracy: dict[str, McNemar] = {}
    f1: dict[str, BootstrapDifference] = {}
    for name, answers in by_name.items():
        if name == reference:
            continue
        if list(answers["row_id"]) != list(base["row_id"]):
            raise ValueError(f"{name} and {reference} were not scored on the same messages")
        accuracy[name] = mcnemar_exact(list(answers["correct"]), list(base["correct"]))
        if not label_metrics:
            continue
        f1[name] = paired_bootstrap(
            len(answers),
            _f1_on(answers),
            _f1_on(base),
            resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
    accuracy_p = holm({name: test.p_value for name, test in accuracy.items()})
    f1_p = holm({name: test.p_value for name, test in f1.items()})
    return {
        name: Comparison(accuracy[name], accuracy_p[name], f1.get(name), f1_p.get(name))
        for name in accuracy
    }


def format_score(value: float | None) -> str:
    """A 0-to-1 score with three decimals; "—" where the task has no such score."""
    return "—" if value is None else f"{value:.3f}"


def _p(value: float) -> str:
    """Below the bootstrap's resolution (1 / resamples) or tinier, shown as < 0.001."""
    return "< 0.001" if value < 0.001 else f"{value:.2g}"


def significance_markdown(rows: Sequence[Scored], *, label_metrics: bool) -> str:
    """The table, best accuracy first, then how to read it."""
    against_reference = compare_with(rows, REFERENCE, label_metrics=label_metrics)
    against_untrained = compare_with(rows, UNTRAINED, label_metrics=False)
    lines = [
        "| | Method | Accuracy | Precision | Recall | F1 "
        f"| Better than {UNTRAINED}? (adjusted p) "
        f"| Messages right only here / only with {REFERENCE} "
        f"| vs {REFERENCE}: adjusted p, accuracy "
        f"| vs {REFERENCE}: F1 difference [95% range] "
        f"| vs {REFERENCE}: adjusted p, F1 |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in sorted(rows, key=lambda r: r.scores.accuracy, reverse=True):
        scores = row.scores
        untrained = against_untrained.get(row.name)
        versus = against_reference.get(row.name)
        light = versus.light if versus else Light.REFERENCE
        untrained_cell = (
            f"{'yes' if untrained.significant and untrained.ahead else 'no'} "
            f"({_p(untrained.accuracy_p)})"
            if untrained
            else "—"
        )
        if versus:
            f1 = versus.f1
            f1_cells = (
                f"{f1.difference:+.3f} [{f1.low:+.3f}, {f1.high:+.3f}] | {_p(versus.f1_p)}"
                if f1 is not None and versus.f1_p is not None
                else "— | —"
            )
            reference_cells = (
                f"{versus.accuracy.only_first_right} / {versus.accuracy.only_second_right} "
                f"| {_p(versus.accuracy_p)} | {f1_cells}"
            )
        else:
            reference_cells = "— | — | — | —"
        lines.append(
            f"| {light.value} | {row.name} | {scores.accuracy:.1%} "
            f"| {format_score(scores.macro_precision)} | {format_score(scores.macro_recall)} "
            f"| {format_score(scores.macro_f1)} | {untrained_cell} "
            f"| {reference_cells} |"
        )
    legend = (
        f"\n{Light.BETTER.value} significantly better than {REFERENCE}, "
        f"{Light.SAME.value} no significant difference, "
        f"{Light.WORSE.value} significantly worse, {Light.REFERENCE.value} {REFERENCE} itself; "
        f"decided by accuracy at adjusted p < {SIGNIFICANCE_LEVEL}. Precision, recall and F1 are "
        "worked out per intent, then averaged. Accuracy: McNemar's exact test on the messages "
        "the two methods disagree on. F1: paired bootstrap, the 1,000 test messages drawn again "
        f"{BOOTSTRAP_RESAMPLES:,} times. p-values corrected with Holm's method for the number "
        "of methods compared.\n"
    )
    return "\n".join(lines) + "\n" + legend
