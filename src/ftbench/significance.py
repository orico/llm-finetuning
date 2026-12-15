"""Paired significance tests for two methods scored on the same test messages.

Paired means each test message is compared with itself: a message both methods get
right, or both get wrong, says nothing about which method is better.
"""

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

Rows = Sequence[int]
"""Positions of test messages; a bootstrap draw repeats some and leaves out others."""


@dataclass(frozen=True)
class McNemar:
    """McNemar's exact test: does one method win the messages they disagree on more often
    than a fair coin would?"""

    only_first_right: int
    only_second_right: int
    p_value: float


def mcnemar_exact(first_right: Sequence[bool], second_right: Sequence[bool]) -> McNemar:
    first = sum(1 for a, b in zip(first_right, second_right, strict=True) if a and not b)
    second = sum(1 for a, b in zip(first_right, second_right, strict=True) if b and not a)
    disagreements = first + second
    if disagreements == 0:
        return McNemar(first, second, 1.0)
    smaller = min(first, second)
    tail = sum(math.comb(disagreements, k) for k in range(smaller + 1)) / 2**disagreements
    return McNemar(first, second, min(1.0, 2 * tail))


@dataclass(frozen=True)
class BootstrapDifference:
    """A score difference (first minus second), the range holding 95% of the bootstrap
    differences, and how often the difference had the other sign."""

    difference: float
    low: float
    high: float
    p_value: float
    """Two-sided; it cannot go below 1 / resamples, so 0.0 means "less than that"."""


def paired_bootstrap(
    rows: int,
    first: Callable[[Rows], float],
    second: Callable[[Rows], float],
    *,
    resamples: int,
    seed: int,
) -> BootstrapDifference:
    """Draw the test messages again ``resamples`` times, with replacement and the same draw
    for both methods, and score both on each draw."""
    everything = range(rows)
    rng = random.Random(seed)
    differences = []
    for _ in range(resamples):
        draw = rng.choices(everything, k=rows)
        differences.append(first(draw) - second(draw))
    differences.sort()
    at_or_below = sum(1 for d in differences if d <= 0) / resamples
    at_or_above = sum(1 for d in differences if d >= 0) / resamples
    return BootstrapDifference(
        difference=first(everything) - second(everything),
        low=differences[int(0.025 * (resamples - 1))],
        high=differences[int(0.975 * (resamples - 1))],
        p_value=min(1.0, 2 * min(at_or_below, at_or_above)),
    )


def holm(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm's correction for testing many methods at once: each p-value is raised so that the
    chance of any false "significant" in the whole family stays at the chosen level."""
    ordered = sorted(p_values, key=lambda name: p_values[name])
    adjusted: dict[str, float] = {}
    running = 0.0
    for rank, name in enumerate(ordered):
        running = max(running, min(1.0, (len(ordered) - rank) * p_values[name]))
        adjusted[name] = running
    return adjusted
