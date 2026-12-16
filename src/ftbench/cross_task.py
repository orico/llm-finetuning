"""Do one experiment's conclusions hold in another? The same methods on two tasks, side by side:
each method's accuracy and traffic light against LoRA on both, and whether the two tasks rank
the methods in the same order (Spearman's rank correlation)."""

from collections.abc import Sequence

from ftbench.comparison import REFERENCE, Light, Scored, compare_with
from ftbench.significance import spearman

RANK_SHUFFLES = 20_000
RANK_SEED = 0


def _lights(rows: Sequence[Scored]) -> dict[str, Light]:
    """Each method's light against the reference, judged on accuracy (every task has it)."""
    against = compare_with(rows, REFERENCE, label_metrics=False)
    return {
        row.name: against[row.name].light if row.name in against else Light.REFERENCE
        for row in rows
    }


def _positions(runs: dict[str, Scored], names: Sequence[str]) -> dict[str, int]:
    """1 for the best accuracy among ``names``, counting only methods run on both tasks."""
    ordered = sorted(names, key=lambda n: runs[n].scores.accuracy, reverse=True)
    return {name: position for position, name in enumerate(ordered, start=1)}


def _movement(now: int, before: int) -> str:
    if now < before:
        return f"{now} ↑ (was {before})"
    if now > before:
        return f"{now} ↓ (was {before})"
    return f"{now} = (same)"


def cross_task_markdown(
    first_name: str,
    first_rows: Sequence[Scored],
    second_name: str,
    second_rows: Sequence[Scored],
) -> str:
    """One row per method in either experiment, best on the second (newer) task first, with its
    position there against its position on the first task; methods run on only one task say
    so. Then how many verdicts agree, and the rank correlation."""
    first = {row.name: row for row in first_rows}
    second = {row.name: row for row in second_rows}
    first_lights, second_lights = _lights(first_rows), _lights(second_rows)
    common = [n for n in second if n in first]
    now, before = _positions(second, common), _positions(first, common)
    names = sorted(second, key=lambda n: second[n].scores.accuracy, reverse=True)
    names += [n for n in first if n not in second]
    lines = [
        f"| Method | Position on {second_name} (on {first_name}) "
        f"| {second_name}: accuracy | {second_name}: vs {REFERENCE} "
        f"| {first_name}: accuracy | {first_name}: vs {REFERENCE} | Same verdict? |",
        "|---|---|---|---|---|---|---|",
    ]
    agree = compared = 0
    for name in names:
        cells = []
        for runs, lights in ((second, second_lights), (first, first_lights)):
            row = runs.get(name)
            cells.append(
                f"{row.scores.accuracy:.1%} | {lights[name].value}" if row else "not run | —"
            )
        both = name in first and name in second
        same = both and first_lights[name] is second_lights[name]
        if both and name != REFERENCE:
            compared += 1
            agree += same
        verdict = "—" if not both or name == REFERENCE else ("yes" if same else "**no**")
        position = _movement(now[name], before[name]) if both else "—"
        lines.append(f"| {name} | {position} | {cells[0]} | {cells[1]} | {verdict} |")
    rank = spearman(
        [first[n].scores.accuracy for n in common],
        [second[n].scores.accuracy for n in common],
        shuffles=RANK_SHUFFLES,
        seed=RANK_SEED,
    )
    p = "< 0.001" if rank.p_value < 0.001 else f"{rank.p_value:.2g}"
    summary = (
        f"\nSame verdict against {REFERENCE} for {agree} of {compared} methods run on both tasks. "
        f"Rank correlation of the {len(common)} methods' accuracies (Spearman): "
        f"{rank.rho:+.2f} (p {p}, from {RANK_SHUFFLES:,} seeded shuffles); +1 would mean both "
        "tasks put the methods in exactly the same order.\n"
    )
    return "\n".join(lines) + "\n" + summary
