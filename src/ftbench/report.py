"""The results report: one table and one chart from the finished runs' folders."""

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ftbench.comparison import format_score, significance_markdown
from ftbench.config import load_experiment
from ftbench.cross_task import cross_task_markdown
from ftbench.evaluation import Z_95, Scores, reparse, score
from ftbench.runner import MissingInputError, latest_finished_run
from ftbench.runs import RunFolder, atomic
from ftbench.tasks import DEFAULT_TASK, Task
from ftbench.trainers.dispatch import weight_file_bytes

BASELINE = "zero-shot"
"""Every gain is measured against the untrained model answering with the intent list."""
HELPER_KINDS = frozenset({"quantize", "teacher-labels"})
QUIZZES = ("hellaswag", "piqa")
QUIZ_NAMES = {"hellaswag": "HellaSwag (everyday scenes)", "piqa": "PIQA (practical tasks)"}


@dataclass(frozen=True)
class Row:
    name: str
    signal: str
    weights: str
    run_id: str
    folder: Path
    result: dict[str, Any]
    answers: pd.DataFrame
    """The run's saved test answers, read again by the current answer reader."""
    scores: Scores
    """Test scores from ``answers``."""

    @property
    def accuracy(self) -> float:
        return self.scores.accuracy

    @property
    def band(self) -> float:
        return self.scores.accuracy_band


class MixedTasksError(ValueError):
    """An experiment's methods name more than one task; one report covers one task."""


def experiment_task(experiment_file: Path) -> str:
    """The task the experiment's methods run on (the `task` setting, default Banking77)."""
    names = {
        str(spec.params.get("task", DEFAULT_TASK))
        for spec in load_experiment(experiment_file)
        if spec.kind not in HELPER_KINDS
    }
    if len(names) != 1:
        raise MixedTasksError(f"{experiment_file} names tasks {sorted(names)}; expected one")
    return names.pop()


def latest_results(runs_dir: Path, experiment_file: Path, task: Task) -> list[Row]:
    """The newest finished run of every method in the experiment file, in file order
    (reruns made by `ftbench reproduce` are left out), scored again from its saved answers
    by ``task``, so a fix to the answer reader reaches every run."""
    rows = []
    for spec in load_experiment(experiment_file):
        if spec.kind in HELPER_KINDS:
            continue
        try:
            folder = latest_finished_run(runs_dir, spec.experiment, spec.name)
        except MissingInputError:
            continue
        training = spec.params.get("training") or {}
        answers = reparse(pd.read_parquet(folder.predictions_file), task)
        rows.append(
            Row(
                name=spec.name,
                signal=training.get("signal", "supervised") if training else "none",
                weights=training.get("weights", "none") if training else "none",
                run_id=folder.run_id,
                folder=folder.path,
                result=atomic.read_json(folder.result_file),
                answers=answers,
                scores=score(answers, label_metrics=task.has_label_list),
            )
        )
    return rows


def _gain(row: Row, base: Row) -> tuple[float, bool]:
    """Points gained over the baseline, and whether that is beyond the noise of both."""
    difference = row.accuracy - base.accuracy
    return difference, abs(difference) > math.hypot(row.band, base.band)


def markdown(rows: list[Row], task_name: str) -> str:
    base = next((row for row in rows if row.name == BASELINE), None)
    header = (
        "| Method | Learns from | Weights changed | Accuracy (±95% band) | Gain over zero-shot "
        "| Macro-F1 | Unreadable answers | HellaSwag (change) | PIQA (change) | Weights trained "
        "| Saved weights | Training time | Run |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|"
    )
    lines = [header]
    for row in rows:
        training = row.result.get("training") or {}
        gain, beyond = _gain(row, base) if base else (0.0, False)
        quizzes = []
        for quiz in QUIZZES:
            value = row.result["forgetting"][quiz]["accuracy"]
            change = value - base.result["forgetting"][quiz]["accuracy"] if base else 0.0
            quizzes.append(f"{value:.1%} ({change * 100:+.1f})")
        share = training.get("trainable_share")
        size = weight_file_bytes(RunFolder(row.folder).weights_dir) if training else None
        seconds = row.result.get("seconds", {}).get("train")
        lines.append(
            f"| {row.name} | {row.signal} | {row.weights} "
            f"| {row.accuracy:.1%} (±{row.band * 100:.1f}) "
            f"| {gain * 100:+.1f}{' (beyond noise)' if beyond else ''} "
            f"| {format_score(row.scores.macro_f1)} "
            f"| {row.scores.unreadable} | {quizzes[0]} | {quizzes[1]} "
            f"| {f'{share:.3%}' if share is not None else '—'} "
            f"| {f'{size / 1e6:,.1f} MB' if size else '—'} "
            f"| {f'{seconds / 60:.1f} min' if seconds else '—'} | `{row.run_id}` |"
        )
    note = (
        f"\nAccuracy on {rows[0].scores.n:,} {task_name} test questions; "
        f"band = {Z_95} x sqrt(p(1-p)/n). "
        'A gain is "beyond noise" when it exceeds the combined band of both runs. HellaSwag and '
        "PIQA: 500 fixed questions each; the change is in points against zero-shot (untrained). "
        "Test scores are worked out again from each run's saved answers with the current "
        "answer reader.\n"
    )
    return "\n".join(lines) + "\n" + note


def chart(rows: list[Row], path: Path, task_name: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [row.name for row in rows]
    figure, (left, right) = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    positions = range(len(rows))
    left.barh(
        positions,
        [r.accuracy * 100 for r in rows],
        xerr=[r.band * 100 for r in rows],
        color="#4C72B0",
    )
    left.set_xlabel(f"{task_name} accuracy, % (black lines: 95% band)")
    left.set_title("The task: sorting bank messages")
    left.set_yticks(list(positions), names)
    left.invert_yaxis()
    _forgetting_panel(right, rows, positions)
    figure.suptitle(f"Gemma 3 270M on {task_name}: every fine-tuning method")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def _forgetting_panel(axis: Any, rows: list[Row], positions: range) -> None:
    """Each method's change on the two general-skills quizzes, in points against the untrained
    model, with a grey band for the changes chance alone would give (95%)."""
    base = next((row for row in rows if row.name == BASELINE), None)
    if base is None:
        axis.set_title("General skills: no untrained run to compare with")
        return
    widest_chance, widest_change = 0.0, 0.0
    untrained = []
    for offset, quiz, colour in ((-0.2, "hellaswag", "#55A868"), (0.2, "piqa", "#C44E52")):
        before = base.result["forgetting"][quiz]
        changes = [
            (r.result["forgetting"][quiz]["accuracy"] - before["accuracy"]) * 100 for r in rows
        ]
        chance = max(
            math.hypot(r.result["forgetting"][quiz]["band"], before["band"]) * 100 for r in rows
        )
        widest_chance = max(widest_chance, chance)
        widest_change = max(widest_change, *(abs(c) for c in changes))
        axis.barh(
            [p + offset for p in positions],
            changes,
            height=0.4,
            label=QUIZ_NAMES[quiz],
            color=colour,
        )
        untrained.append(f"{QUIZ_NAMES[quiz]} {before['accuracy']:.1%}")
    axis.axvspan(
        -widest_chance, widest_chance, color="grey", alpha=0.2, label="within chance (95%)"
    )
    axis.axvline(0, color="black", linewidth=1)
    limit = max(widest_chance, widest_change) * 1.3
    axis.set_xlim(-limit, limit)
    axis.set_title("General skills: change from the untrained model")
    axis.set_xlabel(
        "Points gained or lost on two common-sense quizzes\nUntrained model: "
        + ", ".join(untrained)
    )
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3)


def build_report(
    runs_dir: Path, experiment_file: Path, out_dir: Path, task: Task
) -> tuple[Path, Path]:
    """Write ``<experiment>.md`` and ``figures/<experiment>.png`` in ``out_dir``."""
    rows = latest_results(runs_dir, experiment_file, task)
    experiment = load_experiment(experiment_file)[0].experiment
    table, figure = out_dir / f"{experiment}.md", out_dir / "figures" / f"{experiment}.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic.write_text(
        table,
        f"# Results: {experiment}\n\n![chart](figures/{experiment}.png)\n\n"
        + markdown(rows, task.display_name)
        + "\n## Which differences are real\n\n"
        + significance_markdown(rows, label_metrics=task.has_label_list),
    )
    chart(rows, figure, task.display_name)
    return table, figure


def build_cross_report(
    runs_dir: Path,
    out_dir: Path,
    before: tuple[Path, Task],
    after: tuple[Path, Task],
) -> Path:
    """Write ``<before>-vs-<after>.md``: the same methods on two tasks (``cross_task``)."""
    (before_file, before_task), (after_file, after_task) = before, after
    names = [load_experiment(f)[0].experiment for f in (before_file, after_file)]
    path = out_dir / f"{names[0]}-vs-{names[1]}.md"
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic.write_text(
        path,
        f"# Do the results hold? {before_task.display_name} and {after_task.display_name}\n\n"
        + cross_task_markdown(
            before_task.display_name,
            latest_results(runs_dir, before_file, before_task),
            after_task.display_name,
            latest_results(runs_dir, after_file, after_task),
        ),
    )
    return path
