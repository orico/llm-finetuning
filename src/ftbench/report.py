"""The results report: one table and one chart from the finished runs' folders."""

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from ftbench.comparison import significance_markdown
from ftbench.config import load_experiment
from ftbench.evaluation import Z_95, Scores, reparse, score
from ftbench.runner import MissingInputError, latest_finished_run
from ftbench.runs import RunFolder, atomic
from ftbench.tasks import ParsedAnswer
from ftbench.trainers.dispatch import weight_file_bytes

BASELINE = "zero-shot"
"""Every gain is measured against the untrained model answering with the intent list."""
HELPER_KINDS = frozenset({"quantize", "teacher-labels"})
QUIZZES = ("hellaswag", "piqa")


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


def latest_results(
    runs_dir: Path, experiment_file: Path, parse: Callable[[str], ParsedAnswer]
) -> list[Row]:
    """The newest finished run of every method in the experiment file, in file order
    (reruns made by `ftbench reproduce` are left out), scored again from its saved answers
    with ``parse``, so a fix to the answer reader reaches every run."""
    rows = []
    for spec in load_experiment(experiment_file):
        if spec.kind in HELPER_KINDS:
            continue
        try:
            folder = latest_finished_run(runs_dir, spec.experiment, spec.name)
        except MissingInputError:
            continue
        training = spec.params.get("training") or {}
        answers = reparse(pd.read_parquet(folder.predictions_file), parse)
        rows.append(
            Row(
                name=spec.name,
                signal=training.get("signal", "supervised") if training else "none",
                weights=training.get("weights", "none") if training else "none",
                run_id=folder.run_id,
                folder=folder.path,
                result=atomic.read_json(folder.result_file),
                answers=answers,
                scores=score(answers),
            )
        )
    return rows


def _gain(row: Row, base: Row) -> tuple[float, bool]:
    """Points gained over the baseline, and whether that is beyond the noise of both."""
    difference = row.accuracy - base.accuracy
    return difference, abs(difference) > math.hypot(row.band, base.band)


def markdown(rows: list[Row]) -> str:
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
            f"| {gain * 100:+.1f}{' (beyond noise)' if beyond else ''} | {row.scores.macro_f1:.3f} "
            f"| {row.scores.unreadable} | {quizzes[0]} | {quizzes[1]} "
            f"| {f'{share:.3%}' if share is not None else '—'} "
            f"| {f'{size / 1e6:,.1f} MB' if size else '—'} "
            f"| {f'{seconds / 60:.1f} min' if seconds else '—'} | `{row.run_id}` |"
        )
    note = (
        f"\nAccuracy on 1,000 official Banking77 test messages; band = {Z_95} x sqrt(p(1-p)/n). "
        'A gain is "beyond noise" when it exceeds the combined band of both runs. HellaSwag and '
        "PIQA: 500 fixed questions each; the change is in points against zero-shot (untrained). "
        "Test scores are worked out again from each run's saved answers with the current "
        "answer reader.\n"
    )
    return "\n".join(lines) + "\n" + note


def chart(rows: list[Row], path: Path) -> None:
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
    left.set_xlabel("Banking77 accuracy, % (bars: 95% band)")
    left.set_yticks(list(positions), names)
    left.invert_yaxis()
    for offset, quiz, colour in ((-0.2, "hellaswag", "#55A868"), (0.2, "piqa", "#C44E52")):
        right.barh(
            [p + offset for p in positions],
            [r.result["forgetting"][quiz]["accuracy"] * 100 for r in rows],
            height=0.4,
            label=quiz,
            color=colour,
        )
    right.set_xlabel("General skills after training, % (forgetting check)")
    right.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=2)
    figure.suptitle("Gemma 3 270M on Banking77: every fine-tuning method")
    figure.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=120)
    plt.close(figure)


def build_report(
    runs_dir: Path, experiment_file: Path, out_dir: Path, parse: Callable[[str], ParsedAnswer]
) -> tuple[Path, Path]:
    """Write ``<experiment>.md`` and ``figures/<experiment>.png`` in ``out_dir``."""
    rows = latest_results(runs_dir, experiment_file, parse)
    experiment = load_experiment(experiment_file)[0].experiment
    table, figure = out_dir / f"{experiment}.md", out_dir / "figures" / f"{experiment}.png"
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic.write_text(
        table,
        f"# Results: {experiment}\n\n![chart](figures/{experiment}.png)\n\n"
        + markdown(rows)
        + "\n## Which differences are real\n\n"
        + significance_markdown(rows),
    )
    chart(rows, figure)
    return table, figure
