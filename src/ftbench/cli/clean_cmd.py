"""`ftbench clean-checkpoints` and `ftbench clean-models`: free an ended experiment's space."""

from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer

from ftbench.cli.output import print_table
from ftbench.governor.daemon import queue_path
from ftbench.governor.queue import JobState, Queue
from ftbench.runs.cleanup import (
    ExperimentNotEndedError,
    Removal,
    remove_experiment_checkpoints,
    remove_experiment_models,
)
from ftbench.settings import get_settings

WAITING_STATES = [JobState.QUEUED, JobState.RUNNING, JobState.FROZEN]
Experiment = Annotated[str, typer.Argument(help="Experiment name, for example main or sql.")]


def _clean(experiment: str, remove: Callable[..., list[Removal]]) -> None:
    """Count the experiment's jobs still in the governor's queue, remove, print what went."""
    settings = get_settings()
    path = queue_path(settings)
    active = (
        len(Queue(path).jobs(experiment=experiment, states=WAITING_STATES)) if path.exists() else 0
    )
    try:
        removals = remove(settings.runs_dir, experiment, active_jobs=active)
    except ExperimentNotEndedError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    rows = [[r.run_id, f"{Path(r.path).name}/", f"{r.bytes / 1e6:,.0f} MB"] for r in removals]
    rows.append(["total", "", f"{sum(r.bytes for r in removals) / 1e9:.2f} GB"])
    print_table(["Run", "Folder", "Deleted"], rows)


def clean_checkpoints(experiment: Experiment) -> None:
    """Delete the checkpoints of every finished run of an experiment, only once the whole
    experiment has ended. Trained models, answers, results and records stay."""
    _clean(experiment, remove_experiment_checkpoints)


def clean_models(experiment: Experiment) -> None:
    """Delete every model file (trained weights, full-size copies, checkpoints) of an ended
    experiment. Answers, scores, records and logs stay; sizes are recorded for the report."""
    _clean(experiment, remove_experiment_models)
