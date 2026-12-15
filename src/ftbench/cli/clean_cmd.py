"""`ftbench clean-checkpoints <experiment>`: free the space of an ended experiment's checkpoints."""

from typing import Annotated

import typer

from ftbench.cli.output import print_table
from ftbench.governor.daemon import queue_path
from ftbench.governor.queue import JobState, Queue
from ftbench.runs.cleanup import ExperimentNotEndedError, remove_experiment_checkpoints
from ftbench.settings import get_settings

WAITING_STATES = [JobState.QUEUED, JobState.RUNNING, JobState.FROZEN]


def clean_checkpoints(
    experiment: Annotated[str, typer.Argument(help="Experiment name, for example main or sql.")],
) -> None:
    """Delete the checkpoints of every finished run of an experiment, only once the whole
    experiment has ended. Trained models, answers, results and records stay."""
    settings = get_settings()
    path = queue_path(settings)
    active = (
        len(Queue(path).jobs(experiment=experiment, states=WAITING_STATES)) if path.exists() else 0
    )
    try:
        removals = remove_experiment_checkpoints(settings.runs_dir, experiment, active_jobs=active)
    except ExperimentNotEndedError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error
    rows = [[r.run_id, f"{r.bytes / 1e6:,.0f} MB"] for r in removals]
    rows.append(["total", f"{sum(r.bytes for r in removals) / 1e9:.2f} GB"])
    print_table(["Run", "Checkpoints deleted"], rows)
