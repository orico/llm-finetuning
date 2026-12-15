"""`ftbench submit / status / logs / freeze / thaw / cancel`: queue jobs and control them."""

import time
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer

from ftbench.cli.output import print_table
from ftbench.config import load_experiment
from ftbench.governor import control
from ftbench.governor.daemon import queue_path
from ftbench.governor.queue import ENDED_STATES, FrozenBy, JobRecord, JobState, Queue
from ftbench.governor.resources import BYTES_PER_GB
from ftbench.runs import RunFolder
from ftbench.settings import get_settings

FOLLOW_INTERVAL_S = 1.0
ALL = "all"


def _queue() -> Queue:
    return Queue(queue_path(get_settings()))


def submit(
    experiment_file: Annotated[Path, typer.Argument(help="Experiment YAML file.")],
    job: Annotated[
        list[str] | None, typer.Option(help="Only these jobs (repeat the option); default all.")
    ] = None,
    allow_dirty: Annotated[bool, typer.Option(help="Allow uncommitted code (recorded).")] = False,
    allow_unmerged: Annotated[
        bool, typer.Option(help="Allow code not yet on origin/main (recorded).")
    ] = False,
) -> None:
    """Queue an experiment's jobs for the governor; returns at once."""
    specs = load_experiment(experiment_file)
    if job:
        unknown = sorted(set(job) - {spec.name for spec in specs})
        if unknown:
            typer.echo(f"No jobs {unknown} in {experiment_file}")
            raise typer.Exit(code=1)
        specs = [spec for spec in specs if spec.name in job]
    ids = _queue().submit(specs, allow_dirty=allow_dirty, allow_unmerged=allow_unmerged)
    print_table(
        ["Job", "Name", "Experiment"],
        [[i, s.name, s.experiment] for i, s in zip(ids, specs, strict=True)],
    )


def _row(job: JobRecord) -> list[object]:
    peak = f"{job.peak_memory_bytes / BYTES_PER_GB:.1f} GB" if job.peak_memory_bytes else ""
    return [
        job.id,
        job.experiment,
        job.name,
        job.state.value + (f" ({job.frozen_by.value})" if job.frozen_by else ""),
        job.attempts,
        peak,
        job.folder.name if job.folder else "",
        job.last_error or "",
    ]


def status(
    experiment: Annotated[str | None, typer.Option(help="Only this experiment.")] = None,
) -> None:
    """Table of every job: state, attempts, peak memory, run folder, last error."""
    jobs = _queue().jobs(experiment=experiment)
    print_table(
        ["Job", "Experiment", "Name", "State", "Starts", "Peak memory", "Run folder", "Last error"],
        [_row(job) for job in jobs],
    )


def logs(
    job_id: Annotated[int, typer.Argument(help="Job number from `ftbench status`.")],
    follow: Annotated[
        bool, typer.Option(help="Keep printing new output until the job ends.")
    ] = False,
    errors: Annotated[bool, typer.Option(help="Show the error output instead.")] = False,
) -> None:
    """Show a job's console output."""
    queue = _queue()
    job = queue.get(job_id)
    if job.folder is None:
        typer.echo(f"Job {job_id} has not started yet.")
        raise typer.Exit(code=1)
    folder = RunFolder(job.folder)
    path = folder.stderr_file if errors else folder.stdout_file
    position = 0
    while True:
        if path.exists():
            with path.open() as handle:
                handle.seek(position)
                typer.echo(handle.read(), nl=False)
                position = handle.tell()
        if not follow or queue.get(job_id).state in ENDED_STATES:
            return
        time.sleep(FOLLOW_INTERVAL_S)


def _each(
    target: str, states: frozenset[JobState], action: Callable[[Queue, JobRecord], None]
) -> None:
    queue = _queue()
    jobs = queue.jobs(states=states) if target == ALL else [queue.get(int(target))]
    for job in jobs:
        try:
            action(queue, job)
            typer.echo(f"job {job.id}: done")
        except control.JobControlError as error:
            typer.echo(f"job {job.id}: {error}")


def freeze(target: Annotated[str, typer.Argument(help="Job number, or `all`.")]) -> None:
    """Pause a running job where it is (it keeps its memory). Never thawed automatically."""
    _each(target, frozenset({JobState.RUNNING}), lambda q, j: control.freeze(q, j, FrozenBy.PERSON))


def thaw(target: Annotated[str, typer.Argument(help="Job number, or `all`.")]) -> None:
    """Continue a frozen job."""
    _each(target, frozenset({JobState.FROZEN}), control.thaw)


def cancel(target: Annotated[str, typer.Argument(help="Job number, or `all`.")]) -> None:
    """Cancel a queued job, or ask a running one to save and stop for good."""
    _each(target, frozenset({JobState.QUEUED, JobState.RUNNING, JobState.FROZEN}), control.cancel)
