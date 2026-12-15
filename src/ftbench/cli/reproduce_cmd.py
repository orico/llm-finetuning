"""`ftbench reproduce` and `ftbench compare`."""

import time
from typing import Annotated

import typer

from ftbench.cli.output import print_table
from ftbench.governor.daemon import queue_path
from ftbench.governor.queue import ENDED_STATES, JobState, Queue
from ftbench.reproduce import (
    REPRODUCES_TAG,
    compare_results,
    find_run,
    reproduce,
    reproduced,
    same_result_files,
)
from ftbench.runs import RunFolder, atomic
from ftbench.settings import get_settings

WAIT_INTERVAL_S = 10.0


def _latest_done(queue: Queue, experiment: str) -> list[RunFolder]:
    latest: dict[str, RunFolder] = {}
    for job in queue.jobs(experiment=experiment, states=[JobState.DONE]):
        if job.folder is not None and REPRODUCES_TAG not in job.tags:
            latest[job.name] = RunFolder(job.folder)
    return list(latest.values())


def compare_and_print(a: RunFolder, b: RunFolder) -> None:
    result_a, result_b = atomic.read_json(a.result_file), atomic.read_json(b.result_file)
    if "scores" not in result_a:
        same = same_result_files(a, b)
        typer.echo(f"{a.run_id} vs {b.run_id}: {'identical results' if same else 'results differ'}")
        return
    rows = compare_results(result_a, result_b)
    print_table(
        ["Metric", a.run_id, b.run_id, "Difference", "Noise band (±)", "Within noise"],
        [
            [
                r.metric,
                f"{r.a:.4f}",
                f"{r.b:.4f}",
                f"{r.difference:+.4f}",
                f"{r.band:.4f}" if r.band is not None else "",
                {True: "yes", False: "NO", None: ""}[r.within_noise],
            ]
            for r in rows
        ],
    )
    typer.echo("Verdict: " + ("reproduced" if reproduced(rows) else "NOT reproduced"))


def reproduce_command(
    run_id: Annotated[str | None, typer.Argument(help="Run id (its folder name).")] = None,
    experiment: Annotated[
        str | None,
        typer.Option(help="Instead: the latest finished run of every job of this experiment."),
    ] = None,
    allow_code_change: Annotated[
        bool, typer.Option(help="Rerun although the code or packages changed (recorded).")
    ] = False,
    wait: Annotated[bool, typer.Option(help="Wait for the reruns, then compare them.")] = False,
) -> None:
    """Queue an exact rerun of a run from its saved record (any job kind)."""
    settings = get_settings()
    queue = Queue(queue_path(settings))
    if (run_id is None) == (experiment is None):
        typer.echo("Give either a run id or --experiment.")
        raise typer.Exit(code=1)
    originals = (
        [find_run(settings.runs_dir, run_id)] if run_id else _latest_done(queue, experiment or "")
    )
    submitted: list[tuple[RunFolder, int]] = []
    for folder in originals:
        job_id, differences = reproduce(folder, queue, allow_code_change=allow_code_change)
        submitted.append((folder, job_id))
        note = f" (code changed: {', '.join(d.item for d in differences)})" if differences else ""
        typer.echo(f"{folder.run_id}: queued as job {job_id}{note}")
    if not wait:
        return
    for folder, job_id in submitted:
        while (job := queue.get(job_id)).state not in ENDED_STATES:
            time.sleep(WAIT_INTERVAL_S)
        if job.state is not JobState.DONE or job.folder is None:
            typer.echo(f"job {job_id} ended {job.state.value}: {job.last_error}")
            continue
        compare_and_print(folder, RunFolder(job.folder))


def compare_command(
    run_a: Annotated[str, typer.Argument(help="First run id.")],
    run_b: Annotated[str, typer.Argument(help="Second run id.")],
) -> None:
    """Table of every score of two runs, their difference and whether it is within noise."""
    runs_dir = get_settings().runs_dir
    compare_and_print(find_run(runs_dir, run_a), find_run(runs_dir, run_b))
