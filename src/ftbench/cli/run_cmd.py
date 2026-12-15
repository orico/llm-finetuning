"""`ftbench run`: run one job of an experiment file in the foreground."""

from pathlib import Path
from typing import Annotated

import typer

from ftbench.cli.output import print_table
from ftbench.config import load_experiment
from ftbench.runner import CodePolicy, run_job
from ftbench.settings import get_settings


def run(
    experiment_file: Annotated[Path, typer.Argument(help="Experiment YAML file.")],
    job: Annotated[str, typer.Option(help="Name of the job in the file to run.")],
    allow_dirty: Annotated[
        bool, typer.Option(help="Allow uncommitted code; the diff is recorded.")
    ] = False,
    allow_unmerged: Annotated[
        bool, typer.Option(help="Allow code not yet on origin/main; this is recorded.")
    ] = False,
) -> None:
    """Run one job now, in this terminal, and print where its record is."""
    specs = {spec.name: spec for spec in load_experiment(experiment_file)}
    if job not in specs:
        typer.echo(f"No job {job!r} in {experiment_file}; jobs: {sorted(specs)}")
        raise typer.Exit(code=1)
    policy = CodePolicy(allow_dirty=allow_dirty, allow_unmerged=allow_unmerged)
    folder = run_job(specs[job], get_settings(), policy)
    status = folder.status() or {}
    print_table(
        ["Item", "Value"],
        [["Run", folder.run_id], ["State", status.get("state")], ["Folder", folder.path]],
    )
