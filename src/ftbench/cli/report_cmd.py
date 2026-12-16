"""`ftbench report`: the results table and chart of an experiment."""

from pathlib import Path
from typing import Annotated

import typer

from ftbench.report import build_cross_report, build_report, experiment_task
from ftbench.runs.provenance import code_root
from ftbench.settings import get_settings
from ftbench.tasks import build_task


def report(
    experiment_file: Annotated[Path, typer.Argument(help="Experiment YAML file.")] = Path(
        "configs/experiments/main.yaml"
    ),
    against: Annotated[
        Path | None,
        typer.Option(
            help="An earlier experiment on another task: also write the two side by side."
        ),
    ] = None,
) -> None:
    """Write reports/<experiment>.md (table) and reports/figures/<experiment>.png (chart); with
    --against, also reports/<earlier>-vs-<experiment>.md."""
    settings = get_settings()
    out_dir = code_root() / "reports"
    task = build_task(experiment_task(experiment_file), settings)
    table, figure = build_report(settings.runs_dir, experiment_file, out_dir, task)
    typer.echo(table.read_text())
    typer.echo(f"Written: {table} and {figure}")
    if against is not None:
        earlier = build_task(experiment_task(against), settings)
        cross = build_cross_report(
            settings.runs_dir, out_dir, (against, earlier), (experiment_file, task)
        )
        typer.echo(cross.read_text())
        typer.echo(f"Written: {cross}")
