"""`ftbench report`: the results table and chart of an experiment."""

from pathlib import Path
from typing import Annotated

import typer

from ftbench.report import build_report
from ftbench.runs.provenance import code_root
from ftbench.settings import get_settings


def report(
    experiment_file: Annotated[Path, typer.Argument(help="Experiment YAML file.")] = Path(
        "configs/experiments/main.yaml"
    ),
) -> None:
    """Write reports/<experiment>.md (table) and reports/figures/<experiment>.png (chart)."""
    settings = get_settings()
    table, figure = build_report(settings.runs_dir, experiment_file, code_root() / "reports")
    typer.echo(table.read_text())
    typer.echo(f"Written: {table} and {figure}")
