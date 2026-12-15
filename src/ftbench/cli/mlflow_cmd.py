"""`ftbench mlflow ...`: serve, stop, inspect and catch up the MLflow run viewer."""

import typer

from ftbench import mlflow_server
from ftbench.cli.output import print_table
from ftbench.settings import get_settings
from ftbench.tracking import mlflow_client, sync_runs

app = typer.Typer(help="Serve and sync the MLflow run viewer.", no_args_is_help=True)


def _print_status(status: mlflow_server.ServerStatus) -> None:
    print_table(
        ["Item", "Value"],
        [
            ["Answering", "yes" if status.up else "no"],
            ["Address", status.uri],
            ["Process started by ftbench", status.pid or "none"],
            ["Store", status.store],
        ],
    )


@app.command()
def up() -> None:
    """Start the MLflow server in the background (no-op if it already answers)."""
    _print_status(mlflow_server.start(get_settings()))


@app.command()
def down() -> None:
    """Stop the MLflow server that `ftbench mlflow up` started."""
    _print_status(mlflow_server.stop(get_settings()))


@app.command()
def status() -> None:
    """Show whether the MLflow server answers, and where it keeps its data."""
    _print_status(mlflow_server.status(get_settings()))


@app.command()
def sync() -> None:
    """Send every finished run that MLflow is missing, or has only in part."""
    settings = get_settings()
    if not mlflow_server.status(settings).up:
        typer.echo(f"MLflow is not answering at {settings.mlflow_uri}; run `ftbench mlflow up`.")
        raise typer.Exit(code=1)
    results = sync_runs(mlflow_client(settings), settings.runs_dir)
    print_table(["Run", "Action"], [[r.run_id, r.action.value] for r in results])
