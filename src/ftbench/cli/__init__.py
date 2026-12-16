"""Command-line entry point. Thin: parses arguments and calls the package's services."""

import typer

from ftbench import __version__
from ftbench.cli import (
    clean_cmd,
    data_cmd,
    governor_cmd,
    jobs_cmd,
    mlflow_cmd,
    report_cmd,
    reproduce_cmd,
    run_cmd,
    selftest_cmd,
)

app = typer.Typer(help="Compare LLM fine-tuning methods.", no_args_is_help=True)
app.add_typer(mlflow_cmd.app, name="mlflow")
app.add_typer(governor_cmd.app, name="governor")
app.add_typer(data_cmd.app, name="data")
for command in (
    jobs_cmd.submit,
    jobs_cmd.status,
    jobs_cmd.logs,
    jobs_cmd.freeze,
    jobs_cmd.thaw,
    jobs_cmd.cancel,
):
    app.command()(command)
app.command(name="run")(run_cmd.run)
app.command(name="selftest")(selftest_cmd.selftest)
app.command(name="reproduce")(reproduce_cmd.reproduce_command)
app.command(name="compare")(reproduce_cmd.compare_command)
app.command(name="report")(report_cmd.report)
app.command(name="clean-checkpoints")(clean_cmd.clean_checkpoints)
app.command(name="clean-models")(clean_cmd.clean_models)


@app.callback()
def main() -> None:
    """Compare LLM fine-tuning methods on one small model and one task."""


@app.command()
def version() -> None:
    """Print the installed ftbench version."""
    typer.echo(__version__)
