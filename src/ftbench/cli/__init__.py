"""Command-line entry point. Thin: parses arguments and calls the package's services."""

import typer

from ftbench import __version__
from ftbench.cli import data_cmd, governor_cmd, jobs_cmd, mlflow_cmd, run_cmd, selftest_cmd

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


@app.callback()
def main() -> None:
    """Compare LLM fine-tuning methods on one small model and one task."""


@app.command()
def version() -> None:
    """Print the installed ftbench version."""
    typer.echo(__version__)
