"""Command-line entry point. Thin: parses arguments and calls the package's services."""

import typer

from ftbench import __version__

app = typer.Typer(help="Compare LLM fine-tuning methods.", no_args_is_help=True)


@app.callback()
def main() -> None:
    """Compare LLM fine-tuning methods on one small model and one task."""


@app.command()
def version() -> None:
    """Print the installed ftbench version."""
    typer.echo(__version__)
