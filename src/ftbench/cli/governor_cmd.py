"""`ftbench governor ...`: start, stop and inspect the background run supervisor."""

import typer

from ftbench.cli.output import print_table
from ftbench.governor import launcher
from ftbench.governor.daemon import queue_path
from ftbench.governor.queue import Queue
from ftbench.settings import get_settings

app = typer.Typer(help="Control the governor, the background run supervisor.", no_args_is_help=True)


def _print(status: launcher.GovernorStatus) -> None:
    rows: list[list[object]] = [
        ["Governor running", "yes" if status.running else "no"],
        ["Process", status.pid or "none"],
        ["New starts paused", "yes" if status.paused else "no"],
    ]
    rows += [[f"Jobs {state}", count] for state, count in status.jobs_by_state.items()]
    print_table(["Item", "Value"], rows)


@app.command()
def start() -> None:
    """Start the governor in the background; it keeps running when the terminal closes."""
    _print(launcher.start(get_settings()))


@app.command()
def stop() -> None:
    """Stop the governor. Running jobs continue; the next start adopts them."""
    _print(launcher.stop(get_settings()))


@app.command()
def status() -> None:
    """Show whether the governor runs, and how many jobs are in each state."""
    _print(launcher.status(get_settings()))


@app.command()
def pause() -> None:
    """Start no new jobs; running ones continue."""
    settings = get_settings()
    Queue(queue_path(settings)).set_paused(True)
    _print(launcher.status(settings))


@app.command()
def resume() -> None:
    """Start new jobs again."""
    settings = get_settings()
    Queue(queue_path(settings)).set_paused(False)
    _print(launcher.status(settings))
