"""`ftbench data fetch`: download every dataset and model the bench uses, and make the splits."""

from pathlib import Path
from typing import Annotated

import typer

from ftbench.cli.output import print_table
from ftbench.config import load_experiment
from ftbench.runner import CodePolicy, run_job
from ftbench.runs import atomic
from ftbench.runs.provenance import code_root
from ftbench.settings import get_settings

app = typer.Typer(help="Download data and models.", no_args_is_help=True)
DATA_EXPERIMENT = Path("configs") / "experiments" / "data.yaml"


@app.command()
def fetch(
    allow_dirty: Annotated[bool, typer.Option(help="Allow uncommitted code (recorded).")] = False,
    allow_unmerged: Annotated[
        bool, typer.Option(help="Allow code not yet on origin/main (recorded).")
    ] = False,
) -> None:
    """Download everything in full (kept, never trimmed), make every task's splits once,
    and record file hashes and token counts in a run folder."""
    (spec,) = load_experiment(code_root() / DATA_EXPERIMENT)
    folder = run_job(
        spec, get_settings(), CodePolicy(allow_dirty=allow_dirty, allow_unmerged=allow_unmerged)
    )
    result = atomic.read_json(folder.result_file)
    rows = [
        [f"{task} split {name}", size]
        for task, splits in result["splits"].items()
        for name, size in splits["sizes"].items()
    ]
    rows += [
        [f"{task} tokens {name}", round(value, 1)]
        for task, tokens in result["tokens"].items()
        for name, value in tokens.items()
    ]
    rows += [["run folder", folder.path]]
    print_table(["Item", "Value"], rows)
