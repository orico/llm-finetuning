"""`ftbench selftest`: run the checks CI skips: those needing the Apple GPU, and the slow ones."""

import subprocess
import sys

import typer

from ftbench.runs.provenance import code_root


def selftest() -> None:
    """Run every test marked `gpu` or `slow` in this checkout; do it before each merge."""
    root = code_root()
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-m", "gpu or slow", "-q", "-rA", str(root / "tests")],
        cwd=root,
        check=False,
    )
    raise typer.Exit(code=completed.returncode)
