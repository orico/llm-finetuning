"""`ftbench selftest`: run the checks that need the Apple GPU (skipped on GitHub's CI)."""

import subprocess
import sys

import typer

from ftbench.runs.provenance import code_root


def selftest() -> None:
    """Run every test marked `gpu` in this checkout; do it before each merge."""
    root = code_root()
    completed = subprocess.run(
        [sys.executable, "-m", "pytest", "-m", "gpu", "-q", "-rA", str(root / "tests")],
        cwd=root,
        check=False,
    )
    raise typer.Exit(code=completed.returncode)
