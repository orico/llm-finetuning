"""What produced a run: code, environment and machine, and the check that the code is fit to run.

A run must come from committed code that is already on GitHub's main branch, so
that every result points at code anyone can check out. ``check_code`` refuses
anything else unless the caller explicitly allows it, and the record says so.
"""

import hashlib
import os
import platform
import subprocess
import sys
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import ftbench

MAIN_BRANCH = "origin/main"


class CodeCheckError(RuntimeError):
    """The code about to run is not fit to produce a recorded result."""


@dataclass(frozen=True)
class CodeState:
    """The git state of the checkout the running code was imported from."""

    root: Path
    commit: str
    dirty: bool
    on_main: bool
    diff: str


def git_environment() -> dict[str, str]:
    """This process's environment without git's ``GIT_*`` variables.

    Git hooks set ``GIT_DIR`` and friends; inherited, they make ``git -C <root>``
    act on the hook's repository instead of ``root``.
    """
    return {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}


def _run_git(root: Path, *args: str, check: bool) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=check,
        env=git_environment(),
    )


def _git(root: Path, *args: str) -> str:
    return _run_git(root, *args, check=True).stdout


def code_root() -> Path:
    """The git checkout the ``ftbench`` package was imported from."""
    package_dir = Path(ftbench.__file__).resolve().parent
    return Path(_git(package_dir, "rev-parse", "--show-toplevel").strip())


def read_code_state(root: Path) -> CodeState:
    commit = _git(root, "rev-parse", "HEAD").strip()
    dirty = bool(_git(root, "status", "--porcelain").strip())
    on_main = (
        _run_git(root, "merge-base", "--is-ancestor", commit, MAIN_BRANCH, check=False).returncode
        == 0
    )
    diff = _git(root, "diff", "HEAD") if dirty else ""
    return CodeState(root=root, commit=commit, dirty=dirty, on_main=on_main, diff=diff)


def check_code(
    state: CodeState,
    *,
    expected_root: Path | None,
    allow_dirty: bool,
    allow_unmerged: bool,
) -> None:
    """Refuse code that is not where, or not what, a recorded run requires."""
    if expected_root is not None and state.root.resolve() != expected_root.resolve():
        raise CodeCheckError(
            f"ftbench was imported from {state.root}, not from {expected_root}. "
            "The shared .venv may point at a worktree: run `uv sync` in the main checkout."
        )
    if state.dirty and not allow_dirty:
        raise CodeCheckError(
            f"{state.root} has uncommitted changes; commit them or pass --allow-dirty."
        )
    if not state.on_main and not allow_unmerged:
        raise CodeCheckError(
            f"Commit {state.commit[:12]} is not on {MAIN_BRANCH}; merge it or pass "
            "--allow-unmerged."
        )


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _sysctl(name: str) -> str | None:
    completed = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=False)
    return completed.stdout.strip() or None


def machine_facts() -> dict[str, Any]:
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "model": _sysctl("hw.model"),
        "chip": _sysctl("machdep.cpu.brand_string"),
        "memory_bytes": _sysctl("hw.memsize"),
        "cpu_count": _sysctl("hw.ncpu"),
    }


def installed_packages() -> dict[str, str]:
    """Every installed distribution and its version."""
    return {
        dist.metadata["Name"]: dist.version
        for dist in sorted(metadata.distributions(), key=lambda d: d.metadata["Name"].lower())
    }


def capture_provenance(
    state: CodeState, *, allowed: dict[str, bool], extra: dict[str, Any]
) -> dict[str, Any]:
    """The full record written to ``provenance.json``."""
    return {
        "code": {
            "root": str(state.root),
            "package_file": str(Path(ftbench.__file__).resolve()),
            "commit": state.commit,
            "dirty": state.dirty,
            "on_main": state.on_main,
            "diff": state.diff,
            "allowed": allowed,
            "uv_lock_sha256": _sha256(state.root / "uv.lock"),
        },
        "python": {"version": sys.version, "executable": sys.executable},
        "packages": installed_packages(),
        "machine": machine_facts(),
        **extra,
    }
