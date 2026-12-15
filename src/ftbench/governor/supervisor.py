"""Start job processes and send them signals. Each job runs in its own process group."""

import os
import signal
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import psutil

from ftbench.runs import RunFolder
from ftbench.runs.provenance import git_environment

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
)
"""Read by the numeric libraries when they load, so they must be set before the process starts."""


@dataclass(frozen=True)
class ProcessHandle:
    pid: int
    started: float
    """The process's start time; with the pid it identifies the process even after a restart."""


def job_environment(code_root: Path, threads: int) -> dict[str, str]:
    environment = git_environment()
    environment.update({name: str(threads) for name in THREAD_VARIABLES})
    environment["PYTHONPATH"] = str(code_root / "src")
    environment["TOKENIZERS_PARALLELISM"] = "false"
    return environment


def start(
    folder: RunFolder, code_root: Path, threads: int
) -> tuple[subprocess.Popen[bytes], ProcessHandle]:
    """Start ``python -m ftbench.worker <folder>`` detached, its output appended to the folder."""
    with folder.stdout_file.open("ab") as stdout, folder.stderr_file.open("ab") as stderr:
        process = subprocess.Popen(
            [sys.executable, "-m", "ftbench.worker", str(folder.path)],
            cwd=code_root,
            env=job_environment(code_root, threads),
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
    return process, ProcessHandle(
        pid=process.pid, started=psutil.Process(process.pid).create_time()
    )


def is_alive(handle: ProcessHandle) -> bool:
    """True if this exact process (same pid and start time) still runs."""
    try:
        process = psutil.Process(handle.pid)
        return process.create_time() == handle.started and process.status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


def _signal_group(handle: ProcessHandle, signum: signal.Signals) -> None:
    if is_alive(handle):
        os.killpg(os.getpgid(handle.pid), signum)


def freeze(handle: ProcessHandle) -> None:
    _signal_group(handle, signal.SIGSTOP)


def thaw(handle: ProcessHandle) -> None:
    _signal_group(handle, signal.SIGCONT)


def ask_to_stop(handle: ProcessHandle) -> None:
    """Thaw first (a frozen process cannot act on SIGTERM), then ask it to save and exit."""
    _signal_group(handle, signal.SIGCONT)
    _signal_group(handle, signal.SIGTERM)


def kill(handle: ProcessHandle) -> None:
    _signal_group(handle, signal.SIGKILL)
