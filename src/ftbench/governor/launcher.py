"""Start, stop and inspect the governor process from the command line."""

import os
import signal
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass

import psutil

from ftbench.governor.daemon import pid_path, queue_path
from ftbench.governor.queue import JobState, Queue
from ftbench.governor.supervisor import job_environment
from ftbench.runs.provenance import code_root
from ftbench.settings import Settings

POLL_INTERVAL_S = 0.2
START_TIMEOUT_S = 120.0
"""Measured: the governor took about 85 s to start (load its libraries) on the busy Mac."""
DAEMON_MODULE = "ftbench.governor.daemon"


class GovernorError(RuntimeError):
    """The governor did not start or stop as asked."""


@dataclass(frozen=True)
class GovernorStatus:
    running: bool
    pid: int | None
    paused: bool
    jobs_by_state: dict[str, int]


def running_pid(settings: Settings) -> int | None:
    """The governor's process id, if the recorded process is a live governor."""
    path = pid_path(settings)
    if not path.exists() or not path.read_text().strip():
        return None
    pid = int(path.read_text())
    try:
        command = " ".join(psutil.Process(pid).cmdline())
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None
    return pid if DAEMON_MODULE in command else None


def status(settings: Settings) -> GovernorStatus:
    queue = Queue(queue_path(settings))
    counts = Counter(job.state.value for job in queue.jobs())
    pid = running_pid(settings)
    return GovernorStatus(
        running=pid is not None,
        pid=pid,
        paused=queue.paused(),
        jobs_by_state={state.value: counts.get(state.value, 0) for state in JobState},
    )


def start(settings: Settings) -> GovernorStatus:
    """Start the governor in its own session (it outlives the terminal) unless it runs."""
    if running_pid(settings) is not None:
        return status(settings)
    root = code_root()
    settings.governor_dir.mkdir(parents=True, exist_ok=True)
    environment = job_environment(root, settings.threads_per_job)
    with (settings.governor_dir / "daemon.log").open("ab") as log:
        subprocess.Popen(
            [sys.executable, "-m", DAEMON_MODULE],
            cwd=root,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )
    deadline = time.monotonic() + START_TIMEOUT_S
    while running_pid(settings) is None:
        if time.monotonic() > deadline:
            raise GovernorError(
                f"governor did not start; see {settings.governor_dir / 'daemon.log'}"
            )
        time.sleep(POLL_INTERVAL_S)
    return status(settings)


def stop(settings: Settings) -> GovernorStatus:
    """Stop the governor; jobs keep running and are adopted by the next start."""
    pid = running_pid(settings)
    if pid is not None:
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + START_TIMEOUT_S
        while running_pid(settings) is not None:
            if time.monotonic() > deadline:
                raise GovernorError(f"governor {pid} did not stop")
            time.sleep(POLL_INTERVAL_S)
    return status(settings)
