"""Start, stop and inspect the local MLflow server that shows the runs.

The server runs in its own session (it outlives the terminal), stores runs in
``store/mlflow/mlflow.db`` and files in ``store/mlflow/artifacts``. Its process id
is kept in ``store/mlflow/server.pid``, which is overwritten, never removed.
"""

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import psutil

from ftbench.runs import atomic
from ftbench.settings import Settings
from ftbench.tracking import mlflow_is_up

POLL_INTERVAL_S = 0.5
SERVER_WORKERS = 1
"""One worker is enough for one person browsing and a few runs logging."""


class MlflowServerError(RuntimeError):
    """The server did not start or stop as asked."""


@dataclass(frozen=True)
class ServerStatus:
    up: bool
    uri: str
    pid: int | None
    store: Path


def _pid_file(settings: Settings) -> Path:
    return settings.mlflow_dir / "server.pid"


def _log_file(settings: Settings) -> Path:
    return settings.mlflow_dir / "server.log"


def _recorded_pid(settings: Settings) -> int | None:
    """The recorded process id, if that process is still an MLflow server."""
    path = _pid_file(settings)
    if not path.exists() or not path.read_text().strip():
        return None
    pid = int(path.read_text())
    try:
        command = " ".join(psutil.Process(pid).cmdline())
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None
    return pid if "mlflow" in command and "server" in command else None


def server_command(settings: Settings) -> list[str]:
    return [
        sys.executable,
        "-m",
        "mlflow",
        "server",
        "--backend-store-uri",
        f"sqlite:///{settings.mlflow_dir / 'mlflow.db'}",
        "--artifacts-destination",
        str(settings.mlflow_dir / "artifacts"),
        "--host",
        settings.mlflow_host,
        "--port",
        str(settings.mlflow_port),
        "--workers",
        str(SERVER_WORKERS),
    ]


def status(settings: Settings) -> ServerStatus:
    return ServerStatus(
        up=mlflow_is_up(settings),
        uri=settings.mlflow_uri,
        pid=_recorded_pid(settings),
        store=settings.mlflow_dir,
    )


def _wait_until(condition: Callable[[], bool], timeout_s: float) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if condition():
            return True
        time.sleep(POLL_INTERVAL_S)
    return False


def start(settings: Settings) -> ServerStatus:
    """Start the server unless it already answers; wait until it does."""
    if mlflow_is_up(settings):
        return status(settings)
    settings.mlflow_dir.mkdir(parents=True, exist_ok=True)
    environment = os.environ | {
        "MLFLOW_DISABLE_TELEMETRY": "true",
        "MLFLOW_DISABLE_AGENT_HINT": "1",
    }
    with _log_file(settings).open("ab") as log:
        process = subprocess.Popen(
            server_command(settings),
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
            env=environment,
        )
    atomic.write_text(_pid_file(settings), f"{process.pid}\n")
    if not _wait_until(lambda: mlflow_is_up(settings), settings.mlflow_start_timeout_s):
        raise MlflowServerError(
            f"MLflow did not answer at {settings.mlflow_uri} within "
            f"{settings.mlflow_start_timeout_s:.0f} s; see {_log_file(settings)}"
        )
    return status(settings)


def stop(settings: Settings) -> ServerStatus:
    """Stop the server this tool started: politely, then by force after the timeout."""
    pid = _recorded_pid(settings)
    if pid is None:
        return status(settings)
    group = os.getpgid(pid)
    os.killpg(group, signal.SIGTERM)
    if not _wait_until(lambda: _recorded_pid(settings) is None, settings.mlflow_stop_timeout_s):
        os.killpg(group, signal.SIGKILL)
    return status(settings)
