"""Start a real MLflow server in a temporary home, run a job, check MLflow shows it, stop it."""

import socket
from pathlib import Path

import pytest

from ftbench import mlflow_server
from ftbench.config import JobSpec
from ftbench.runner import CodePolicy, run_job
from ftbench.settings import Settings
from ftbench.tracking import SyncAction, mlflow_client, sync_runs

pytestmark = pytest.mark.slow


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def test_server_mirrors_a_live_run_then_stops(tmp_path: Path) -> None:
    settings = Settings(home=tmp_path, mlflow_port=_free_port())
    started = mlflow_server.start(settings)
    try:
        assert started.up
        assert started.pid is not None

        spec = JobSpec(experiment="test", name="check", kind="plumbing-check", params={"steps": 2})
        folder = run_job(spec, settings, CodePolicy(allow_dirty=True, allow_unmerged=True))

        client = mlflow_client(settings)
        (run,) = client.search_runs([client.get_experiment_by_name("test").experiment_id])
        assert run.info.run_name == folder.run_id
        assert run.info.status == "FINISHED"
        assert [r.action for r in sync_runs(client, settings.runs_dir)] == [
            SyncAction.ALREADY_COMPLETE
        ]
    finally:
        stopped = mlflow_server.stop(settings)
    assert not stopped.up
    assert stopped.pid is None
