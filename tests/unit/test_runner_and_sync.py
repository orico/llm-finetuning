from pathlib import Path

import pytest

from ftbench.config import JobSpec
from ftbench.runner import CodePolicy, resolve, run_job
from ftbench.runs import atomic
from ftbench.runs.provenance import CodeCheckError
from ftbench.settings import Settings
from ftbench.tracking import SyncAction, sync_runs
from tests.unit.mlflow_helpers import sqlite_client

ALLOW_WORKTREE_CODE = CodePolicy(allow_dirty=True, allow_unmerged=True)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    # Port 9 (discard) never answers HTTP, so MLflow counts as down: files only.
    return Settings(home=tmp_path, mlflow_port=9, mlflow_request_timeout_s=0.5)


def _spec(**params: object) -> JobSpec:
    return JobSpec(experiment="test", name="check", kind="plumbing-check", params=params)


def test_a_run_writes_a_complete_folder_with_mlflow_down(settings: Settings) -> None:
    folder = run_job(_spec(steps=2), settings, ALLOW_WORKTREE_CODE)

    status = folder.status()
    assert status is not None and status["state"] == "done"
    assert folder.read_spec()["kind"] == "plumbing-check"
    provenance = atomic.read_json(folder.provenance_file)
    assert provenance["code"]["allowed"] == {"dirty": True, "unmerged": True}
    assert provenance["spec_hash"] == resolve(_spec(steps=2)).spec_hash()
    assert len(atomic.read_jsonl(folder.metrics_file)) == 2
    assert atomic.read_json(folder.result_file) == {"steps": 2}
    assert [e["state"] for e in atomic.read_jsonl(folder.events_file)] == ["running", "done"]


def test_a_failing_job_is_recorded_with_its_traceback(settings: Settings) -> None:
    with pytest.raises(RuntimeError, match="asked to fail"):
        run_job(_spec(fail=True), settings, ALLOW_WORKTREE_CODE)

    (folder_path,) = (settings.runs_dir / "test").iterdir()
    status = atomic.read_json(folder_path / "status.json")
    assert status["state"] == "failed"
    assert "asked to fail" in status["traceback"]


def test_code_from_another_checkout_is_refused_before_any_folder_is_made(
    settings: Settings, tmp_path: Path
) -> None:
    policy = CodePolicy(expected_root=tmp_path / "elsewhere", allow_dirty=True, allow_unmerged=True)

    with pytest.raises(CodeCheckError):
        run_job(_spec(), settings, policy)
    assert not settings.runs_dir.exists()


def test_sync_sends_runs_mlflow_missed_once(settings: Settings, tmp_path: Path) -> None:
    folder = run_job(_spec(steps=3), settings, ALLOW_WORKTREE_CODE)
    client = sqlite_client(tmp_path, "test")

    first = sync_runs(client, settings.runs_dir)
    second = sync_runs(client, settings.runs_dir)

    assert [r.action for r in first] == [SyncAction.SENT]
    assert [r.action for r in second] == [SyncAction.ALREADY_COMPLETE]
    (run,) = client.search_runs([client.get_experiment_by_name("test").experiment_id])
    assert run.info.run_name == folder.run_id
    assert [m.value for m in client.get_metric_history(run.info.run_id, "loss")] == [
        1.0,
        0.5,
        1.0 / 3,
    ]


def test_a_failure_after_a_stop_request_is_recorded_as_stopped(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ftbench import runner, stopping

    monkeypatch.setattr(runner, "stop_requested", lambda: True)

    with pytest.raises(stopping.StopRequestedError):
        run_job(_spec(fail=True), settings, ALLOW_WORKTREE_CODE)

    (folder_path,) = (settings.runs_dir / "test").iterdir()
    assert atomic.read_json(folder_path / "status.json")["state"] == "stopped"


def test_the_saved_spec_has_every_setting_with_defaults_filled_in(settings: Settings) -> None:
    folder = run_job(_spec(steps=2), settings, ALLOW_WORKTREE_CODE)

    saved = folder.read_spec()["params"]
    assert saved["steps"] == 2
    assert saved["seconds_per_step"] == 0.0
    assert saved["resource_class"] == "cpu"


def test_a_dependent_job_records_and_receives_the_finished_run_it_depends_on(
    settings: Settings,
) -> None:
    from ftbench.runner import MissingInputError

    dependent = JobSpec(
        experiment="test", name="after", kind="plumbing-check", depends_on=("check",)
    )
    with pytest.raises(MissingInputError):
        run_job(dependent, settings, ALLOW_WORKTREE_CODE)

    first = run_job(_spec(), settings, ALLOW_WORKTREE_CODE)
    second = run_job(dependent, settings, ALLOW_WORKTREE_CODE)

    assert atomic.read_json(second.provenance_file)["inputs"] == {"check": str(first.path)}


def test_queue_tags_are_recorded_in_provenance(settings: Settings) -> None:
    from ftbench.runner import prepare_run

    folder = prepare_run(_spec(), settings, ALLOW_WORKTREE_CODE, {"reproduces": "run-1"})

    assert atomic.read_json(folder.provenance_file)["tags"] == {"reproduces": "run-1"}
