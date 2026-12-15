from pathlib import Path
from typing import Any

import pytest
from mlflow import MlflowClient

from ftbench.config import JobSpec
from ftbench.runs import RunFolder, RunState, atomic
from ftbench.tracking.fanout import FanoutTracker
from ftbench.tracking.files import FileTracker
from ftbench.tracking.mlflow_tracker import COMPLETE_TAG, RUN_ID_TAG, MlflowTracker, flatten
from tests.unit.mlflow_helpers import sqlite_client

SPEC = JobSpec(experiment="test", name="job", kind="plumbing-check", params={"a": {"b": 1}})


@pytest.fixture
def folder(tmp_path: Path) -> RunFolder:
    folder = RunFolder.create(tmp_path / "runs", "test", "run-1")
    atomic.write_yaml(folder.spec_file, SPEC.model_dump(mode="json"))
    return folder


@pytest.fixture
def client(tmp_path: Path) -> MlflowClient:
    return sqlite_client(tmp_path, SPEC.experiment)


class BrokenTracker:
    calls = 0

    def __getattr__(self, name: str) -> Any:
        def fail(*args: Any, **kwargs: Any) -> None:
            BrokenTracker.calls += 1
            raise ConnectionError("down")

        return fail


def test_file_tracker_records_params_metrics_and_status(folder: RunFolder) -> None:
    tracker = FileTracker(folder)

    tracker.log_params({"a": 1})
    tracker.log_params({"b": 2})
    tracker.log_metrics({"loss": 0.5}, step=3, time_ms=1000)
    tracker.set_status(RunState.DONE)

    assert atomic.read_json(folder.params_file) == {"a": 1, "b": 2}
    assert atomic.read_jsonl(folder.metrics_file) == [
        {"step": 3, "time_ms": 1000, "metrics": {"loss": 0.5}}
    ]
    assert folder.status() is not None


def test_file_tracker_copies_outside_files_into_the_folder(
    folder: RunFolder, tmp_path: Path
) -> None:
    outside = tmp_path / "chart.png"
    outside.write_bytes(b"png")

    FileTracker(folder).log_artifact(outside)

    assert (folder.path / "artifacts" / "chart.png").read_bytes() == b"png"


def test_a_failing_mirror_is_switched_off_and_never_fails_the_run(folder: RunFolder) -> None:
    BrokenTracker.calls = 0
    tracker = FanoutTracker(FileTracker(folder), [BrokenTracker()])  # type: ignore[list-item]

    tracker.log_metrics({"loss": 1.0}, step=0)
    tracker.log_metrics({"loss": 0.5}, step=1)

    assert BrokenTracker.calls == 1
    assert len(atomic.read_jsonl(folder.metrics_file)) == 2


def test_mlflow_tracker_mirrors_the_run_and_marks_it_complete(
    folder: RunFolder, client: MlflowClient
) -> None:
    tracker = MlflowTracker(client, folder)
    tracker.start(SPEC, folder.run_id)
    tracker.log_params({"steps": 2})
    tracker.log_params({"steps": 2})
    tracker.log_metrics({"loss": 0.5}, step=1)
    tracker.set_status(RunState.DONE)

    run = client.get_run(tracker.mlflow_run_id or "")
    assert run.data.tags[RUN_ID_TAG] == "run-1"
    assert run.data.tags[COMPLETE_TAG] == "true"
    assert run.data.params["spec.a.b"] == "1"
    assert run.data.metrics["loss"] == 0.5
    assert run.info.status == "FINISHED"
    assert "spec.yaml" in {a.path for a in client.list_artifacts(run.info.run_id)}


def test_flatten_makes_dotted_names() -> None:
    assert flatten({"a": {"b": 1, "c": {"d": "x"}}, "e": 2}) == {"a.b": "1", "a.c.d": "x", "e": "2"}
