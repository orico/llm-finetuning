from pathlib import Path

import pytest

from ftbench.runs import RunFolder, RunState, atomic
from ftbench.runs.cleanup import (
    ExperimentNotEndedError,
    remove_experiment_checkpoints,
    remove_experiment_models,
    saved_weight_bytes,
)


def run(tmp_path: Path, run_id: str, state: RunState, experiment: str = "main") -> RunFolder:
    folder = RunFolder.create(tmp_path, experiment, run_id)
    (folder.checkpoints_dir / "checkpoint-62").mkdir()
    (folder.checkpoints_dir / "checkpoint-62" / "optimizer.pt").write_bytes(b"0" * 1000)
    (folder.weights_dir / "model.safetensors").write_bytes(b"0" * 500)
    folder.set_status(state)
    return folder


def kept(folder: RunFolder) -> bool:
    return (folder.checkpoints_dir / "checkpoint-62" / "optimizer.pt").exists()


def test_an_ended_experiment_loses_its_done_runs_checkpoints_and_nothing_else(
    tmp_path: Path,
) -> None:
    done = run(tmp_path, "a", RunState.DONE)
    failed = run(tmp_path, "b", RunState.FAILED)
    other = run(tmp_path, "c", RunState.DONE, experiment="sql")

    removals = remove_experiment_checkpoints(tmp_path, "main", active_jobs=0)

    assert [(r.run_id, r.bytes) for r in removals] == [("a", 1000)]
    assert not any(done.checkpoints_dir.iterdir()) and done.checkpoints_dir.is_dir()
    assert (done.weights_dir / "model.safetensors").exists()
    assert atomic.read_jsonl(done.removals_file)[0]["bytes"] == 1000
    assert kept(failed), "a failed run keeps its checkpoints"
    assert kept(other), "another experiment is not touched"


@pytest.mark.parametrize("state", [RunState.RUNNING, RunState.STOPPED])
def test_nothing_is_deleted_while_a_run_of_the_experiment_may_still_go_on(
    tmp_path: Path, state: RunState
) -> None:
    done = run(tmp_path, "a", RunState.DONE)
    run(tmp_path, "b", state)

    with pytest.raises(ExperimentNotEndedError):
        remove_experiment_checkpoints(tmp_path, "main", active_jobs=0)

    assert kept(done)


def test_nothing_is_deleted_while_the_governor_still_has_jobs_of_the_experiment(
    tmp_path: Path,
) -> None:
    done = run(tmp_path, "a", RunState.DONE)

    with pytest.raises(ExperimentNotEndedError, match="1 job"):
        remove_experiment_checkpoints(tmp_path, "main", active_jobs=1)

    assert kept(done)


def test_clean_models_removes_every_model_folder_of_ended_runs_and_keeps_results(
    tmp_path: Path,
) -> None:
    done = run(tmp_path, "a", RunState.DONE)
    cancelled = run(tmp_path, "b", RunState.CANCELLED)
    (done.weights_dir / "tokenizer.json").write_bytes(b"0" * 200)
    (done.path / "fused").mkdir()
    (done.path / "fused" / "model.safetensors").write_bytes(b"0" * 300)
    atomic.write_json(done.result_file, {"scores": {"accuracy": 0.5}})
    done.predictions_file.write_bytes(b"answers")

    removals = remove_experiment_models(tmp_path, "main", active_jobs=0)

    assert sorted((r.run_id, r.path.name, r.bytes) for r in removals) == [
        ("a", "checkpoints", 1000),
        ("a", "fused", 300),
        ("a", "weights", 700),
        ("b", "checkpoints", 1000),
        ("b", "weights", 500),
    ], "cancelled runs lose their model files too"
    for folder in (done.weights_dir, done.path / "fused", done.checkpoints_dir):
        assert folder.is_dir() and not any(folder.iterdir())
    assert done.result_file.exists() and done.predictions_file.exists(), "results stay"
    assert saved_weight_bytes(done) == 500, "the weight files' size is kept for the report"
    assert not kept(cancelled)


def test_clean_models_refuses_while_the_experiment_is_going(tmp_path: Path) -> None:
    done = run(tmp_path, "a", RunState.DONE)
    run(tmp_path, "b", RunState.STOPPED)

    with pytest.raises(ExperimentNotEndedError):
        remove_experiment_models(tmp_path, "main", active_jobs=0)

    assert (done.weights_dir / "model.safetensors").exists()


def test_saved_weight_size_is_measured_while_the_files_are_there(tmp_path: Path) -> None:
    folder = run(tmp_path, "a", RunState.DONE)

    assert saved_weight_bytes(folder) == 500
    assert saved_weight_bytes(RunFolder.create(tmp_path, "main", "untrained")) is None
