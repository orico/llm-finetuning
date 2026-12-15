from pathlib import Path

import pytest

from ftbench.runs import RunFolder, RunState, atomic
from ftbench.runs.cleanup import ExperimentNotEndedError, remove_experiment_checkpoints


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
