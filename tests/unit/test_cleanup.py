from pathlib import Path

import pytest

from ftbench.runs import RunFolder, RunState, atomic
from ftbench.runs.cleanup import RunNotFinishedError, remove_checkpoints


def run_with_checkpoints(tmp_path: Path, state: RunState) -> RunFolder:
    folder = RunFolder.create(tmp_path, "main", "run")
    (folder.checkpoints_dir / "checkpoint-62").mkdir()
    (folder.checkpoints_dir / "checkpoint-62" / "optimizer.pt").write_bytes(b"0" * 1000)
    (folder.checkpoints_dir / "checkpoint-62" / "model.safetensors").write_bytes(b"0" * 500)
    (folder.weights_dir / "model.safetensors").write_bytes(b"0" * 500)
    folder.set_status(state)
    return folder


def test_a_finished_run_loses_its_checkpoints_and_keeps_everything_else(tmp_path: Path) -> None:
    folder = run_with_checkpoints(tmp_path, RunState.DONE)

    freed = remove_checkpoints(folder)

    assert freed == 1500
    assert folder.checkpoints_dir.is_dir() and not any(folder.checkpoints_dir.iterdir())
    assert (folder.weights_dir / "model.safetensors").stat().st_size == 500
    assert atomic.read_jsonl(folder.removals_file)[0]["bytes"] == 1500


@pytest.mark.parametrize("state", [RunState.RUNNING, RunState.STOPPED, RunState.FAILED])
def test_a_run_that_may_resume_keeps_its_checkpoints(tmp_path: Path, state: RunState) -> None:
    folder = run_with_checkpoints(tmp_path, state)

    with pytest.raises(RunNotFinishedError):
        remove_checkpoints(folder)

    assert (folder.checkpoints_dir / "checkpoint-62" / "optimizer.pt").exists()


def test_nothing_to_remove_records_nothing(tmp_path: Path) -> None:
    folder = RunFolder.create(tmp_path, "main", "run")
    folder.set_status(RunState.DONE)

    assert remove_checkpoints(folder) == 0
    assert not folder.removals_file.exists()
