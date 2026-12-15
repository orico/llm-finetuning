from datetime import UTC, datetime
from pathlib import Path

import pytest

from ftbench.runs import RunFolder, RunState, atomic, make_run_id


def test_run_id_holds_time_name_and_short_hash() -> None:
    now = datetime(2026, 12, 14, 9, 30, 5, tzinfo=UTC)

    assert make_run_id("lora", "abcdef1234567890", now) == "20261214T093005Z-lora-abcdef12"


def test_create_makes_the_folder_layout_and_refuses_to_reuse_it(tmp_path: Path) -> None:
    folder = RunFolder.create(tmp_path, "main", "run-1")

    assert folder.path == tmp_path / "main" / "run-1"
    assert folder.weights_dir.is_dir()
    assert folder.checkpoints_dir.is_dir()
    assert (folder.experiment, folder.run_id) == ("main", "run-1")
    with pytest.raises(FileExistsError):
        RunFolder.create(tmp_path, "main", "run-1")


def test_status_is_current_and_every_change_is_logged(tmp_path: Path) -> None:
    folder = RunFolder.create(tmp_path, "main", "run-1")
    assert folder.status() is None

    folder.set_status(RunState.RUNNING)
    folder.set_status(RunState.FAILED, error="boom")

    status = folder.status()
    assert status is not None
    assert status["state"] == "failed"
    assert status["error"] == "boom"
    assert [event["state"] for event in atomic.read_jsonl(folder.events_file)] == [
        "running",
        "failed",
    ]


def test_atomic_write_replaces_content_and_leaves_no_temporary_file(tmp_path: Path) -> None:
    target = tmp_path / "result.json"

    atomic.write_json(target, {"accuracy": 0.5})
    atomic.write_json(target, {"accuracy": 0.6})

    assert atomic.read_json(target) == {"accuracy": 0.6}
    assert [p.name for p in tmp_path.iterdir()] == ["result.json"]


def test_missing_line_log_reads_as_empty(tmp_path: Path) -> None:
    assert atomic.read_jsonl(tmp_path / "metrics.jsonl") == []
