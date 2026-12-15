from pathlib import Path

import pytest

from ftbench.pipeline import Stage, run_stages
from ftbench.runs import RunFolder, atomic
from ftbench.tracking.files import FileTracker


class StoppedPartWayError(Exception):
    pass


def test_a_stage_stopped_and_resumed_counts_every_attempt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = RunFolder.create(tmp_path, "main", "run")
    clock = iter([0.0, 30.0, 100.0, 105.0])  # attempt 1 runs 30 s, attempt 2 runs 5 s
    monkeypatch.setattr("ftbench.pipeline.time.perf_counter", lambda: next(clock))
    attempts = []

    def work() -> None:
        attempts.append(1)
        if len(attempts) == 1:
            raise StoppedPartWayError

    stages = [Stage("train", work)]
    tracker = FileTracker(folder)
    with pytest.raises(StoppedPartWayError):
        run_stages(folder, tracker, stages)
    seconds = run_stages(folder, tracker, stages)

    assert seconds == {"train": 35.0}
    assert atomic.read_json(folder.path / "stages" / "train.json") == {"seconds": 35.0}
