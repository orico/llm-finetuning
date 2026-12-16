from pathlib import Path

from ftbench.config import JobSpec
from ftbench.governor import control
from ftbench.governor.queue import JobState, Queue
from ftbench.runs import RunFolder, RunState


def test_cancelling_a_queued_job_that_ran_before_also_cancels_its_run_folder(
    tmp_path: Path,
) -> None:
    queue = Queue(tmp_path / "queue.db")
    (job_id,) = queue.submit([JobSpec(experiment="e", name="a", kind="plumbing-check")])
    folder = RunFolder.create(tmp_path / "runs", "e", "run-a")
    folder.set_status(RunState.STOPPED)
    queue.update(job_id, folder=folder.path)

    control.cancel(queue, queue.get(job_id))

    assert queue.get(job_id).state is JobState.CANCELLED
    assert (folder.status() or {})["state"] == RunState.CANCELLED


def test_cancelling_a_job_that_never_started_needs_no_folder(tmp_path: Path) -> None:
    queue = Queue(tmp_path / "queue.db")
    (job_id,) = queue.submit([JobSpec(experiment="e", name="a", kind="plumbing-check")])

    control.cancel(queue, queue.get(job_id))

    assert queue.get(job_id).state is JobState.CANCELLED
