"""The governor with real job processes. The machine reading is faked, so high CPU
or low memory can be shown without loading this shared Mac."""

import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

import psutil
import pytest

from ftbench.config import JobSpec
from ftbench.governor import control
from ftbench.governor.daemon import Governor, queue_path
from ftbench.governor.queue import FrozenBy, JobState, Queue
from ftbench.governor.resources import BYTES_PER_GB, Reading
from ftbench.runs import RunFolder, atomic
from ftbench.runs.provenance import code_root
from ftbench.settings import Settings, get_settings

pytestmark = pytest.mark.slow
WAIT_S = 60.0


@dataclass
class FakeSampler:
    cpu_percent: float = 10.0
    memory_free_gb: float = 16.0

    def read(self) -> Reading:
        return Reading(
            time=time.monotonic(),
            wall_time=time.time(),
            cpu_percent=self.cpu_percent,
            memory_free_bytes=int(self.memory_free_gb * BYTES_PER_GB),
            disk_free_bytes=80 * BYTES_PER_GB,
        )


@pytest.fixture
def settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Settings]:
    for name, value in {
        "FTBENCH_HOME": str(tmp_path),
        "FTBENCH_MLFLOW_PORT": "9",
        "FTBENCH_MLFLOW_REQUEST_TIMEOUT_S": "0.5",
        "FTBENCH_CPU_WINDOW_S": "0.5",
        "FTBENCH_CPU_OVER_LIMIT_S": "0.5",
        "FTBENCH_STOP_GRACE_S": "20",
        "FTBENCH_MEMORY_RETRY_S": "0.5",
    }.items():
        monkeypatch.setenv(name, value)
    get_settings.cache_clear()
    yield get_settings()
    get_settings.cache_clear()


@pytest.fixture
def sampler() -> FakeSampler:
    return FakeSampler()


@pytest.fixture
def governor(settings: Settings, sampler: FakeSampler) -> Iterator[Governor]:
    governor = Governor(settings, Queue(queue_path(settings)), sampler, code_root())
    yield governor
    for job in governor.queue.jobs(states=[JobState.RUNNING, JobState.FROZEN]):
        control.cancel(governor.queue, job)
    governor.keep_awake.hold(False)


def submit(governor: Governor, name: str, *deps: str, **params: object) -> int:
    spec = JobSpec(experiment="t", name=name, kind="plumbing-check", depends_on=deps, params=params)
    (job_id,) = governor.queue.submit([spec], allow_dirty=True, allow_unmerged=True)
    return job_id


def tick_until(governor: Governor, condition: Callable[[], bool]) -> None:
    deadline = time.monotonic() + WAIT_S
    while not condition():
        assert time.monotonic() < deadline, [j.state for j in governor.queue.jobs()]
        governor.tick()
        time.sleep(0.1)


def state(governor: Governor, job_id: int) -> JobState:
    return governor.queue.get(job_id).state


def steps_logged(governor: Governor, job_id: int) -> list[int]:
    folder = governor.queue.get(job_id).folder
    assert folder is not None
    return [r["step"] for r in atomic.read_jsonl(RunFolder(folder).metrics_file)]


def test_runs_a_job_to_the_end_in_its_own_process(governor: Governor) -> None:
    job_id = submit(governor, "a", steps=3, seconds_per_step=0.1)

    tick_until(governor, lambda: state(governor, job_id) is JobState.DONE)

    job = governor.queue.get(job_id)
    assert job.folder is not None and job.attempts == 1
    folder = RunFolder(job.folder)
    assert atomic.read_json(folder.result_file) == {"steps": 3}
    assert folder.stdout_file.exists() and folder.stderr_file.exists()
    assert job.peak_memory_bytes is not None and job.peak_memory_bytes > 0


def test_high_cpu_freezes_the_job_and_calm_cpu_thaws_it(
    governor: Governor, sampler: FakeSampler
) -> None:
    job_id = submit(governor, "a", steps=40, seconds_per_step=0.1)
    tick_until(governor, lambda: state(governor, job_id) is JobState.RUNNING)

    sampler.cpu_percent = 95
    tick_until(governor, lambda: state(governor, job_id) is JobState.FROZEN)
    job = governor.queue.get(job_id)
    assert job.frozen_by is FrozenBy.CPU
    assert psutil.Process(job.pid or 0).status() == psutil.STATUS_STOPPED

    sampler.cpu_percent = 10
    tick_until(governor, lambda: state(governor, job_id) is JobState.DONE)


def test_low_memory_stops_the_job_which_resumes_from_its_saved_step(
    governor: Governor, sampler: FakeSampler
) -> None:
    job_id = submit(governor, "a", steps=30, seconds_per_step=0.1)
    tick_until(
        governor,
        lambda: (
            len(steps_logged(governor, job_id) if governor.queue.get(job_id).folder else []) >= 3
        ),
    )

    sampler.memory_free_gb = 1
    tick_until(governor, lambda: governor.queue.get(job_id).state is JobState.QUEUED)
    sampler.memory_free_gb = 16
    tick_until(governor, lambda: state(governor, job_id) is JobState.DONE)

    steps = steps_logged(governor, job_id)
    assert steps == list(range(30)), "every step logged once: the second start resumed"
    assert governor.queue.get(job_id).attempts == 1, (
        "a requested stop does not count as a failed start"
    )
    assert governor.queue.get(job_id).memory_stops == 1


def test_a_killed_job_is_started_again_and_resumes(governor: Governor) -> None:
    job_id = submit(governor, "a", steps=30, seconds_per_step=0.1)
    tick_until(
        governor,
        lambda: (
            len(steps_logged(governor, job_id) if governor.queue.get(job_id).folder else []) >= 3
        ),
    )

    os.killpg(os.getpgid(governor.queue.get(job_id).pid or 0), signal.SIGKILL)
    tick_until(governor, lambda: state(governor, job_id) is JobState.DONE)

    assert governor.queue.get(job_id).attempts == 2
    assert steps_logged(governor, job_id)[-1] == 29


def test_a_job_waiting_on_a_failed_job_is_blocked(governor: Governor) -> None:
    submit(governor, "a", fail=True)
    waiting = submit(governor, "b", "a")

    tick_until(governor, lambda: state(governor, waiting) is JobState.BLOCKED)


def test_cancel_asks_a_running_job_to_stop_for_good(governor: Governor) -> None:
    job_id = submit(governor, "a", steps=100, seconds_per_step=0.1)
    tick_until(governor, lambda: state(governor, job_id) is JobState.RUNNING)

    control.cancel(governor.queue, governor.queue.get(job_id))
    tick_until(governor, lambda: state(governor, job_id) is JobState.CANCELLED)

    folder = governor.queue.get(job_id).folder
    assert folder is not None
    assert (RunFolder(folder).status() or {})["state"] == "cancelled"


def test_detached_governor_runs_jobs_after_the_command_that_started_it_has_exited(
    settings: Settings, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FTBENCH_CPU_LIMIT_PERCENT", "101")  # the real Mac's load must not matter
    monkeypatch.setenv("FTBENCH_CPU_RESUME_PERCENT", "101")
    monkeypatch.setenv("FTBENCH_DEFAULT_JOB_MEMORY_GB", "0.1")  # nor the memory other programs use
    monkeypatch.setenv("FTBENCH_MEMORY_FLOOR_GB", "0.1")
    experiment = tmp_path / "t.yaml"
    experiment.write_text("experiment: t\njobs:\n  - {name: a, kind: plumbing-check}\n")
    ftbench = [sys.executable, "-m", "ftbench.cli"]
    environment = os.environ | {"PYTHONPATH": str(code_root() / "src")}

    def cli(*args: str) -> str:
        return subprocess.run(
            [*ftbench, *args], env=environment, capture_output=True, text=True, check=True
        ).stdout

    cli("governor", "start")
    try:
        cli("submit", str(experiment), "--allow-dirty", "--allow-unmerged")
        queue = Queue(queue_path(settings))
        deadline = time.monotonic() + WAIT_S
        while queue.jobs()[0].state is not JobState.DONE:
            assert time.monotonic() < deadline, cli("status")
            time.sleep(0.5)
        assert "| a | done |" in cli("status")
    finally:
        cli("governor", "stop")
    assert "| Governor running | no |" in cli("governor", "status")


def test_a_memory_stop_doubles_the_memory_the_job_is_expected_to_need(
    governor: Governor, sampler: FakeSampler
) -> None:
    job_id = submit(governor, "a", steps=200, seconds_per_step=0.1)
    tick_until(governor, lambda: (governor.queue.get(job_id).peak_memory_bytes or 0) > 0)
    before = governor.queue.get(job_id).peak_memory_bytes or 0

    sampler.memory_free_gb = 1
    tick_until(governor, lambda: governor.queue.get(job_id).stop_requested_at is not None)

    assert (governor.queue.get(job_id).peak_memory_bytes or 0) >= 2 * before


def test_the_doubling_never_goes_above_the_never_measured_figure(
    settings: Settings, sampler: FakeSampler
) -> None:
    capped = settings.model_copy(update={"default_job_memory_gb": 0.001})
    governor = Governor(capped, Queue(queue_path(capped)), sampler, code_root())
    try:
        job_id = submit(governor, "a", steps=200, seconds_per_step=0.1)
        tick_until(governor, lambda: (governor.queue.get(job_id).peak_memory_bytes or 0) > 0)
        before = governor.queue.get(job_id).peak_memory_bytes

        sampler.memory_free_gb = 1
        tick_until(governor, lambda: governor.queue.get(job_id).stop_requested_at is not None)

        after = governor.queue.get(job_id).peak_memory_bytes or 0
        assert after < 2 * (before or 0), "not doubled past the cap (it may still grow by itself)"
    finally:
        for job in governor.queue.jobs(states=[JobState.RUNNING, JobState.FROZEN]):
            control.cancel(governor.queue, job)
