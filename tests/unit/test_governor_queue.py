import sqlite3
from pathlib import Path

import pytest

from ftbench.config import JobSpec
from ftbench.governor.queue import (
    ADDED_COLUMNS,
    SCHEMA,
    DependencyCycleError,
    JobState,
    Queue,
    UnknownDependencyError,
)
from ftbench.jobs import ResourceClass


def spec(name: str, *deps: str, **params: object) -> JobSpec:
    return JobSpec(experiment="e", name=name, kind="plumbing-check", depends_on=deps, params=params)


def test_submit_resolves_dependencies_within_the_submission_and_to_earlier_jobs(
    tmp_path: Path,
) -> None:
    queue = Queue(tmp_path / "queue.db")
    (first,) = queue.submit([spec("a")])
    second, third = queue.submit([spec("b", "a"), spec("c", "b")], allow_dirty=True)

    assert queue.get(second).depends_on == (first,)
    assert queue.get(third).depends_on == (second,)
    assert queue.get(third).allow_dirty is True
    assert queue.get(first).state is JobState.QUEUED
    with pytest.raises(UnknownDependencyError):
        queue.submit([spec("d", "nope")])


def test_resource_class_comes_from_the_job_kind(tmp_path: Path) -> None:
    queue = Queue(tmp_path / "queue.db")
    (job_id,) = queue.submit([spec("g", resource_class="gpu")])

    assert queue.get(job_id).resource_class is ResourceClass.GPU


def test_update_filter_pause_and_measured_peaks(tmp_path: Path) -> None:
    queue = Queue(tmp_path / "queue.db")
    a, b = queue.submit([spec("a"), spec("b")])
    queue.update(a, state=JobState.DONE, peak_memory_bytes=100, folder=tmp_path)
    queue.update(b, peak_memory_bytes=300)

    assert [j.id for j in queue.jobs(states=[JobState.DONE])] == [a]
    assert queue.get(a).folder == tmp_path
    assert queue.peak_memory_by_name() == {"a": 100, "b": 300}
    assert queue.paused() is False
    queue.set_paused(True)
    assert Queue(tmp_path / "queue.db").paused() is True


def test_a_queue_made_before_new_columns_existed_gets_them_and_keeps_its_jobs(
    tmp_path: Path,
) -> None:
    path = tmp_path / "queue.db"
    old_schema = "\n".join(
        line for line in SCHEMA.splitlines() if line.strip().split(" ")[0] not in ADDED_COLUMNS
    )
    with sqlite3.connect(path) as old:
        old.executescript(old_schema)
    (job_id,) = Queue(path).submit([spec("a")])

    record = Queue(path).get(job_id)

    assert (record.memory_stops, record.start_after) == (0, None)


def test_a_job_listed_before_the_job_it_depends_on_still_waits_for_it(tmp_path: Path) -> None:
    queue = Queue(tmp_path / "queue.db")

    needs, helper, _plain = queue.submit([spec("needs", "helper"), spec("helper"), spec("plain")])

    assert queue.get(needs).depends_on == (helper,)
    assert helper < needs, "the dependency is queued first"
    assert [j.name for j in queue.jobs()] == ["helper", "needs", "plain"]


def test_circular_dependencies_are_refused(tmp_path: Path) -> None:
    with pytest.raises(DependencyCycleError):
        Queue(tmp_path / "queue.db").submit([spec("a", "b"), spec("b", "a")])
