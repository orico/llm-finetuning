from dataclasses import replace

from ftbench.config import JobSpec
from ftbench.governor.policy import Action, ActionKind, Limits, decide, memory_retry_wait
from ftbench.governor.queue import FrozenBy, JobRecord, JobState
from ftbench.governor.resources import BYTES_PER_GB, Snapshot
from ftbench.jobs import ResourceClass

GB = BYTES_PER_GB
LIMITS = Limits(
    cpu_limit_percent=80,
    cpu_resume_percent=70,
    cpu_over_limit_s=30,
    memory_floor_bytes=4 * GB,
    default_job_memory_bytes=6 * GB,
    memory_margin=1.2,
    memory_retry_s=60,
    memory_retry_max_s=900,
    disk_floor_bytes=5 * GB,
    default_job_disk_bytes=2 * GB,
    max_jobs={ResourceClass.GPU: 1, ResourceClass.CPU: 2},
)
CALM = Snapshot(
    time=100,
    wall_time=1_000_000,
    cpu_percent=20,
    cpu_over_limit_since=None,
    memory_free_bytes=16 * GB,
    disk_free_bytes=80 * GB,
)


def job(job_id: int, state: JobState = JobState.QUEUED, **fields: object) -> JobRecord:
    base = JobRecord(
        id=job_id,
        experiment="e",
        name=f"j{job_id}",
        spec=JobSpec(experiment="e", name=f"j{job_id}", kind="plumbing-check"),
        resource_class=ResourceClass.GPU,
        depends_on=(),
        state=state,
        attempts=0,
        folder=None,
        pid=None,
        pid_started=None,
        frozen_by=None,
        cancel_requested=False,
        stop_requested_at=None,
        peak_memory_bytes=None,
        memory_stops=0,
        start_after=None,
        allow_dirty=False,
        allow_unmerged=False,
        tags={},
        submitted_at="t",
        started_at=f"2026-12-15T00:00:0{job_id}" if state is not JobState.QUEUED else None,
        ended_at=None,
        last_error=None,
    )
    return replace(base, **fields)  # type: ignore[arg-type]


def run(
    snapshot: Snapshot,
    jobs: list[JobRecord],
    *,
    paused: bool = False,
    peaks: dict[str, int] | None = None,
) -> list[Action]:
    return decide(snapshot, jobs, paused=paused, peaks=peaks or {}, limits=LIMITS)


def test_starts_the_first_queued_job_when_the_mac_is_calm() -> None:
    assert run(CALM, [job(1), job(2)]) == [Action(ActionKind.START, 1, "resources available")]


def test_respects_the_number_of_gpu_jobs_at_once_but_lets_cpu_jobs_start() -> None:
    jobs = [job(1, JobState.RUNNING), job(2), job(3, resource_class=ResourceClass.CPU)]

    assert [a.job_id for a in run(CALM, jobs)] == [3]


def test_waits_for_dependencies_and_blocks_when_one_failed() -> None:
    assert run(CALM, [job(1, JobState.RUNNING), job(2, depends_on=(1,))]) == []
    blocked = run(CALM, [job(1, JobState.FAILED), job(2, depends_on=(1,))])
    assert blocked == [Action(ActionKind.BLOCK, 2, "job 1 is failed")]


def test_freezes_the_newest_job_only_after_cpu_stays_high_long_enough() -> None:
    jobs = [
        job(1, JobState.RUNNING, resource_class=ResourceClass.CPU),
        job(2, JobState.RUNNING, resource_class=ResourceClass.CPU),
    ]
    briefly_high = replace(CALM, cpu_percent=95, cpu_over_limit_since=90)
    long_high = replace(CALM, cpu_percent=95, cpu_over_limit_since=60)

    assert run(briefly_high, jobs) == []
    assert run(long_high, jobs) == [Action(ActionKind.FREEZE, 2, "cpu")]


def test_thaws_the_oldest_auto_frozen_job_when_cpu_is_back_down_but_never_a_hand_frozen_one() -> (
    None
):
    jobs = [
        job(1, JobState.FROZEN, frozen_by=FrozenBy.PERSON),
        job(2, JobState.FROZEN, frozen_by=FrozenBy.CPU),
        job(3, JobState.FROZEN, frozen_by=FrozenBy.CPU),
    ]

    assert run(CALM, jobs) == [Action(ActionKind.THAW, 2, "resources back under the limits")]
    assert run(CALM, jobs[:1]) == []


def test_no_start_while_cpu_is_between_resume_and_limit() -> None:
    assert run(replace(CALM, cpu_percent=75), [job(1)]) == []


def test_low_memory_stops_the_newest_job_once() -> None:
    low = replace(CALM, memory_free_bytes=3 * GB)
    jobs = [job(1, JobState.RUNNING), job(2, JobState.RUNNING, resource_class=ResourceClass.CPU)]

    assert run(low, jobs) == [Action(ActionKind.STOP, 2, "memory")]
    assert run(low, [jobs[0], replace(jobs[1], stop_requested_at=1.0)]) == [
        Action(ActionKind.STOP, 1, "memory")
    ]


def test_low_disk_freezes_every_running_job() -> None:
    low = replace(CALM, disk_free_bytes=4 * GB)
    jobs = [job(1, JobState.RUNNING), job(2, JobState.RUNNING, resource_class=ResourceClass.CPU)]

    assert [(a.kind, a.job_id) for a in run(low, jobs)] == [
        (ActionKind.FREEZE, 1),
        (ActionKind.FREEZE, 2),
    ]


def test_a_job_starts_only_if_its_expected_memory_leaves_the_floor_free() -> None:
    tight = replace(CALM, memory_free_bytes=9 * GB)

    assert run(tight, [job(1)]) == []  # 9 GB - 6 GB never measured = 3 GB, under the 4 GB floor
    measured = run(tight, [job(1)], peaks={"j1": 2 * GB})  # 9 - 2 x 1.2 = 6.6 GB left
    assert [a.kind for a in measured] == [ActionKind.START]


def test_pause_stops_new_starts_but_still_thaws() -> None:
    assert run(CALM, [job(1)], paused=True) == []
    frozen = [job(2, JobState.FROZEN, frozen_by=FrozenBy.CPU)]
    assert [a.kind for a in run(CALM, frozen, paused=True)] == [ActionKind.THAW]


def test_a_job_stopped_for_memory_waits_before_it_starts_again() -> None:
    waiting = job(1, start_after=CALM.wall_time + 30)

    assert run(CALM, [waiting]) == []
    assert run(replace(CALM, wall_time=CALM.wall_time + 31), [waiting])[0].kind is ActionKind.START


def test_the_wait_after_a_memory_stop_doubles_up_to_its_cap() -> None:
    assert [memory_retry_wait(stops, LIMITS) for stops in (1, 2, 3, 5, 9)] == [
        60,
        120,
        240,
        900,
        900,
    ]
