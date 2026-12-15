"""The governor's decision rules: pure functions from (machine, queue) to actions.

One tick decides at most one change of each kind, so the effect of a change is
measured before the next one is made. Order of the rules: block, disk, memory,
CPU too high, thaw, start.
"""

from dataclasses import dataclass
from enum import StrEnum

from ftbench.governor.queue import ACTIVE_STATES, FrozenBy, JobRecord, JobState
from ftbench.governor.resources import BYTES_PER_GB, Snapshot
from ftbench.jobs import ResourceClass
from ftbench.settings import Settings


class ActionKind(StrEnum):
    START = "start"
    FREEZE = "freeze"
    THAW = "thaw"
    STOP = "stop"
    BLOCK = "block"


@dataclass(frozen=True)
class Action:
    kind: ActionKind
    job_id: int
    reason: str


@dataclass(frozen=True)
class Limits:
    cpu_limit_percent: float
    cpu_resume_percent: float
    cpu_over_limit_s: float
    memory_floor_bytes: int
    default_job_memory_bytes: int
    memory_margin: float
    memory_retry_s: float
    memory_retry_max_s: float
    disk_floor_bytes: int
    default_job_disk_bytes: int
    max_jobs: dict[ResourceClass, int]

    @classmethod
    def from_settings(cls, settings: Settings) -> "Limits":
        return cls(
            cpu_limit_percent=settings.cpu_limit_percent,
            cpu_resume_percent=settings.cpu_resume_percent,
            cpu_over_limit_s=settings.cpu_over_limit_s,
            memory_floor_bytes=int(settings.memory_floor_gb * BYTES_PER_GB),
            default_job_memory_bytes=int(settings.default_job_memory_gb * BYTES_PER_GB),
            memory_margin=settings.memory_margin,
            memory_retry_s=settings.memory_retry_s,
            memory_retry_max_s=settings.memory_retry_max_s,
            disk_floor_bytes=int(settings.disk_floor_gb * BYTES_PER_GB),
            default_job_disk_bytes=int(settings.default_job_disk_gb * BYTES_PER_GB),
            max_jobs={
                ResourceClass.GPU: settings.max_gpu_jobs,
                ResourceClass.CPU: settings.max_cpu_jobs,
            },
        )


FAILED_DEPENDENCY_STATES = frozenset({JobState.FAILED, JobState.CANCELLED, JobState.BLOCKED})
AUTO_FROZEN = frozenset({FrozenBy.CPU, FrozenBy.DISK})


def _newest(jobs: list[JobRecord]) -> JobRecord:
    return max(jobs, key=lambda job: (job.started_at or "", job.id))


def _block(jobs: list[JobRecord]) -> list[Action]:
    """Queued jobs that can never start, because a job they wait for did not succeed."""
    state_of = {job.id: job.state for job in jobs}
    actions = []
    for job in jobs:
        if job.state is not JobState.QUEUED:
            continue
        failed = [dep for dep in job.depends_on if state_of.get(dep) in FAILED_DEPENDENCY_STATES]
        if failed:
            actions.append(
                Action(ActionKind.BLOCK, job.id, f"job {failed[0]} is {state_of[failed[0]].value}")
            )
    return actions


def expected_memory(job: JobRecord, peaks: dict[str, int], limits: Limits) -> int:
    measured = peaks.get(job.name)
    if measured is None:
        return limits.default_job_memory_bytes
    return int(measured * limits.memory_margin)


def memory_retry_wait(memory_stops: int, limits: Limits) -> float:
    """Seconds a job waits after its ``memory_stops``-th memory stop: doubling, capped."""
    return float(min(limits.memory_retry_s * 2 ** (memory_stops - 1), limits.memory_retry_max_s))


def _may_start(
    job: JobRecord,
    jobs: list[JobRecord],
    snapshot: Snapshot,
    peaks: dict[str, int],
    limits: Limits,
) -> bool:
    if job.start_after is not None and snapshot.wall_time < job.start_after:
        return False
    state_of = {other.id: other.state for other in jobs}
    if any(state_of.get(dep) is not JobState.DONE for dep in job.depends_on):
        return False
    active_same_class = sum(
        1 for o in jobs if o.state in ACTIVE_STATES and o.resource_class is job.resource_class
    )
    if active_same_class >= limits.max_jobs[job.resource_class]:
        return False
    memory_left = snapshot.memory_free_bytes - expected_memory(job, peaks, limits)
    disk_left = snapshot.disk_free_bytes - limits.default_job_disk_bytes
    return memory_left >= limits.memory_floor_bytes and disk_left >= limits.disk_floor_bytes


def decide(
    snapshot: Snapshot,
    jobs: list[JobRecord],
    *,
    paused: bool,
    peaks: dict[str, int],
    limits: Limits,
) -> list[Action]:
    """What to do now. ``jobs`` is the whole queue; ``peaks`` the measured memory per job name."""
    blocks = _block(jobs)
    if blocks:
        return blocks
    running = [job for job in jobs if job.state is JobState.RUNNING]
    if snapshot.disk_free_bytes < limits.disk_floor_bytes:
        return [Action(ActionKind.FREEZE, job.id, FrozenBy.DISK.value) for job in running]
    if snapshot.memory_free_bytes < limits.memory_floor_bytes:
        not_stopping = [job for job in running if job.stop_requested_at is None]
        if not_stopping:
            return [Action(ActionKind.STOP, _newest(not_stopping).id, "memory")]
        return []
    over_since = snapshot.cpu_over_limit_since
    if over_since is not None and snapshot.time - over_since >= limits.cpu_over_limit_s:
        if running:
            return [Action(ActionKind.FREEZE, _newest(running).id, FrozenBy.CPU.value)]
        return []
    if snapshot.cpu_percent >= limits.cpu_resume_percent:
        return []
    auto_frozen = [
        job for job in jobs if job.state is JobState.FROZEN and job.frozen_by in AUTO_FROZEN
    ]
    if auto_frozen:
        oldest = min(auto_frozen, key=lambda job: (job.started_at or "", job.id))
        return [Action(ActionKind.THAW, oldest.id, "resources back under the limits")]
    if paused:
        return []
    for job in jobs:
        if job.state is JobState.QUEUED and _may_start(job, jobs, snapshot, peaks, limits):
            return [Action(ActionKind.START, job.id, "resources available")]
    return []
