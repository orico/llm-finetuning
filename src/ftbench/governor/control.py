"""Actions on queued and running jobs, shared by the command line and the governor."""

import time

from ftbench.governor import supervisor
from ftbench.governor.queue import ACTIVE_STATES, FrozenBy, JobRecord, JobState, Queue
from ftbench.governor.supervisor import ProcessHandle
from ftbench.runs import RunFolder, RunState, utc_now


class JobControlError(RuntimeError):
    """The job is not in a state that allows this action."""


def handle_of(job: JobRecord) -> ProcessHandle:
    if job.pid is None or job.pid_started is None:
        raise JobControlError(f"job {job.id} has no process")
    return ProcessHandle(pid=job.pid, started=job.pid_started)


def freeze(queue: Queue, job: JobRecord, by: FrozenBy) -> None:
    if job.state is not JobState.RUNNING:
        raise JobControlError(f"job {job.id} is {job.state.value}, not running")
    supervisor.freeze(handle_of(job))
    queue.update(job.id, state=JobState.FROZEN, frozen_by=by)


def thaw(queue: Queue, job: JobRecord) -> None:
    if job.state is not JobState.FROZEN:
        raise JobControlError(f"job {job.id} is {job.state.value}, not frozen")
    supervisor.thaw(handle_of(job))
    queue.update(job.id, state=JobState.RUNNING, frozen_by=None)


def ask_to_stop(queue: Queue, job: JobRecord) -> None:
    """Ask a running job to save and exit; the governor runs it again later."""
    supervisor.ask_to_stop(handle_of(job))
    queue.update(job.id, state=JobState.RUNNING, frozen_by=None, stop_requested_at=time.time())


def cancel(queue: Queue, job: JobRecord) -> None:
    """A queued job is cancelled at once (its run folder too, if it started before and was
    stopped); an active one is asked to stop and then cancelled."""
    if job.state is JobState.QUEUED:
        queue.update(job.id, state=JobState.CANCELLED, ended_at=utc_now().isoformat())
        if job.folder is not None and RunFolder(job.folder).status() is not None:
            RunFolder(job.folder).set_status(RunState.CANCELLED, reason="cancelled while queued")
    elif job.state in ACTIVE_STATES:
        queue.update(job.id, cancel_requested=1)
        ask_to_stop(queue, job)
    else:
        raise JobControlError(f"job {job.id} has already ended ({job.state.value})")
