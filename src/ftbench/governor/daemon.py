"""The governor loop: measure, update running jobs, decide, act.

Run as ``python -m ftbench.governor.daemon`` (``ftbench governor start`` does that)."""

import fcntl
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import FrameType

from ftbench.governor import control, supervisor
from ftbench.governor.policy import Action, ActionKind, Limits, decide, memory_retry_wait
from ftbench.governor.queue import ACTIVE_STATES, FrozenBy, JobRecord, JobState, Queue
from ftbench.governor.resources import (
    BYTES_PER_GB,
    CpuMonitor,
    MachineSampler,
    Sampler,
    process_tree_usage,
)
from ftbench.governor.supervisor import ProcessHandle
from ftbench.runner import CodePolicy, prepare_run
from ftbench.runs import RunFolder, RunState, atomic, utc_now
from ftbench.runs.provenance import code_root
from ftbench.settings import Settings, get_settings

logger = logging.getLogger("ftbench.governor")


def queue_path(settings: Settings) -> Path:
    return settings.governor_dir / "queue.db"


def lock_path(settings: Settings) -> Path:
    return settings.governor_dir / "daemon.lock"


def pid_path(settings: Settings) -> Path:
    return settings.governor_dir / "daemon.pid"


class KeepAwake:
    """Holds `caffeinate -i` (macOS: no idle sleep) while any job is active."""

    def __init__(self) -> None:
        self._process: subprocess.Popen[bytes] | None = None

    def hold(self, wanted: bool) -> None:
        if wanted and self._process is None:
            self._process = subprocess.Popen(["caffeinate", "-i"])
        elif not wanted and self._process is not None:
            self._process.terminate()
            self._process.wait()
            self._process = None


class Governor:
    """One instance per machine; ``tick`` is one round of the loop."""

    def __init__(self, settings: Settings, queue: Queue, sampler: Sampler, root: Path) -> None:
        self.settings = settings
        self.queue = queue
        self.sampler = sampler
        self.root = root
        self.limits = Limits.from_settings(settings)
        self.cpu = CpuMonitor(settings.cpu_window_s, settings.cpu_limit_percent)
        self.keep_awake = KeepAwake()
        self._children: dict[int, subprocess.Popen[bytes]] = {}

    def tick(self) -> list[Action]:
        snapshot = self.cpu.snapshot(self.sampler.read())
        self._update_active_jobs()
        jobs = self.queue.jobs()
        actions = decide(
            snapshot,
            jobs,
            paused=self.queue.paused(),
            peaks=self.queue.peak_memory_by_name(),
            limits=self.limits,
        )
        by_id = {job.id: job for job in jobs}
        for action in actions:
            logger.info("%s job %s (%s)", action.kind.value, action.job_id, action.reason)
            self._apply(action, by_id[action.job_id])
        self.keep_awake.hold(any(j.state in ACTIVE_STATES for j in self.queue.jobs()))
        return actions

    def _apply(self, action: Action, job: JobRecord) -> None:
        if action.kind is ActionKind.START:
            self._start(job)
        elif action.kind is ActionKind.FREEZE:
            control.freeze(self.queue, job, FrozenBy(action.reason))
        elif action.kind is ActionKind.THAW:
            control.thaw(self.queue, job)
        elif action.kind is ActionKind.STOP:
            control.ask_to_stop(self.queue, job)
            # Stopping the job frees the memory that let it start, so without a wait it would
            # start again at once into the same shortage.
            stops = job.memory_stops + 1
            self.queue.update(
                job.id,
                memory_stops=stops,
                start_after=time.time() + memory_retry_wait(stops, self.limits),
            )
            # Memory the Apple GPU uses does not show in a process's resident memory, so
            # the measured peak understates GPU jobs. Each memory stop doubles what the
            # job is expected to need, so it is not restarted into the same shortage.
            # Capped at the never-measured figure, so memory other programs take cannot
            # lock a job out for good.
            if job.peak_memory_bytes:
                ceiling = int(self.settings.default_job_memory_gb * BYTES_PER_GB)
                doubled = min(job.peak_memory_bytes * 2, ceiling)
                self.queue.update(job.id, peak_memory_bytes=max(doubled, job.peak_memory_bytes))
        elif action.kind is ActionKind.BLOCK:
            self.queue.update(
                job.id, state=JobState.BLOCKED, last_error=action.reason, ended_at=_now()
            )

    def _start(self, job: JobRecord) -> None:
        folder = RunFolder(job.folder) if job.folder else None
        if folder is None:
            policy = CodePolicy(
                expected_root=self.root,
                allow_dirty=job.allow_dirty,
                allow_unmerged=job.allow_unmerged,
            )
            try:
                folder = prepare_run(job.spec, self.settings, policy, job.tags)
            except Exception as error:
                self.queue.update(
                    job.id, state=JobState.FAILED, last_error=repr(error), ended_at=_now()
                )
                return
        process, handle = supervisor.start(folder, self.root, self.settings.threads_per_job)
        self._children[handle.pid] = process
        self.queue.update(
            job.id,
            state=JobState.RUNNING,
            attempts=job.attempts + 1,
            folder=folder.path,
            pid=handle.pid,
            pid_started=handle.started,
            frozen_by=None,
            stop_requested_at=None,
            started_at=job.started_at or _now(),
        )

    def _update_active_jobs(self) -> None:
        for job in self.queue.jobs(states=ACTIVE_STATES):
            handle = control.handle_of(job)
            child = self._children.get(handle.pid)
            if child is not None:
                child.poll()
            if supervisor.is_alive(handle):
                self._record_usage(job, handle)
                if (
                    job.stop_requested_at is not None
                    and time.time() - job.stop_requested_at > self.settings.stop_grace_s
                ):
                    logger.warning("job %s did not stop within the grace time; killing", job.id)
                    supervisor.kill(handle)
            else:
                self._children.pop(handle.pid, None)
                self._finish(job)

    def _record_usage(self, job: JobRecord, handle: ProcessHandle) -> None:
        usage = process_tree_usage(handle.pid)
        if usage is None or job.folder is None:
            return
        atomic.append_jsonl(
            RunFolder(job.folder).resources_file,
            {"time": _now(), "cpu_percent": usage.cpu_percent, "memory_bytes": usage.memory_bytes},
        )
        if usage.memory_bytes > (job.peak_memory_bytes or 0):
            self.queue.update(job.id, peak_memory_bytes=usage.memory_bytes)

    def _finish(self, job: JobRecord) -> None:
        """The job's process has ended: read its folder to learn how, and update the queue."""
        folder = RunFolder(job.folder) if job.folder else None
        status = folder.status() if folder else None
        state = RunState(status["state"]) if status else RunState.RUNNING
        error = status.get("error") if status else None
        if job.cancel_requested:
            if folder is not None and state is not RunState.CANCELLED:
                folder.set_status(RunState.CANCELLED, reason="cancelled by request")
            self.queue.update(job.id, state=JobState.CANCELLED, ended_at=_now())
        elif state is RunState.DONE:
            self.queue.update(job.id, state=JobState.DONE, ended_at=_now())
        elif state in (RunState.FAILED, RunState.CANCELLED):
            ended = JobState.FAILED if state is RunState.FAILED else JobState.CANCELLED
            self.queue.update(job.id, state=ended, last_error=error, ended_at=_now())
        elif state is RunState.STOPPED or job.attempts < self.settings.max_attempts:
            # A stop on request saved progress and does not count against the job;
            # a crash does, up to max_attempts.
            reason = "stopped on request" if state is RunState.STOPPED else "process ended early"
            logger.info("job %s %s; queued again", job.id, reason)
            attempts = job.attempts - 1 if state is RunState.STOPPED else job.attempts
            self.queue.update(
                job.id, state=JobState.QUEUED, pid=None, pid_started=None, attempts=attempts
            )
        else:
            if folder is not None:
                folder.set_status(RunState.FAILED, error="process ended early too many times")
            self.queue.update(
                job.id,
                state=JobState.FAILED,
                last_error=f"ended early {job.attempts} times",
                ended_at=_now(),
            )


def _now() -> str:
    return utc_now().isoformat()


_stop = False


def _on_sigterm(signum: int, frame: FrameType | None) -> None:
    global _stop
    _stop = True


def run(settings: Settings) -> int:
    """Run until SIGTERM. Jobs keep running when the governor stops; the next start adopts them."""
    settings.governor_dir.mkdir(parents=True, exist_ok=True)
    with lock_path(settings).open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            logger.error("another governor is already running")
            return 1
        atomic.write_text(pid_path(settings), f"{os.getpid()}\n")
        signal.signal(signal.SIGTERM, _on_sigterm)
        governor = Governor(
            settings, Queue(queue_path(settings)), MachineSampler(settings.home), code_root()
        )
        logger.info("governor started")
        while not _stop:
            try:
                governor.tick()
            except Exception:
                logger.exception("governor tick failed; trying again next tick")
            time.sleep(settings.tick_s)
        governor.keep_awake.hold(False)
        logger.info("governor stopped; running jobs continue")
    return 0


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stderr
    )
    sys.exit(run(get_settings()))
