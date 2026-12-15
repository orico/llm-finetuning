"""Run one job end to end: check the code, make its folder, record, execute, record the outcome."""

import traceback
from dataclasses import dataclass
from pathlib import Path

from ftbench.config import JobSpec
from ftbench.jobs import JobContext, build_job
from ftbench.runs import RunFolder, RunState, atomic, make_run_id, utc_now
from ftbench.runs.provenance import capture_provenance, check_code, code_root, read_code_state
from ftbench.settings import Settings
from ftbench.tracking import build_tracker


@dataclass(frozen=True)
class CodePolicy:
    """Which code a run may use. Anything allowed beyond the default is recorded."""

    expected_root: Path | None = None
    allow_dirty: bool = False
    allow_unmerged: bool = False


def run_job(spec: JobSpec, settings: Settings, policy: CodePolicy) -> RunFolder:
    """Execute ``spec`` in a new run folder. Failures are recorded, then re-raised."""
    job = build_job(spec)
    state = read_code_state(code_root())
    check_code(
        state,
        expected_root=policy.expected_root,
        allow_dirty=policy.allow_dirty,
        allow_unmerged=policy.allow_unmerged,
    )
    run_id = make_run_id(spec.name, spec.spec_hash(), utc_now())
    folder = RunFolder.create(settings.runs_dir, spec.experiment, run_id)
    atomic.write_yaml(folder.spec_file, spec.model_dump(mode="json"))
    allowed = {"dirty": policy.allow_dirty, "unmerged": policy.allow_unmerged}
    atomic.write_json(
        folder.provenance_file,
        capture_provenance(
            state,
            allowed=allowed,
            extra={"spec_hash": spec.spec_hash(), "resource_class": job.resource_class.value},
        ),
    )
    tracker = build_tracker(folder, settings)
    tracker.start(spec, run_id)
    tracker.set_status(RunState.RUNNING)
    try:
        job.execute(JobContext(folder=folder, tracker=tracker, settings=settings))
    except BaseException as error:
        state_after = (
            RunState.CANCELLED if isinstance(error, KeyboardInterrupt) else RunState.FAILED
        )
        tracker.set_status(state_after, error=repr(error), traceback=traceback.format_exc())
        raise
    tracker.set_status(RunState.DONE)
    return folder
