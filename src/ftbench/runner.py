"""Run one job: prepare its folder (code check, spec, provenance), then execute it.

``prepare_run`` and ``execute_run`` are separate so the governor can make the
folder before it starts the job's own process, which writes its console output
there; ``run_job`` does both in the foreground.
"""

import traceback
from dataclasses import dataclass
from pathlib import Path

from ftbench.config import JobSpec
from ftbench.jobs import JobContext, build_job
from ftbench.runs import RunFolder, RunState, atomic, make_run_id, utc_now
from ftbench.runs.cleanup import remove_checkpoints
from ftbench.runs.provenance import capture_provenance, check_code, code_root, read_code_state
from ftbench.settings import Settings
from ftbench.stopping import StopRequestedError, stop_requested
from ftbench.tracking import build_tracker


@dataclass(frozen=True)
class CodePolicy:
    """Which code a run may use. Anything allowed beyond the default is recorded."""

    expected_root: Path | None = None
    allow_dirty: bool = False
    allow_unmerged: bool = False


def _check(policy: CodePolicy) -> None:
    check_code(
        read_code_state(code_root()),
        expected_root=policy.expected_root,
        allow_dirty=policy.allow_dirty,
        allow_unmerged=policy.allow_unmerged,
    )


def resolve(spec: JobSpec) -> JobSpec:
    """The spec with every job setting filled in, defaults included, so the record shows
    exactly what ran even if a default changes later."""
    return spec.model_copy(update={"params": build_job(spec).params.model_dump(mode="json")})


class MissingInputError(LookupError):
    """A job this one depends on has no finished run."""


def latest_finished_run(runs_dir: Path, experiment: str, name: str) -> RunFolder:
    """The newest finished run of job ``name`` in ``experiment``. Reruns made by
    `ftbench reproduce` only check an earlier run, so they are never picked."""
    for spec_file in sorted((runs_dir / experiment).glob(f"*-{name}-*/spec.yaml"), reverse=True):
        folder = RunFolder(spec_file.parent)
        status = folder.status()
        if (
            folder.read_spec()["name"] == name
            and status
            and status["state"] == RunState.DONE
            and not folder.is_rerun
        ):
            return folder
    raise MissingInputError(f"no finished run of {name!r} in experiment {experiment!r}")


def resolve_inputs(spec: JobSpec, settings: Settings) -> dict[str, str]:
    """The run folders of the jobs ``spec`` depends on, fixed now and recorded."""
    return {
        name: str(latest_finished_run(settings.runs_dir, spec.experiment, name).path)
        for name in spec.depends_on
    }


def prepare_run(
    spec: JobSpec,
    settings: Settings,
    policy: CodePolicy,
    tags: dict[str, str] | None = None,
) -> RunFolder:
    """Check the code, then make the run folder with its resolved spec, its inputs (the
    finished runs it depends on), its queue tags (such as ``reproduces``) and provenance."""
    spec = resolve(spec)
    inputs = resolve_inputs(spec, settings)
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
            extra={
                "spec_hash": spec.spec_hash(),
                "resource_class": job.resource_class.value,
                "inputs": inputs,
                "tags": tags or {},
            },
        ),
    )
    return folder


def policy_of(folder: RunFolder) -> CodePolicy:
    """The code policy a prepared run was made under, for re-checking in its own process."""
    code = atomic.read_json(folder.provenance_file)["code"]
    return CodePolicy(
        expected_root=Path(code["root"]),
        allow_dirty=code["allowed"]["dirty"],
        allow_unmerged=code["allowed"]["unmerged"],
    )


def execute_run(folder: RunFolder, settings: Settings) -> None:
    """Run a prepared job in its folder. A stop request is recorded as stopped; other
    failures as failed with the traceback, then re-raised. Running again resumes."""
    _check(policy_of(folder))
    spec = JobSpec.model_validate(folder.read_spec())
    job = build_job(spec)
    tracker = build_tracker(folder, settings)
    tracker.start(spec, folder.run_id)
    tracker.set_status(RunState.RUNNING)
    try:
        recorded = atomic.read_json(folder.provenance_file).get("inputs", {})
        inputs = {name: RunFolder(Path(path)) for name, path in recorded.items()}
        job.execute(JobContext(folder=folder, tracker=tracker, settings=settings, inputs=inputs))
    except StopRequestedError:
        tracker.set_status(RunState.STOPPED)
        raise
    except Exception as error:
        if stop_requested():
            # The stop signal also ends the job's helper processes (it goes to the whole
            # process group), so their failure is part of the stop, not a real failure.
            tracker.set_status(RunState.STOPPED, error=repr(error))
            raise StopRequestedError("stop requested") from error
        tracker.set_status(RunState.FAILED, error=repr(error), traceback=traceback.format_exc())
        raise
    except BaseException as error:
        final = RunState.CANCELLED if isinstance(error, KeyboardInterrupt) else RunState.FAILED
        tracker.set_status(final, error=repr(error), traceback=traceback.format_exc())
        raise
    tracker.set_status(RunState.DONE)
    if not settings.keep_checkpoints:
        remove_checkpoints(folder)


def run_job(spec: JobSpec, settings: Settings, policy: CodePolicy) -> RunFolder:
    """Prepare and execute ``spec`` in this process."""
    folder = prepare_run(spec, settings, policy)
    execute_run(folder, settings)
    return folder
