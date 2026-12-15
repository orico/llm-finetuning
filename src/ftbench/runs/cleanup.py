"""Delete an experiment's checkpoints once the whole experiment has ended.

Checkpoints are only for resuming a stopped run. Ori allows deleting them only at the end of
an experiment, never run by run (2026-12-15). The trained model in ``weights/``, the answers,
results and records always stay.
"""

import shutil
from dataclasses import dataclass
from pathlib import Path

from ftbench.runs import atomic
from ftbench.runs.folder import FINAL_STATES, RunFolder, RunState, utc_now


class ExperimentNotEndedError(RuntimeError):
    """A run of the experiment is still going or may resume, so its checkpoints are needed."""


@dataclass(frozen=True)
class Removal:
    run_id: str
    path: Path
    bytes: int


def folder_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def experiment_runs(runs_dir: Path, experiment: str) -> list[RunFolder]:
    return [RunFolder(p.parent) for p in sorted((runs_dir / experiment).glob("*/status.json"))]


def unfinished(runs: list[RunFolder]) -> list[str]:
    """Runs that are running, stopped (may resume) or have no state yet."""
    final = {state.value for state in FINAL_STATES}
    return [run.run_id for run in runs if (run.status() or {}).get("state") not in final]


def remove_experiment_checkpoints(
    runs_dir: Path, experiment: str, *, active_jobs: int
) -> list[Removal]:
    """Delete the checkpoints of every finished (done) run of ``experiment`` and record each
    deletion in that run's ``removed.jsonl``. Refuses while the governor still has jobs of the
    experiment (``active_jobs``: queued, running or frozen) or any run folder is unfinished.
    Failed and cancelled runs keep theirs. Each ``checkpoints/`` folder stays, empty."""
    runs = experiment_runs(runs_dir, experiment)
    waiting = unfinished(runs)
    if active_jobs or waiting:
        raise ExperimentNotEndedError(
            f"experiment {experiment!r} has not ended: {active_jobs} job(s) in the queue, "
            f"unfinished runs {waiting}; no checkpoints deleted"
        )
    removals = []
    for run in runs:
        path = run.checkpoints_dir
        done = (run.status() or {}).get("state") == RunState.DONE
        if not done or not path.exists() or not any(path.iterdir()):
            continue
        freed = folder_bytes(path)
        shutil.rmtree(path)
        path.mkdir()
        atomic.append_jsonl(
            run.removals_file,
            {"time": utc_now().isoformat(), "removed": "checkpoints/", "bytes": freed},
        )
        removals.append(Removal(run.run_id, path, freed))
    return removals
