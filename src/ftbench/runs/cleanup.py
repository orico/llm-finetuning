"""Free the space of an ended experiment: its checkpoints, or all its model files.

Nothing is deleted while an experiment is going (Ori, 2026-12-15): checkpoints are needed to
resume a stopped run. Once every run has ended, ``ftbench clean-checkpoints`` deletes the
finished runs' checkpoints, and ``ftbench clean-models`` every model file (Ori, 2026-12-16:
saved models need no backup). Answers, scores, records and logs always stay, and each
deletion is recorded with its size in the run's ``removed.jsonl``.
"""

import shutil
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

from ftbench.runs import atomic
from ftbench.runs.folder import FINAL_STATES, RunFolder, RunState, utc_now, weight_file_bytes

CHECKPOINT_FOLDERS = ("checkpoints",)
MODEL_FOLDERS = ("weights", "fused", "domain-adapter", "checkpoints")
"""Trained add-ons or full copies, full-size copies for the quiz check, continued
pre-training's first-stage add-ons, and checkpoints."""


class ExperimentNotEndedError(RuntimeError):
    """A run of the experiment is still going or may resume, so its files are needed."""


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


def remove_experiment_folders(
    runs_dir: Path,
    experiment: str,
    folders: Collection[str],
    *,
    from_states: Collection[RunState],
    active_jobs: int,
) -> list[Removal]:
    """Delete the named sub-folders of every run of ``experiment`` whose state is in
    ``from_states``, recording each deletion (its size, and for ``weights/`` the size of its
    weight files, which the report shows) in the run's ``removed.jsonl``. Refuses while the
    governor still has jobs of the experiment (``active_jobs``: queued, running or frozen) or
    any run folder is unfinished. Each emptied folder stays, so run folders keep one layout."""
    runs = experiment_runs(runs_dir, experiment)
    waiting = unfinished(runs)
    if active_jobs or waiting:
        raise ExperimentNotEndedError(
            f"experiment {experiment!r} has not ended: {active_jobs} job(s) in the queue, "
            f"unfinished runs {waiting}; nothing deleted"
        )
    allowed = {state.value for state in from_states}
    removals = []
    for run in runs:
        if (run.status() or {}).get("state") not in allowed:
            continue
        for name in folders:
            path = run.path / name
            if not path.is_dir() or not any(path.iterdir()):
                continue
            freed = folder_bytes(path)
            record: dict[str, object] = {
                "time": utc_now().isoformat(),
                "removed": f"{name}/",
                "bytes": freed,
            }
            if path == run.weights_dir:
                record["weight_file_bytes"] = weight_file_bytes(path)
            shutil.rmtree(path)
            path.mkdir()
            atomic.append_jsonl(run.removals_file, record)
            removals.append(Removal(run.run_id, path, freed))
    return removals


def remove_experiment_checkpoints(
    runs_dir: Path, experiment: str, *, active_jobs: int
) -> list[Removal]:
    """The finished (done) runs' checkpoints; failed and cancelled runs keep theirs."""
    return remove_experiment_folders(
        runs_dir,
        experiment,
        CHECKPOINT_FOLDERS,
        from_states={RunState.DONE},
        active_jobs=active_jobs,
    )


def remove_experiment_models(runs_dir: Path, experiment: str, *, active_jobs: int) -> list[Removal]:
    """Every model file of every ended run (done, failed or cancelled)."""
    return remove_experiment_folders(
        runs_dir, experiment, MODEL_FOLDERS, from_states=FINAL_STATES, active_jobs=active_jobs
    )


def saved_weight_bytes(folder: RunFolder) -> int | None:
    """The size of the run's weight files: measured if they are there, else as recorded when
    they were deleted; None if there never were any."""
    measured = weight_file_bytes(folder.weights_dir)
    if measured:
        return measured
    if folder.removals_file.exists():
        for record in atomic.read_jsonl(folder.removals_file):
            if record.get("removed") == "weights/" and "weight_file_bytes" in record:
                return int(record["weight_file_bytes"])
    return None
