"""Send finished runs that MLflow is missing, or has only in part, from their folders."""

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from mlflow import MlflowClient

from ftbench.config import JobSpec
from ftbench.runs import FINAL_STATES, RunFolder, RunState, atomic
from ftbench.tracking.mlflow_tracker import (
    COMPLETE_TAG,
    RUN_ID_TAG,
    SUPERSEDED_TAG,
    MlflowTracker,
)


class SyncAction(StrEnum):
    ALREADY_COMPLETE = "already complete"
    SENT = "sent"
    NOT_FINISHED = "not finished, skipped"


@dataclass(frozen=True)
class SyncResult:
    run_id: str
    action: SyncAction


def run_folders(runs_dir: Path) -> list[RunFolder]:
    """Every run folder (``runs/<experiment>/<run-id>/`` with a ``spec.yaml``), oldest first."""
    return [RunFolder(spec.parent) for spec in sorted(runs_dir.glob("*/*/spec.yaml"))]


def replay(folder: RunFolder, tracker: MlflowTracker) -> None:
    """Send everything a finished run folder holds, as if the run happened now."""
    status = folder.status()
    if status is None:
        raise ValueError(f"{folder.path} has no status")
    tracker.start(JobSpec.model_validate(folder.read_spec()), folder.run_id)
    if folder.params_file.exists():
        tracker.log_params(atomic.read_json(folder.params_file))
    for record in atomic.read_jsonl(folder.metrics_file):
        tracker.log_metrics(record["metrics"], step=record["step"], time_ms=record["time_ms"])
    details = {key: value for key, value in status.items() if key not in {"state", "time"}}
    tracker.set_status(RunState(status["state"]), **details)


def sync_folder(client: MlflowClient, folder: RunFolder) -> SyncResult:
    status = folder.status()
    if status is None or RunState(status["state"]) not in FINAL_STATES:
        return SyncResult(folder.run_id, SyncAction.NOT_FINISHED)
    experiment = client.get_experiment_by_name(folder.experiment)
    existing = (
        client.search_runs(
            [experiment.experiment_id], filter_string=f"tags.`{RUN_ID_TAG}` = '{folder.run_id}'"
        )
        if experiment is not None
        else []
    )
    if any(run.data.tags.get(COMPLETE_TAG) == "true" for run in existing):
        return SyncResult(folder.run_id, SyncAction.ALREADY_COMPLETE)
    for partial in existing:
        client.set_tag(partial.info.run_id, SUPERSEDED_TAG, "true")
    replay(folder, MlflowTracker(client, folder))
    return SyncResult(folder.run_id, SyncAction.SENT)


def sync_runs(client: MlflowClient, runs_dir: Path) -> list[SyncResult]:
    return [sync_folder(client, folder) for folder in run_folders(runs_dir)]
