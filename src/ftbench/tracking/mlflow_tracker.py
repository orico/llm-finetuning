"""The MLflow tracker: mirrors a run into MLflow so it can be browsed. Never the source of truth."""

import os
from pathlib import Path
from typing import Any

from mlflow import MlflowClient
from mlflow.entities import Metric, Param, RunTag

from ftbench.config import JobSpec
from ftbench.runs import FINAL_STATES, RunFolder, RunState, utc_now
from ftbench.settings import Settings

RUN_ID_TAG = "ftbench.run_id"
STATE_TAG = "ftbench.state"
COMPLETE_TAG = "ftbench.complete"
"""Set to "true" once every record of a finished run reached MLflow; sync skips those runs."""
SUPERSEDED_TAG = "ftbench.superseded"
MLFLOW_PARAM_LIMIT = 6000
"""MLflow's maximum length of one parameter value."""

_FINAL_MLFLOW_STATUS = {
    RunState.DONE: "FINISHED",
    RunState.FAILED: "FAILED",
    RunState.CANCELLED: "KILLED",
}

SUMMARY_FILES = (
    "spec.yaml",
    "provenance.json",
    "status.json",
    "events.jsonl",
    "params.json",
    "metrics.jsonl",
    "resources.jsonl",
    "result.json",
    "predictions.parquet",
    "stdout.log",
    "stderr.log",
)
"""Small files uploaded when a run ends. Weights and checkpoints stay in the folder only."""


def configure_client_environment(settings: Settings) -> None:
    """Make MLflow requests fail fast instead of retrying for minutes."""
    os.environ["MLFLOW_HTTP_REQUEST_TIMEOUT"] = str(int(settings.mlflow_request_timeout_s))
    os.environ["MLFLOW_HTTP_REQUEST_MAX_RETRIES"] = str(settings.mlflow_request_retries)
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"


def flatten(values: dict[str, Any], prefix: str = "") -> dict[str, str]:
    """Nested settings as dotted MLflow parameters, values cut to MLflow's length limit."""
    flat: dict[str, str] = {}
    for key, value in values.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = str(value)[:MLFLOW_PARAM_LIMIT]
    return flat


class MlflowTracker:
    """Mirrors one run folder into one MLflow run, tagged with the ftbench run id."""

    def __init__(self, client: MlflowClient, folder: RunFolder) -> None:
        self.client = client
        self.folder = folder
        self.mlflow_run_id: str | None = None
        self._logged_params: dict[str, str] = {}

    def _run(self) -> str:
        if self.mlflow_run_id is None:
            raise RuntimeError("MlflowTracker.start was not called")
        return self.mlflow_run_id

    def start(self, spec: JobSpec, run_id: str) -> None:
        """Open the MLflow run of this ftbench run: continue an unfinished one, else create it."""
        experiment = self.client.get_experiment_by_name(spec.experiment)
        experiment_id = (
            experiment.experiment_id
            if experiment is not None
            else self.client.create_experiment(spec.experiment)
        )
        unfinished = [
            run
            for run in self.client.search_runs(
                [experiment_id], filter_string=f"tags.`{RUN_ID_TAG}` = '{run_id}'"
            )
            if run.data.tags.get(COMPLETE_TAG) != "true"
            and run.data.tags.get(SUPERSEDED_TAG) != "true"
        ]
        if unfinished:
            self.mlflow_run_id = unfinished[0].info.run_id
            self.client.update_run(self.mlflow_run_id, status="RUNNING")
            self._logged_params = dict(unfinished[0].data.params)
            return
        tags = {
            RUN_ID_TAG: run_id,
            "ftbench.kind": spec.kind,
            "ftbench.job": spec.name,
            "ftbench.spec_hash": spec.spec_hash(),
        }
        run = self.client.create_run(experiment_id, tags=tags, run_name=run_id)
        self.mlflow_run_id = run.info.run_id
        self.log_params(flatten({"seed": spec.seed, **spec.params}, "spec."))

    def log_params(self, params: dict[str, Any]) -> None:
        """MLflow parameters cannot change, so only new ones are sent."""
        new = {k: v for k, v in flatten(params).items() if k not in self._logged_params}
        if new:
            self.client.log_batch(self._run(), params=[Param(k, v) for k, v in new.items()])
            self._logged_params.update(new)

    def log_metrics(self, metrics: dict[str, float], step: int, time_ms: int | None = None) -> None:
        moment = time_ms if time_ms is not None else int(utc_now().timestamp() * 1000)
        batch = [Metric(key, float(value), moment, step) for key, value in metrics.items()]
        self.client.log_batch(self._run(), metrics=batch)

    def log_artifact(self, path: Path) -> None:
        self.client.log_artifact(self._run(), str(path))

    def set_status(self, state: RunState, **details: Any) -> None:
        run = self._run()
        tags = [RunTag(STATE_TAG, state.value)]
        tags += [
            RunTag(f"ftbench.{key}", str(value)[:MLFLOW_PARAM_LIMIT])
            for key, value in details.items()
        ]
        self.client.log_batch(run, tags=tags)
        if state is RunState.STOPPED:
            self.client.set_terminated(run, status="KILLED")
        if state in FINAL_STATES:
            for name in SUMMARY_FILES:
                path = self.folder.path / name
                if path.exists():
                    self.log_artifact(path)
            self.client.set_terminated(run, status=_FINAL_MLFLOW_STATUS[state])
            self.client.set_tag(run, COMPLETE_TAG, "true")
