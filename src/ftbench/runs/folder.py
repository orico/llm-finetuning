"""The run folder: the source of truth for one job's settings, record and results."""

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from ftbench.runs import atomic


class RunState(StrEnum):
    """Where a job's process is. Queue states (queued, frozen) belong to the governor."""

    RUNNING = "running"
    STOPPED = "stopped"
    """Stopped on request after saving its progress; the governor may run it again."""
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"


FINAL_STATES = frozenset({RunState.DONE, RunState.FAILED, RunState.CANCELLED})

REPRODUCES_TAG = "reproduces"
"""Provenance tag on a rerun made by `ftbench reproduce`; its value is the original run's id."""


def utc_now() -> datetime:
    return datetime.now(UTC)


def make_run_id(name: str, spec_hash: str, now: datetime) -> str:
    """``<UTC time>-<job name>-<first 8 characters of the spec hash>``."""
    return f"{now:%Y%m%dT%H%M%SZ}-{name}-{spec_hash[:8]}"


class RunFolder:
    """Paths and small read/write helpers for ``runs/<experiment>/<run-id>/``."""

    def __init__(self, path: Path) -> None:
        self.path = path

    @classmethod
    def create(cls, runs_dir: Path, experiment: str, run_id: str) -> "RunFolder":
        """Make a new, empty run folder; refuses one that already exists."""
        folder = cls(runs_dir / experiment / run_id)
        folder.path.mkdir(parents=True, exist_ok=False)
        folder.weights_dir.mkdir()
        folder.checkpoints_dir.mkdir()
        return folder

    @property
    def run_id(self) -> str:
        return self.path.name

    @property
    def experiment(self) -> str:
        return self.path.parent.name

    @property
    def spec_file(self) -> Path:
        return self.path / "spec.yaml"

    @property
    def provenance_file(self) -> Path:
        return self.path / "provenance.json"

    @property
    def is_rerun(self) -> bool:
        """Made by `ftbench reproduce` to check another run, not a result of its own."""
        if not self.provenance_file.exists():
            return False
        return REPRODUCES_TAG in (atomic.read_json(self.provenance_file).get("tags") or {})

    @property
    def status_file(self) -> Path:
        return self.path / "status.json"

    @property
    def events_file(self) -> Path:
        return self.path / "events.jsonl"

    @property
    def params_file(self) -> Path:
        return self.path / "params.json"

    @property
    def metrics_file(self) -> Path:
        return self.path / "metrics.jsonl"

    @property
    def resources_file(self) -> Path:
        return self.path / "resources.jsonl"

    @property
    def stdout_file(self) -> Path:
        return self.path / "stdout.log"

    @property
    def stderr_file(self) -> Path:
        return self.path / "stderr.log"

    @property
    def predictions_file(self) -> Path:
        return self.path / "predictions.parquet"

    @property
    def result_file(self) -> Path:
        return self.path / "result.json"

    @property
    def weights_dir(self) -> Path:
        return self.path / "weights"

    @property
    def full_precision_dir(self) -> Path:
        """A full-precision copy of a 4-bit model (with any QLoRA add-ons merged in), for
        Transformers and lm-eval, which cannot read MLX's 4-bit files."""
        return self.path / "fused"

    @property
    def checkpoints_dir(self) -> Path:
        return self.path / "checkpoints"

    @property
    def removals_file(self) -> Path:
        """What was deleted from the folder after the run finished, and the space freed."""
        return self.path / "removed.jsonl"

    def read_spec(self) -> dict[str, Any]:
        spec: dict[str, Any] = atomic.read_yaml(self.spec_file)
        return spec

    def set_status(self, state: RunState, **details: Any) -> None:
        """Record the current state and append it to the event log."""
        record = {"state": state.value, "time": utc_now().isoformat(), **details}
        atomic.write_json(self.status_file, record)
        atomic.append_jsonl(self.events_file, record)

    def status(self) -> dict[str, Any] | None:
        """The last recorded state, or None before the first one."""
        if not self.status_file.exists():
            return None
        status: dict[str, Any] = atomic.read_json(self.status_file)
        return status


def weight_file_bytes(folder: Path) -> int:
    """Size of the weight files only (*.safetensors), not the tokenizer saved beside them."""
    return sum(f.stat().st_size for f in folder.rglob("*.safetensors"))
