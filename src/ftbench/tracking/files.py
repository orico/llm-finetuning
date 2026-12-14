"""The file tracker: writes into the run folder, the source of truth."""

import shutil
from pathlib import Path
from typing import Any

from ftbench.config import JobSpec
from ftbench.runs import RunFolder, RunState, atomic, utc_now

ARTIFACTS_SUBDIR = "artifacts"


class FileTracker:
    """Records params in ``params.json``, metrics in ``metrics.jsonl``, state in ``status.json``."""

    def __init__(self, folder: RunFolder) -> None:
        self.folder = folder

    def start(self, spec: JobSpec, run_id: str) -> None:
        """Nothing to do: the runner wrote ``spec.yaml`` when it made the folder."""

    def log_params(self, params: dict[str, Any]) -> None:
        current = (
            atomic.read_json(self.folder.params_file) if self.folder.params_file.exists() else {}
        )
        atomic.write_json(self.folder.params_file, current | params)

    def log_metrics(self, metrics: dict[str, float], step: int, time_ms: int | None = None) -> None:
        moment = time_ms if time_ms is not None else int(utc_now().timestamp() * 1000)
        atomic.append_jsonl(
            self.folder.metrics_file, {"step": step, "time_ms": moment, "metrics": metrics}
        )

    def log_artifact(self, path: Path) -> None:
        """Files inside the run folder are already kept; others are copied in."""
        if path.resolve().is_relative_to(self.folder.path.resolve()):
            return
        target_dir = self.folder.path / ARTIFACTS_SUBDIR
        target_dir.mkdir(exist_ok=True)
        shutil.copy2(path, target_dir / path.name)

    def set_status(self, state: RunState, **details: Any) -> None:
        self.folder.set_status(state, **details)
