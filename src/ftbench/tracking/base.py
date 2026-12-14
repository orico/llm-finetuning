"""The tracker interface every job reports through."""

from pathlib import Path
from typing import Any, Protocol

from ftbench.config import JobSpec
from ftbench.runs import RunState


class Tracker(Protocol):
    """Records one job's parameters, metrics, files and state.

    ``set_status`` with a final state (done, failed, cancelled) also closes the run.
    """

    def start(self, spec: JobSpec, run_id: str) -> None: ...

    def log_params(self, params: dict[str, Any]) -> None: ...

    def log_metrics(
        self, metrics: dict[str, float], step: int, time_ms: int | None = None
    ) -> None: ...

    def log_artifact(self, path: Path) -> None: ...

    def set_status(self, state: RunState, **details: Any) -> None: ...
