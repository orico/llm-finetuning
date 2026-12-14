"""Send every record to the file tracker and to mirrors; a failing mirror never fails a run."""

import logging
from pathlib import Path
from typing import Any

from ftbench.config import JobSpec
from ftbench.runs import RunState
from ftbench.tracking.base import Tracker

logger = logging.getLogger(__name__)


class FanoutTracker:
    """The primary tracker's errors propagate; a mirror that fails once is switched off.

    A switched-off mirror never marks its run complete, so ``ftbench mlflow sync``
    sends the whole run again later.
    """

    def __init__(self, primary: Tracker, mirrors: list[Tracker]) -> None:
        self.primary = primary
        self.mirrors = list(mirrors)

    def _each(self, method: str, *args: Any, **kwargs: Any) -> None:
        getattr(self.primary, method)(*args, **kwargs)
        for mirror in list(self.mirrors):
            try:
                getattr(mirror, method)(*args, **kwargs)
            except Exception:
                logger.warning(
                    "%s failed in %s; it is off for the rest of this run",
                    method,
                    type(mirror).__name__,
                    exc_info=True,
                )
                self.mirrors.remove(mirror)

    def start(self, spec: JobSpec, run_id: str) -> None:
        self._each("start", spec, run_id)

    def log_params(self, params: dict[str, Any]) -> None:
        self._each("log_params", params)

    def log_metrics(self, metrics: dict[str, float], step: int, time_ms: int | None = None) -> None:
        self._each("log_metrics", metrics, step, time_ms)

    def log_artifact(self, path: Path) -> None:
        self._each("log_artifact", path)

    def set_status(self, state: RunState, **details: Any) -> None:
        self._each("set_status", state, **details)
