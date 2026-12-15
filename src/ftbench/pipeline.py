"""Ordered, resumable stages of one run: a finished stage leaves a marker and is skipped later."""

import time
from collections.abc import Callable
from dataclasses import dataclass

from ftbench import stopping
from ftbench.runs import RunFolder, atomic
from ftbench.tracking import Tracker


@dataclass(frozen=True)
class Stage:
    name: str
    run: Callable[[], None]
    """Does the stage's work and saves its output in the run folder."""


def run_stages(folder: RunFolder, tracker: Tracker, stages: list[Stage]) -> dict[str, float]:
    """Run the stages not yet finished, in order; return every stage's measured seconds."""
    markers = folder.path / "stages"
    markers.mkdir(exist_ok=True)
    seconds: dict[str, float] = {}
    for stage in stages:
        marker = markers / f"{stage.name}.json"
        if marker.exists():
            seconds[stage.name] = float(atomic.read_json(marker)["seconds"])
            continue
        stopping.raise_if_stop_requested()
        start = time.perf_counter()
        stage.run()
        seconds[stage.name] = time.perf_counter() - start
        atomic.write_json(marker, {"seconds": seconds[stage.name]})
        tracker.log_metrics({f"seconds_{stage.name}": seconds[stage.name]}, step=0)
    return seconds
