"""Ordered, resumable stages of one run: a finished stage leaves a marker and is skipped later."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from ftbench import stopping
from ftbench.runs import RunFolder, atomic
from ftbench.tracking import Tracker


@dataclass(frozen=True)
class Stage:
    name: str
    run: Callable[[], None]
    """Does the stage's work and saves its output in the run folder."""


def _timed(stage: Stage, earlier_file: Path) -> float:
    """Run the stage; return its seconds, adding the time of earlier attempts that were
    stopped part-way (kept in ``earlier_file``, which a stopped attempt updates)."""
    earlier = float(atomic.read_json(earlier_file)["seconds"]) if earlier_file.exists() else 0.0
    start = time.perf_counter()
    try:
        stage.run()
    except BaseException:
        atomic.write_json(earlier_file, {"seconds": earlier + time.perf_counter() - start})
        raise
    return earlier + time.perf_counter() - start


def run_stages(folder: RunFolder, tracker: Tracker, stages: list[Stage]) -> dict[str, float]:
    """Run the stages not yet finished, in order; return every stage's measured seconds,
    over every attempt (a run stopped and resumed counts each piece of work)."""
    markers = folder.path / "stages"
    markers.mkdir(exist_ok=True)
    seconds: dict[str, float] = {}
    for stage in stages:
        marker = markers / f"{stage.name}.json"
        if marker.exists():
            seconds[stage.name] = float(atomic.read_json(marker)["seconds"])
            continue
        stopping.raise_if_stop_requested()
        seconds[stage.name] = _timed(stage, markers / f"{stage.name}.earlier-attempts.json")
        atomic.write_json(marker, {"seconds": seconds[stage.name]})
        tracker.log_metrics({f"seconds_{stage.name}": seconds[stage.name]}, step=0)
    return seconds
