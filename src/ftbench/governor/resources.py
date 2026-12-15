"""Measure the whole Mac (CPU, memory, disk) and one job's process tree."""

import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import psutil

BYTES_PER_GB = 1024**3


@dataclass(frozen=True)
class Reading:
    """One instant measurement of the whole machine (every program, not only jobs)."""

    time: float
    """Seconds on a clock that only moves forward (for CPU windows)."""
    wall_time: float
    """Seconds since 1970, comparable with times stored in the queue."""
    cpu_percent: float
    memory_free_bytes: int
    disk_free_bytes: int


@dataclass(frozen=True)
class Snapshot:
    """What the decision rules see: CPU averaged over a window, and since when it is too high."""

    time: float
    wall_time: float
    cpu_percent: float
    cpu_over_limit_since: float | None
    memory_free_bytes: int
    disk_free_bytes: int


class Sampler(Protocol):
    def read(self) -> Reading: ...


class MachineSampler:
    """Reads this Mac through psutil. CPU is the share used since the previous read."""

    def __init__(self, disk_path: Path) -> None:
        self.disk_path = disk_path
        psutil.cpu_percent(interval=None)

    def read(self) -> Reading:
        return Reading(
            time=time.monotonic(),
            wall_time=time.time(),
            cpu_percent=psutil.cpu_percent(interval=None),
            memory_free_bytes=psutil.virtual_memory().available,
            disk_free_bytes=psutil.disk_usage(str(self.disk_path)).free,
        )


class CpuMonitor:
    """Averages CPU over a sliding window and remembers when the average went over the limit."""

    def __init__(self, window_s: float, limit_percent: float) -> None:
        self.window_s = window_s
        self.limit_percent = limit_percent
        self._readings: deque[tuple[float, float]] = deque()
        self._over_since: float | None = None

    def snapshot(self, reading: Reading) -> Snapshot:
        self._readings.append((reading.time, reading.cpu_percent))
        while self._readings and self._readings[0][0] < reading.time - self.window_s:
            self._readings.popleft()
        average = sum(cpu for _, cpu in self._readings) / len(self._readings)
        if average > self.limit_percent:
            self._over_since = self._over_since if self._over_since is not None else reading.time
        else:
            self._over_since = None
        return Snapshot(
            time=reading.time,
            wall_time=reading.wall_time,
            cpu_percent=average,
            cpu_over_limit_since=self._over_since,
            memory_free_bytes=reading.memory_free_bytes,
            disk_free_bytes=reading.disk_free_bytes,
        )


@dataclass(frozen=True)
class ProcessUsage:
    cpu_percent: float
    memory_bytes: int


def process_tree_usage(pid: int) -> ProcessUsage | None:
    """CPU and resident memory of a process and all its children; None if it is gone."""
    try:
        root = psutil.Process(pid)
        processes = [root, *root.children(recursive=True)]
        cpu = sum(p.cpu_percent(interval=None) for p in processes)
        memory = sum(p.memory_info().rss for p in processes)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        return None
    return ProcessUsage(cpu_percent=cpu, memory_bytes=memory)
