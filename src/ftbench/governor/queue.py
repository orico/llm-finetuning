"""The durable job queue: one SQLite file, safe to read and write from several processes."""

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from ftbench.config import JobSpec
from ftbench.jobs import ResourceClass, build_job
from ftbench.runs import utc_now

BUSY_TIMEOUT_S = 30.0
"""How long a writer waits for another process's write to finish."""


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    FROZEN = "frozen"
    DONE = "done"
    FAILED = "failed"
    CANCELLED = "cancelled"
    BLOCKED = "blocked"
    """A job it depends on failed, was cancelled or is itself blocked."""


ACTIVE_STATES = frozenset({JobState.RUNNING, JobState.FROZEN})
ENDED_STATES = frozenset({JobState.DONE, JobState.FAILED, JobState.CANCELLED, JobState.BLOCKED})


class FrozenBy(StrEnum):
    PERSON = "person"
    CPU = "cpu"
    DISK = "disk"


SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    experiment TEXT NOT NULL,
    name TEXT NOT NULL,
    spec_json TEXT NOT NULL,
    spec_hash TEXT NOT NULL,
    resource_class TEXT NOT NULL,
    depends_on TEXT NOT NULL,
    state TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    folder TEXT,
    pid INTEGER,
    pid_started REAL,
    frozen_by TEXT,
    cancel_requested INTEGER NOT NULL DEFAULT 0,
    stop_requested_at REAL,
    peak_memory_bytes INTEGER,
    memory_stops INTEGER NOT NULL DEFAULT 0,
    start_after REAL,
    allow_dirty INTEGER NOT NULL,
    allow_unmerged INTEGER NOT NULL,
    tags TEXT NOT NULL,
    submitted_at TEXT NOT NULL,
    started_at TEXT,
    ended_at TEXT,
    last_error TEXT
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

ADDED_COLUMNS = {
    "memory_stops": "INTEGER NOT NULL DEFAULT 0",
    "start_after": "REAL",
}
"""Columns added after the first queues were made; an older queue file gets them on open."""


@dataclass(frozen=True)
class JobRecord:
    """One row of the queue."""

    id: int
    experiment: str
    name: str
    spec: JobSpec
    resource_class: ResourceClass
    depends_on: tuple[int, ...]
    state: JobState
    attempts: int
    folder: Path | None
    pid: int | None
    pid_started: float | None
    frozen_by: FrozenBy | None
    cancel_requested: bool
    stop_requested_at: float | None
    peak_memory_bytes: int | None
    memory_stops: int
    """How often the governor stopped this job for lack of memory."""
    start_after: float | None
    """Seconds since 1970 before which the job may not start (set by a memory stop)."""
    allow_dirty: bool
    allow_unmerged: bool
    tags: dict[str, str]
    submitted_at: str
    started_at: str | None
    ended_at: str | None
    last_error: str | None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> "JobRecord":
        return cls(
            id=row["id"],
            experiment=row["experiment"],
            name=row["name"],
            spec=JobSpec.model_validate_json(row["spec_json"]),
            resource_class=ResourceClass(row["resource_class"]),
            depends_on=tuple(json.loads(row["depends_on"])),
            state=JobState(row["state"]),
            attempts=row["attempts"],
            folder=Path(row["folder"]) if row["folder"] else None,
            pid=row["pid"],
            pid_started=row["pid_started"],
            frozen_by=FrozenBy(row["frozen_by"]) if row["frozen_by"] else None,
            cancel_requested=bool(row["cancel_requested"]),
            stop_requested_at=row["stop_requested_at"],
            peak_memory_bytes=row["peak_memory_bytes"],
            memory_stops=row["memory_stops"],
            start_after=row["start_after"],
            allow_dirty=bool(row["allow_dirty"]),
            allow_unmerged=bool(row["allow_unmerged"]),
            tags=json.loads(row["tags"]),
            submitted_at=row["submitted_at"],
            started_at=row["started_at"],
            ended_at=row["ended_at"],
            last_error=row["last_error"],
        )


class DependencyCycleError(ValueError):
    """Jobs of one submission depend on each other in a circle."""


def dependencies_first(specs: list[JobSpec]) -> list[JobSpec]:
    """The specs in their given order, except that a job comes after every job of the same
    list it depends on (dependencies on jobs outside the list are left to the queue)."""
    names = {spec.name for spec in specs}
    placed: set[str] = set()
    ordered: list[JobSpec] = []
    waiting = list(specs)
    while waiting:
        ready = [s for s in waiting if all(d in placed or d not in names for d in s.depends_on)]
        if not ready:
            raise DependencyCycleError(f"circular dependencies among {[s.name for s in waiting]}")
        ordered.append(ready[0])
        placed.add(ready[0].name)
        waiting.remove(ready[0])
    return ordered


class UnknownDependencyError(ValueError):
    """A job depends on a name that is neither in the submission nor already queued."""


class Queue:
    """The job queue in ``store/governor/queue.db``."""

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        setup = sqlite3.connect(path, timeout=BUSY_TIMEOUT_S, isolation_level=None)
        try:
            setup.execute("PRAGMA journal_mode=WAL")  # not allowed inside a transaction
            setup.executescript(SCHEMA)
            present = {row[1] for row in setup.execute("PRAGMA table_info(jobs)")}
            for column, definition in ADDED_COLUMNS.items():
                if column not in present:
                    setup.execute(f"ALTER TABLE jobs ADD COLUMN {column} {definition}")
        finally:
            setup.close()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(self.path, timeout=BUSY_TIMEOUT_S, isolation_level=None)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("BEGIN IMMEDIATE")
            yield connection
            connection.execute("COMMIT")
        except BaseException:
            connection.execute("ROLLBACK")
            raise
        finally:
            connection.close()

    def submit(
        self,
        specs: Iterable[JobSpec],
        *,
        allow_dirty: bool = False,
        allow_unmerged: bool = False,
        tags: dict[str, str] | None = None,
    ) -> list[int]:
        """Queue jobs, each after the jobs of the same submission it depends on (otherwise in
        the given order). A dependency names a job of the same submission, or else the newest
        job of that name already in the queue for the experiment. Ids are returned in the
        given order."""
        given = list(specs)
        by_name: dict[str, int] = {}
        with self._connect() as connection:
            submitted: dict[str, int] = {}
            for spec in dependencies_first(given):
                depends_on = [
                    self._resolve(connection, spec.experiment, name, submitted)
                    for name in spec.depends_on
                ]
                cursor = connection.execute(
                    "INSERT INTO jobs (experiment, name, spec_json, spec_hash, resource_class,"
                    " depends_on, state, allow_dirty, allow_unmerged, tags, submitted_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        spec.experiment,
                        spec.name,
                        spec.model_dump_json(),
                        spec.spec_hash(),
                        build_job(spec).resource_class.value,
                        json.dumps(depends_on),
                        JobState.QUEUED.value,
                        int(allow_dirty),
                        int(allow_unmerged),
                        json.dumps(tags or {}),
                        utc_now().isoformat(),
                    ),
                )
                job_id = int(cursor.lastrowid or 0)
                submitted[spec.name] = job_id
                by_name[spec.name] = job_id
        return [by_name[spec.name] for spec in given]

    @staticmethod
    def _resolve(
        connection: sqlite3.Connection, experiment: str, name: str, submitted: dict[str, int]
    ) -> int:
        if name in submitted:
            return submitted[name]
        row = connection.execute(
            "SELECT id FROM jobs WHERE experiment = ? AND name = ? ORDER BY id DESC LIMIT 1",
            (experiment, name),
        ).fetchone()
        if row is None:
            raise UnknownDependencyError(f"no job {name!r} in experiment {experiment!r}")
        return int(row["id"])

    def get(self, job_id: int) -> JobRecord:
        with self._connect() as connection:
            row = connection.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise KeyError(f"no job {job_id}")
        return JobRecord.from_row(row)

    def jobs(
        self, *, experiment: str | None = None, states: Iterable[JobState] | None = None
    ) -> list[JobRecord]:
        query, values = "SELECT * FROM jobs WHERE 1=1", []
        if experiment is not None:
            query += " AND experiment = ?"
            values.append(experiment)
        if states is not None:
            wanted = [state.value for state in states]
            query += f" AND state IN ({','.join('?' * len(wanted))})"
            values.extend(wanted)
        with self._connect() as connection:
            rows = connection.execute(query + " ORDER BY id", values).fetchall()
        return [JobRecord.from_row(row) for row in rows]

    def update(self, job_id: int, **fields: Any) -> None:
        """Change columns of one job; enums and paths are stored as text."""
        stored = {
            key: (
                value.value
                if isinstance(value, StrEnum)
                else str(value)
                if isinstance(value, Path)
                else value
            )
            for key, value in fields.items()
        }
        assignments = ", ".join(f"{key} = ?" for key in stored)
        with self._connect() as connection:
            connection.execute(
                f"UPDATE jobs SET {assignments} WHERE id = ?", [*stored.values(), job_id]
            )

    def set_paused(self, paused: bool) -> None:
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO meta (key, value) VALUES ('paused', ?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(int(paused)),),
            )

    def paused(self) -> bool:
        with self._connect() as connection:
            row = connection.execute("SELECT value FROM meta WHERE key = 'paused'").fetchone()
        return row is not None and row["value"] == "1"

    def peak_memory_by_name(self) -> dict[str, int]:
        """The highest memory peak measured for each job name, over finished jobs."""
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT name, MAX(peak_memory_bytes) AS peak FROM jobs"
                " WHERE peak_memory_bytes IS NOT NULL GROUP BY name"
            ).fetchall()
        return {row["name"]: int(row["peak"]) for row in rows}
