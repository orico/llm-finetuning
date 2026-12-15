"""Kind name -> Job class."""

from typing import Any

from ftbench.config import JobSpec
from ftbench.jobs.base import Job

_REGISTRY: dict[str, type[Job[Any]]] = {}


class UnknownJobKindError(KeyError):
    """No job class is registered under this kind."""


def register[J: type[Job[Any]]](job_class: J) -> J:
    """Class decorator: make a job kind available by its ``kind`` name."""
    if job_class.kind in _REGISTRY:
        raise ValueError(f"job kind {job_class.kind!r} is registered twice")
    _REGISTRY[job_class.kind] = job_class
    return job_class


def job_kinds() -> list[str]:
    return sorted(_REGISTRY)


def build_job(spec: JobSpec) -> Job[Any]:
    """The job that runs ``spec``; its params are validated here."""
    try:
        job_class = _REGISTRY[spec.kind]
    except KeyError:
        raise UnknownJobKindError(
            f"unknown job kind {spec.kind!r}; known kinds: {job_kinds()}"
        ) from None
    return job_class(spec)
