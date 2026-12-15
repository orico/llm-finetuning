"""Jobs: the one interface for anything the governor runs. Importing this registers every kind."""

from ftbench.jobs import data_fetch, method, plumbing_check, quantize, teacher_labels
from ftbench.jobs.base import Job, JobContext, JobParams, ResourceClass
from ftbench.jobs.registry import UnknownJobKindError, build_job, job_kinds, register

__all__ = [
    "Job",
    "JobContext",
    "JobParams",
    "ResourceClass",
    "UnknownJobKindError",
    "build_job",
    "data_fetch",
    "job_kinds",
    "method",
    "plumbing_check",
    "quantize",
    "register",
    "teacher_labels",
]
