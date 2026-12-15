"""The one interface for anything the governor runs.

Every job kind (training run, baseline run, teacher labelling, data fetch, ...)
is a ``Job`` subclass registered under a kind name. The governor, the command
line and ``reproduce`` only ever see ``Job``.
"""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import ClassVar

from pydantic import BaseModel, ConfigDict

from ftbench.config import JobSpec
from ftbench.runs import RunFolder
from ftbench.settings import Settings
from ftbench.tracking.base import Tracker


class ResourceClass(StrEnum):
    """What a job mostly uses; the governor limits how many of each run at once."""

    GPU = "gpu"
    CPU = "cpu"


class JobParams(BaseModel):
    """Base of every job kind's settings: unknown keys are an error."""

    model_config = ConfigDict(frozen=True, extra="forbid")


@dataclass(frozen=True)
class JobContext:
    """What a job gets while it runs."""

    folder: RunFolder
    tracker: Tracker
    settings: Settings
    inputs: Mapping[str, RunFolder] = field(default_factory=dict)
    """Run folders of the jobs this one depends on, by job name, as recorded at preparation."""


class Job[P: JobParams](ABC):
    """One unit of work with a spec, a resource class and dependencies."""

    kind: ClassVar[str]
    default_resource_class: ClassVar[ResourceClass]
    params_model: ClassVar[type[JobParams]]

    def __init__(self, spec: JobSpec) -> None:
        self.spec = spec
        self.params: P = self.params_model.model_validate(spec.params)  # type: ignore[assignment]

    @property
    def resource_class(self) -> ResourceClass:
        """What the job mostly uses; a kind may let its params choose."""
        return self.default_resource_class

    @property
    def depends_on(self) -> tuple[str, ...]:
        return self.spec.depends_on

    @abstractmethod
    def execute(self, context: JobContext) -> None:
        """Do the work, writing results into ``context.folder`` and reporting to the tracker."""
