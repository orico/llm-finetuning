"""A job's fully resolved settings, and its content hash."""

import hashlib
import json
import re
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

NAME_PATTERN = re.compile(r"^[a-z0-9][a-z0-9-]*$")


class JobSpec(BaseModel):
    """Everything needed to run one job, defaults filled in. Saved as ``spec.yaml``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment: str = Field(description="Experiment the job belongs to; its runs/ subfolder.")
    name: str = Field(description="Short job name, unique in the experiment.")
    kind: str = Field(description="Job kind: which registered Job class runs it.")
    seed: int = Field(default=0, description="Random seed.")
    depends_on: tuple[str, ...] = Field(
        default=(), description="Names of jobs in the same experiment that must finish first."
    )
    params: dict[str, Any] = Field(default_factory=dict, description="Settings of the job kind.")

    @field_validator("experiment", "name")
    @classmethod
    def _is_slug(cls, value: str) -> str:
        if not NAME_PATTERN.match(value):
            raise ValueError(f"{value!r} must be lower-case letters, digits and dashes")
        return value

    def spec_hash(self) -> str:
        """SHA-256 of the canonical JSON form: equal settings give an equal hash."""
        canonical = json.dumps(self.model_dump(mode="json"), sort_keys=True)
        return hashlib.sha256(canonical.encode()).hexdigest()
