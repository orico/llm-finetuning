"""Load an experiment file and expand it into fully resolved job specs.

An experiment file looks like::

    experiment: main
    defaults:            # merged into every job; a job's own values win
      seed: 0
      params: {epochs: 2}
    jobs:
      - name: lora
        kind: train
        params: {weights: lora}
"""

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from ftbench.config.spec import JobSpec


class ExperimentError(ValueError):
    """The experiment file is inconsistent."""


class ExperimentFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment: str
    defaults: dict[str, Any] = Field(default_factory=dict)
    jobs: list[dict[str, Any]]


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """``base`` with ``override`` on top; nested dictionaries are merged, not replaced."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def expand(raw: dict[str, Any]) -> list[JobSpec]:
    """Validate an experiment and return one spec per job, in file order."""
    experiment = ExperimentFile.model_validate(raw)
    specs = [
        JobSpec.model_validate(
            deep_merge(experiment.defaults, job) | {"experiment": experiment.experiment}
        )
        for job in experiment.jobs
    ]
    names = [spec.name for spec in specs]
    duplicates = sorted({name for name in names if names.count(name) > 1})
    if duplicates:
        raise ExperimentError(f"job names used more than once: {duplicates}")
    for spec in specs:
        unknown = sorted(set(spec.depends_on) - set(names))
        if unknown:
            raise ExperimentError(f"job {spec.name!r} depends on unknown jobs {unknown}")
    return specs


def load_experiment(path: Path) -> list[JobSpec]:
    return expand(yaml.safe_load(path.read_text()))
