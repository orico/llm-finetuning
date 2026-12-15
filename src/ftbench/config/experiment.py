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

Another experiment can reuse those jobs and change only what differs::

    experiment: sql
    jobs_from: main.yaml          # the jobs (and defaults) of that file, same folder
    defaults_by_kind:             # merged into every job of that kind, after defaults
      method: {params: {task: sql}}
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
    jobs_from: str | None = None
    """Another experiment file (same folder) whose jobs and defaults this one starts from."""
    defaults: dict[str, Any] = Field(default_factory=dict)
    defaults_by_kind: dict[str, dict[str, Any]] = Field(default_factory=dict)
    """Per job kind, merged after ``defaults``: settings only some kinds of job accept."""
    jobs: list[dict[str, Any]] = Field(default_factory=list)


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
    specs = []
    for job in experiment.jobs:
        kind = str(job.get("kind", experiment.defaults.get("kind", "")))
        defaults = deep_merge(experiment.defaults, experiment.defaults_by_kind.get(kind, {}))
        specs.append(
            JobSpec.model_validate(
                deep_merge(defaults, job) | {"experiment": experiment.experiment}
            )
        )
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
    return expand(_with_jobs_from(yaml.safe_load(path.read_text()), path.parent))


def _with_jobs_from(raw: dict[str, Any], folder: Path) -> dict[str, Any]:
    """Fold the file named in ``jobs_from`` in: its jobs first, then this file's own; its
    defaults under this file's. Only one level deep, so files cannot loop."""
    source = raw.pop("jobs_from", None)
    if source is None:
        return raw
    base = yaml.safe_load((folder / source).read_text())
    if "jobs_from" in base:
        raise ExperimentError(f"{source} itself uses jobs_from; only one level is allowed")
    return raw | {
        "defaults": deep_merge(base.get("defaults", {}), raw.get("defaults", {})),
        "defaults_by_kind": base.get("defaults_by_kind", {}) | raw.get("defaults_by_kind", {}),
        "jobs": base["jobs"] + raw.get("jobs", []),
    }
