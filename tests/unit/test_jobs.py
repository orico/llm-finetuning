import pytest
from pydantic import ValidationError

from ftbench.config import JobSpec
from ftbench.jobs import ResourceClass, UnknownJobKindError, build_job, job_kinds


def _spec(kind: str, **params: object) -> JobSpec:
    return JobSpec(experiment="test", name="job", kind=kind, params=params)


def test_registered_kind_is_built_with_validated_params() -> None:
    job = build_job(_spec("plumbing-check", steps=5))

    assert "plumbing-check" in job_kinds()
    assert job.resource_class is ResourceClass.CPU
    assert job.params.steps == 5  # type: ignore[attr-defined]


def test_unknown_kind_and_unknown_params_are_refused() -> None:
    with pytest.raises(UnknownJobKindError, match="known kinds"):
        build_job(_spec("no-such-kind"))
    with pytest.raises(ValidationError):
        build_job(_spec("plumbing-check", stpes=5))
