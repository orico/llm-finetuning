import pytest
from pydantic import ValidationError

from ftbench.config import ExperimentError, JobSpec, expand


def _experiment(
    *jobs: dict[str, object], defaults: dict[str, object] | None = None
) -> dict[str, object]:
    return {"experiment": "main", "defaults": defaults or {}, "jobs": list(jobs)}


def test_defaults_are_merged_into_each_job_and_the_job_wins() -> None:
    raw = _experiment(
        {"name": "lora", "kind": "train", "params": {"weights": "lora", "epochs": 3}},
        defaults={"seed": 7, "params": {"epochs": 2, "lr": 0.1}},
    )

    (spec,) = expand(raw)

    assert spec.experiment == "main"
    assert spec.seed == 7
    assert spec.params == {"epochs": 3, "lr": 0.1, "weights": "lora"}


def test_equal_settings_give_equal_hashes_and_any_change_alters_it() -> None:
    first = JobSpec(experiment="main", name="a", kind="k", params={"x": 1, "y": 2})
    same = JobSpec(experiment="main", name="a", kind="k", params={"y": 2, "x": 1})
    changed = JobSpec(experiment="main", name="a", kind="k", params={"x": 1, "y": 3})

    assert first.spec_hash() == same.spec_hash()
    assert first.spec_hash() != changed.spec_hash()


@pytest.mark.parametrize(
    ("jobs", "message"),
    [
        (({"name": "a", "kind": "k"}, {"name": "a", "kind": "k"}), "more than once"),
        (({"name": "a", "kind": "k", "depends_on": ["b"]},), "unknown jobs"),
    ],
)
def test_inconsistent_experiments_are_refused(
    jobs: tuple[dict[str, object], ...], message: str
) -> None:
    with pytest.raises(ExperimentError, match=message):
        expand(_experiment(*jobs))


def test_names_must_be_simple_and_unknown_fields_are_refused() -> None:
    with pytest.raises(ValidationError):
        JobSpec(experiment="main", name="Has Spaces", kind="k")
    with pytest.raises(ValidationError):
        expand(_experiment({"name": "a", "kind": "k", "typo_field": 1}))
