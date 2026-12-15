from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from ftbench.config import ExperimentError, JobSpec, expand, load_experiment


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


def test_an_experiment_can_reuse_another_files_jobs_with_defaults_per_kind(
    tmp_path: Path,
) -> None:
    (tmp_path / "base.yaml").write_text(
        yaml.safe_dump(
            {
                "experiment": "base",
                "defaults": {"seed": 0, "kind": "method"},
                "jobs": [
                    {"name": "lora", "params": {"list_labels": False}},
                    {"name": "quantize", "kind": "quantize"},
                ],
            }
        )
    )
    (tmp_path / "other.yaml").write_text(
        yaml.safe_dump(
            {
                "experiment": "other",
                "jobs_from": "base.yaml",
                "defaults_by_kind": {"method": {"params": {"task": "sql"}}},
            }
        )
    )

    lora, quantize = load_experiment(tmp_path / "other.yaml")

    assert (lora.experiment, lora.seed, lora.params) == (
        "other",
        0,
        {"list_labels": False, "task": "sql"},
    )
    assert quantize.params == {}, "settings for one kind of job do not reach the others"


def test_jobs_from_is_only_one_level_deep(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text(yaml.safe_dump({"experiment": "a", "jobs_from": "b.yaml"}))
    (tmp_path / "c.yaml").write_text(yaml.safe_dump({"experiment": "c", "jobs_from": "a.yaml"}))

    with pytest.raises(ExperimentError, match="one level"):
        load_experiment(tmp_path / "c.yaml")


def test_the_sql_experiment_has_the_main_jobs_on_the_sql_task() -> None:
    root = Path(__file__).resolve().parents[2] / "configs" / "experiments"
    main, sql = load_experiment(root / "main.yaml"), load_experiment(root / "sql.yaml")

    assert [s.name for s in sql] == [s.name for s in main]
    assert {s.params.get("task") for s in sql if s.kind in {"method", "teacher-labels"}} == {"sql"}
