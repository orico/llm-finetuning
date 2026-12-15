"""Every training signal end to end on a few messages, including the jobs they depend on."""

from pathlib import Path
from typing import Any

import pytest

from ftbench.config import JobSpec
from ftbench.runner import CodePolicy, run_job
from ftbench.runs import RunFolder, atomic
from ftbench.settings import get_settings

pytestmark = pytest.mark.gpu
QUICK = {"list_labels": False, "test_limit": 8, "forgetting_questions": 4}


def run(
    name: str, kind: str = "method", depends_on: tuple[str, ...] = (), **params: Any
) -> RunFolder:
    spec = JobSpec(experiment="check", name=name, kind=kind, depends_on=depends_on, params=params)
    return run_job(spec, get_settings(), CodePolicy(allow_dirty=True, allow_unmerged=True))


def training(**values: Any) -> dict[str, Any]:
    return {"weights": "lora", "epochs": 1, "train_limit": 16, **values}


def test_every_signal_trains_answers_and_records(bench_home: Path) -> None:
    run("lora", **QUICK, training=training())
    teacher = run("teacher", kind="teacher-labels", train_limit=16)
    assert (teacher.path / "teacher_labels.parquet").exists()

    results = {
        "distillation": run(
            "distillation",
            depends_on=("teacher",),
            **QUICK,
            training=training(signal="distillation", labels_from="teacher"),
        ),
        "continued-pretraining": run(
            "cpt", **QUICK, training=training(signal="continued-pretraining", spare_messages=32)
        ),
        "orpo": run("orpo", **QUICK, training=training(signal="orpo")),
        "kto": run("kto", **QUICK, training=training(signal="kto")),
        "dpo": run(
            "dpo",
            depends_on=("lora",),
            **QUICK,
            training=training(signal="dpo", start_from="lora", spare_messages=32),
        ),
        "grpo": run(
            "grpo",
            depends_on=("lora",),
            **QUICK,
            training=training(signal="grpo", start_from="lora", spare_messages=8),
        ),
    }

    for name, folder in results.items():
        result = atomic.read_json(folder.result_file)
        assert result["training"]["steps"] > 0, name
        assert 0.0 <= result["scores"]["accuracy"] <= 1.0, name
    assert (results["dpo"].path / "start_model_mistakes.parquet").exists()
    assert (results["dpo"].weights_dir / "config.json").exists(), "DPO saves a merged full copy"
