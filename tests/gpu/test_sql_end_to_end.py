"""The text-to-SQL task end to end on a few questions: training, answers, the teacher, and
the two methods that start from LoRA (DPO, GRPO)."""

from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from ftbench.config import JobSpec
from ftbench.runner import CodePolicy, run_job
from ftbench.runs import RunFolder, atomic
from ftbench.settings import get_settings

pytestmark = pytest.mark.gpu
QUICK = {"task": "sql", "list_labels": False, "test_limit": 8, "forgetting_questions": 4}


def run(
    name: str, kind: str = "method", depends_on: tuple[str, ...] = (), **params: Any
) -> RunFolder:
    spec = JobSpec(experiment="sql", name=name, kind=kind, depends_on=depends_on, params=params)
    return run_job(spec, get_settings(), CodePolicy(allow_dirty=True, allow_unmerged=True))


def training(**values: Any) -> dict[str, Any]:
    return {"weights": "lora", "epochs": 1, "train_limit": 16, **values}


def test_sql_methods_train_write_queries_and_record(bench_home: Path) -> None:
    lora = run("lora", **QUICK, training=training())
    full = run("full", **QUICK, training=training(weights="full"))
    teacher = run("teacher", kind="teacher-labels", task="sql", train_limit=8)
    dpo = run(
        "dpo",
        depends_on=("lora",),
        **QUICK,
        training=training(signal="dpo", start_from="lora", spare_messages=16),
    )
    grpo = run(
        "grpo",
        depends_on=("lora",),
        **QUICK,
        training=training(signal="grpo", start_from="lora", spare_messages=4),
    )

    for name, folder in {"lora": lora, "full": full, "dpo": dpo, "grpo": grpo}.items():
        result = atomic.read_json(folder.result_file)
        assert result["training"]["steps"] > 0, name
        assert result["scores"].get("macro_f1") is None, "no label list, so no macro scores"
        answers = pd.read_parquet(folder.predictions_file)
        assert len(answers) == 8, name
        assert answers["label"].str.upper().str.startswith("SELECT").all(), name
    labels = pd.read_parquet(teacher.path / "teacher_labels.parquet")
    assert len(labels) == 8
    assert labels["parsed_label"].notna().any(), "the teacher writes readable queries"
