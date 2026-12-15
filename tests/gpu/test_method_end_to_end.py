"""A method run end to end on 20 test messages: answers, scores, forgetting check, result."""

from pathlib import Path

import pandas as pd
import pytest

from ftbench.config import JobSpec
from ftbench.runner import CodePolicy, run_job
from ftbench.runs import atomic
from ftbench.settings import get_settings

pytestmark = pytest.mark.gpu


def test_zero_shot_run_writes_predictions_scores_and_forgetting(bench_home: Path) -> None:
    spec = JobSpec(
        experiment="check",
        name="zero-shot",
        kind="method",
        params={"shots": 0, "list_labels": True, "test_limit": 20, "forgetting_questions": 10},
    )

    folder = run_job(spec, get_settings(), CodePolicy(allow_dirty=True, allow_unmerged=True))

    predictions = pd.read_parquet(folder.path / "predictions.parquet")
    result = atomic.read_json(folder.result_file)
    assert len(predictions) == 20
    assert set(predictions.columns) >= {"answer", "parsed_label", "parse_reason", "correct"}
    assert 0.0 <= result["scores"]["accuracy"] <= 1.0
    assert set(result["forgetting"]) == {"hellaswag", "piqa"}
    assert set(result["seconds"]) == {"answer", "forgetting"}


@pytest.mark.parametrize("weights", ["lora", "full", "prompt-tuning", "ia3", "dora", "last-layers"])
def test_trained_run_saves_weights_and_answers_with_them(bench_home: Path, weights: str) -> None:
    spec = JobSpec(
        experiment="check",
        name=weights,
        kind="method",
        params={
            "list_labels": False,
            "test_limit": 20,
            "forgetting_questions": 10,
            "training": {"weights": weights, "epochs": 1, "train_limit": 40},
        },
    )

    folder = run_job(spec, get_settings(), CodePolicy(allow_dirty=True, allow_unmerged=True))

    result = atomic.read_json(folder.result_file)
    training = result["training"]
    assert set(result["seconds"]) == {"train", "answer", "forgetting"}
    assert training["steps"] == 5
    assert 0 < training["trainable_share"] <= 1
    assert training["best_checkpoint"] is not None
    assert any(folder.weights_dir.iterdir())
    assert not any(folder.checkpoints_dir.iterdir()), "a finished run's checkpoints are deleted"
    assert atomic.read_jsonl(folder.removals_file)[0]["bytes"] > 0, "and the deletion recorded"


def test_qlora_run_trains_on_a_4_bit_copy_and_answers_through_mlx(bench_home: Path) -> None:
    settings = get_settings()
    policy = CodePolicy(allow_dirty=True, allow_unmerged=True)
    run_job(JobSpec(experiment="check", name="quantize", kind="quantize"), settings, policy)
    spec = JobSpec(
        experiment="check",
        name="qlora",
        kind="method",
        params={
            "list_labels": False,
            "test_limit": 20,
            "forgetting_questions": 10,
            "training": {"weights": "qlora", "epochs": 1, "train_limit": 40},
        },
    )

    folder = run_job(spec, settings, policy)

    result = atomic.read_json(folder.result_file)
    assert 0 < result["training"]["trainable_share"] < 0.05
    assert (folder.weights_dir / "adapters.safetensors").exists()
    assert (folder.path / "fused" / "config.json").exists()
    assert not any(folder.checkpoints_dir.iterdir()), "a finished run's checkpoints are deleted"


def test_zero_shot_on_the_4_bit_copy_answers_through_mlx_and_checks_a_full_copy(
    bench_home: Path,
) -> None:
    settings = get_settings()
    policy = CodePolicy(allow_dirty=True, allow_unmerged=True)
    run_job(JobSpec(experiment="check", name="quantize", kind="quantize"), settings, policy)
    spec = JobSpec(
        experiment="check",
        name="zero-shot-4bit",
        kind="method",
        params={
            "list_labels": True,
            "quantized": True,
            "test_limit": 20,
            "forgetting_questions": 10,
        },
    )

    folder = run_job(spec, settings, policy)

    result = atomic.read_json(folder.result_file)
    assert len(pd.read_parquet(folder.predictions_file)) == 20
    assert (folder.full_precision_dir / "config.json").exists()
    assert set(result["seconds"]) == {"dequantize", "answer", "forgetting"}
    assert set(result["forgetting"]) == {"hellaswag", "piqa"}
