"""QLoRA through Apple's MLX, and the forgetting check through lm-eval, on the Apple GPU."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from lm_eval import simple_evaluate

from tests.gpu.conftest import EXAMPLES, assistant, user

QUESTIONS_PER_QUIZ = 5

pytestmark = pytest.mark.gpu


def _write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_mlx_qlora_trains_one_step_on_a_4_bit_copy(model_dir: Path, tmp_path: Path) -> None:
    quantized, data, adapters = tmp_path / "q4", tmp_path / "data", tmp_path / "adapters"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mlx_lm",
            "convert",
            "--hf-path",
            str(model_dir),
            "--mlx-path",
            str(quantized),
            "-q",
            "--q-bits",
            "4",
        ],
        check=True,
    )
    data.mkdir()
    rows = [{"messages": user(t) + assistant(label)} for t, label in EXAMPLES]
    _write_jsonl(data / "train.jsonl", rows)
    _write_jsonl(data / "valid.jsonl", rows)

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "mlx_lm",
            "lora",
            "--model",
            str(quantized),
            "--train",
            "--data",
            str(data),
            "--iters",
            "1",
            "--batch-size",
            "2",
            "--val-batches",
            "1",
            "--steps-per-report",
            "1",
            "--adapter-path",
            str(adapters),
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    assert "Trainable parameters" in completed.stdout, completed.stdout
    assert (adapters / "adapters.safetensors").stat().st_size > 0


def test_lm_eval_scores_fixed_quiz_questions_on_the_gpu(model_dir: Path) -> None:
    picked = list(range(QUESTIONS_PER_QUIZ))

    output = simple_evaluate(
        model="hf",
        model_args={"pretrained": str(model_dir), "device": "mps", "dtype": "float32"},
        tasks=["hellaswag", "piqa"],
        samples={"hellaswag": picked, "piqa": picked},
    )

    assert output is not None
    for quiz in ("hellaswag", "piqa"):
        accuracy = output["results"][quiz]["acc,none"]
        assert 0.0 <= accuracy <= 1.0
        assert len(output["samples"][quiz]) == QUESTIONS_PER_QUIZ
