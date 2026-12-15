from pathlib import Path

import pytest
from pydantic import ValidationError

from ftbench.jobs.method import MethodParams
from ftbench.runs import RunFolder
from ftbench.trained_model import ADAPTER_CONFIG, TrainedModel
from ftbench.trainers import mlx_backend
from ftbench.weights import WeightsMethod


def model(tmp_path: Path, weights: WeightsMethod | None, *, on_quantized: bool) -> TrainedModel:
    folder = RunFolder.create(tmp_path, "main", "run")
    return TrainedModel(
        base_dir=tmp_path / "base",
        weights=weights,
        folder=folder,
        quantized=tmp_path / "q4",
        on_quantized=on_quantized,
    )


def test_the_untrained_baselines_check_forgetting_on_the_model_they_answer_with(
    tmp_path: Path,
) -> None:
    original = model(tmp_path / "a", None, on_quantized=False)
    four_bit = model(tmp_path / "b", None, on_quantized=True)

    assert original.forgetting_model == (tmp_path / "a" / "base", None)
    assert four_bit.forgetting_model == (four_bit.folder.full_precision_dir, None)
    assert four_bit.uses_quantized and not original.uses_quantized


def test_qlora_and_add_ons_keep_their_answer_sources(tmp_path: Path) -> None:
    qlora = model(tmp_path / "q", WeightsMethod.QLORA, on_quantized=False)
    lora = model(tmp_path / "l", WeightsMethod.LORA, on_quantized=False)
    (lora.folder.weights_dir / ADAPTER_CONFIG).write_text("{}")

    assert qlora.forgetting_model == (qlora.folder.full_precision_dir, None)
    assert lora.forgetting_model == (tmp_path / "l" / "base", lora.folder.weights_dir)


def test_quantized_is_only_for_untrained_baselines() -> None:
    assert MethodParams(quantized=True).quantized
    with pytest.raises(ValidationError, match="weights: qlora"):
        MethodParams(quantized=True, training={"weights": "lora"})  # type: ignore[arg-type]


def test_dequantize_converts_the_4bit_copy_back_with_mlx(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []
    monkeypatch.setattr(
        "ftbench.trainers.mlx_backend.subprocess.run", lambda args, **_: calls.append(args)
    )

    mlx_backend.dequantize(tmp_path / "q4", tmp_path / "out")

    (args,) = calls
    assert args[2:] == [
        "mlx_lm", "convert", "--hf-path", str(tmp_path / "q4"),
        "--mlx-path", str(tmp_path / "out"), "--dequantize",
    ]  # fmt: skip
