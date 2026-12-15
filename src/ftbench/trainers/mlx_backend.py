"""QLoRA through Apple's MLX: LoRA add-ons trained on a 4-bit copy of the model.

PEFT's own 4-bit path needs NVIDIA-only code, so QLoRA runs here. Training uses
the same settings as the TRL backend (decision 0007). MLX cannot resume an
optimizer mid-run, so a stopped QLoRA training restarts from the beginning (it
takes minutes); every checkpoint is kept while the run may resume.
"""

import json
import math
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from ftbench import stopping
from ftbench.models import QUANT_BITS
from ftbench.tracking import Tracker
from ftbench.trainers.trl_backend import WARMUP_SHARE, TrainResult, TrainSettings, steps_per_epoch
from ftbench.weights import LORA_ALPHA, LORA_RANK

ADAPTER_FILE = "adapters.safetensors"
ADAPTER_CONFIG = "adapter_config.json"


def _convert(source: Path, target: Path, *options: str) -> None:
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mlx_lm",
            "convert",
            "--hf-path",
            str(source),
            "--mlx-path",
            str(target),
            *options,
        ],
        check=True,
    )


def quantize(model_dir: Path, target: Path) -> None:
    """A 4-bit copy of the pinned model, made with `mlx_lm convert -q`."""
    _convert(model_dir, target, "-q", "--q-bits", str(QUANT_BITS))


def dequantize(quantized_dir: Path, target: Path) -> None:
    """The 4-bit copy written back at full precision (its rounding kept), for Transformers and
    lm-eval, which cannot read MLX's 4-bit files."""
    _convert(quantized_dir, target, "--dequantize")


def write_chats(path: Path, chats: list[list[dict[str, str]]]) -> None:
    path.write_text("".join(json.dumps({"messages": chat}) + "\n" for chat in chats))


def _schedule(learning_rate: float, total: int) -> Any:
    import mlx.optimizers as optim

    warmup = math.ceil(total * WARMUP_SHARE)
    return optim.join_schedules(
        [
            optim.linear_schedule(0.0, learning_rate, warmup),
            optim.linear_schedule(learning_rate, 0.0, total - warmup),
        ],
        [warmup],
    )


def train_qlora(
    quantized_dir: Path,
    full_parameters: int,
    data_dir: Path,
    examples: int,
    settings: TrainSettings,
    *,
    checkpoints: Path,
    weights_dir: Path,
    tracker: Tracker,
) -> TrainResult:
    """Train LoRA add-ons on every layer of the 4-bit model; the copy with the lowest loss
    on the check messages (``data_dir/valid.jsonl``) is saved to ``weights_dir``.
    ``full_parameters`` is the unquantized model's weight count: MLX packs 8 four-bit
    weights into each stored number, so counting its arrays would understate the model."""
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.tuner.callbacks import TrainingCallback
    from mlx_lm.tuner.datasets import CacheDataset, load_local_dataset
    from mlx_lm.tuner.trainer import TrainingArgs, train
    from mlx_lm.tuner.utils import linear_to_lora_layers

    mx.random.seed(settings.seed)
    loaded: Any = load(str(quantized_dir))
    model, tokenizer = loaded[0], loaded[1]
    model.freeze()
    lora = {"rank": LORA_RANK, "scale": LORA_ALPHA / LORA_RANK, "dropout": 0.0}
    linear_to_lora_layers(model, len(model.layers), lora)
    flat: Any = tree_flatten
    trainable = sum(v.size for _, v in flat(model.trainable_parameters()))
    config = SimpleNamespace(
        mask_prompt=True,
        chat_feature="messages",
        prompt_feature="prompt",
        completion_feature="completion",
        text_feature="text",
    )
    train_set, valid_set, _ = load_local_dataset(data_dir, tokenizer, config)
    # Updates are counted as in TRL; MLX counts passes, `gradient_accumulation` per update.
    accumulate = settings.gradient_accumulation
    per_epoch = steps_per_epoch(examples, settings.batch_size * accumulate)
    total_updates = math.ceil(per_epoch * settings.epochs)
    total_steps = total_updates * accumulate
    every = max(1, per_epoch // settings.evaluations_per_epoch) * accumulate
    checkpoints.mkdir(parents=True, exist_ok=True)
    adapter_config = {
        "fine_tune_type": "lora",
        "num_layers": len(model.layers),
        "lora_parameters": lora,
    }
    (checkpoints / ADAPTER_CONFIG).write_text(json.dumps(adapter_config))
    check_messages = len(valid_set)

    def checkpoint_after(step: int) -> Path | None:
        """The checkpoint MLX saves after ``step``: numbered every ``every`` steps, and the
        plain adapter file after the last step."""
        if step % every == 0:
            return checkpoints / f"{step:07d}_{ADAPTER_FILE}"
        if step == total_steps:
            return checkpoints / ADAPTER_FILE
        return None

    class Report(TrainingCallback):
        best: tuple[float, Path] | None = None

        def on_train_loss_report(self, info: dict[str, Any]) -> None:
            tracker.log_metrics(
                {"loss": float(info["train_loss"]), "learning_rate": float(info["learning_rate"])},
                step=info["iteration"],
            )
            stopping.raise_if_stop_requested()

        def on_val_loss_report(self, info: dict[str, Any]) -> None:
            # MLX measures the check loss one step before it saves the matching checkpoint.
            loss, step = float(info["val_loss"]), int(info["iteration"]) + 1
            tracker.log_metrics({"eval_loss": loss}, step=step)
            checkpoint = checkpoint_after(step)
            if checkpoint is not None and (self.best is None or loss < self.best[0]):
                self.best = (loss, checkpoint)

    report = Report()
    train(
        model,
        optim.Adam(learning_rate=_schedule(settings.learning_rate, total_updates)),
        CacheDataset(train_set),
        CacheDataset(valid_set),
        args=TrainingArgs(
            batch_size=settings.batch_size,
            iters=total_steps,
            grad_accumulation_steps=accumulate,
            val_batches=math.ceil(check_messages / settings.batch_size),
            steps_per_report=10,
            steps_per_eval=every,
            steps_per_save=every,
            max_seq_length=settings.max_length,
            adapter_file=str(checkpoints / ADAPTER_FILE),
        ),
        training_callback=report,
    )
    if report.best is None:
        raise RuntimeError("QLoRA training reported no check loss")
    best_loss, best_file = report.best
    weights_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_file, weights_dir / ADAPTER_FILE)
    shutil.copy2(checkpoints / ADAPTER_CONFIG, weights_dir / ADAPTER_CONFIG)
    return TrainResult(
        trainable_parameters=int(trainable),
        total_parameters=full_parameters,
        steps=total_updates,
        best_checkpoint=str(best_file),
        best_check_loss=best_loss,
    )


def fuse_dequantized(quantized_dir: Path, adapter_dir: Path, target: Path) -> None:
    """The add-ons merged into a full-precision copy that Transformers (and lm-eval) can load."""
    subprocess.run(
        [
            sys.executable,
            "-m",
            "mlx_lm",
            "fuse",
            "--model",
            str(quantized_dir),
            "--adapter-path",
            str(adapter_dir),
            "--save-path",
            str(target),
            "--dequantize",
        ],
        check=True,
    )
