"""Shared pieces of the GPU checks: the pinned model, a tiny labelled set, trainer settings."""

import math
import os
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
)

from ftbench.models import get_model, local_files
from ftbench.settings import get_settings

MODEL = get_model("gemma270m")

EXAMPLES = [
    ("I lost my card yesterday", "lost_or_stolen_card"),
    ("Where is the new card you sent?", "card_arrival"),
    ("My top-up has not shown up", "top_up_failed"),
    ("How do I change my PIN?", "change_pin"),
]
"""Four made-up bank messages and intents: enough for one training step."""

WRONG = "exchange_rate"
"""A wrong intent, for methods that learn from right-versus-wrong answers."""


@pytest.fixture(scope="session")
def model_dir() -> Path:
    settings = get_settings()
    if settings.hf_token is not None:
        os.environ["HF_TOKEN"] = settings.hf_token.get_secret_value()
    return local_files(MODEL, settings)


@pytest.fixture
def model(model_dir: Path) -> PreTrainedModel:
    assert torch.backends.mps.is_available(), "these checks need the Apple GPU"
    loaded: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager"
    )
    return loaded


@pytest.fixture
def tokenizer(model_dir: Path) -> PreTrainedTokenizerBase:
    loaded: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(model_dir)
    return loaded


def user(text: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": f"Bank message: {text}\nIntent:"}]


def assistant(label: str) -> list[dict[str, str]]:
    return [{"role": "assistant", "content": label}]


def common_args(output_dir: Path) -> dict[str, Any]:
    """Trainer settings shared by every check: one step, nothing saved, no reporting."""
    return {
        "output_dir": str(output_dir),
        "max_steps": 1,
        "per_device_train_batch_size": 2,
        "logging_steps": 1,
        "save_strategy": "no",
        "report_to": "none",
        "seed": 0,
        "dataloader_pin_memory": False,  # not supported on the Apple GPU
    }


def assert_trained_one_step(trainer: Trainer) -> None:
    """The trainer ran on the Apple GPU and logged a finite loss."""
    assert trainer.args.device.type == "mps", trainer.args.device
    log_history = trainer.state.log_history
    losses = [entry["loss"] for entry in log_history if "loss" in entry]
    assert losses, f"no training loss logged: {log_history}"
    assert all(math.isfinite(loss) for loss in losses), losses


def main_checkout() -> Path:
    """The main checkout (first in `git worktree list`), whose data/ was fetched."""
    import subprocess

    listing = subprocess.run(
        ["git", "worktree", "list", "--porcelain"], capture_output=True, text=True, check=True
    ).stdout
    return Path(listing.splitlines()[0].removeprefix("worktree "))


@pytest.fixture
def bench_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A temporary home that reads the main checkout's downloads and splits; anything a
    test builds (such as the 4-bit model copy) stays in the temporary folder."""
    (tmp_path / "data").mkdir()
    for part in ("raw", "splits"):
        (tmp_path / "data" / part).symlink_to(main_checkout() / "data" / part)
    monkeypatch.setenv("FTBENCH_HOME", str(tmp_path))
    monkeypatch.setenv("FTBENCH_MLFLOW_PORT", "9")
    monkeypatch.setenv("FTBENCH_MLFLOW_REQUEST_TIMEOUT_S", "0.5")
    get_settings.cache_clear()
    return tmp_path
