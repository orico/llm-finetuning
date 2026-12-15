"""One training step of every TRL + PEFT path the experiment uses, on the Apple GPU.

These answer "does this library path work on this Mac at all?" before anything
is built on it. Each test loads a fresh copy of the pinned model.
"""

from pathlib import Path
from typing import Any

import pytest
from datasets import Dataset
from peft import IA3Config, LoraConfig, PeftConfig, PromptTuningConfig
from transformers import PreTrainedModel, PreTrainedTokenizerBase
from trl import (
    DPOConfig,
    DPOTrainer,
    GRPOConfig,
    GRPOTrainer,
    KTOConfig,
    KTOTrainer,
    SFTConfig,
    SFTTrainer,
)
from trl.experimental.orpo import ORPOConfig, ORPOTrainer

from tests.gpu.conftest import (
    EXAMPLES,
    WRONG,
    assert_trained_one_step,
    assistant,
    common_args,
    user,
)

LORA = LoraConfig(task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules="all-linear")

SUPERVISED_WEIGHTS: dict[str, PeftConfig | None] = {
    "full": None,
    "lora": LORA,
    "dora": LoraConfig(
        task_type="CAUSAL_LM", r=8, lora_alpha=16, target_modules="all-linear", use_dora=True
    ),
    "ia3": IA3Config(
        task_type="CAUSAL_LM",
        target_modules=["k_proj", "v_proj", "down_proj"],
        feedforward_modules=["down_proj"],
    ),
    "prompt-tuning": PromptTuningConfig(task_type="CAUSAL_LM", num_virtual_tokens=20),
}

pytestmark = pytest.mark.gpu


def _conversations() -> Dataset:
    return Dataset.from_list([{"messages": user(t) + assistant(label)} for t, label in EXAMPLES])


def _pairs() -> Dataset:
    return Dataset.from_list(
        [
            {"prompt": user(t), "chosen": assistant(label), "rejected": assistant(WRONG)}
            for t, label in EXAMPLES
        ]
    )


@pytest.mark.parametrize("weights", sorted(SUPERVISED_WEIGHTS))
def test_supervised(
    weights: str, model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, tmp_path: Path
) -> None:
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(**common_args(tmp_path)),
        train_dataset=_conversations(),
        processing_class=tokenizer,
        peft_config=SUPERVISED_WEIGHTS[weights],
    )
    trainer.train()
    assert_trained_one_step(trainer)


def test_dpo_with_lora(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, tmp_path: Path
) -> None:
    trainer = DPOTrainer(
        model=model,
        args=DPOConfig(**common_args(tmp_path)),
        train_dataset=_pairs(),
        processing_class=tokenizer,
        peft_config=LORA,
    )
    trainer.train()
    assert_trained_one_step(trainer)


def test_orpo_with_lora(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, tmp_path: Path
) -> None:
    trainer = ORPOTrainer(
        model=model,
        args=ORPOConfig(**common_args(tmp_path)),
        train_dataset=_pairs(),
        processing_class=tokenizer,
        peft_config=LORA,
    )
    trainer.train()
    assert_trained_one_step(trainer)


def test_kto_with_lora(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, tmp_path: Path
) -> None:
    marked = [
        {"prompt": user(t), "completion": assistant(answer), "label": answer == label}
        for t, label in EXAMPLES
        for answer in (label, WRONG)
    ]
    trainer = KTOTrainer(
        model=model,
        args=KTOConfig(**common_args(tmp_path)),
        train_dataset=Dataset.from_list(marked),
        processing_class=tokenizer,
        peft_config=LORA,
    )
    trainer.train()
    assert_trained_one_step(trainer)


def test_grpo_with_lora(
    model: PreTrainedModel, tokenizer: PreTrainedTokenizerBase, tmp_path: Path
) -> None:
    labels = {user(t)[0]["content"]: label for t, label in EXAMPLES}

    def right_intent(prompts: list[Any], completions: list[Any], **_: Any) -> list[float]:
        return [
            float(labels[p[-1]["content"]] in c[0]["content"])
            for p, c in zip(prompts, completions, strict=True)
        ]

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=right_intent,
        args=GRPOConfig(**common_args(tmp_path), num_generations=2, max_completion_length=8),
        train_dataset=Dataset.from_list([{"prompt": user(t)} for t, _ in EXAMPLES]),
        processing_class=tokenizer,
        peft_config=LORA,
    )
    trainer.train()
    assert_trained_one_step(trainer)
