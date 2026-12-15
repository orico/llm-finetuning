"""Weights methods: which of the model's weights a training run may change."""

from dataclasses import dataclass
from enum import StrEnum

from peft import IA3Config, LoraConfig, PeftConfig, PromptTuningConfig, PromptTuningInit
from transformers import PreTrainedModel


class WeightsMethod(StrEnum):
    FULL = "full"
    LAST_LAYERS = "last-layers"
    LORA = "lora"
    QLORA = "qlora"
    DORA = "dora"
    IA3 = "ia3"
    PROMPT_TUNING = "prompt-tuning"


DEFAULT_LEARNING_RATE: dict[WeightsMethod, float] = {
    WeightsMethod.FULL: 2e-5,
    WeightsMethod.LAST_LAYERS: 1e-4,
    WeightsMethod.LORA: 2e-4,
    WeightsMethod.QLORA: 2e-4,
    WeightsMethod.DORA: 2e-4,
    WeightsMethod.IA3: 3e-3,
    WeightsMethod.PROMPT_TUNING: 3e-2,
}
"""Commonly used starting rates: small for every weight, larger the fewer weights change
(decision 0007). The experiment does not tune them; suggestion S1 checks three rates."""

LORA_RANK = 16
LORA_ALPHA = 32
LAST_LAYERS = 4
VIRTUAL_TOKENS = 20
PROMPT_TUNING_INIT_TEXT = "Sort this bank customer's message into its intent:"
"""Prompt tuning starts its virtual words from the embedding of this text."""


@dataclass(frozen=True)
class WeightsPlan:
    """How to make a model trainable for one weights method."""

    method: WeightsMethod
    peft_config: PeftConfig | None
    """Add-on weights for PEFT methods; None when the model's own weights change."""
    trainable_last_layers: int | None
    """Only the last N transformer layers change; None means all (or PEFT decides)."""


def plan(method: WeightsMethod, model_dir: str) -> WeightsPlan:
    """The plan for one method. QLoRA trains through MLX, so it has no plan here."""
    lora = {
        "task_type": "CAUSAL_LM",
        "r": LORA_RANK,
        "lora_alpha": LORA_ALPHA,
        "target_modules": "all-linear",
    }
    configs: dict[WeightsMethod, PeftConfig | None] = {
        WeightsMethod.FULL: None,
        WeightsMethod.LAST_LAYERS: None,
        WeightsMethod.LORA: LoraConfig(**lora),  # type: ignore[arg-type]
        WeightsMethod.DORA: LoraConfig(**lora, use_dora=True),  # type: ignore[arg-type]
        WeightsMethod.IA3: IA3Config(
            task_type="CAUSAL_LM",
            target_modules=["k_proj", "v_proj", "down_proj"],
            feedforward_modules=["down_proj"],
        ),
        WeightsMethod.PROMPT_TUNING: PromptTuningConfig(
            task_type="CAUSAL_LM",
            num_virtual_tokens=VIRTUAL_TOKENS,
            prompt_tuning_init=PromptTuningInit.TEXT,
            prompt_tuning_init_text=PROMPT_TUNING_INIT_TEXT,
            tokenizer_name_or_path=model_dir,
        ),
    }
    if method not in configs:
        raise ValueError(f"{method.value} is not trained through Transformers")
    layers = LAST_LAYERS if method is WeightsMethod.LAST_LAYERS else None
    return WeightsPlan(method=method, peft_config=configs[method], trainable_last_layers=layers)


def freeze_all_but_last_layers(model: PreTrainedModel, layers: int) -> None:
    """Freeze every weight, then unfreeze the last ``layers`` transformer layers."""
    model.requires_grad_(False)
    for layer in model.model.layers[-layers:]:
        layer.requires_grad_(True)


def count_parameters(model: PreTrainedModel) -> tuple[int, int]:
    """(trainable, total) number of weights."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
