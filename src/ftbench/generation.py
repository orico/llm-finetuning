"""Produce answers to chats from a model: the pinned base model, optionally with trained weights."""

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

from ftbench.tasks import Messages

DEVICE = "mps"


class Generator(Protocol):
    def answer(
        self, chats: Sequence[Messages], progress: Callable[[int], None] | None = None
    ) -> list[str]:
        """One answer per chat, in order; ``progress`` gets the number answered so far."""
        ...


def load_model(model_dir: Path, adapter_dir: Path | None) -> PreTrainedModel:
    """The base model, or a fully trained copy, with optional add-on weights, on the Apple GPU."""
    model: PreTrainedModel = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.float32, attn_implementation="eager"
    )
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter_dir)  # type: ignore[assignment]
    model.to(DEVICE)  # type: ignore[arg-type]
    model.eval()  # type: ignore[no-untyped-call]
    return model


class HfGenerator:
    """Greedy answers through Transformers, in batches of similar-length chats."""

    def __init__(
        self,
        model_dir: Path,
        tokenizer_dir: Path,
        *,
        adapter_dir: Path | None = None,
        batch_size: int,
        max_new_tokens: int,
    ) -> None:
        self.model = load_model(model_dir, adapter_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, padding_side="left")
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens

    def answer(
        self, chats: Sequence[Messages], progress: Callable[[int], None] | None = None
    ) -> list[str]:
        texts = [
            self.tokenizer.apply_chat_template(chat, add_generation_prompt=True, tokenize=False)
            for chat in chats
        ]
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        answers: dict[int, str] = {}
        for start in range(0, len(order), self.batch_size):
            batch = order[start : start + self.batch_size]
            inputs = self.tokenizer(
                [texts[i] for i in batch],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(DEVICE)
            with torch.inference_mode():
                output = self.model.generate(  # type: ignore[operator]
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
            new_tokens = output[:, inputs["input_ids"].shape[1] :]
            for i, text in zip(
                batch,
                self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True),
                strict=True,
            ):
                answers[i] = text
            if progress is not None:
                progress(len(answers))
        return [answers[i] for i in range(len(texts))]


class MlxGenerator:
    """Greedy answers through Apple's MLX: the 4-bit model, with QLoRA add-ons if given."""

    def __init__(
        self,
        quantized_dir: Path,
        adapter_dir: Path | None,
        *,
        batch_size: int,
        max_new_tokens: int,
    ) -> None:
        from mlx_lm import load

        loaded: Any = load(
            str(quantized_dir), adapter_path=str(adapter_dir) if adapter_dir else None
        )
        self.model, self.tokenizer = loaded[0], loaded[1]
        self.batch_size = batch_size
        self.max_new_tokens = max_new_tokens

    def answer(
        self, chats: Sequence[Messages], progress: Callable[[int], None] | None = None
    ) -> list[str]:
        from mlx_lm import batch_generate

        prompts = [
            self.tokenizer.apply_chat_template(chat, add_generation_prompt=True) for chat in chats
        ]
        answers: list[str] = []
        for start in range(0, len(prompts), self.batch_size):
            response = batch_generate(
                self.model,
                self.tokenizer,
                prompts[start : start + self.batch_size],
                max_tokens=self.max_new_tokens,
            )
            answers.extend(response.texts)
            if progress is not None:
                progress(len(answers))
        return answers


class OllamaGenerator:
    """Greedy answers from a model served by Ollama (the local model runner), one at a time."""

    def __init__(self, model: str, *, max_new_tokens: int, seed: int, timeout_s: float) -> None:
        self.model = model
        self.max_new_tokens = max_new_tokens
        self.seed = seed
        self.timeout_s = timeout_s

    def answer(
        self, chats: Sequence[Messages], progress: Callable[[int], None] | None = None
    ) -> list[str]:
        import json
        from urllib.request import Request, urlopen

        from ftbench.data.ollama import OLLAMA_API

        answers: list[str] = []
        for chat in chats:
            body = {
                "model": self.model,
                "messages": chat,
                "stream": False,
                "options": {
                    "temperature": 0,
                    "seed": self.seed,
                    "num_predict": self.max_new_tokens,
                },
            }
            request = Request(
                f"{OLLAMA_API}/chat",
                data=json.dumps(body).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urlopen(request, timeout=self.timeout_s) as response:
                answers.append(json.load(response)["message"]["content"])
            if progress is not None:
                progress(len(answers))
        return answers
