# Methods

Every fine-tuning method is **two independent choices**: what the model learns from (the training signal) and which weights change (the weights method). Any signal can be combined with any weights method; DPO with LoRA, for example, is normal. The main experiment compares weights methods using plain supervised training, and compares signals using LoRA.

The plain-English explanation of each of the 15 runs is the methods table in the [README](../README.md#the-methods-in-plain-english); this page holds what sits behind it.

## Share of weights each weights method trains (Gemma 3 270M)

| Weights method | Share trained | Where the number comes from |
|---|---|---|
| Full fine-tuning | 100% | Definition |
| Last 4 of 18 layers | ~8% | Model config: the word table (262,144 words × 640) holds ~62% of the weights, the 18 layers the rest |
| LoRA, rank 16, all linear layers | 1.40% (3.80 million of 271.9 million with the add-ons) | Quick check, `training.json` |
| QLoRA through MLX, rank 16, all layers | 1.42% (3.80 million of 268.1 million) | Quick check; the 268.1 million is read from the model files, because MLX's 4-bit arrays pack 8 weights per stored number |
| IA3 | 0.017% | Quick check |
| Prompt tuning, 20 virtual words | 0.005% | Quick check |
| DoRA | measured by its run | `training.json` |

## Libraries, and whether each path works on this Mac

Checked by `ftbench selftest` on 2026-12-15 (MacBook Air M4, Apple GPU): one training step with the pinned Gemma 3 270M on a 4-message set.

| Path | Library | Works on the Apple GPU | Seconds for the check (incl. loading the model) |
|---|---|---|---|
| Supervised, full fine-tuning | TRL `SFTTrainer` | yes | 14 |
| Supervised + LoRA | TRL + PEFT | yes | 12 |
| Supervised + DoRA | TRL + PEFT (`use_dora`) | yes | 18 |
| Supervised + IA3 | TRL + PEFT | yes | 13 |
| Supervised + prompt tuning (20 virtual words) | TRL + PEFT | yes | 12 |
| DPO + LoRA | TRL `DPOTrainer` | yes | 15 |
| ORPO + LoRA | TRL `trl.experimental.orpo` (experimental part, may change between versions) | yes | 22 |
| KTO + LoRA | TRL `KTOTrainer` | yes | 13 |
| GRPO + LoRA (2 tries per message, answers written with the model's own `generate`) | TRL `GRPOTrainer` | yes | 6 |
| QLoRA (4-bit copy made with `mlx_lm convert -q`) | MLX-LM (Apple) | yes | 26–28 |
| Forgetting check (HellaSwag + PIQA) | lm-evaluation-harness (EleutherAI) | yes | see below |

PEFT's own 4-bit path needs bitsandbytes, which calls NVIDIA-only code, so QLoRA uses MLX.

**The 4-bit baseline (job `zero-shot-4bit`).** QLoRA trains on a compressed copy of the model, not on the original, so its fair starting point is that copy untrained. This baseline asks the 4-bit copy the zero-shot question (the 77 intent names listed, no training) through MLX, the same way QLoRA's answers are written. The forgetting check needs Transformers files, which cannot hold MLX's 4-bit numbers, so the copy is first written back at full precision with `mlx_lm convert --dequantize`; its rounding is kept, as with QLoRA's merged copy.

## Forgetting check

| Fact | Value | How measured |
|---|---|---|
| Quizzes | 500 HellaSwag + 500 PIQA questions, picked at fixed random positions (seed 0) with lm-eval's `samples` option | Choice: see [decision 0005](decisions/0005-forgetting-check-hellaswag-piqa.md) |
| Time per run | 135 s with batches of 16 | Timed run of 500 + 500 |
| Untrained Gemma 3 270M | HellaSwag 31.4%, PIQA 67.8% (chance: 25% and 50%) | Same run |
| Noise band | About ±4 points per quiz | 1.96 × √(p(1−p)/500) |
