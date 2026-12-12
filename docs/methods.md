# Methods

Every fine-tuning method is **two independent choices**. Any training signal can be combined with any weights method; DPO with LoRA, for example, is normal.

## What the model learns from (training signal)

| Signal | Learns from | Needs |
|---|---|---|
| Supervised fine-tuning | The right answer for each question | Question + right answer |
| Distillation | Supervised, but the answers come from a bigger "teacher" model | A teacher model |
| Continued pre-training | Predicting the next word of raw domain text | Raw text, no answers |
| ORPO | Pairs of right and wrong answers, merged with supervised training in one step | Pairs |
| KTO | Single answers marked good or bad | Good/bad marks |
| DPO | Pairs: prefer the right answer over the wrong one | Pairs |
| GRPO (reinforcement learning) | Several tries per question, scored by an automatic checker | A checker |

## Which weights change

| Weights method | What changes | Share of weights trained (Gemma 270M) |
|---|---|---|
| Full fine-tuning | Every weight | 100% |
| Last layers only | The last 4 of 18 layers | ~8% (the word table holds ~62% of the weights) |
| LoRA | Small add-on matrices beside the frozen weights | ~1–3% |
| QLoRA | LoRA on a 4-bit compressed copy of the model (saves memory) | ~1–3% |
| DoRA | LoRA variant that learns size and direction of the change separately | ~1–3% |
| IA3 | Tiny scaling vectors | < 0.1% |
| Prompt tuning | 20 learned "virtual words" in front of every prompt; the model is untouched | < 0.01% |

Shares are estimates from the model's shape; each run records the exact number its library reports.

## No-training baselines

| Baseline | What it is |
|---|---|
| Zero-shot | Ask the untrained model, with the 77 intent names in the prompt |
| 5-example prompt | Same, plus 5 solved examples in the prompt |

## Libraries

| Library | Used for |
|---|---|
| TRL (Hugging Face) | Training signals: supervised, DPO, KTO, GRPO; ORPO from its experimental part |
| PEFT (Hugging Face) | LoRA, DoRA, IA3, prompt tuning |
| MLX-LM (Apple) | QLoRA (4-bit), since PEFT's 4-bit path needs NVIDIA-only code |
| lm-evaluation-harness (EleutherAI) | The forgetting check |
| MLflow | Run tracking and viewing |
