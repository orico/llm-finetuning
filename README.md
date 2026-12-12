# llm-finetuneing

A test bench that compares fine-tuning methods (ways of further training a language model on new examples) on one small model and one task, on an Apple-chip Mac.

- Model: Google Gemma 3 270M (instruction-tuned).
- Task: Banking77, sorting a bank customer's message into one of 77 intents.
- Methods: 15 runs covering two baselines, seven ways of choosing which weights change (full, last layers, LoRA, QLoRA, DoRA, IA3, prompt tuning) and seven training signals (supervised, distillation, continued pre-training, ORPO, KTO, DPO, GRPO).

Status: being set up. Setup steps, commands and results will be added here as they land.
