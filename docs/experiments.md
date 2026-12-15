# Experiments

## Main experiment

| Fixed part | Choice | Source of the facts |
|---|---|---|
| Model | `google/gemma-3-270m-it`, revision `ac82b4e820` (18 layers, width 640, vocabulary 262,144) | Model config and Hugging Face API |
| Task | Banking77 (PolyAI, ACL NLP4ConvAI workshop 2020): 10,003 training / 3,080 test messages, 77 intents, mean message 59 characters | Hugging Face dataset API |
| Training data | 1,000 messages (~13 per intent), 2 passes | Choice |
| Check set | 300 other training messages, for picking the best checkpoint (by their loss, so no answers need writing) | Choice |
| Spare pool | The other 8,703 training messages: the only source of extra data (3,000 unlabelled messages for run 11, 1,000 messages for run 14's wrong answers, 300 for run 15) | Choice |
| Test | 1,000 fixed messages from the official test set; noise band ±3.1 points at 50% accuracy (1.96 × √(0.25 / 1,000)) | Computed |
| Forgetting check | 500 HellaSwag + 500 PIQA questions via lm-evaluation-harness, fixed positions; 135 s per run | Measured; [decision 0005](decisions/0005-forgetting-check-hellaswag-piqa.md) |
| Wrong answers for ORPO and KTO | A random wrong intent per message, seeded | Choice |
| Splits | Balanced over the 77 intents (12–13 training and about 4 check rows each), seed 0, saved once in `data/splits/banking77.json` with a hash per list; a later fetch refuses to overwrite different splits | Made by `ftbench data fetch` |
| Questions | Baselines list the 77 intents (562 tokens, 693 with 5 examples); trained methods get a short question (39 tokens) | Measured; [decision 0006](decisions/0006-short-prompt-for-trained-models.md) |
| Settings | Each library's recommended settings per method, seed 0 | Choice |

### The 15 runs

| # | Run | Learns from | Weights changed | Starts from | Library | Estimated time |
|---|---|---|---|---|---|---|
| 1 | Zero-shot | nothing | none | untrained | Transformers | 4.8 min |
| 2 | 5-example prompt | nothing | none | untrained | Transformers | 5.7 min |
| 3 | Full fine-tuning | right labels | all | untrained | TRL | 6.3 min |
| 4 | Last layers only | right labels | last 4 of 18 layers | untrained | TRL | 3.7 min |
| 5 | LoRA | right labels | add-on matrices | untrained | TRL + PEFT | 4.6 min |
| 6 | QLoRA | right labels | add-ons on a 4-bit copy | untrained | MLX-LM | 2.8 min |
| 7 | DoRA | right labels | LoRA variant | untrained | TRL + PEFT | 5.4 min |
| 8 | IA3 | right labels | scaling vectors | untrained | TRL + PEFT | 4.1 min |
| 9 | Prompt tuning | right labels | 20 virtual words | untrained | TRL + PEFT | 4.1 min |
| 10 | Distillation | labels from `qwen2.5:3b` (Ollama) | LoRA | untrained | Ollama + TRL | 4.6 min + 12.7 min teacher job |
| 11 | Continued pre-training, then supervised | 3,000 unlabelled messages, then labels | LoRA | untrained | TRL | 6.7 min |
| 12 | ORPO | right vs wrong label pairs | LoRA | untrained | TRL (experimental) | 5.4 min |
| 13 | KTO | answers marked good or bad | LoRA | untrained | TRL | 6.9 min |
| 14 | DPO | right label vs run 5's wrong answers | LoRA | run 5 | TRL | 5.0 min |
| 15 | GRPO | 300 messages × 4 tries, reward 1 if right | LoRA | run 5 | TRL | 5.6 min |

**Times are estimates, not measurements**, except the forgetting check, which was measured at 135 s and comes on top of each trained run's time. The estimates come from measured message lengths, an assumed GPU speed and rule-of-thumb factors. Run 5 runs first and is timed; its measured speed replaces these numbers, and any run that measures over 10 minutes gets fewer training examples.

**Fallback.** If neither run 5 nor run 3 beats run 1 by more than 5 points (combined noise of two 1,000-question scores, √2 × 3.1 = 4.4, rounded up), the model switches to `Qwen/Qwen3-0.6B` and the runs are repeated.

### Results

None yet.

## Optional suggestions

| # | Suggestion | Runs |
|---|---|---|
| S1 | Learning-rate check, 3 rates for LoRA and full | 6 |
| S2 | LoRA rank 4 vs 16 vs 64 | 2 |
| S3 | 100 / 300 / 3,000 training messages | 3 |
| S4 | 2 more seeds for the top 3 methods | 6 |
| S5 | Top 3 on all 3,080 official test messages | 3 |
| S6 | Our own LoRA and DPO vs the library's | 2 |
| S7 | Automatically improved prompt (DSPy) vs fine-tuning | 1 |
| S8 | Same 15 runs on Qwen3-0.6B | 15 |
| S9 | Same 15 runs on PubMedQA, SQL or GSM8K | 15 per task |
| S10 | Export the best model to Ollama | 1 |

### How each training signal's data is made

| Run | Data | Starts from |
|---|---|---|
| 10 Distillation | The teacher (`qwen2.5:3b` in Ollama, given the 77 intent names) labels the 1,000 training messages; the small model trains on the teacher's labels. Teacher answers without a readable intent stay in the teacher's table and are left out of training | Untrained model |
| 11 Continued pre-training | First 1 pass over 3,000 spare-pool messages as plain text (no labels) on LoRA add-ons, then supervised training of the same add-ons | Untrained model |
| 12 ORPO | Pairs: right intent chosen, a seeded random wrong intent rejected | Untrained model |
| 13 KTO | Each message twice: right intent marked good, a seeded random wrong one marked bad | Untrained model |
| 14 DPO | Run 5 answers 1,000 spare-pool messages; each wrong answer, readable or not, becomes a pair (right intent chosen, run 5's exact answer rejected). All its answers are kept in `start_model_mistakes.parquet` | Run 5 merged into the model, fresh LoRA add-ons; saved as a full copy |
| 15 GRPO | 300 spare-pool messages, 4 tries each, reward 1 when the answer names the right intent, 1 pass | Run 5 merged, fresh LoRA add-ons; saved as a full copy |

A run that depends on another (10 on the teacher, 14 and 15 on run 5) records the exact run folder it used in its `provenance.json`.
