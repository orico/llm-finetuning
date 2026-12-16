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
| 2b | Zero-shot on the 4-bit copy (added after the 15 runs, as QLoRA's own starting point) | nothing | none | untrained 4-bit copy | MLX-LM | not estimated |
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

Produced by `ftbench report configs/experiments/main.yaml` on 2026-12-15; the full table with macro-F1 (the average of each intent's score), unreadable answers and run ids is in [reports/main.md](../reports/main.md), and the README has the chart and a summary of what it shows.

| Method | Accuracy (± 95% band) | Gain over zero-shot, points | Unreadable answers (of 1,000) | HellaSwag / PIQA change, points |
|---|---|---|---|---|
| Zero-shot | 1.3% ± 0.7 | — | 0 | — |
| Five examples | 11.3% ± 2.0 | +10.0 | 692 | 0.0 / 0.0 |
| Zero-shot on the untrained 4-bit copy | 3.5% ± 1.1 | +2.2 | 874 | −0.2 / −1.6 |
| Full fine-tuning | 79.4% ± 2.5 | +78.1 | 30 | +1.4 / +0.8 |
| Last 4 layers | 73.7% ± 2.7 | +72.4 | 52 | −0.2 / +2.2 |
| Continued pre-training, then LoRA | 71.8% ± 2.8 | +70.5 | 40 | −0.2 / −1.0 |
| DPO | 69.5% ± 2.9 | +68.2 | 44 | +0.6 / +1.0 |
| GRPO | 68.4% ± 2.9 | +67.1 | 48 | +0.6 / +1.0 |
| LoRA | 68.2% ± 2.9 | +66.9 | 49 | +0.8 / +0.8 |
| DoRA | 67.7% ± 2.9 | +66.4 | 53 | +0.8 / +0.8 |
| ORPO | 59.2% ± 3.0 | +57.9 | 172 | −1.4 / −1.2 |
| QLoRA | 45.5% ± 3.1 | +44.2 | 267 | −0.8 / −0.4 |
| Distillation | 44.7% ± 3.1 | +43.4 | 45 | +0.6 / +1.0 |
| KTO | 25.9% ± 2.7 | +24.6 | 684 | +0.8 / +2.8 |
| IA3 | 15.7% ± 2.3 | +14.4 | 751 | +0.2 / +2.0 |
| Prompt tuning | 7.9% ± 1.7 | +6.6 | 888 | −1.6 / −1.4 |

**Which differences are real.** All methods answered the same 1,000 test messages, so `ftbench report` compares each one with LoRA message by message (McNemar's exact test for accuracy, a paired bootstrap for F1, Holm's correction for comparing 15 methods at once). Significantly better than LoRA: full fine-tuning, last 4 layers, and continued pre-training (+3.6 points, adjusted p = 0.014; the unpaired noise bands had called this "just inside the noise"). No significant difference: DPO, GRPO, DoRA. Significantly worse: all the others. The table with traffic lights is in the README and `reports/main.md`.

**The fallback rule** (switch to Qwen3-0.6B if neither LoRA nor full fine-tuning beats zero-shot by more than 5 points) was not triggered: LoRA gained 66.9 points and full fine-tuning 78.1.

**Things that changed the numbers, and what was done**

| What happened | Effect | What was done |
|---|---|---|
| The scorer could not read two official intent names, `Refund_not_showing_up` and `reverted_card_payment?`, which are not in clean form | Every run lost the messages of those two intents: 0 to 2 points each (for example full fine-tuning 77.4% → 79.4%) | Scorer fixed; the report scores every run again from its saved answers, and each run's own `result.json` keeps the original numbers. The bug also touched three things that ran before the fix: the teacher's labels for distillation (its answers for those two intents were dropped as unreadable), the first DPO run's choice of mistakes, and the first GRPO run's reward. Distillation was not rerun |
| DPO and GRPO first trained at LoRA's learning rate, 2e-4 | DPO fell to 2.7% (954 unreadable answers such as `why_verify_why_not_getting_...`); GRPO to 50.5% | Rerun at 5e-6 and 1e-5 (decision 0008). The first runs are kept: `20261215T094741Z-dpo-a072fc1e`, `20261215T100345Z-grpo-545295ee` |
| The governor stopped ORPO for memory and restarted it at once, 51 times in 25 minutes | ORPO saved 55 checkpoints (4.1 GB), and its recorded training time (0.6 min) is only the last piece | Governor now waits 1 to 15 minutes after a memory stop; stage times now add every attempt. ORPO was not rerun: each restart resumed from the last saved step, so its training is complete |
| Other programs on the Mac changed how busy it was | The same LoRA training took 167 s in the first run and 420 s in the rerun | Times are measured on a shared Mac and are only a rough guide |

**The 4-bit baseline** (job `zero-shot-4bit`, run `20261215T141345Z-zero-shot-4bit-3159be38`, added after the 15 runs as QLoRA's own starting point). The untrained 4-bit copy scored 3.5% ± 1.1, against 1.3% for the original model and 45.5% for QLoRA. Its answers differ in kind: the original named `activate_my_card` for every message, while the 4-bit copy mostly wrote formatting such as empty code blocks or bulleted lists of made-up names (874 answers name no intent). Two things change at once compared with zero-shot, the 4-bit rounding and the answering library (MLX instead of Transformers), so this run cannot say which caused the difference. Its general-skills scores stay within noise (HellaSwag 31.2%, PIQA 66.2%). Stage times: writing the full-precision copy 3 s, answering 76 s, forgetting check 135 s.

**Reproduce check.** `ftbench reproduce` reran LoRA (`20261215T060242Z-lora-a04821db`) as `20261215T101132Z-lora-5b25da11` from newer code (allowed with `--allow-code-change` and recorded). `ftbench compare`: accuracy 66.8% in both (scored before the scorer fix), macro-F1 0.675 in both, HellaSwag 32.2% and PIQA 68.6% in both. Verdict: reproduced, with every score identical.

**Not done**

| Planned item | Why not |
|---|---|
| Measuring whether two GPU jobs at once finish sooner than one after another | Other agents' programs left 6.8–14.0 GB of the 24 GB free while the runs went, and a single run already needs about 4 GB plus the 2.5 GB floor; two at once would have been stopped for memory. `max_gpu_jobs` stays 1 |

## Second task: text-to-SQL (decision 0010)

The main experiment's jobs, unchanged, on `b-mc2/sql-create-context` (`configs/experiments/sql.yaml`, `jobs_from: main.yaml`). Runs on 2026-12-15 and 16; results in the README ("Results: text-to-SQL", "Do the results hold on a second task?"), [reports/sql.md](../reports/sql.md) and [reports/main-vs-sql.md](../reports/main-vs-sql.md).

| Item | Value | How measured |
|---|---|---|
| Methods run | 15 of 16; ORPO skipped | Governor queue |
| Best | Full fine-tuning 61.2%, continued pre-training 61.0%, LoRA 59.9%: no significant difference | McNemar's exact test, Holm-adjusted |
| Same verdict against LoRA as on Banking77 | 11 of 14 methods | `ftbench report --against` |
| Rank correlation of the methods' accuracies across the two tasks | +0.88 (p < 0.001) | Spearman, 20,000 seeded shuffles |
| SQL training time against Banking77's, same method | 1.75 to 4.7 times longer | Run records |

**What happened during the runs**

| Event | Effect | What was done |
|---|---|---|
| Full fine-tuning was stopped for memory 9 times | Each stop saved a 3 GB checkpoint; with every checkpoint kept, the disk fell to 6.6 GB free and the governor (correctly) started nothing | Ori deleted all but the newest checkpoint. The best copy (step 248) went with them, so the run kept its last copy (step 250); check losses 0.13091 and 0.13108 |
| ORPO was stopped for memory 20 times | It handles the right and the wrong answer together, and on SQL's long sequences its memory spike crossed the governor's floor even with 12 GB free | Skipped at Ori's request; its folder is kept and its job cancelled |
| The SQL experiment file listed `zero-shot-4bit` before `quantize`, which it needs | Submitting failed | The queue now orders each submission so dependencies come first (pull request #32) |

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
