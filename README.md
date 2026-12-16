# llm-finetuneing

A test bench that compares **fine-tuning methods** (ways of further training a language model on new examples) on **one small model and one task**, on an Apple-chip Mac, then checks whether the conclusions hold on a second task. Only the method changes between runs, so differences in the results come from the method.

| Fixed part | Choice |
|---|---|
| Model | Google `gemma-3-270m-it` (270 million weights, instruction-tuned) |
| Task | Banking77: sort a bank customer's message into one of 77 intents. Check: text-to-SQL, write the database query that answers a question |
| Training data | 1,000 messages, 2 passes |
| Test | 1,000 fixed messages from the official test set |

The main experiment has 15 runs: 2 baselines without training, 7 ways of choosing **which weights change** (full, last layers, LoRA, QLoRA, DoRA, IA3, prompt tuning) and 7 **training signals** (supervised, distillation, continued pre-training, ORPO, KTO, DPO, GRPO). See [docs/experiments.md](docs/experiments.md) and [docs/methods.md](docs/methods.md).

## Status

| Part | State |
|---|---|
| Repository, tooling, CI, docs | done |
| Run folders, tracking (MLflow), settings, jobs interface, GPU checks of every library | done |
| Governor (background run supervisor) | done |
| Data, task, scoring | done |
| The 15 runs | done; results below and in [reports/main.md](reports/main.md) |
| The same runs on text-to-SQL | done except ORPO (skipped: it did not fit in memory); results below and in [reports/sql.md](reports/sql.md) |

Progress and decisions are logged in [WORKLOG.md](WORKLOG.md); work items are GitHub issues under the "Main experiment" milestone.

## How the experiment works

| Step | What happens | Where |
|---|---|---|
| 1. Fetch | Download each dataset and the model at one fixed version, and record their file hashes | `ftbench data fetch` |
| 2. Split | Take 1,000 training messages, 300 check messages (to pick the best copy during training) and 1,000 test messages, never overlapping; the rest are spare. Saved once, reused by every run | `data/splits/` |
| 3. Queue | Put every method of an experiment in line; a background program, the governor, starts one at a time within the Mac's CPU, memory and disk limits | `ftbench submit`, `ftbench governor` |
| 4. Train | Each method trains Gemma its own way (see "The methods") on the same 1,000 messages, 2 passes | One folder per run under `runs/` |
| 5. Answer | The trained model answers the 1,000 test messages; every answer is saved | `predictions.parquet` |
| 6. Score | Each answer is read and marked right or wrong; accuracy and its noise band | `result.json` |
| 7. Forgetting check | The model takes two common-sense quizzes it already did fairly well on, to see whether training made it forget | `forgetting.json` |
| 8. Compare | Every method against LoRA, message by message, with traffic lights for real differences | `ftbench report` |
| 9. Second task | Steps 2–8 again on text-to-SQL, then the two tasks side by side | `ftbench report configs/experiments/sql.yaml --against configs/experiments/main.yaml` |

## The two models

| Model | Size | Role | Trained? |
|---|---|---|---|
| **Gemma 3 270M** (`google/gemma-3-270m-it`) | 270 million numbers | The model every method trains and every result is about | Yes, by every method |
| **Qwen 2.5 3B** (`qwen2.5:3b`, run locally in Ollama) | 3 billion numbers | The "teacher" for one method only, distillation: it answers the 1,000 training messages, and Gemma learns from its answers instead of the true ones | Never |

The teacher gave the official intent for 48.2% of the Banking77 training messages and wrote the exact query for 35.5% of the SQL training questions, which is why distillation came out weak on both tasks.

## Results: Banking77

Accuracy is the share of 1,000 official Banking77 test messages sorted into the right intent; ± is the 95% noise band. "General skills" is a check for forgetting: 500 HellaSwag and 500 PIQA common-sense quiz questions, compared with the untrained model (31.4% and 67.8%). A change of up to about ±6 points there is within noise.

![Results chart](reports/figures/main.png)

| Method | Accuracy | Gain over the untrained model, points | HellaSwag change | PIQA change | Share of weights trained | Saved size | Training time |
|---|---|---|---|---|---|---|---|
| Zero-shot (no training, intent list in the question) | 1.3% ± 0.7 | — | — | — | — | — | — |
| Five examples in the question | 11.3% ± 2.0 | +10.0 | 0.0 | 0.0 | — | — | — |
| Zero-shot on the untrained 4-bit copy (QLoRA's starting point) | 3.5% ± 1.1 | +2.2 | −0.2 | −1.6 | — | — | — |
| **Full fine-tuning** | **79.4% ± 2.5** | **+78.1** | +1.4 | +0.8 | 100% | 1,072 MB | 4.1 min |
| Last 4 layers only | 73.7% ± 2.7 | +72.4 | −0.2 | +2.2 | 8.3% | 1,072 MB | 6.3 min |
| Continued pre-training, then LoRA | 71.8% ± 2.8 | +70.5 | −0.2 | −1.0 | 1.4% | 15 MB | 14.2 min |
| DPO (on top of the LoRA run) | 69.5% ± 2.9 | +68.2 | +0.6 | +1.0 | 1.4% | 1,072 MB¹ | 9.8 min |
| GRPO (on top of the LoRA run) | 68.4% ± 2.9 | +67.1 | +0.6 | +1.0 | 1.4% | 1,072 MB¹ | 5.4 min |
| LoRA | 68.2% ± 2.9 | +66.9 | +0.8 | +0.8 | 1.4% | 15 MB | 2.8 min |
| DoRA | 67.7% ± 2.9 | +66.4 | +0.8 | +0.8 | 1.4% | 16 MB | 8.1 min |
| ORPO | 59.2% ± 3.0 | +57.9 | −1.4 | −1.2 | 1.4% | 15 MB | see ² |
| QLoRA (4-bit model, MLX) | 45.5% ± 3.1 | +44.2 | −0.8 | −0.4 | 1.4% | 15 MB | 3.1 min |
| Distillation (labels from `qwen2.5:3b`) | 44.7% ± 3.1 | +43.4 | +0.6 | +1.0 | 1.4% | 15 MB | 5.9 min |
| KTO | 25.9% ± 2.7 | +24.6 | +0.8 | +2.8 | 1.4% | 15 MB | 25.5 min |
| IA3 | 15.7% ± 2.3 | +14.4 | +0.2 | +2.0 | 0.017% | 0.2 MB | 6.1 min |
| Prompt tuning | 7.9% ± 1.7 | +6.6 | −1.6 | −1.4 | 0.005% | 0.1 MB | 7.8 min |

¹ DPO and GRPO start from the LoRA run merged into the model, so they save a full copy. ² ORPO was stopped and restarted 51 times by a governor bug since fixed; its recorded 0.6 min counts only the last piece, and the training stage took 25 min of wall-clock time including the restarts.

**What this shows**

| Finding | Evidence |
|---|---|
| Any real training beats prompting by a wide margin | The untrained model gets 1.3%, or 11.3% with five examples; every method that trains add-ons or weights on the right labels gets 44–79% |
| Changing more weights helps, at a cost in size | Full fine-tuning 79.4% and last 4 layers 73.7% beat LoRA's 68.2% beyond noise, but each saves a 1 GB copy instead of 15 MB |
| LoRA and DoRA are the same here | 68.2% and 67.7%, well within noise; DoRA took about 3× as long |
| Very small add-ons are too small for 77 intents | IA3 (0.017% of the weights) 15.7%; prompt tuning (20 learned words) 7.9%; most of their answers name no intent |
| Reading the bank's own messages first helps a little | Continued pre-training then LoRA: 71.8% vs 68.2%. Small, but real: a paired test on the same test messages finds it significant (adjusted p = 0.014; table below) |
| Preference training on top of LoRA adds nothing measurable | DPO 69.5% and GRPO 68.4% vs 68.2%, at learning rates 40 and 20 times below LoRA's. At LoRA's rate they damaged the model (2.7% and 50.5%; decision 0008) |
| Training on a bigger model's labels is only as good as those labels | Distillation 44.7%: the 3-billion-weight teacher (`qwen2.5:3b`) gave the official label for only 48.2% of the 1,000 training messages |
| The 4-bit model loses a lot at this size | QLoRA 45.5% vs LoRA 68.2% with the same settings. Untrained, the 4-bit copy scores 3.5% (874 of 1,000 answers name no intent), so QLoRA's training gained 42 points from its own starting point |
| No method made the model forget its general skills | Every HellaSwag and PIQA change is within ±3 points, inside the noise band |
| Runs reproduce | Rerunning LoRA from its record gave identical accuracy, macro-F1 and quiz scores (`ftbench compare`) |

Full table with macro-F1, unreadable answers and run ids: [reports/main.md](reports/main.md). Discussion: [docs/experiments.md](docs/experiments.md#results).

### Which differences are real

Every method answered the same 1,000 test messages, so each one is compared message by message with LoRA (the usual first choice) and with the untrained model.

| | Method | Accuracy | Precision | Recall | F1 | Better than the untrained model? (adjusted p) | Messages right only with this method / only with LoRA | vs LoRA: adjusted p, accuracy | vs LoRA: F1 difference [95% range] | vs LoRA: adjusted p, F1 |
|---|---|---|---|---|---|---|---|---|---|---|
| 🟢 | Full fine-tuning | 79.4% | 0.837 | 0.794 | 0.803 | yes (< 0.001) | 144 / 32 | < 0.001 | +0.113 [+0.088, +0.139] | < 0.001 |
| 🟢 | Last 4 layers | 73.7% | 0.808 | 0.737 | 0.754 | yes (< 0.001) | 130 / 75 | < 0.001 | +0.064 [+0.038, +0.091] | < 0.001 |
| 🟢 | Continued pre-training, then LoRA | 71.8% | 0.773 | 0.718 | 0.727 | yes (< 0.001) | 91 / 55 | 0.014 | +0.037 [+0.013, +0.060] | < 0.001 |
| 🟡 | DPO | 69.5% | 0.758 | 0.695 | 0.704 | yes (< 0.001) | 30 / 17 | 0.24 | +0.014 [−0.000, +0.028] | 0.15 |
| 🟡 | GRPO | 68.4% | 0.757 | 0.684 | 0.692 | yes (< 0.001) | 34 / 32 | 0.9 | +0.002 [−0.015, +0.018] | 0.82 |
| ⚪ | LoRA | 68.2% | 0.758 | 0.682 | 0.690 | yes (< 0.001) | — | — | — | — |
| 🟡 | DoRA | 67.7% | 0.757 | 0.677 | 0.687 | yes (< 0.001) | 4 / 9 | 0.53 | −0.003 [−0.010, +0.003] | 0.74 |
| 🔴 | ORPO | 59.2% | 0.755 | 0.592 | 0.632 | yes (< 0.001) | 42 / 132 | < 0.001 | −0.058 [−0.086, −0.035] | < 0.001 |
| 🔴 | QLoRA | 45.5% | 0.645 | 0.455 | 0.481 | yes (< 0.001) | 41 / 268 | < 0.001 | −0.209 [−0.238, −0.179] | < 0.001 |
| 🔴 | Distillation | 44.7% | 0.488 | 0.447 | 0.417 | yes (< 0.001) | 49 / 284 | < 0.001 | −0.273 [−0.302, −0.242] | < 0.001 |
| 🔴 | KTO | 25.9% | 0.553 | 0.259 | 0.319 | yes (< 0.001) | 13 / 436 | < 0.001 | −0.371 [−0.400, −0.340] | < 0.001 |
| 🔴 | IA3 | 15.7% | 0.459 | 0.157 | 0.203 | yes (< 0.001) | 4 / 529 | < 0.001 | −0.487 [−0.518, −0.455] | < 0.001 |
| 🔴 | Five examples in the question | 11.3% | 0.280 | 0.113 | 0.131 | yes (< 0.001) | 15 / 584 | < 0.001 | −0.559 [−0.587, −0.525] | < 0.001 |
| 🔴 | Prompt tuning | 7.9% | 0.281 | 0.079 | 0.101 | yes (< 0.001) | 6 / 609 | < 0.001 | −0.589 [−0.615, −0.553] | < 0.001 |
| 🔴 | Zero-shot on the 4-bit copy | 3.5% | 0.109 | 0.035 | 0.038 | yes (< 0.001) | 7 / 654 | < 0.001 | −0.652 [−0.675, −0.618] | < 0.001 |
| 🔴 | Zero-shot (the untrained model) | 1.3% | 0.000 | 0.013 | 0.000 | — | 3 / 672 | < 0.001 | −0.690 [−0.709, −0.656] | < 0.001 |

| Light | Meaning |
|---|---|
| 🟢 | Significantly better than LoRA |
| 🟡 | No significant difference from LoRA |
| 🔴 | Significantly worse than LoRA |
| ⚪ | LoRA itself, the reference |

| Term | Meaning |
|---|---|
| Accuracy | Share of the 1,000 test messages put in the right intent |
| Precision | When the method names an intent, how often it is right |
| Recall | Of the messages that truly have an intent, how many the method finds. Equal to accuracy here, because the test set has about the same number of messages per intent |
| F1 | One number from 0 to 1 that balances precision and recall |
| Precision, recall and F1 | Worked out for each of the 77 intents, then averaged, so every intent counts equally ("macro" average) |
| Adjusted p | The chance of a difference at least this big if the two methods were truly equal, corrected (Holm's method) because 15 methods are compared at once. Below 0.05 counts as real, and decides the light |
| Accuracy test | McNemar's exact test: only the messages one method gets right and the other wrong say which is better |
| F1 test and range | Paired bootstrap: the 1,000 test messages drawn again 2,000 times, with replacement; 95% of the F1 differences fell inside the range |

Regenerate with `ftbench report configs/experiments/main.yaml`; the same table is in [reports/main.md](reports/main.md).


## Results: text-to-SQL

The same methods, settings and order, on a second task (decision 0010): write the SQLite query that answers a question about the tables described (`b-mc2/sql-create-context`, pinned). A query counts as right only if it matches the reference exactly after tidying (case and spacing outside quoted values). Example: tables `CREATE TABLE head (age INTEGER)`, question "How many heads of the departments are older than 56?", answer `SELECT COUNT(*) FROM head WHERE age > 56`. 1,000 test questions; ± is the 95% noise band.

![Text-to-SQL results chart](reports/figures/sql.png)

| Method | Accuracy | Gain over the untrained model, points | HellaSwag change | PIQA change | Share of weights trained | Saved size | Training time |
|---|---|---|---|---|---|---|---|
| **Full fine-tuning**¹ | **61.2% ± 3.0** | +60.5 | −2.6 | −1.8 | 100% | 1,072 MB | 16.2 min |
| Continued pre-training, then LoRA | 61.0% ± 3.0 | +60.3 | −0.6 | −1.6 | 1.4% | 15 MB | 23.9 min |
| LoRA | 59.9% ± 3.0 | +59.2 | −1.2 | −0.8 | 1.4% | 15 MB | 13.0 min |
| DoRA | 59.8% ± 3.0 | +59.1 | −1.2 | −1.0 | 1.4% | 16 MB | 14.0 min |
| DPO (on top of the LoRA run) | 59.1% ± 3.0 | +58.4 | −1.2 | −1.0 | 1.4% | 1,072 MB | 21.3 min |
| GRPO (on top of the LoRA run) | 58.7% ± 3.1 | +58.0 | −1.4 | −0.8 | 1.4% | 1,072 MB | 7.7 min |
| QLoRA (4-bit model, MLX) | 54.0% ± 3.1 | +53.3 | −2.0 | −4.4 | 1.4% | 15 MB | 4.8 min |
| Last 4 layers only | 43.1% ± 3.1 | +42.4 | −0.8 | +1.0 | 8.3% | 1,072 MB | 11.9 min |
| KTO | 34.3% ± 2.9 | +33.6 | −0.4 | +1.2 | 1.4% | 15 MB | 45.9 min |
| IA3 | 30.3% ± 2.8 | +29.6 | −1.2 | +0.4 | 0.017% | 0.2 MB | 10.9 min |
| Distillation (queries from `qwen2.5:3b`) | 28.4% ± 2.8 | +27.7 | −1.2 | −0.8 | 1.4% | 15 MB | 11.3 min |
| Prompt tuning | 23.5% ± 2.6 | +22.8 | −2.4 | −5.8 | 0.005% | 0.1 MB | 12.3 min |
| Five examples in the question | 11.8% ± 2.0 | +11.1 | 0.0 | 0.0 | — | — | — |
| Zero-shot (no training) | 0.7% ± 0.5 | — | — | — | — | — | — |
| Zero-shot on the 4-bit copy | 0.0% | −0.7 | −0.2 | −1.6 | — | — | — |
| ORPO | not run² | | | | | | |

¹ Full fine-tuning was stopped for memory 9 times and resumed from its checkpoints; its training time adds up all tries. Its best copy (step 248) was deleted to free disk, so it uses the last copy (step 250); their check losses differ by 0.0002. ² ORPO handles the right and the wrong answer at once; on SQL's long sequences it was stopped for memory 20 times and was skipped.

**What this shows**

| Finding | Evidence |
|---|---|
| Training is again what matters | The untrained model gets 0.7%, or 11.8% with five examples; the trained methods get 23–61% |
| On SQL, changing more weights does not beat LoRA | Full fine-tuning 61.2% vs LoRA 59.9%: no significant difference (adjusted p = 0.96). Last 4 layers falls to 43.1% |
| The 4-bit copy costs little here | QLoRA 54.0% vs LoRA 59.9% (on Banking77: 45.5% vs 68.2%) |
| Very small add-ons do better on SQL than on intents, but still fail | IA3 30.3% (15.7% on Banking77), prompt tuning 23.5% (7.9%) |
| A weak teacher still gives a weak student | `qwen2.5:3b` wrote the exact reference query for 35.5% of the training questions; distillation 28.4% |
| Preference training on top of LoRA still adds nothing measurable | DPO 59.1%, GRPO 58.7% vs LoRA 59.9% |
| No method damaged general skills beyond noise | Every HellaSwag and PIQA change is within ±6 points (largest: prompt tuning, PIQA −5.8) |

### Which differences are real (text-to-SQL)

| | Method | Accuracy | Right only with this method / only with LoRA | vs LoRA: adjusted p |
|---|---|---|---|---|
| 🟡 | Full fine-tuning | 61.2% | 79 / 66 | 0.96 |
| 🟡 | Continued pre-training, then LoRA | 61.0% | 80 / 69 | 0.96 |
| ⚪ | LoRA | 59.9% | — | — |
| 🟡 | DoRA | 59.8% | 9 / 10 | 1 |
| 🟡 | DPO | 59.1% | 31 / 39 | 1 |
| 🟡 | GRPO | 58.7% | 26 / 38 | 0.84 |
| 🔴 | QLoRA | 54.0% | 59 / 118 | < 0.001 |
| 🔴 | Last 4 layers | 43.1% | 42 / 210 | < 0.001 |
| 🔴 | KTO | 34.3% | 48 / 304 | < 0.001 |
| 🔴 | IA3 | 30.3% | 26 / 322 | < 0.001 |
| 🔴 | Distillation | 28.4% | 24 / 339 | < 0.001 |
| 🔴 | Prompt tuning | 23.5% | 26 / 390 | < 0.001 |
| 🔴 | Five examples | 11.8% | 11 / 492 | < 0.001 |
| 🔴 | Zero-shot | 0.7% | 1 / 593 | < 0.001 |
| 🔴 | Zero-shot on the 4-bit copy | 0.0% | 0 / 599 | < 0.001 |

Lights and tests as for Banking77. Precision, recall and F1 are not given: every SQL query is its own answer, so there is no list of answers to average over. Regenerate with `ftbench report configs/experiments/sql.yaml`.

## Do the results hold on a second task?

Each method's position among the 15 run on both tasks: now on text-to-SQL, with an arrow and its position before on Banking77.

| Method | Position on Text-to-SQL (on Banking77) | Text-to-SQL: accuracy | Text-to-SQL: vs lora | Banking77: accuracy | Banking77: vs lora | Same verdict? |
|---|---|---|---|---|---|---|
| full | 1 = (same) | 61.2% | 🟡 | 79.4% | 🟢 | **no** |
| continued-pretraining | 2 ↑ (was 3) | 61.0% | 🟡 | 71.8% | 🟢 | **no** |
| lora | 3 ↑ (was 6) | 59.9% | ⚪ | 68.2% | ⚪ | — |
| dora | 4 ↑ (was 7) | 59.8% | 🟡 | 67.7% | 🟡 | yes |
| dpo | 5 ↓ (was 4) | 59.1% | 🟡 | 69.5% | 🟡 | yes |
| grpo | 6 ↓ (was 5) | 58.7% | 🟡 | 68.4% | 🟡 | yes |
| qlora | 7 ↑ (was 8) | 54.0% | 🔴 | 45.5% | 🔴 | yes |
| last-layers | 8 ↓ (was 2) | 43.1% | 🔴 | 73.7% | 🟢 | **no** |
| kto | 9 ↑ (was 10) | 34.3% | 🔴 | 25.9% | 🔴 | yes |
| ia3 | 10 ↑ (was 11) | 30.3% | 🔴 | 15.7% | 🔴 | yes |
| distillation | 11 ↓ (was 9) | 28.4% | 🔴 | 44.7% | 🔴 | yes |
| prompt-tuning | 12 ↑ (was 13) | 23.5% | 🔴 | 7.9% | 🔴 | yes |
| five-shot | 13 ↓ (was 12) | 11.8% | 🔴 | 11.3% | 🔴 | yes |
| zero-shot | 14 ↑ (was 15) | 0.7% | 🔴 | 1.3% | 🔴 | yes |
| zero-shot-4bit | 15 ↓ (was 14) | 0.0% | 🔴 | 3.5% | 🔴 | yes |
| orpo | — | not run | — | 59.2% | 🔴 | — |

Same verdict against lora for 11 of 14 methods run on both tasks. Rank correlation of the 15 methods' accuracies (Spearman): +0.88 (p < 0.001, from 20,000 seeded shuffles); +1 would mean both tasks put the methods in exactly the same order.

| Conclusion from Banking77 | On text-to-SQL |
|---|---|
| Training beats prompting by far | **Holds** |
| LoRA, DoRA, DPO and GRPO are equal | **Holds** |
| Very small add-ons (IA3, prompt tuning), distillation from a weak teacher, KTO and QLoRA are worse than LoRA | **Holds** |
| No method damages general skills | **Holds** |
| Full fine-tuning and last 4 layers beat LoRA | **Does not hold**: full fine-tuning is equal to LoRA, last 4 layers is far worse (from 2nd to 8th) |
| Reading the field's text first beats LoRA | **Does not hold** as significant: same direction (+1.1 points), adjusted p = 0.96 |

Overall the two tasks rank the methods much the same way (rank correlation +0.88, where +1 is the same order). What does not carry over is the advantage of training more weights: on writing queries, small add-on tables (LoRA) did as well as changing the whole model. Regenerate with `ftbench report configs/experiments/sql.yaml --against configs/experiments/main.yaml` ([reports/main-vs-sql.md](reports/main-vs-sql.md)).

## Datasets for future evaluations

Every dataset suggested so far for checking the results further. Facts marked "checked" were read from Hugging Face on 2026-12-15; the rest needs checking before use.

| Dataset | Task for the model | Field | Size | Licence | State | Why |
|---|---|---|---|---|---|---|
| Text-to-SQL (`b-mc2/sql-create-context`, `9d80a6a118`) | Write a database query | Databases / code | 78,577 (checked) | CC BY 4.0 (checked) | **Done** (this README) | A different field and a written answer |
| CLINC150 (`clinc/clinc_oos`, "plus", `155b9c7104`) | Sort a message into one of 150 intents, or "out of scope" | Virtual assistant, 10 areas | 23,850 (checked) | CC BY 3.0 (checked) | Candidate | Same kind of task as Banking77 with twice the intents |
| MASSIVE (`AmazonScience/massive`, `ff6bd8e4b2`) | Sort a message into about 60 intents, many languages | Voice assistant | Not checked | CC BY 4.0 (checked) | Candidate; loading with the current `datasets` not checked | Adds other languages |
| PubMedQA (`qiaojin/PubMedQA`, `9001f2853f`) | Answer yes, no or maybe about a medical abstract | Medicine | 1,000 labelled by people; 211,269 by a program (checked) | MIT (checked) | Candidate, limited | Too few human labels for 1,000 training and 1,000 test questions |
| Spider (`xlangai/spider`, `0c350918f3`) | Write a database query, checked by running it on real databases | Databases / code | 8,034 (checked) | CC BY-SA 4.0 (checked) | Candidate | The authoritative SQL benchmark; would remove exact match's strictness |
| WikiSQL (`Salesforce/wikisql`) | Write a query for one table | Databases / code | Not readable through the dataset viewer (checked) | Unknown (checked) | Doubtful | May need a loading script the current `datasets` no longer runs |
| HWU64 | Sort a message into 64 intents | Home assistant | — | — | The Hugging Face address tried does not exist (checked) | Needs another source |
| GSM8K (`openai/gsm8k`, `740312add8`) | Solve school maths word problems | Maths | 8,792 (checked) | MIT (checked) | Not recommended for this model | Expected near 0% for a 270-million-weight model |

## The methods, in plain English

Every method is two choices: **what the model learns from** (the right answers, a bigger model's answers, pairs of good and bad answers, or a score) and **how much of the model may change** (every number in it, part of it, or a small add-on beside it). The training examples below use one real Banking77 training message, "Why has my new card still not come?", whose right intent is `card_arrival`; text-to-SQL works the same way with a question and a query.

| # | Method | What it does, in plain English | What it trains on, for one message | Runs with |
|---|---|---|---|---|
| 1 | Zero-shot | No training: the untrained model is simply given the list of 77 intents and asked to pick one. The bar every method must beat | Nothing | job `zero-shot` |
| 2 | Five examples in the question | No training: each question includes 5 solved examples to copy from | Nothing | job `five-shot` |
| 2b | Zero-shot on the 4-bit copy | No training: the zero-shot question asked of the compressed copy QLoRA starts from (each number stored in 4 bits instead of 32), to see what compression alone costs | Nothing | job `zero-shot-4bit` |
| 3 | Full fine-tuning | Every number inside the model is adjusted a little, using 1,000 example messages with their correct intents | The question and its right answer, `card_arrival` | job `full` |
| 4 | Last layers only | The same, but only the model's last 4 processing stages (out of 18) may change | The question and `card_arrival` | job `last-layers` |
| 5 | LoRA | The model is frozen, and small extra tables trained beside it nudge its answers; they hold only 1.4% as many numbers as the model. The usual first choice | The question and `card_arrival` | job `lora` |
| 6 | QLoRA | LoRA on a compressed copy of the model that stores each number in 4 bits instead of 32, to save memory | The question and `card_arrival` | job `qlora` |
| 7 | DoRA | A variant of LoRA that adjusts the size and the direction of the model's numbers separately | The question and `card_arrival` | job `dora` |
| 8 | IA3 | Trains only a tiny set of dials that turn parts of the model up or down, about 47,000 numbers in all | The question and `card_arrival` | job `ia3` |
| 9 | Prompt tuning | Trains only 20 extra input slots placed in front of every question. The model reads each slot as if it were a word, but a slot is just a list of numbers with no spelling, so no one can type it; training changes only those numbers | The question and `card_arrival` | job `prompt-tuning` |
| 10 | Distillation | Learns from the answers of a bigger "teacher" model instead of the true intents (see "The two models") | The question and the teacher's answer, which may be wrong | job `distillation` |
| 11 | Continued pre-training, then LoRA | The model first reads 3,000 unlabelled bank messages to get used to the topic, then learns the intents the LoRA way | First the bare messages; then the question and `card_arrival` | job `continued-pretraining` |
| 12 | ORPO | Learns the right answers and, in the same step, to dislike a randomly chosen wrong answer | The question, preferred `card_arrival`, rejected `receiving_money` (random) | job `orpo` |
| 13 | KTO | Is shown single answers marked only "good" or "bad", and learns to give more good ones | Two rows: `card_arrival` marked good, `receiving_money` marked bad | job `kto` |
| 14 | DPO | Starts from the LoRA model, collects its real mistakes, and learns to prefer the right answer over each mistake | "On the card that is coming, what's the tracking info?": preferred `card_arrival`, rejected `card_delivery_estimate` (what the LoRA model actually said) | job `dpo` |
| 15 | GRPO (reinforcement learning) | Starts from the LoRA model, tries 4 answers per message and is rewarded when one names the right intent, like learning by trial and error | Only the question; its 4 tries score 1 if right, else 0, and it moves towards the tries that beat their average | job `grpo` |

Every run is checked the same way: accuracy on 1,000 official test messages (noise about ±3 points), and a forgetting check on 500 HellaSwag + 500 PIQA questions (two standard common-sense quizzes) to see whether training damaged general skills. The job names come from `configs/experiments/main.yaml`; `configs/experiments/sql.yaml` reuses them on text-to-SQL.

## Quick start

```sh
git clone git@github.com:orico/llm-finetuneing.git
cd llm-finetuneing
cp .env.example .env          # then put your Hugging Face token in it
uv sync                       # creates the one shared .venv
uv run ftbench --help
uv run ftbench selftest       # the checks CI skips: every library path on the Apple GPU, slow tests (~5 min)
```

The Hugging Face account behind the token must have accepted the Gemma terms on the model page.

## Commands

| Command | Does | Example | State |
|---|---|---|---|
| `ftbench version` | Print the installed version | `ftbench version` | available |
| `ftbench run <experiment.yaml> --job <name>` | Run one job now, in this terminal; prints where its record is. Refuses uncommitted or unmerged code unless `--allow-dirty` / `--allow-unmerged` (recorded) | `ftbench run configs/experiments/check.yaml --job check` | available |
| `ftbench selftest` | Run the checks CI skips: one training step of every library path on the Apple GPU, MLX QLoRA, the forgetting check, and slow tests such as a real MLflow server | `ftbench selftest` | available |
| `ftbench mlflow up` / `down` / `status` | Start, stop or inspect the local MLflow run viewer at http://127.0.0.1:5050 | `ftbench mlflow up` | available |
| `ftbench mlflow sync` | Send every finished run MLflow is missing (for example, runs made while it was down) | `ftbench mlflow sync` | available |
| `ftbench data fetch` | Download every dataset and model in full at pinned versions (Banking77, HellaSwag, PIQA, Gemma, the Ollama teacher), make the Banking77 splits once, record file hashes and token counts | `ftbench data fetch` | available |
| `ftbench submit <experiment.yaml>` | Queue an experiment's jobs for the governor (`--job` to pick some); returns at once | `ftbench submit configs/experiments/check.yaml` | available |
| `ftbench governor start/stop/status/pause/resume` | Control the governor, the background program that starts jobs within the Mac's limits (whole-Mac CPU under 80%, memory, disk) | `ftbench governor start` | available |
| `ftbench status`, `logs`, `freeze`, `thaw`, `cancel` | Watch and control jobs by their number in `ftbench status` (or `all`) | `ftbench logs 3 --follow` | available |
| `ftbench reproduce <run-id>` / `compare <a> <b>` | Rerun any job from its saved record (refused if the code changed, unless allowed and recorded), and compare two runs within their noise bands | `ftbench reproduce <run-id> --wait` | available |
| `ftbench report <experiment.yaml>` | Results table (`reports/<experiment>.md`) and chart (`reports/figures/<experiment>.png`) from the newest finished run of each method; test scores are worked out again from each run's saved answers, and a second table tests which differences are real (traffic lights against LoRA). `--against <earlier.yaml>` also writes the two experiments side by side (`reports/<earlier>-vs-<experiment>.md`) | `ftbench report configs/experiments/main.yaml` | available |
| `ftbench clean-checkpoints <experiment>` | Once every job of an experiment has ended, delete its finished runs' checkpoints (only needed to resume a stopped run) and print the space freed; refuses while any job of it is queued, running or stopped. Trained models, answers and results stay | `ftbench clean-checkpoints main` | available |
| `ftbench clean-models <experiment>` | Once every job of an experiment has ended, delete all its model files (trained weights, full-size copies for the quiz check, checkpoints). Answers, scores, records and logs stay, and each deleted folder's size is recorded so the report still shows saved sizes | `ftbench clean-models sql` | available |

## Folder layout

| Path | Holds |
|---|---|
| `src/ftbench/` | The package |
| `tests/` | Tests (`-m gpu` ones need the Apple GPU and run only locally) |
| `configs/` | Experiment and method settings (YAML) |
| `docs/` | Architecture, methods, experiments, governor, reproducibility, decisions |
| `scripts/` | Developer helpers |
| `data/`, `runs/`, `store/` | Downloaded data, run folders, MLflow and governor state — git-ignored, backed up with DVC |

## Development

See [docs/development.md](docs/development.md): one shared `.venv`, a worktree and pull request per change, checks that must pass, and how to keep docs current.
