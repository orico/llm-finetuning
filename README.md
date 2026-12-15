# llm-finetuneing

A test bench that compares **fine-tuning methods** (ways of further training a language model on new examples) on **one small model and one task**, on an Apple-chip Mac. Only the method changes between runs, so differences in the results come from the method.

| Fixed part | Choice |
|---|---|
| Model | Google `gemma-3-270m-it` (270 million weights, instruction-tuned) |
| Task | Banking77: sort a bank customer's message into one of 77 intents |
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

Progress and decisions are logged in [WORKLOG.md](WORKLOG.md); work items are GitHub issues under the "Main experiment" milestone.

## Results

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


## The methods, in plain English

Every fine-tuning method is two separate choices: **what the model learns from** and **which of its weights (the numbers inside the model) are allowed to change**. The runs below change one choice at a time. Details and sources: [docs/methods.md](docs/methods.md).

| # | Method | Learns from | Weights changed | In plain English | Runs with |
|---|---|---|---|---|---|
| 1 | Zero-shot | nothing | none | Ask the untrained model, listing the 77 possible intents in the question. The bar every method must beat | job `zero-shot` |
| 2 | 5-example prompt | nothing | none | Same, but the question also shows 5 solved examples. Tests how far you get without any training | job `five-shot` |
| 2b | Zero-shot on the 4-bit copy | nothing | none | The zero-shot question asked of the compressed copy that QLoRA trains on (each weight stored in 4 bits instead of 32). Shows what compression alone costs, so QLoRA can be judged against its own starting point | job `zero-shot-4bit` |
| 3 | Full fine-tuning | right answers | all 270 million | Show the model each message with its right intent and nudge every weight towards it. Strongest, but changes the most and costs the most memory | job `full` |
| 4 | Last layers only | right answers | the last 4 of 18 layers (~8%) | Same, but only the top of the model may change; the rest stays as Google trained it | job `last-layers` |
| 5 | LoRA | right answers | small add-on tables (~1–3% of the size) | The original weights stay frozen; the model learns small extra tables that adjust its answers. The usual default | job `lora` |
| 6 | QLoRA | right answers | add-on tables on a 4-bit copy | LoRA on a compressed copy of the model (each weight stored in 4 bits instead of 32), which needs far less memory | job `qlora` |
| 7 | DoRA | right answers | add-on tables, split into size and direction | A LoRA variant that learns how much and in which direction each weight moves, separately | job `dora` |
| 8 | IA3 | right answers | tiny scaling factors (<0.1%) | Learns one multiplier per channel that turns parts of the model up or down. Very small | job `ia3` |
| 9 | Prompt tuning | right answers | 20 learned "virtual words" | The model is untouched; it learns 20 made-up words placed before every question that steer it | job `prompt-tuning` |
| 10 | Distillation | answers from a bigger model | LoRA tables | A bigger model (Qwen 2.5 3B, run locally in Ollama) labels the messages, and the small model learns from its labels instead of the official ones | job `distillation` |
| 11 | Continued pre-training, then supervised | unlabelled bank messages, then right answers | LoRA tables | First the model reads 3,000 bank messages without labels to learn the domain's language, then learns the intents | job `continued-pretraining` |
| 12 | ORPO | right vs wrong answer pairs | LoRA tables | Learns the right intent and, in the same step, to like it more than a wrong one | job `orpo` |
| 13 | KTO | single answers marked good or bad | LoRA tables | Learns from answers that are only marked "good" or "bad", without pairing them | job `kto` |
| 14 | DPO | right vs its own wrong answers | LoRA tables, starting from run 5 | Takes the LoRA model, collects its mistakes, and teaches it to prefer the right intent over each mistake | job `dpo` |
| 15 | GRPO (reinforcement learning) | a score for each try | LoRA tables, starting from run 5 | The model answers each message 4 times; tries that name the right intent get a reward of 1, and the model shifts towards them | job `grpo` |

Every run is checked the same way: accuracy on 1,000 official test messages (noise about ±3 points), and a forgetting check on 500 HellaSwag + 500 PIQA questions (two standard common-sense quizzes) to see whether training damaged general skills. The job names come from `configs/experiments/main.yaml`, which arrives with the first runs.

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
| `ftbench report <experiment.yaml>` | Results table (`reports/<experiment>.md`) and chart (`reports/figures/<experiment>.png`) from the newest finished run of each method; test scores are worked out again from each run's saved answers, and a second table tests which differences are real (traffic lights against LoRA) | `ftbench report configs/experiments/main.yaml` | available |
| `ftbench clean-checkpoints <experiment>` | Once every job of an experiment has ended, delete its finished runs' checkpoints (only needed to resume a stopped run) and print the space freed; refuses while any job of it is queued, running or stopped. Trained models, answers and results stay | `ftbench clean-checkpoints main` | available |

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
