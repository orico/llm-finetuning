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
| The 15 runs | all defined in `configs/experiments/main.yaml`; running |

Progress and decisions are logged in [WORKLOG.md](WORKLOG.md); work items are GitHub issues under the "Main experiment" milestone.

## The methods, in plain English

Every fine-tuning method is two separate choices: **what the model learns from** and **which of its weights (the numbers inside the model) are allowed to change**. The runs below change one choice at a time. Details and sources: [docs/methods.md](docs/methods.md).

| # | Method | Learns from | Weights changed | In plain English | Runs with |
|---|---|---|---|---|---|
| 1 | Zero-shot | nothing | none | Ask the untrained model, listing the 77 possible intents in the question. The bar every method must beat | job `zero-shot` |
| 2 | 5-example prompt | nothing | none | Same, but the question also shows 5 solved examples. Tests how far you get without any training | job `five-shot` |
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
| `ftbench report <experiment>` | Results table and chart | `ftbench report main` | planned |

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
