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
| Run folders, tracking (MLflow), settings | next |
| Governor (background run supervisor) | planned |
| Data, task, scoring | planned |
| The 15 runs | planned |

Progress and decisions are logged in [WORKLOG.md](WORKLOG.md); work items are GitHub issues under the "Main experiment" milestone.

## Quick start

```sh
git clone git@github.com:orico/llm-finetuneing.git
cd llm-finetuneing
cp .env.example .env          # then put your Hugging Face token in it
uv sync                       # creates the one shared .venv
uv run ftbench --help
```

The Hugging Face account behind the token must have accepted the Gemma terms on the model page.

## Commands

| Command | Does | State |
|---|---|---|
| `ftbench version` | Print the installed version | available |
| `ftbench data fetch` | Download all datasets used, save splits | planned |
| `ftbench submit <experiment.yaml>` | Queue an experiment's runs for the governor | planned |
| `ftbench governor start/stop/status/pause/resume` | Control the background run supervisor | planned |
| `ftbench status`, `logs`, `freeze`, `thaw`, `cancel` | Watch and control runs | planned |
| `ftbench reproduce <run-id>` / `compare <a> <b>` | Rerun a run from its saved record and compare | planned |
| `ftbench report <experiment>` | Results table and chart | planned |
| `ftbench mlflow up/down/status/sync` | Serve and sync the MLflow run viewer | planned |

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
