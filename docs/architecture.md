# Architecture

Each component has one job and sits behind a small interface. Most of these are planned and land step by step; this page is updated as they do.

```mermaid
flowchart LR
  CLI[ftbench CLI] --> Q[(Run queue, SQLite)]
  G[Governor daemon] --> Q
  G -->|start / freeze / thaw / stop| W[Run worker, one process per run]
  W --> P[Pipeline: data, train, generate, score]
  P --> T[Task]
  P --> S[Signal]
  P --> TR[Trainer: TRL or MLX]
  P --> GEN[Generator]
  P --> E[Evaluator]
  W --> RF[Run folder: source of truth]
  W --> ML[MLflow: viewer]
  RF -. sync .-> ML
```

| Package (`src/ftbench/`) | Its one job | Interface |
|---|---|---|
| `cli` | Parse commands, call services, print tables | `ftbench …` |
| `settings` | Every limit and constant, overridable by environment variables | `Settings` |
| `config` | Load and validate experiment YAML; expand into resolved run specs with a content hash | `load_experiment(path)` |
| `tasks` | Load and split data; build prompts; score one answer | `Task` |
| `models` | Short model name → Hugging Face ID, revision, chat settings | `get_model(name)` |
| `signals` | Build training data per training signal | `Signal.build(task, spec)` |
| `weights` | Build the weights-method config (PEFT or MLX) | `WeightsMethod.config(spec)` |
| `trainers` | Train with checkpoints and resume; TRL and MLX backends | `Trainer.train(...)` |
| `generation` | Produce answers from a model, trained weights, or Ollama | `Generator.answer(prompts)` |
| `evaluation` | Scores, noise band, forgetting check | `evaluate(task, answers)` |
| `runs` | Run folder paths, atomic writes, status, provenance | `RunFolder` |
| `tracking` | File tracker (source of truth), MLflow tracker (viewer), fan-out | `Tracker` |
| `pipeline` | Ordered, resumable stages of one run | `run_spec(...)` |
| `worker` | One run's process: thread limits, folder, tracker, pipeline, failure record | `python -m ftbench.worker` |
| `governor` | Queue, resource sampling, pure decision policy, process supervisor, daemon loop | `ftbench governor …` |
| `reproduce` | Rebuild a run from its folder, rerun, compare | `reproduce(run_id)` |
| `report` | Results table and chart | `build_report(experiment)` |

Details: [governor.md](governor.md), [reproducibility.md](reproducibility.md).
