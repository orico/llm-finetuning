# Architecture

Each component has one job and sits behind a small interface. The State column says which exist; the rest land step by step, and this page is updated as they do.

```mermaid
flowchart LR
  CLI[ftbench CLI] --> Q[(Run queue, SQLite)]
  CLI -->|ftbench run| R[Runner]
  R --> J[Job: one interface for every kind of work]
  R --> RF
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

| Package (`src/ftbench/`) | Its one job | Interface | State |
|---|---|---|---|
| `cli` | Parse commands, call services, print tables (one file per command group) | `ftbench …` | built |
| `settings` | Every path, limit and service address, overridable by `FTBENCH_*` environment variables | `Settings`, `get_settings()` | built |
| `config` | Load and validate experiment YAML; expand into resolved job specs with a content hash | `load_experiment(path)`, `JobSpec` | built |
| `jobs` | The one interface for anything the governor runs; each kind (training run, teacher labelling, data fetch, …) is a registered subclass | `Job`, `build_job(spec)` | built (kind `plumbing-check` so far) |
| `runner` | Prepare a run (code check, folder, provenance) and execute it (in the job's own process), recording the outcome | `prepare_run()`, `execute_run()`, `run_job()` | built |
| `runs` | Run folder layout, atomic writes, status log, provenance and the code check | `RunFolder`, `capture_provenance()`, `check_code()` | built |
| `tracking` | File tracker (source of truth), MLflow tracker (viewer), fan-out that switches off a failing mirror, sync of missed runs | `Tracker`, `build_tracker()`, `sync_runs()` | built |
| `mlflow_server` | Start, stop and inspect the local MLflow server | `start()`, `stop()`, `status()` | built |
| `models` | Short model name → Hugging Face ID pinned to a commit; local copy of those exact files | `get_model(name)`, `local_files(model, settings)` | built |
| `data` | Pinned dataset sources, full downloads with file manifests, Ollama pulls | `fetch(source)`, `ollama.pull(model)` | built |
| `tasks` | Banking77: official rows, seeded balanced splits saved as row lists, prompts with or without the intent list, answer parsing | `Banking77`, `parse_label()`, `make_splits()` | built |
| `signals` | Turn each training signal into its dataset: question and answer (own or teacher's), raw text, seeded wrong intents, preference pairs, good/bad marks, questions with a reward checker | `Signal`, `supervised()`, `pairs()`, `marked()`, `right_intent_reward()` | built |
| `jobs/teacher_labels` | The teacher model in Ollama labels the training messages; every answer kept | kind `teacher-labels` | built |
| `weights` | Turn a weights method into a PEFT configuration or a set of frozen layers; default learning rates | `WeightsMethod`, `plan()` | built |
| `trainers` | TRL backend (check-set loss, kept checkpoints, resume, polite stop); MLX backend for QLoRA on a 4-bit copy; `dispatch` picks the backend and records the training | `dispatch.train()`, `train_supervised()`, `train_qlora()` | built |
| `trained_model` | Where a run's answers and forgetting check come from: base model, trained copy, add-on weights, or 4-bit model with QLoRA add-ons | `trained_model()` | built |
| `generation` | Greedy answers: Transformers (base, trained copy or add-ons), MLX (4-bit with QLoRA add-ons) or Ollama (the teacher) | `Generator.answer(chats)`, `HfGenerator`, `MlxGenerator`, `OllamaGenerator` | built |
| `evaluation` | Predictions table, accuracy with its 95% band, macro-F1, unreadable count; forgetting-check scoring | `predictions_table()`, `score()`, `forgetting_check()` | built |
| `forgetting` | Runs the forgetting check in a fresh process (lm-eval deadlocks in a process that already used the model and tokenizer threads) | `run_in_fresh_process()` | built |
| `pipeline` | Ordered stages of one run; each finished stage leaves a marker and is skipped on resume | `run_stages(folder, tracker, stages)` | built |
| `jobs/method` | The main experiment's job: stages answer, forgetting, then scores and result | kind `method` | built (training in step 6) |
| `worker` | One job's process: polite-stop handler, then the runner's `execute_run` | `python -m ftbench.worker <folder>` | built |
| `governor` | Queue (SQLite), resource sampling, pure decision rules, process supervisor, control actions, daemon loop, launcher | `Queue`, `decide()`, `Governor.tick()`, `ftbench governor …` | built |
| `stopping` | The polite stop: SIGTERM sets a flag that jobs check at safe points | `stop_requested()`, `raise_if_stop_requested()` | built |
| `reproduce` | Rerun any job from its saved spec after checking the code; compare scores within noise bands | `reproduce()`, `compare_results()` | built |
| `report` | Results table and chart from the newest finished run of each method, scored again from saved answers | `build_report(runs_dir, experiment_file, out_dir, parse)` | built |
| `comparison` | Which methods differ from LoRA and from the untrained model beyond chance, as a table with traffic lights | `compare_with(rows, reference)`, `significance_markdown(rows)` | built |
| `significance` | Paired tests for two methods on the same test messages: McNemar's exact test, paired bootstrap, Holm's correction | `mcnemar_exact()`, `paired_bootstrap()`, `holm()` | built |

Details: [governor.md](governor.md), [reproducibility.md](reproducibility.md).
