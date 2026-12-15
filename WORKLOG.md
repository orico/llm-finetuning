# Work log

Newest entry first. Each entry: what changed, numbers measured, decisions, open problems.

## 2026-12-15 — step 5, answers, scores and the baselines

**Changed** (pull request for issue #5)

| Item | State |
|---|---|
| Answer generator, scoring (accuracy with band, macro-F1, unreadable answers), forgetting check, resumable stages, job kind `method`, `configs/experiments/main.yaml` with runs 1–2 | Built, with tests |
| Real data fetched from main: datasets 39 MB, Ollama teacher `qwen2.5:3b` 1.8 GB (digest `357c53fb659c`) | Done in 2 min 53 s |

**Measured**

| Fact | Value | How |
|---|---|---|
| Quick end-to-end run (20 test messages, 10 + 10 quiz questions) | 71 s: answers 10 s, forgetting check 58 s | GPU test |
| Untrained Gemma, zero-shot, on those 20 messages | Answers "activate_my_card" (the first name in the list) every time | `predictions.parquet` |

**Problems found and fixed**

| Problem | Fix |
|---|---|
| The forgetting check hung for 10 minutes at 0% CPU: lm-eval deadlocks in a process that already loaded a model and used the tokenizer's threads (every thread waiting in OpenMP and tokenizer thread pools) | The check runs in its own fresh process |

## 2026-12-15 — step 4, data and the Banking77 task

**Changed** (pull request for issue #4)

| Item | State |
|---|---|
| `ftbench data fetch`: Banking77, HellaSwag, PIQA at pinned commits, every file kept with hashes; Gemma files; the Ollama teacher; Banking77 splits made once; token counts | Built, run in a temporary folder |
| Banking77 task: prompts with or without the 77 intent names, answer parser that keeps unreadable answers with a reason | Built, with tests |
| Decision 0006: trained models get a short question | Written |

**Measured**

| Fact | Value | How |
|---|---|---|
| Download of the three datasets | 18 s, 39 MB (Banking77 391 KB, HellaSwag 35.9 MB, PIQA 3.4 MB) | `time ftbench run … data-fetch` into a temporary folder, Ollama skipped |
| Splits | 1,000 training, 300 check, 8,703 spare, 1,000 test; the same on a second run | `data/splits/banking77.json` |
| Tokens | Message 14.4 on average (longest 97); intent name 6.9 (17); question with the intent list 562; with 5 solved examples 693 (3,403 before the fix); short question 39 | Gemma tokenizer and chat format |

**Problems found and fixed**

| Problem | Fix |
|---|---|
| The 5-example question repeated the 77-name list in every example: 3,403 tokens | Examples are later turns of one chat: 693 tokens |
| Counting tokens with `apply_chat_template(tokenize=True)` gave 2: in transformers 5 it returns a dictionary | Render the chat as text, then tokenize |

## 2026-12-15 — step 3, the governor

**Changed** (pull request for issue #3)

| Item | State |
|---|---|
| Governor: SQLite queue, pure decision rules, whole-Mac CPU, memory and disk sampling, per-job process groups with thread limits, freeze/thaw/stop/kill, loop with one-copy lock, detached launcher, keep-awake while jobs run | Built, with tests |
| Runner split into prepare (governor) and execute (job process); polite stop recorded as `stopped` and resumed | Built |
| Commands: `submit`, `status`, `logs`, `freeze`, `thaw`, `cancel`, `governor start/stop/status/pause/resume` | Built |

**Measured**

| Fact | Value | How |
|---|---|---|
| Governor tests with real job processes | 7 pass in 59 s | `pytest tests/integration/test_governor.py` |
| All tests without the GPU | 60 pass in 134 s | `pytest -m "not gpu"` |
| Memory the Mac had free while other agents worked | 10.0 GB of 24 GB | `psutil.virtual_memory()` |

**Problems found and fixed**

| Problem | Fix |
|---|---|
| SQLite refuses to switch to WAL mode inside a transaction | The queue sets it up on a plain connection |
| `python -m ftbench.cli` did not run: the package had no `__main__.py` | Added |
| The detached test waited forever on the real Mac: a never-measured job needs 6 GB plus the 4 GB floor, and 10.0 GB was free | The test sets small memory needs; real jobs get measured peaks after their first run |

**Open**

| Item | Next step |
|---|---|
| Do 2 GPU jobs at once finish sooner? | Measured in step 6 with real training |
| With 10 GB free, a never-measured job (6 GB + 4 GB floor) only just fits | Watch on the first real runs; lower the 6 GB guess once peaks are measured |

## 2026-12-14 and 2026-12-15

**Changed** (pull request for issue #2)

| Item | State |
|---|---|
| Shared `.venv` stays pointed at the main checkout: `dev-env.sh` sets `UV_NO_SYNC` and `PYTHONPATH`; `sync-deps.sh` installs without touching ftbench; pytest imports its own checkout; hooks never sync | Done |
| Libraries: torch 2.15.0, transformers 5.27.1, trl 1.20.0, peft 0.22.0, mlx 0.32.5, mlx-lm 0.32.2, mlflow 3.18.1, lm-eval 0.4.13 and helpers | Installed |
| `settings`, `config` (job specs with content hash), `jobs` (one interface, registry), `runs` (folder, atomic writes, provenance, code check), `tracking` (files, MLflow, fan-out, sync), `runner`, `mlflow_server`, `models` | Built, with tests |
| Commands `ftbench run`, `ftbench selftest`, `ftbench mlflow up/down/status/sync` | Built |
| GPU checks of every library path | 11 of 11 pass |
| README methods table in plain English; methods, experiments, architecture, development pages; decision 0005 | Written |

**Measured**

| Fact | Value | How |
|---|---|---|
| Installing the libraries into the shared `.venv` | 17 s; `.venv` is 1.7 GB | `time scripts/sync-deps.sh`, `du -sh .venv` |
| Downloading Gemma 3 270M at the pinned commit | 11 files in 46 s | `time` of `local_files()` |
| Apple GPU visible to PyTorch and MLX | yes (`mps`, `Device(gpu, 0)`) | Python check |
| One training step per library path, including model load | 6 s (GRPO) to 22 s (ORPO); MLX QLoRA 26–28 s | `pytest --durations` |
| Full GPU check (`ftbench selftest`) | 270 s, about one core busy on average | `time` |
| Forgetting check, 500 HellaSwag + 500 PIQA | 135 s with batches of 16 (50 + 50: 75 s one at a time, 56 s batched; 200 + 200: 83 s) | Timed runs |
| Untrained Gemma on those quizzes | HellaSwag 31.4%, PIQA 67.8% | Same run |
| MLX QLoRA share of weights trained | 0.63% (1.688 M of 268.1 M) | `mlx_lm lora` output |
| Unit and integration tests | 39 pass in about 50 s | `pytest -m "not gpu"` |

**Problems found and fixed**

| Problem | Fix |
|---|---|
| A `uv sync` or `uv run` in a worktree repoints the shared `.venv` at the worktree, so runs could quietly use unmerged code | `dev-env.sh` settings; provenance records where the code came from and refuses other checkouts, uncommitted code and code not on `origin/main` unless allowed |
| uv refuses `UV_NO_INSTALL_PROJECT` together with `UV_NO_SYNC` | Only `UV_NO_SYNC`; `sync-deps.sh` clears it for its own install |
| A test's `git init` inside the pre-push hook inherited `GIT_DIR` and set `core.bare=true` on the main checkout (2026-12-14 09:25:50) | Set back to `false`; git calls drop `GIT_*` variables; every test runs without them; a test covers it |
| The GPU test helpers marked every test as a GPU test, so `-m "not gpu"` ran nothing | Each GPU test file marks itself |
| lm-eval scores one question at a time by default | Batches of 16 |
| The `.gitignore` rule `runs/` (meant for the output folder) also hid the code package `src/ftbench/runs/`, so it was never committed; CI caught it | Output-folder rules anchored to the project root (`/runs/` and so on) |
| MLflow tests without a server wrote run files into `./mlruns` in the worktree | Tests give their experiment a location in the temporary folder; `/mlruns/` ignored |
| CI ran the real-MLflow-server test (31 s on this Mac), most of its 39 s of tests (whole CI run: 1 min 51 s) | CI skips tests marked `slow`; `ftbench selftest` runs them on the Mac. Then, at Ori's request (limited CI minutes), CI no longer runs on its own: it is started by hand once at the end of the plan |

**Decisions**: 0005 (forgetting check: HellaSwag + PIQA, 500 each). Ori allowed pytest to clean up its own temporary test folders. Heavy work runs only when the whole Mac is under 80% CPU, at low priority, because other agents share the Mac.

**Open**

| Item | Next step |
|---|---|
| Run times other than the forgetting check are still estimates | Measured on the first LoRA run (step 6) |
| README methods table names jobs that `configs/experiments/main.yaml` will define | A test checks the names once that file exists |

## 2026-12-12

**Changed**

| Item | State |
|---|---|
| Plan for the main experiment (Gemma 3 270M, Banking77, 15 runs) | Approved |
| Private GitHub repo `orico/llm-finetuneing` | Created |
| Tooling: uv (Python 3.12, one shared `.venv`), ruff, mypy strict, pytest, pre-commit, GitHub Actions | Added |
| Docs: README, development, architecture, methods, experiments, governor, reproducibility, decisions 0001–0004 | Added |

**Measured**

| Fact | Value | How |
|---|---|---|
| Machine | MacBook Air M4, 10 CPU cores, 10 GPU cores, 24 GB memory, no fan | `system_profiler`, `sysctl` |
| Free disk | 79 GB | `df -h /` |
| Banking77 rows | 10,003 train / 3,080 test; mean message 59 characters | Hugging Face dataset API |
| Gemma 3 270M | 18 layers, width 640, vocabulary 262,144; weights file 536 MB | Model config, Hugging Face file list |
| Gemma access | Token for account `oricohen` gets HTTP 200 for the model after the terms were accepted | `curl` with the project token |

**Decisions**: see `docs/decisions/` 0001–0004.

**Open**

| Item | Next step |
|---|---|
| All run times are still estimates | Measured on the first LoRA run |
| GRPO, ORPO, KTO, prompt tuning, IA3 on the Mac GPU are untested | Smoke test in the next step |
