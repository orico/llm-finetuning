# Work log

Newest entry first. Each entry: what changed, numbers measured, decisions, open problems.

## 2026-12-15 and 16 — the text-to-SQL check

**Changed** (pull requests #27–#32 and this one)

| Item | State |
|---|---|
| Checkpoints deleted only when a whole experiment has ended (`ftbench clean-checkpoints`), after per-run deletion was withdrawn | Built (#27, then #30) |
| The task is replaceable: a registry, and the task sets lengths, batch, right and wrong answers | Built (#28); Banking77 numbers unchanged |
| Text-to-SQL task, pinned data, grouped splits | Built (#29) |
| `sql.yaml` reuses the main jobs; batch accumulation (SQL 4 x 2) | Built (#31) |
| The queue puts dependencies first within a submission | Fixed (#32) |
| Cross-task report with position changes and rank correlation | Built |
| README: text-to-SQL results, "Do the results hold?", datasets for future evaluations | Done |

**Measured**

| Fact | Value | How |
|---|---|---|
| All 78,577 reference queries match themselves after reading | Yes (28 did not until `;` inside quotes was handled) | Pinned file |
| Full fine-tuning on SQL, 8 per pass vs 4 x 2 | GPU allocation 12.2 GB vs 9.5 GB | Scratch measurement |
| Training on the CPU, 4 threads, LoRA | 1.34 s per step, about half the GPU's speed | Scratch measurement |
| Text-to-SQL results | Best 61.2% (full), LoRA 59.9%; rank correlation with Banking77 +0.88 | `ftbench report --against` |

**Problems**

| Problem | Fix or state |
|---|---|
| Full fine-tuning's checkpoints (13 x 3 GB) filled the disk | Ori deleted all but the newest; I had not checked that the best one (step 248) was among them. Rule saved: no delete advice without checking every reader of the files |
| ORPO did not fit in memory on SQL | Skipped (Ori) |
| A run stopped many times keeps every checkpoint it saves | Open: keep only the newest few while a run may resume |

## 2026-12-15 — the 4-bit baseline

**Changed** (pull request #23 and this one, issue #22)

| Item | State |
|---|---|
| Job `zero-shot-4bit`: the untrained 4-bit copy asked the zero-shot question, through MLX; forgetting checked on the copy written back at full precision | Built, run |

**Measured**

| Fact | Value | How |
|---|---|---|
| Accuracy | 3.5% ± 1.1 on 1,000 test messages (zero-shot on the original: 1.3%; QLoRA: 45.5%) | `ftbench report` |
| Answers naming no intent | 874 of 1,000 | Same |
| HellaSwag / PIQA | 31.2% / 66.2% (original 31.4% / 67.8%) | Same |
| Stage times | Full-precision copy 3 s, answers 76 s, forgetting check 135 s | `result.json` |
| GPU tests for the 4-bit baseline and QLoRA | 2 passed in 3 min 39 s | `pytest tests/gpu/test_method_end_to_end.py -k "4_bit or qlora"` |

**Open**

| Item | State |
|---|---|
| Whether the gap to zero-shot comes from the rounding or from MLX answering instead of Transformers | Not measured; asking the original model through MLX would separate the two |

## 2026-12-15 — which differences are real

**Changed**

| Item | State |
|---|---|
| Macro precision and recall beside macro-F1, from one per-intent calculation | Built |
| Paired tests: McNemar's exact test (accuracy), paired bootstrap with 2,000 draws (F1), Holm's correction | Built |
| `ftbench report` writes a second table: every method against LoRA and the untrained model, with traffic lights | Built |
| The table in the README | Done |

**Measured**

| Fact | Value | How |
|---|---|---|
| Better than LoRA | Full fine-tuning, last 4 layers, continued pre-training (adjusted p < 0.001, < 0.001, 0.014) | `ftbench report` |
| Not different from LoRA | DPO (p = 0.24), GRPO (0.9), DoRA (0.53) | `ftbench report` |
| One bootstrap comparison | 0.6 s for 2,000 draws of 1,000 messages | Timed on this Mac |

**Correction:** continued pre-training's +3.6 points over LoRA had been called "just inside the noise band". The bands compared the scores as if from different messages; the paired test on the same messages finds the gain significant.

## 2026-12-15 — step 10, the report and the results

**Changed** (pull requests #20 and this one, issue #10)

| Item | State |
|---|---|
| `ftbench report`: results table and chart from the newest finished run of each method | Built |
| Scorer reads the two official intent names not in clean form | Fixed |
| The report scores every run again from its saved answers | Built |
| One search for the newest finished run, skipping `ftbench reproduce` reruns (used by inputs and the report) | Built |
| A stage's time adds every attempt | Fixed |
| Governor: wait 1 min after a memory stop, doubling, at most 15 min | Built |
| DPO at 5e-6, GRPO at 1e-5 (decision 0008); both rerun | Done |
| Results in the README and `docs/experiments.md` | Done |

**Measured**

| Fact | Value | How |
|---|---|---|
| Best method | Full fine-tuning, 79.4% ± 2.5 on 1,000 test messages | `ftbench report` |
| LoRA, and its rerun from the saved record | 66.8% in both by the old scorer, with identical macro-F1 and quiz scores | `ftbench compare` |
| Teacher `qwen2.5:3b` agreement with the official labels | 48.2% of the 1,000 training messages | Its saved answers, scored again |
| Effect of the scorer fix | 0 to +2.0 points per run | Report before and after |
| Disk used by the runs before Ori removed finished checkpoints | 44 GB, of which 40 GB checkpoints (27 GB for full fine-tuning alone; 21 GB of it optimizer state) | `du` |
| GPU and slow tests on the busy Mac | 81 min for 30 tests | `time pytest -m "gpu or slow"` |

**Problems found and fixed**

| Problem | Fix |
|---|---|
| `Refund_not_showing_up` and `reverted_card_payment?` could never be read | Answer and names cleaned the same way; the official name is returned |
| DPO at 2e-4 fell to 2.7% and GRPO to 50.5% from LoRA's 68.2% | Lower rates; both now match LoRA within noise |
| ORPO was stopped and restarted 51 times in 25 minutes (stopping it freed the memory that let it start) | Wait after a memory stop |
| ORPO's training time showed 0.6 min | Stage times add every attempt |
| The LoRA rerun would have become the input of new DPO and GRPO runs, and the report's LoRA row | Reruns are skipped. The rerun was made by older code that did not record its tag, so its tag was copied from governor queue job 20 into its `provenance.json`, with a note saying so |

**Open**

| Item | State |
|---|---|
| Checkpoints keep the optimizer state (21 GB here) | Could save the model only; not changed, since a stopped run would then restart its optimizer from zero |
| Measuring 2 GPU jobs at once | Dropped: not enough free memory on the shared Mac (see `docs/experiments.md`) |
| Suggestions S1–S10 | Offered, not started |

## 2026-12-15 — step 9, the training signals

**Changed** (pull request for issue #9)

| Item | State |
|---|---|
| Distillation (teacher labels from `qwen2.5:3b` in Ollama), continued pre-training then supervised, ORPO, KTO, DPO (from run 5's own mistakes), GRPO (reward 1 for the right intent), all on LoRA | Built; every one passed a quick end-to-end check |
| Dependent jobs: input runs fixed at preparation, recorded in provenance | Built |
| Governor memory: floor 2.5 GB, never-measured job 4 GB, doubling capped | Changed |
| Test that the README methods table and `main.yaml` list the same 15 methods | Added |

**Measured**

| Fact | Value | How |
|---|---|---|
| Free memory while other agents worked | 6.8–14.0 GB of 24 GB, changing by the minute | `psutil` |
| Quick checks (16 training messages, 1 pass, 8 test messages, 4 + 4 quiz questions) | All six signals pass; DPO built 32 pairs from 32 spare messages; ORPO's check-set scoring takes 29 s each time | Run folders in the scratchpad |

**Problems found and fixed**

| Problem | Fix |
|---|---|
| Every run stalled: with other programs holding 17 GB, a 4 GB floor plus a 6 GB guess fit nothing, and each memory stop doubled a job's expected memory without limit | Floor 2.5 GB, guess 4 GB (from measurements), doubling capped at 4 GB |
| My quick GPU checks ran alongside the governor's jobs and pushed free memory under the floor, so the governor stopped its jobs | No GPU checks while the governor has jobs running |
| DPO had no pairs when run 5's wrong answers named no intent | Every wrong answer, in the model's own words, is a rejected answer; no mistakes stops with a clear message |
| Runs started from run 5 save a merged full copy, but answering looked for add-ons | The weights folder says what it holds (`adapter_config.json` or `config.json`) and answering follows it |

## 2026-12-15 — step 8, the weights methods

**Changed** (pull request for issue #8)

| Item | State |
|---|---|
| QLoRA through MLX: `quantize` job (4-bit copy), MLX training with kept checkpoints and best-copy choice, MLX answers, add-ons merged into a full-precision copy for the forgetting check | Built, quick check passes |
| Training dispatch and trained-model lookup split out of the main job | Built |
| Runs 4 (last layers), 6 (QLoRA), 7 (DoRA), 8 (IA3), 9 (prompt tuning) in `main.yaml` | Added |

**Measured**

| Fact | Value | How |
|---|---|---|
| Run 1, zero-shot, 1,000 test messages | 1.3% accuracy (±0.7): answered "activate_my_card" every time; HellaSwag 31.4%, PIQA 67.8%; answers 160 s, forgetting check 139 s | `runs/main/20261215T053205Z-zero-shot-8d2cdb67` |
| Quick QLoRA check (40 messages, 5 steps) | 1.42% of weights; 4-bit copy 176 MB; training 92 s | GPU test |
| Quick prompt tuning / IA3 checks | 0.005% / 0.017% of weights | GPU test |

**Problems found and fixed**

| Problem | Fix |
|---|---|
| MLX counts packed 4-bit arrays (8 weights per stored number): QLoRA's share came out 8.3% | The share uses the model's real weight count, read from its safetensors headers (268,098,176) |
| MLX measures the check loss one step before it saves the matching checkpoint | Each loss is matched to the checkpoint saved right after it |

## 2026-12-15 — steps 6 and 7, training, reproduce and the first real runs

**Changed** (pull requests for issues #6 and #7)

| Item | State |
|---|---|
| Training: weights methods, supervised signal, TRL backend with kept checkpoints and resume; runs `lora` and `full` added to `main.yaml` | Built, merged |
| `ftbench reproduce` and `ftbench compare` | Built |
| Spec files now hold every setting, defaults filled in | Fixed |

**Measured**

| Fact | Value | How |
|---|---|---|
| Quick LoRA run (40 messages, 5 steps) | Trains 1.40% of the weights (3.8 M of 271.9 M); weights 48.6 MB; training 88 s, answers on 20 messages 7.5 s | GPU test |
| Quick full fine-tuning run (40 messages, 5 steps) | Weights 1.1 GB; training 114 s | GPU test |
| Forgetting check memory, 100 + 100 questions | Batch 16: free memory fell 8.8 GB (29 s); batch 4: 5.9 GB (34 s); batch 2: 2.9 GB (39 s); batch 1: 3.1 GB (51 s) | Lowest free memory sampled every 0.5 s |

**Problems found and fixed**

| Problem | Fix |
|---|---|
| Both baseline runs ended "failed": the governor's memory stop (free memory under the 4 GB floor) also ended the forgetting check's helper process, and the job reported that as a failure | An error after a stop request is recorded as "stopped" and the job resumes |
| Then a loop: the forgetting check took 8.8 GB, the governor stopped the job, restarted it at once, every 20 s | Forgetting batch size 2 (2.9 GB); each memory stop doubles the job's expected memory |
| The governor's memory peak misses memory the Apple GPU uses (it is not in a process's resident memory) | Doubling on memory stops; noted as a limit in `docs/governor.md` |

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
