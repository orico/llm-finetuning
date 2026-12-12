# Work log

Newest entry first. Each entry: what changed, numbers measured, decisions, open problems.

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
