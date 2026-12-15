# 0009 — A finished run's checkpoints are deleted

Date: 2026-12-15. Status: accepted.

**Decision.** When a run has finished every stage and is marked done, `runner.execute_run` deletes its `checkpoints/` folder (`runs/cleanup.py`) and records the space freed in the run's `removed.jsonl`. A run that is running, stopped or failed keeps its checkpoints, since it may resume from them. The trained model (`weights/`), the answers, results and records are never deleted. The setting `keep_checkpoints` (environment variable `FTBENCH_KEEP_CHECKPOINTS=true`) turns this off.

**Why.** Checkpoints only serve to resume a stopped run. The 16 Banking77 runs left 40 GB of them (27 GB for full fine-tuning alone, 21 GB of it optimizer state), and Ori had to delete them by hand. On 2026-12-15 Ori allowed it: "at the end of each run finished and completed in full, delete checkpoints".

**Cost.** A finished run can no longer be continued from a mid-training state, and the copies in between are gone. `ftbench reproduce` reruns a run from its record, so a run can still be rebuilt.
