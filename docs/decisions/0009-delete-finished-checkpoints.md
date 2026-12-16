# 0009 — Checkpoints are deleted only when a whole experiment has ended

Date: 2026-12-15. Status: accepted (revised the same day).

**Decision.** Nothing deletes checkpoints while an experiment is going. Once every job of an experiment has ended, `ftbench clean-checkpoints <experiment>` deletes the checkpoints of its finished (done) runs and records the space freed in each run's `removed.jsonl`. It refuses while the governor still has a job of that experiment queued, running or frozen, or while any run folder of it is running or stopped. Failed and cancelled runs keep theirs. The trained model (`weights/`), the answers, results and records are never deleted.

**Why.** Checkpoints only serve to resume a stopped run. The 16 Banking77 runs left 40 GB of them (27 GB for full fine-tuning alone, 21 GB of it optimizer state), and Ori had to delete them by hand.

**History.** The first version (pull request #27) deleted a run's checkpoints right after that run finished. Ori withdrew that the same day: checkpoints may be deleted "only at the end of an experiment". Under the first version, 4 finished runs lost their checkpoints (1.98 GB; recorded in their `removed.jsonl`); their trained models and results were untouched.

**Cost.** After clean-up a run can no longer be continued from a mid-training state. `ftbench reproduce` reruns a run from its record, so a run can still be rebuilt.

**Model files (2026-12-16).** Ori: saved models need no backup, results do. Once an experiment has ended, `ftbench clean-models <experiment>` deletes every run's model files: `weights/`, `fused/` (full-size copies for the quiz check), `domain-adapter/` and `checkpoints/`, from done, failed and cancelled runs alike. Answers (`predictions.parquet`), scores (`result.json`), records and logs stay. The size of each run's weight files is recorded in `removed.jsonl`, and the report reads it from there, so its "Saved size" column survives.
