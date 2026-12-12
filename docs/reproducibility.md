# Reproducibility

(Planned; this page states the design and is updated as it is built.)

## Every run keeps a complete record

Each run has a folder, `runs/<experiment>/<run-id>/`, which is the source of truth. MLflow shows the same information but is only a viewer.

| File | Contents |
|---|---|
| `spec.yaml` | Fully resolved settings, defaults filled in, seed |
| `provenance.json` | Git commit, uncommitted changes (refused unless `--allow-dirty`, then the diff is saved), `uv.lock` hash, Python and package versions, machine facts, model revision, dataset revision, hashes of the row-ID lists |
| `status.json`, `events.jsonl` | Current state and every state change |
| `metrics.jsonl` | Every training and evaluation metric |
| `resources.jsonl` | CPU and memory samples |
| `stdout.log`, `stderr.log` | Full console output |
| `predictions.parquet` | Every test answer: prompt, raw text, parsed label, right or wrong |
| `result.json` | Final scores, times, sizes |
| `weights/`, `checkpoints/` | Trained weights and every checkpoint |

Files are written atomically. If MLflow is down the run continues, and `ftbench mlflow sync` uploads it later.

## Reproducing a run

| Command | Does |
|---|---|
| `ftbench reproduce <run-id>` | Rebuilds the spec from the run folder, checks that the code commit and `uv.lock` match (refuses on a mismatch unless `--allow-code-change`, which is recorded), queues the rerun tagged with the original run, and compares when it is done |
| `ftbench reproduce --experiment main` | The same for every run of an experiment |
| `ftbench compare <run-a> <run-b>` | Each metric, the difference, the noise band and a verdict |

Results on Apple's GPU are not bit-identical between runs, so the verdict "reproduced" means every score differs by less than the noise band.
