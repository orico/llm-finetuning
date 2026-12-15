# Reproducibility

Built in steps 2 (run folders), 3 (governor) and 7 (reproduce and compare).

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
| `weights/`, `checkpoints/` | Trained weights; every checkpoint while the run may still resume. Once the whole experiment has ended, `ftbench clean-checkpoints <experiment>` deletes them (decision 0009) and `removed.jsonl` records it |

Files are written atomically. If MLflow is down the run continues, and `ftbench mlflow sync` uploads it later.

## Reproducing a run

| Command | Does |
|---|---|
| `ftbench reproduce <run-id> [--wait]` | Queues the run's saved spec again (every setting, defaults included), tagged `reproduces=<run-id>`. Refuses when the code commit or `uv.lock` differ unless `--allow-code-change`, which is recorded on the job. Works for any job kind: data download, teacher labels, training runs. With `--wait` it compares when the rerun is done |
| `ftbench reproduce --experiment main` | The same for the latest finished run of every job of the experiment |
| `ftbench compare <run-a> <run-b>` | Each score, the difference, the combined 95% band (√(band a² + band b²)) and whether the difference is within it; verdict "reproduced" when every banded score is. Jobs without scores compare their result files, ignoring time and place fields. Bit-identical results are not expected on the Apple GPU |

Results on Apple's GPU are not bit-identical between runs, so the verdict "reproduced" means every score differs by less than the noise band.
