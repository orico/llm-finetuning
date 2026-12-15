# Governor

The governor is a background program that starts, watches and controls experiment runs. It keeps the Mac within its limits and keeps going when the terminal closes. Built in step 3; every row below is covered by a test.

| Concern | Behaviour |
|---|---|
| Detached | `ftbench governor start` launches it in a new session, with a pid file, a log and a lock against a second copy. It keeps the Mac awake (`caffeinate -i`) while runs are active |
| One job per process | Each run is its own process doing one job; no worker pools inside runs |
| Parallel where possible | Runs are `gpu` (training, local generation, Ollama) or `cpu` (data, reports, sync). Default: 1 GPU run and up to 2 CPU runs at once. More GPU runs only if a measurement shows they finish sooner together |
| CPU at most 80% | Thread counts set per run before libraries load (4 threads each, so two jobs use at most 8 of 10 cores). The CPU measured is the **whole Mac's**, every program including other agents' work, averaged over 10 s: above 80% for 30 s the newest job is frozen; below 70% it is thawed. New jobs start only below 70% |
| Memory | A run starts only if free memory covers its expected peak × 1.2 plus a 2.5 GB floor (4 GB for a run never measured). Under the floor, the newest run is stopped cleanly (checkpoint saved) and requeued. It may not start again for 1 minute, and each further memory stop doubles that wait, up to 15 minutes: stopping a run frees the very memory that lets it start, so without the wait ORPO was stopped and restarted 51 times in 25 minutes on 2026-12-15. Freezing is not used for memory, because a frozen process keeps its memory |
| Disk | A run starts only if free disk covers its expected output plus a 5 GB floor. Under the floor, all runs are frozen and the problem reported. Nothing is deleted by code |
| Dependencies | A run can wait for other jobs (for example DPO waits for the LoRA run); if one fails, it is marked blocked |
| By hand | `ftbench freeze/thaw/cancel <run-id|all>`; `ftbench governor pause/resume` stops or restarts new starts. Runs frozen by hand are never thawed automatically |
| Crash safety | The queue lives in SQLite on disk. After a restart the governor re-adopts live runs and requeues dead ones (up to 3 attempts); runs resume from their last checkpoint |

All limits live in `settings.py` and can be overridden with environment variables.

## Using it

```sh
ftbench governor start                       # once; survives closing the terminal
ftbench submit configs/experiments/main.yaml # queue an experiment's jobs (--job to pick some)
ftbench status                               # table of jobs: state, starts, peak memory, folder, error
ftbench logs 3 --follow                      # a job's console output
ftbench freeze 3 / thaw 3 / cancel 3         # or `all`
ftbench governor pause / resume / stop       # stop leaves running jobs alive; the next start adopts them
```

| File | Holds |
|---|---|
| `store/governor/queue.db` | The queue (SQLite) |
| `store/governor/daemon.log` | What the governor decided and why |
| `store/governor/daemon.pid`, `daemon.lock` | Its process id (overwritten), and the lock that prevents a second copy (never removed) |

## Tested behaviour

| Test | Shows |
|---|---|
| Decision rules (unit tests) | Start order, per-class limits, dependencies and blocking, CPU freeze only after 30 s, thaw of automatic freezes only, memory floor with measured peaks, the doubling wait after a memory stop, disk freeze, pause |
| Real job processes, faked machine reading | A job runs in its own process; high CPU freezes it (process state "stopped") and calm CPU thaws it; low memory stops it and it resumes from its saved step with every step logged once; `kill -9` restarts it and it resumes; a job waiting on a failed one is blocked; cancel ends a running job |
| Detached | `ftbench governor start` from a separate process runs a submitted job to the end, then `stop` |

## Not done, and why

| Item in the plan | State |
|---|---|
| Measure whether 2 GPU jobs at once finish sooner than one after another | Moved to step 6: it needs real training jobs, which arrive there. `max_gpu_jobs` stays 1 until then |
| The governor updates the progress side bar after each job | Dropped: the side bar's steps belong to the working session, which reports them itself |
| Exact memory per job | Not possible from outside: memory the Apple GPU uses is not in a process's resident memory. The governor measures resident memory and doubles a job's expected memory each time it has to stop it for memory |
