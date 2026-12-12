# Governor

The governor is a background program that starts, watches and controls experiment runs. It keeps the Mac within its limits and keeps going when the terminal closes. (Planned; this page states the design and is updated as it is built.)

| Concern | Behaviour |
|---|---|
| Detached | `ftbench governor start` launches it in a new session, with a pid file, a log and a lock against a second copy. It keeps the Mac awake (`caffeinate -i`) while runs are active |
| One job per process | Each run is its own process doing one job; no worker pools inside runs |
| Parallel where possible | Runs are `gpu` (training, local generation, Ollama) or `cpu` (data, reports, sync). Default: 1 GPU run and up to 2 CPU runs at once. More GPU runs only if a measurement shows they finish sooner together |
| CPU at most 80% | Thread counts set per run before libraries load (share of 8 of 10 cores); the daemon freezes the newest run if total CPU stays above 80% for 30 s, and thaws it below 70% |
| Memory | A run starts only if free memory covers its expected peak × 1.2 plus a 4 GB floor. Under the floor, the newest run is stopped cleanly (checkpoint saved) and requeued. Freezing is not used for memory, because a frozen process keeps its memory |
| Disk | A run starts only if free disk covers its expected output plus a 5 GB floor. Under the floor, all runs are frozen and the problem reported. Nothing is deleted by code |
| Dependencies | A run can wait for other jobs (for example DPO waits for the LoRA run); if one fails, it is marked blocked |
| By hand | `ftbench freeze/thaw/cancel <run-id|all>`; `ftbench governor pause/resume` stops or restarts new starts. Runs frozen by hand are never thawed automatically |
| Crash safety | The queue lives in SQLite on disk. After a restart the governor re-adopts live runs and requeues dead ones (up to 3 attempts); runs resume from their last checkpoint |

All limits live in `settings.py` and can be overridden with environment variables.
