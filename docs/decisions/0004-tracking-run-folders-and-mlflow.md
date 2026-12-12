# 0004 — Tracking: run folders as source of truth, MLflow as viewer

Date: 2026-12-12. Status: accepted (chosen by Ori).

**Decision.** Build tracking fresh in this project: each run writes a complete folder (`runs/<experiment>/<run-id>/`), and MLflow receives the same information for viewing. MLflow is installed in this project's `.venv` and served locally from SQLite on port 5050.

**Alternatives.**

| Option | Why not |
|---|---|
| Reuse `run_record` from the movie-thesis repo as a shared package | Needs extraction work in another repo first |
| Path dependency on movie-thesis | Pulls in that whole project and its dependencies; couples the repos |
| MLflow in Docker | Not present in Docker on this Mac; not needed |

**Consequence.** If MLflow is down, runs continue and `ftbench mlflow sync` uploads them later.
