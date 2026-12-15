# Development

## One environment

There is one `pyproject.toml`, one `uv.lock` and one `.venv`, in the main checkout (`~/Projects/llm-finetuneing`). Worktrees use the same `.venv`:

```sh
. scripts/dev-env.sh     # in every shell, in a worktree or the main checkout
scripts/sync-deps.sh     # after pulling or changing dependencies
```

The `.venv` finds ftbench's code through one file, `ftbench.pth`, which must always point at the main checkout. Runs started by the governor use it, so if it pointed at a worktree they would quietly run unmerged code. A plain `uv sync` or `uv run` inside a worktree would rewrite that file. So:

| Setting or rule | What it does |
|---|---|
| `dev-env.sh` sets `UV_PROJECT_ENVIRONMENT` | uv uses the main checkout's `.venv` |
| `dev-env.sh` sets `UV_NO_SYNC=1` | `uv run` and `uv add` never install anything, so they never touch `ftbench.pth` |
| Never run plain `uv sync` in a worktree | It ignores `UV_NO_SYNC` and repoints `ftbench.pth`; if it happens, `uv sync` in the main checkout repairs it, and runs refuse to start meanwhile (see below). uv does not allow `UV_NO_INSTALL_PROJECT` together with `UV_NO_SYNC`, so this cannot be blocked by a setting |
| `dev-env.sh` sets `PYTHONPATH=<this checkout>/src` | `uv run ftbench …` runs this checkout's code |
| pytest's `pythonpath = ["src"]` | Tests always import the code of the checkout they run in |
| pre-commit hooks use `uv run --frozen --no-sync` | Commits never touch `ftbench.pth` |
| Changing dependencies | `uv add <package>` (edits `pyproject.toml` and `uv.lock` only), then `scripts/sync-deps.sh` (installs without touching ftbench) |

Each run also records where its code was imported from and refuses to start if that is not the checkout whose commit it records.

## One change, one worktree, one pull request

```sh
git -C ~/Projects/llm-finetuneing fetch origin
git -C ~/Projects/llm-finetuneing worktree add -b <branch> /tmp/worktrees/llm-finetuneing-<name> origin/main
```

| Stage | Rule |
|---|---|
| While working | Commit and push often (`/tmp` is emptied when the Mac restarts) |
| Pull request | Closes its GitHub issue; fills in the checklist in the template |
| Merge | When the checks pass on this Mac (pre-push hook and `ftbench selftest`) and there are no conflicts: `gh pr merge <n> --merge`. CI does not run on pull requests (limited CI minutes); it is started by hand once at the end of the plan |
| After merge | `git worktree remove …`, `git branch -d …`, `git -C ~/Projects/llm-finetuneing pull`, then `uv sync` in the main checkout (without `dev-env.sh`) |

## Checks

| Check | Command | Where it runs |
|---|---|---|
| Format | `uv run ruff format --check` | pre-commit; CI at the end of the plan |
| Lint | `uv run ruff check` | pre-commit; CI at the end of the plan |
| Types | `uv run mypy` (strict) | pre-commit; CI at the end of the plan |
| Fast tests (no Apple GPU, not slow) | `uv run pytest -m "not gpu and not slow"` | pre-push; CI at the end of the plan |
| Tests that need the Apple GPU, and slow tests (a real MLflow server) | `uv run ftbench selftest` (about 5 minutes) | This Mac only, before merging; the pull request records the result. GitHub's Mac machines have no usable Apple GPU, and slow tests would only use up CI time |

Heavy commands on this shared Mac run at low priority with capped threads, and only when the whole Mac is under 80% CPU: `top -l 2 -s 1` first, then `OMP_NUM_THREADS=4 taskpolicy -b uv run …`.

Install the hooks once per clone: `pre-commit install --hook-type pre-commit --hook-type pre-push`.

## Code rules

| Rule | Meaning here |
|---|---|
| One job per component | Each module and function does one thing; if describing it needs "and", split it |
| Behind small interfaces | Callers use `Task`, `Trainer`, `Tracker`, `Generator` and so on, never a library directly |
| No copies | A new method is a config entry, not a new copy of training code |
| No magic numbers | Limits live in `settings.py`; method settings in `configs/` |
| Errors at the right layer | Raised where they happen; handled by the run worker (run marked failed, traceback saved) or the governor (requeue or report) |
| Never delete files from code | Outputs are kept; tools only report what takes space. One exception (decision 0009): a run's checkpoints are deleted once it is done, by `runs/cleanup.py` |
| Keep all data | Downloads keep every row; selection happens when reading |
| Tests for changed behaviour | Every pull request adds or updates tests for what it changes |

## Documentation

| Change | Update |
|---|---|
| New or changed command, setup step or folder | `README.md` |
| Structure | `docs/architecture.md` |
| Method | `docs/methods.md` |
| Experiment design or results | `docs/experiments.md` |
| A decision with alternatives | New `docs/decisions/NNNN-title.md` |
| Every working session | Dated entry in `WORKLOG.md` |
