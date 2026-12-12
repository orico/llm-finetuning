# Development

## One environment

There is one `pyproject.toml`, one `uv.lock` and one `.venv`, in the main checkout (`~/Projects/llm-finetuneing`). Worktrees use the same `.venv`:

```sh
. scripts/dev-env.sh   # sets UV_PROJECT_ENVIRONMENT to the main checkout's .venv
uv sync
```

While a worktree is in use, the editable install points at it. After a merge, run `uv sync` in the main checkout to point it back.

## One change, one worktree, one pull request

```sh
git -C ~/Projects/llm-finetuneing fetch origin
git -C ~/Projects/llm-finetuneing worktree add -b <branch> /tmp/worktrees/llm-finetuneing-<name> origin/main
```

| Stage | Rule |
|---|---|
| While working | Commit and push often (`/tmp` is emptied when the Mac restarts) |
| Pull request | Closes its GitHub issue; fills in the checklist in the template |
| Merge | When CI is green, the local GPU tests pass and there are no conflicts: `gh pr merge <n> --merge` |
| After merge | `git worktree remove …`, `git branch -d …`, `git -C ~/Projects/llm-finetuneing pull`, `uv sync` |

## Checks

| Check | Command | Where it runs |
|---|---|---|
| Format | `uv run ruff format --check` | pre-commit, CI |
| Lint | `uv run ruff check` | pre-commit, CI |
| Types | `uv run mypy` (strict) | pre-commit, CI |
| Tests without the Apple GPU | `uv run pytest -m "not gpu"` | pre-push, CI |
| Tests that need the Apple GPU | `uv run pytest -m gpu` (later: `ftbench selftest`) | This Mac, before merging. GitHub's Mac machines have no usable Apple GPU |

Install the hooks once per clone: `pre-commit install --hook-type pre-commit --hook-type pre-push`.

## Code rules

| Rule | Meaning here |
|---|---|
| One job per component | Each module and function does one thing; if describing it needs "and", split it |
| Behind small interfaces | Callers use `Task`, `Trainer`, `Tracker`, `Generator` and so on, never a library directly |
| No copies | A new method is a config entry, not a new copy of training code |
| No magic numbers | Limits live in `settings.py`; method settings in `configs/` |
| Errors at the right layer | Raised where they happen; handled by the run worker (run marked failed, traceback saved) or the governor (requeue or report) |
| Never delete files from code | Checkpoints and outputs are kept; tools only report what takes space |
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
