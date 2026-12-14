#!/bin/sh
# Use the one shared environment (the main checkout's .venv) from any checkout,
# without ever repointing it away from the main checkout's code.
#
#   . scripts/dev-env.sh        (source it from a worktree or the main checkout)
#
# Why: the .venv finds ftbench's code through one file (ftbench.pth). A plain
# `uv sync` or `uv run` inside a worktree rewrites that file to point at the
# worktree, and runs the governor starts from the main checkout would then
# quietly use unmerged code. So:
#   UV_NO_SYNC=1             `uv run` and `uv add` never sync (never touch ftbench.pth)
#   UV_NO_INSTALL_PROJECT=1  an accidental `uv sync` fails loudly instead of repointing
#   PYTHONPATH=<this>/src    this checkout's code is imported first
# To change dependencies from a worktree: `uv add <pkg>` (only edits pyproject and
# uv.lock here), then `scripts/sync-deps.sh`.
#
# Setting: FTBENCH_MAIN_CHECKOUT (default: the first worktree git lists, which
# is always the main checkout).
MAIN="${FTBENCH_MAIN_CHECKOUT:-$(git worktree list --porcelain | awk '/^worktree /{print $2; exit}')}"
HERE="$(git rev-parse --show-toplevel)"
export UV_PROJECT_ENVIRONMENT="$MAIN/.venv"
export UV_NO_SYNC=1
export UV_NO_INSTALL_PROJECT=1
export PYTHONPATH="$HERE/src"
echo "uv environment: $UV_PROJECT_ENVIRONMENT; code imported from: $PYTHONPATH"
