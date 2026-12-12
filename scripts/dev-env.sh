#!/bin/sh
# Point uv at the one shared environment in the main checkout, so every
# worktree uses the same .venv instead of creating its own.
#
#   . scripts/dev-env.sh        (source it from a worktree or the main checkout)
#
# Setting: FTBENCH_MAIN_CHECKOUT (default: the first worktree git lists, which
# is always the main checkout).
MAIN="${FTBENCH_MAIN_CHECKOUT:-$(git worktree list --porcelain | awk '/^worktree /{print $2; exit}')}"
export UV_PROJECT_ENVIRONMENT="$MAIN/.venv"
echo "uv environment: $UV_PROJECT_ENVIRONMENT"
