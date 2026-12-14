#!/bin/sh
# Install the dependencies in this checkout's uv.lock into the shared .venv,
# without removing or repointing the ftbench install (which must keep pointing
# at the main checkout). Safe to run from a worktree.
#
#   scripts/sync-deps.sh
set -eu
. "$(dirname "$0")/dev-env.sh"
uv sync --frozen --inexact --no-install-project --all-groups
