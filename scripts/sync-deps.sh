#!/bin/sh
# Install the dependencies in this checkout's uv.lock into the shared .venv,
# without removing or repointing the ftbench install (which must keep pointing
# at the main checkout). Safe to run from a worktree.
#
#   scripts/sync-deps.sh
set -eu
. "$(dirname "$0")/dev-env.sh"
env -u UV_NO_SYNC uv sync --frozen --inexact --no-install-project --all-groups
