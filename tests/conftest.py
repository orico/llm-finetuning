"""Settings shared by every test."""

import os

import pytest


@pytest.fixture(autouse=True)
def _no_git_hook_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    """Git hooks export GIT_DIR and friends; a test's git command would then act on
    this project's own repository. On 2026-12-14 a `git init` in a test did exactly
    that and marked the main checkout bare."""
    for key in [k for k in os.environ if k.startswith("GIT_")]:
        monkeypatch.delenv(key)
