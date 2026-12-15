import subprocess
from pathlib import Path

import pytest

from ftbench.runs.provenance import (
    CodeCheckError,
    CodeState,
    capture_provenance,
    check_code,
    read_code_state,
)


def _state(root: Path, *, dirty: bool = False, on_main: bool = True) -> CodeState:
    return CodeState(root=root, commit="a" * 40, dirty=dirty, on_main=on_main, diff="")


def test_clean_merged_code_in_the_expected_checkout_passes(tmp_path: Path) -> None:
    check_code(_state(tmp_path), expected_root=tmp_path, allow_dirty=False, allow_unmerged=False)


def test_code_imported_from_another_checkout_is_refused(tmp_path: Path) -> None:
    with pytest.raises(CodeCheckError, match="imported from"):
        check_code(
            _state(tmp_path / "worktree"),
            expected_root=tmp_path / "main",
            allow_dirty=True,
            allow_unmerged=True,
        )


@pytest.mark.parametrize(
    ("dirty", "on_main", "message"),
    [(True, True, "uncommitted"), (False, False, "not on origin/main")],
)
def test_dirty_or_unmerged_code_is_refused_unless_allowed(
    tmp_path: Path, dirty: bool, on_main: bool, message: str
) -> None:
    state = _state(tmp_path, dirty=dirty, on_main=on_main)

    with pytest.raises(CodeCheckError, match=message):
        check_code(state, expected_root=None, allow_dirty=False, allow_unmerged=False)
    check_code(state, expected_root=None, allow_dirty=True, allow_unmerged=True)


def test_provenance_records_code_packages_machine_and_extras(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)

    record = capture_provenance(
        _state(tmp_path), allowed={"dirty": False}, extra={"model_revision": "abc"}
    )

    assert record["code"]["commit"] == "a" * 40
    assert record["code"]["allowed"] == {"dirty": False}
    assert "torch" in record["packages"]
    assert record["machine"]["chip"]
    assert record["model_revision"] == "abc"


def test_git_location_variables_from_a_hook_do_not_redirect_the_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    inspected, other = tmp_path / "inspected", tmp_path / "other"
    for repo in (inspected, other):
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                str(repo),
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@t",
                "commit",
                "-q",
                "--allow-empty",
                "-m",
                repo.name,
            ],
            check=True,
        )
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))

    state = read_code_state(inspected)

    expected = subprocess.run(
        ["git", "-C", str(inspected), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
        env={"PATH": "/usr/bin:/bin"},
    ).stdout.strip()
    assert state.commit == expected
