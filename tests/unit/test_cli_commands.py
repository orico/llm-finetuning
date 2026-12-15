from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from ftbench.cli import app
from ftbench.settings import get_settings


@pytest.fixture(autouse=True)
def _temporary_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("FTBENCH_HOME", str(tmp_path))
    monkeypatch.setenv("FTBENCH_MLFLOW_PORT", "9")
    monkeypatch.setenv("FTBENCH_MLFLOW_REQUEST_TIMEOUT_S", "0.5")
    get_settings.cache_clear()


def test_mlflow_status_prints_a_table_when_the_server_is_down() -> None:
    result = CliRunner().invoke(app, ["mlflow", "status"])

    assert result.exit_code == 0
    assert "| Answering | no |" in result.stdout


def test_mlflow_sync_refuses_when_the_server_is_down() -> None:
    result = CliRunner().invoke(app, ["mlflow", "sync"])

    assert result.exit_code == 1
    assert "ftbench mlflow up" in result.stdout


def test_run_executes_one_job_of_an_experiment_file(tmp_path: Path) -> None:
    experiment = tmp_path / "check.yaml"
    experiment.write_text(
        yaml.safe_dump(
            {"experiment": "test", "jobs": [{"name": "check", "kind": "plumbing-check"}]}
        )
    )

    result = CliRunner().invoke(
        app, ["run", str(experiment), "--job", "check", "--allow-dirty", "--allow-unmerged"]
    )

    assert result.exit_code == 0, result.stdout
    assert "| State | done |" in result.stdout
    assert len(list((tmp_path / "runs" / "test").iterdir())) == 1


def test_run_names_the_jobs_when_the_job_is_unknown(tmp_path: Path) -> None:
    experiment = tmp_path / "check.yaml"
    experiment.write_text(
        yaml.safe_dump(
            {"experiment": "test", "jobs": [{"name": "check", "kind": "plumbing-check"}]}
        )
    )

    result = CliRunner().invoke(app, ["run", str(experiment), "--job", "nope"])

    assert result.exit_code == 1
    assert "['check']" in result.stdout


def test_the_example_experiment_in_the_readme_runs() -> None:
    example = Path(__file__).resolve().parents[2] / "configs" / "experiments" / "check.yaml"

    result = CliRunner().invoke(
        app, ["run", str(example), "--job", "check", "--allow-dirty", "--allow-unmerged"]
    )

    assert result.exit_code == 0, result.stdout
    assert "| State | done |" in result.stdout
