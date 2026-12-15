from pathlib import Path

import pytest

from ftbench.settings import PROJECT_ROOT, Settings


def test_defaults_put_every_folder_under_the_checkout() -> None:
    settings = Settings()

    assert settings.home == PROJECT_ROOT
    assert settings.runs_dir == PROJECT_ROOT / "runs"
    assert settings.mlflow_dir == PROJECT_ROOT / "store" / "mlflow"
    assert settings.mlflow_uri == "http://127.0.0.1:5050"


def test_environment_variables_override_values(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("FTBENCH_HOME", str(tmp_path))
    monkeypatch.setenv("FTBENCH_MLFLOW_PORT", "5099")

    settings = Settings()

    assert settings.runs_dir == tmp_path / "runs"
    assert settings.mlflow_uri == "http://127.0.0.1:5099"


def test_token_is_read_from_the_env_file_and_kept_secret(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("HF_TOKEN=hf_example\n")

    settings = Settings(_env_file=env_file)  # type: ignore[call-arg]

    assert settings.hf_token is not None
    assert settings.hf_token.get_secret_value() == "hf_example"
    assert "hf_example" not in repr(settings)
