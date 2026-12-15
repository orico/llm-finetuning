"""Every path, limit and service address in one place.

Each value can be overridden by an environment variable named ``FTBENCH_<FIELD>``
(for example ``FTBENCH_MLFLOW_PORT=5051``). Secrets come from the project's
``.env`` file; ``FTBENCH_ENV_FILE`` points at another one (worktrees use the main
checkout's, see ``scripts/dev-env.sh``).
"""

import os
from functools import cache
from pathlib import Path

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
"""The checkout this code was imported from (``<checkout>/src/ftbench/settings.py``)."""

ENV_FILE_VARIABLE = "FTBENCH_ENV_FILE"


class Settings(BaseSettings):
    """Paths, limits and service addresses. Build with :func:`get_settings`."""

    model_config = SettingsConfigDict(env_prefix="FTBENCH_", extra="ignore", frozen=True)

    home: Path = Field(
        default=PROJECT_ROOT,
        description="Folder holding data/, runs/ and store/.",
    )
    hf_token: SecretStr | None = Field(
        default=None,
        validation_alias=AliasChoices("HF_TOKEN", "FTBENCH_HF_TOKEN"),
        description="Hugging Face access token (needed for the gated Gemma model).",
    )
    mlflow_host: str = Field(default="127.0.0.1", description="Address MLflow listens on.")
    mlflow_port: int = Field(default=5050, description="Port MLflow listens on.")
    mlflow_start_timeout_s: float = Field(
        default=60.0, description="How long `ftbench mlflow up` waits for the server."
    )
    mlflow_stop_timeout_s: float = Field(
        default=15.0, description="How long `ftbench mlflow down` waits before force-stopping."
    )
    mlflow_request_timeout_s: float = Field(
        default=5.0, description="Timeout of one request to the MLflow server."
    )
    mlflow_request_retries: int = Field(
        default=0,
        description="Retries of a failed MLflow request; 0 so a run never waits on a down server.",
    )

    @property
    def data_dir(self) -> Path:
        return self.home / "data"

    @property
    def runs_dir(self) -> Path:
        return self.home / "runs"

    @property
    def store_dir(self) -> Path:
        return self.home / "store"

    @property
    def mlflow_dir(self) -> Path:
        return self.store_dir / "mlflow"

    @property
    def mlflow_uri(self) -> str:
        return f"http://{self.mlflow_host}:{self.mlflow_port}"


def env_file() -> Path:
    """The ``.env`` file secrets are read from."""
    return Path(os.environ.get(ENV_FILE_VARIABLE, PROJECT_ROOT / ".env"))


@cache
def get_settings() -> Settings:
    """The settings for this process, read once."""
    return Settings(_env_file=env_file())  # type: ignore[call-arg]
