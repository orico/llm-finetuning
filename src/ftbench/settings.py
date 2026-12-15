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

    # Governor: the background program that starts and limits jobs.
    cpu_limit_percent: float = Field(
        default=80.0, description="Whole-Mac CPU use (all programs) above which jobs are frozen."
    )
    cpu_resume_percent: float = Field(
        default=70.0,
        description="Whole-Mac CPU use below which frozen jobs are thawed and new ones start.",
    )
    cpu_window_s: float = Field(default=10.0, description="CPU use is averaged over this window.")
    cpu_over_limit_s: float = Field(
        default=30.0, description="How long CPU must stay above the limit before a freeze."
    )
    memory_floor_gb: float = Field(
        default=2.5,
        description="Free memory always kept; below it the newest job is stopped. Measured "
        "need of a run: about 2.2 GB resident, and a 2.9 GB drop in free memory during the "
        "forgetting check; a higher floor blocked every run while other programs held 17 GB.",
    )
    default_job_memory_gb: float = Field(
        default=4.0,
        description="Expected peak memory of a job never measured before (measured runs: "
        "about 2.2 GB resident, plus GPU memory that resident memory does not show).",
    )
    memory_margin: float = Field(
        default=1.2, description="Measured peak memory is multiplied by this when planning."
    )
    memory_retry_s: float = Field(
        default=60.0,
        description="After a memory stop a job waits this long before it may start again; "
        "each further memory stop doubles the wait. Without it ORPO was stopped and restarted "
        "51 times in 25 minutes, since stopping it freed the memory that let it start.",
    )
    memory_retry_max_s: float = Field(
        default=900.0, description="The longest wait after a memory stop."
    )
    disk_floor_gb: float = Field(
        default=5.0, description="Free disk always kept; below it every job is frozen."
    )
    default_job_disk_gb: float = Field(default=2.0, description="Expected output of a job.")
    max_gpu_jobs: int = Field(default=1, description="GPU jobs allowed at once.")
    max_cpu_jobs: int = Field(default=2, description="CPU jobs allowed at once.")
    max_attempts: int = Field(default=3, description="Starts of a job before it counts as failed.")
    threads_per_job: int = Field(
        default=4, description="CPU threads each job may use (8 of 10 cores for 2 jobs)."
    )
    tick_s: float = Field(default=2.0, description="Seconds between governor checks.")
    keep_checkpoints: bool = Field(
        default=False,
        description="Keep a run's checkpoints after it has finished in full. By default they "
        "are deleted then (Ori, 2026-12-15): they only serve to resume a stopped run, and "
        "full fine-tuning alone left 27 GB of them.",
    )
    stop_grace_s: float = Field(
        default=120.0, description="Seconds a stopped job gets to save before it is killed."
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
    def governor_dir(self) -> Path:
        return self.store_dir / "governor"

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
