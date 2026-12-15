"""Build the tracker a job reports through: files always, MLflow when its server answers."""

import logging
import urllib.error
import urllib.request

from mlflow import MlflowClient

from ftbench.runs import RunFolder
from ftbench.settings import Settings
from ftbench.tracking.base import Tracker
from ftbench.tracking.fanout import FanoutTracker
from ftbench.tracking.files import FileTracker
from ftbench.tracking.mlflow_tracker import MlflowTracker, configure_client_environment

logger = logging.getLogger(__name__)

HEALTH_PATH = "/health"


def mlflow_is_up(settings: Settings) -> bool:
    """True when the MLflow server answers its health check."""
    try:
        with urllib.request.urlopen(
            settings.mlflow_uri + HEALTH_PATH, timeout=settings.mlflow_request_timeout_s
        ) as response:
            return bool(response.status == 200)
    except (urllib.error.URLError, TimeoutError, ConnectionError):
        return False


def mlflow_client(settings: Settings) -> MlflowClient:
    configure_client_environment(settings)
    return MlflowClient(tracking_uri=settings.mlflow_uri)


def build_tracker(folder: RunFolder, settings: Settings) -> Tracker:
    mirrors: list[Tracker] = []
    if mlflow_is_up(settings):
        mirrors.append(MlflowTracker(mlflow_client(settings), folder))
    else:
        logger.warning(
            "MLflow is not answering at %s; run %s is recorded in its folder only. "
            "`ftbench mlflow sync` sends it later.",
            settings.mlflow_uri,
            folder.run_id,
        )
    return FanoutTracker(FileTracker(folder), mirrors)
