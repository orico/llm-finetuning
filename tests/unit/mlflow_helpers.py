"""An MLflow client on a temporary SQLite file whose files also stay in the temporary folder."""

from pathlib import Path

from mlflow import MlflowClient


def sqlite_client(tmp_path: Path, experiment: str) -> MlflowClient:
    """Without a server, MLflow would write run files to ./mlruns in the current folder."""
    client = MlflowClient(tracking_uri=f"sqlite:///{tmp_path / 'mlflow.db'}")
    client.create_experiment(experiment, artifact_location=(tmp_path / "artifacts").as_uri())
    return client
