"""ftbench: compare LLM fine-tuning methods on one small model and one task."""

import os
from importlib.metadata import version

# MLflow prints an advert for an AI coding skill each time it is imported.
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

__version__ = version("ftbench")
