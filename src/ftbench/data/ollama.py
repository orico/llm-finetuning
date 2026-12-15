"""Models served by Ollama (the local model runner): pull them, record the version pulled."""

import json
import subprocess
from dataclasses import dataclass
from urllib.request import urlopen

OLLAMA_API = "http://127.0.0.1:11434/api"
REQUEST_TIMEOUT_S = 30.0


@dataclass(frozen=True)
class OllamaModel:
    """A model in Ollama's library. Tags can move, so the pulled digest is recorded each time."""

    name: str


TEACHER = OllamaModel("qwen2.5:3b")


class OllamaError(RuntimeError):
    """Ollama is not running, or the model could not be pulled."""


def pull(model: OllamaModel) -> dict[str, object]:
    """Pull the model (a no-op if it is current) and return Ollama's record of it."""
    completed = subprocess.run(
        ["ollama", "pull", model.name], capture_output=True, text=True, check=False
    )
    if completed.returncode != 0:
        raise OllamaError(f"ollama pull {model.name} failed: {completed.stderr.strip()}")
    return installed(model)


def installed(model: OllamaModel) -> dict[str, object]:
    """Ollama's record of an installed model: name, digest, size, details."""
    with urlopen(f"{OLLAMA_API}/tags", timeout=REQUEST_TIMEOUT_S) as response:
        models = json.load(response)["models"]
    for entry in models:
        if entry["name"] == model.name:
            record: dict[str, object] = entry
            return record
    raise OllamaError(f"{model.name} is not installed in Ollama")
