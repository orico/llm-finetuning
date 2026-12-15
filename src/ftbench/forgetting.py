"""The forgetting check in a fresh process.

Run as ``python -m ftbench.forgetting <request.json> <result.json>``.

lm-eval deadlocks in a process that has already loaded a model and used the
tokenizer's threads, so the check always runs in its own process. That also
leaves the memory of the process that asked for it free.
"""

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from ftbench.runs import atomic
from ftbench.runs.provenance import git_environment


class ForgettingCheckError(RuntimeError):
    """The forgetting check's own process failed."""


def run_in_fresh_process(request: dict[str, Any], folder: Path) -> dict[str, Any]:
    """Run the check in a child process; its console output goes to the run folder."""
    request_file, result_file = folder / "forgetting-request.json", folder / "forgetting.json"
    atomic.write_json(request_file, request)
    environment = git_environment() | {"TOKENIZERS_PARALLELISM": "false"}
    with (folder / "forgetting.log").open("ab") as log:
        completed = subprocess.run(
            [sys.executable, "-m", "ftbench.forgetting", str(request_file), str(result_file)],
            stdout=log,
            stderr=log,
            env=environment,
            check=False,
        )
    if completed.returncode != 0:
        raise ForgettingCheckError(f"forgetting check failed; see {folder / 'forgetting.log'}")
    result: dict[str, Any] = atomic.read_json(result_file)
    return result


def main(request_path: str, result_path: str) -> None:
    from ftbench.evaluation import forgetting_check

    request = json.loads(Path(request_path).read_text())
    adapter = request["adapter_dir"]
    result = forgetting_check(
        Path(request["model_dir"]),
        adapter_dir=Path(adapter) if adapter else None,
        questions=request["questions"],
        seed=request["seed"],
        batch_size=request["batch_size"],
    )
    atomic.write_json(Path(result_path), result)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main(sys.argv[1], sys.argv[2])
