"""Delete what a run no longer needs once it has finished in full: its checkpoints.

Checkpoints are only for resuming a stopped run. Ori allowed deleting them once a run is
done (2026-12-15); the trained model in ``weights/``, the answers, results and records stay.
"""

import shutil
from pathlib import Path

from ftbench.runs import atomic
from ftbench.runs.folder import RunFolder, RunState, utc_now


class RunNotFinishedError(RuntimeError):
    """Checkpoints are kept while a run may still need them to resume."""


def folder_bytes(path: Path) -> int:
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def remove_checkpoints(folder: RunFolder) -> int:
    """Delete the checkpoints of a finished run and record it; return the bytes freed. The
    empty ``checkpoints/`` folder stays, so every run folder keeps the same layout."""
    state = (folder.status() or {}).get("state")
    if state != RunState.DONE:
        raise RunNotFinishedError(f"{folder.run_id} is {state}, not done: checkpoints kept")
    path = folder.checkpoints_dir
    if not path.exists() or not any(path.iterdir()):
        return 0
    freed = folder_bytes(path)
    shutil.rmtree(path)
    path.mkdir()
    atomic.append_jsonl(
        folder.removals_file,
        {"time": utc_now().isoformat(), "removed": "checkpoints/", "bytes": freed},
    )
    return freed
