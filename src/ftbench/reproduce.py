"""Rerun any job from its saved record, and compare two runs within their noise bands."""

import hashlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ftbench.config import JobSpec
from ftbench.governor.queue import Queue
from ftbench.runs import RunFolder, atomic
from ftbench.runs.provenance import code_root, read_code_state

REPRODUCES_TAG = "reproduces"


class RunNotFoundError(LookupError):
    """No run folder has this run id."""


class CodeChangedError(RuntimeError):
    """The code or locked packages differ from the run's; rerunning would not reproduce it."""


def find_run(runs_dir: Path, run_id: str) -> RunFolder:
    matches = sorted(runs_dir.glob(f"*/{run_id}/spec.yaml"))
    if not matches:
        raise RunNotFoundError(f"no run {run_id!r} under {runs_dir}")
    return RunFolder(matches[0].parent)


@dataclass(frozen=True)
class CodeDifference:
    item: str
    recorded: str
    now: str


def code_differences(folder: RunFolder) -> list[CodeDifference]:
    """What differs between the code that made the run and the code that would rerun it."""
    recorded = atomic.read_json(folder.provenance_file)["code"]
    root = code_root()
    now_lock = root / "uv.lock"
    now = {
        "commit": read_code_state(root).commit,
        "uv.lock SHA-256": hashlib.sha256(now_lock.read_bytes()).hexdigest()
        if now_lock.exists()
        else "",
    }
    before = {"commit": recorded["commit"], "uv.lock SHA-256": recorded["uv_lock_sha256"] or ""}
    return [CodeDifference(k, before[k], now[k]) for k in now if before[k] != now[k]]


def reproduce(
    folder: RunFolder, queue: Queue, *, allow_code_change: bool
) -> tuple[int, list[CodeDifference]]:
    """Queue the run's exact spec again, tagged with the run it reproduces."""
    differences = code_differences(folder)
    if differences and not allow_code_change:
        listed = "; ".join(
            f"{d.item}: {d.recorded[:12]} then, {d.now[:12]} now" for d in differences
        )
        raise CodeChangedError(
            f"code differs from run {folder.run_id} ({listed}); pass --allow-code-change"
        )
    tags = {REPRODUCES_TAG: folder.run_id}
    if differences:
        tags["code_changed"] = "; ".join(d.item for d in differences)
    (job_id,) = queue.submit([JobSpec.model_validate(folder.read_spec())], tags=tags)
    return job_id, differences


@dataclass(frozen=True)
class MetricComparison:
    metric: str
    a: float
    b: float
    band: float | None
    """Half-width of the 95% band of the difference; None where no band applies."""

    @property
    def difference(self) -> float:
        return self.b - self.a

    @property
    def within_noise(self) -> bool | None:
        return None if self.band is None else abs(self.difference) <= self.band


def _combined(band_a: float, band_b: float) -> float:
    return math.sqrt(band_a**2 + band_b**2)


def compare_results(a: dict[str, Any], b: dict[str, Any]) -> list[MetricComparison]:
    """Every score of two method runs; accuracy and forgetting scores carry a noise band."""
    rows = [
        MetricComparison(
            "accuracy",
            a["scores"]["accuracy"],
            b["scores"]["accuracy"],
            _combined(a["scores"]["accuracy_band"], b["scores"]["accuracy_band"]),
        ),
        MetricComparison("macro_f1", a["scores"]["macro_f1"], b["scores"]["macro_f1"], None),
        MetricComparison("unreadable", a["scores"]["unreadable"], b["scores"]["unreadable"], None),
    ]
    for quiz in sorted(a["forgetting"]):
        qa, qb = a["forgetting"][quiz], b["forgetting"][quiz]
        rows.append(
            MetricComparison(
                f"{quiz}_accuracy",
                qa["accuracy"],
                qb["accuracy"],
                _combined(qa["band"], qb["band"]),
            )
        )
    for stage in sorted(set(a.get("seconds", {})) & set(b.get("seconds", {}))):
        rows.append(
            MetricComparison(f"seconds_{stage}", a["seconds"][stage], b["seconds"][stage], None)
        )
    return rows


def reproduced(rows: list[MetricComparison]) -> bool:
    """Reproduced when every score with a noise band agrees within it. Bit-identical
    results are not expected on the Apple GPU."""
    return all(row.within_noise is not False for row in rows)


VOLATILE_KEYS = frozenset({"modified_at", "folder"})
"""Result fields that record when or where, not what: ignored when comparing."""


def _without_volatile(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_volatile(v) for k, v in value.items() if k not in VOLATILE_KEYS}
    if isinstance(value, list):
        return [_without_volatile(v) for v in value]
    return value


def same_result_files(a: RunFolder, b: RunFolder) -> bool:
    """For jobs without scores (data download, teacher labels): the same results."""
    first = _without_volatile(atomic.read_json(a.result_file))
    second = _without_volatile(atomic.read_json(b.result_file))
    return bool(first == second)
